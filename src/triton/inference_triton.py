import torch
from sentencepiece import SentencePieceProcessor
from tqdm import tqdm
from typing import Optional
import json
import time
from pathlib import Path
from src.models.config import Config
from self_attn_kernel import FusedSelfAttention
from src.models.utils import RMSNorm
from src.models.layers import FFN
import torch.nn as nn


class EncoderBlockTriton(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        
        self.n_head = config.n_head
        self.dim = config.dim
        self.head_dim = config.dim // config.n_head

        self.attention = FusedSelfAttention(config)
        self.ffn = FFN(config)
        
        self.attn_norm = RMSNorm(config.dim, eps=config.eps)
        self.ffn_norm = RMSNorm(config.dim, eps=config.eps)
    
    def forward(self, x: torch.Tensor, start_pos: int):
        h = x + self.attention.forward(self.attn_norm(x), start_pos)
        out = h + self.ffn.forward(self.ffn_norm(h))
        return out


class TransformerTriton(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        
        assert config.vocab_size != -1, "Vocab size must be set"
        
        self.config = config
        self.vocab_size = config.vocab_size
        self.n_layers = config.n_layers
        self.n_head = config.n_head
        
        self.te = nn.Embedding(config.vocab_size, config.dim)
        
        self.layers = nn.ModuleList()
        for _ in range(config.n_layers):
            self.layers.append(EncoderBlockTriton(config))
        
        self.norm = RMSNorm(config.dim, eps=config.eps)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
    
    def forward(self, tokens: torch.Tensor, start_pos: int):
        B, L = tokens.shape
        assert L == 1, "Only one token at a time can be processed"
        
        h = self.te(tokens)
        
        for layer in self.layers:
            h = layer(h, start_pos)
        
        h = self.norm(h)
        output = self.lm_head(h).float()
        return output


class LLaMaTriton:
    def __init__(self, model: TransformerTriton, tokenizer: SentencePieceProcessor, config: Config):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
    
    @staticmethod
    def build(
        checkpoints_dir: Optional[str],
        tokenizer_path: Optional[str],
        load_model: bool,
        max_seq_len: int,
        max_batch_size: int,
        device: str,
        vocab_size: int = 32000
    ):
        start = time.time()
        
        checkpoint = None
        params = {}
        
        if load_model and checkpoints_dir:
            checkpoints = sorted(Path(checkpoints_dir).glob("*.pth"))
            assert len(checkpoints) > 0, "No checkpoints found"
            chk_path = checkpoints[0]
            print(f"Loading checkpoint {chk_path}")
            checkpoint = torch.load(chk_path, map_location="cpu")
            print(f"Loaded checkpoint in {time.time() - start:.2f}s")
            
            params_path = Path(checkpoints_dir) / "params.json"
            if params_path.exists():
                with open(params_path, "r") as f:
                    params = json.loads(f.read())
        
        config = Config(
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
            device=device,
            vocab_size=vocab_size,
            **params
        )
        
        tokenizer = None
        if tokenizer_path:
            tokenizer = SentencePieceProcessor()
            tokenizer.load(tokenizer_path)
            config.vocab_size = tokenizer.vocab_size()
        
        model = TransformerTriton(config).to(device)
        
        if load_model and checkpoint:
            if "rope.freqs" in checkpoint:
                del checkpoint["rope.freqs"]
            # ! IMP: Weight mapping may need adjustment for fused attention
            model.load_state_dict(checkpoint, strict=False)
            print(f"Loaded state in {time.time() - start:.2f}s")
        
        return LLaMaTriton(model, tokenizer, config)
    
    @torch.inference_mode()
    def generate(
        self,
        prompt_tokens: list[list[int]],
        max_gen_len: int,
        temperature: float = 0.6,
        top_p: float = 0.9,
        echo: bool = False
    ) -> list[list[int]]:
        batch_size = len(prompt_tokens)
        assert batch_size <= self.config.max_batch_size
        
        max_prompt_len = max(len(t) for t in prompt_tokens)
        assert max_prompt_len <= self.config.max_seq_len
        
        total_len = min(self.config.max_seq_len, max_gen_len + max_prompt_len)
        tokens = torch.full((batch_size, total_len), 0, dtype=torch.long, device=self.config.device)
        
        for k, t in enumerate(prompt_tokens):
            tokens[k, :len(t)] = torch.tensor(t, dtype=torch.long, device=self.config.device)
        
        input_text_mask = tokens != 0
        
        prev_pos = 0
        eos_reached = torch.tensor([False] * batch_size, device=self.config.device)
        
        for cur_pos in range(max_prompt_len, total_len):
            logits = self.model(tokens[:, prev_pos:cur_pos], prev_pos)
            
            if temperature > 0:
                probs = torch.softmax(logits[:, -1] / temperature, dim=-1)
                next_token = self._sample_top_p(probs, top_p)
            else:
                next_token = torch.argmax(logits[:, -1], dim=-1)
            
            next_token = next_token.reshape(-1)

            next_token = torch.where(
                input_text_mask[:, cur_pos], tokens[:, cur_pos], next_token
            )
            tokens[:, cur_pos] = next_token

            eos_reached |= (~input_text_mask[:, cur_pos]) & (next_token == self.tokenizer.eos_id())
            prev_pos = cur_pos
            
            if all(eos_reached):
                break
        
        out_tokens = []
        for i, toks in enumerate(tokens.tolist()):
            if self.tokenizer.eos_id() in toks:
                eos_idx = toks.index(self.tokenizer.eos_id())
                toks = toks[:eos_idx]
            out_tokens.append(toks)
        
        return out_tokens
    
    def _sample_top_p(self, probs: torch.Tensor, p: float):
        probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True)
        probs_sum = torch.cumsum(probs_sort, dim=-1)
        mask = probs_sum - probs_sort > p
        probs_sort[mask] = 0.0
        probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True))
        next_token = torch.multinomial(probs_sort, num_samples=1)
        next_token = torch.gather(probs_idx, -1, next_token)
        return next_token


if __name__ == "__main__":
    torch.manual_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    if device == 'cpu':
        print("WARNING: Triton kernels require CUDA!")
    
    print(f"Building Triton model on {device}...")
    model = LLaMaTriton.build(
        checkpoints_dir=None,
        tokenizer_path=None,
        load_model=False,
        max_batch_size=1,
        max_seq_len=2048,
        device=device,
        vocab_size=32000
    )
    print("Triton model ready!")
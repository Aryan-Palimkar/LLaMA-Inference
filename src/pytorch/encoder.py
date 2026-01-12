import torch
import torch.nn as nn
from src.models.config import Config
from selfattention import SelfAttention
from src.models.utils import RMSNorm
from src.models.layers import FFN

class EncoderBlock(nn.Module):
    def __init__(self, config: Config):
        super().__init__()

        self.n_head = config.n_head
        self.dim = config.dim
        self.head_dim = config.dim // config.n_head

        self.attention = SelfAttention(config)
        self.ffn = FFN(config)

        self.attn_norm = RMSNorm(config.dim, eps=config.eps)
        self.ffn_norm = RMSNorm(config.dim, eps=config.eps)
    
    def forward(self, x: torch.Tensor, start_pos: int, freqs_complex: torch.Tensor):
        h = x + self.attention.forward(self.attn_norm(x), start_pos, freqs_complex)
        out = h + self.ffn.forward(self.ffn_norm(h))
        return out

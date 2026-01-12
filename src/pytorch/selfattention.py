import torch
import torch.nn as nn
import math
from src.models.config import Config
from src.models.utils import *

class SelfAttention(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.n_kv_head = config.n_kv_heads
        self.n_heads_q = config.n_head
        self.n_rep = self.n_heads_q // self.n_kv_head
        self.head_dim = config.dim // config.n_head
        self.wq = nn.Linear(config.dim, config.n_head * self.head_dim, bias=False)
        self.wk = nn.Linear(config.dim, self.n_kv_head * self.head_dim, bias=False)
        self.wv = nn.Linear(config.dim, self.n_kv_head * self.head_dim, bias=False)
        self.wo = nn.Linear(config.n_head * self.head_dim, config.dim, bias=False)
        self.cache_k = torch.zeros((config.max_batch_size, config.max_seq_len, self.n_kv_head, self.head_dim))
        self.cache_v = torch.zeros((config.max_batch_size, config.max_seq_len, self.n_kv_head, self.head_dim))

    def forward(self, x: torch.Tensor, start_pos: int, freqs_complex: torch.Tensor):
        B, L, _ = x.shape  # (batch, seq_len=1, dim)
        
        q = self.wq(x)  # (B, L, n_heads_q * head_dim)
        k = self.wk(x)  # (B, L, n_kv_heads * head_dim)
        v = self.wv(x)  # (B, L, n_kv_heads * head_dim)
        Q = q.view(B, L, self.n_heads_q, self.head_dim)  # (B, L, n_heads_q, head_dim)
        K = k.view(B, L, self.n_kv_head, self.head_dim)  # (B, L, n_kv_heads, head_dim)
        V = v.view(B, L, self.n_kv_head, self.head_dim)  # (B, L, n_kv_heads, head_dim)

        Q = apply_rotations(Q, freqs_complex, device=x.device)
        K = apply_rotations(K, freqs_complex, device=x.device)

        if self.cache_k.device != x.device or self.cache_k.dtype != x.dtype:
            self.cache_k = self.cache_k.to(device=x.device, dtype=x.dtype)
            self.cache_v = self.cache_v.to(device=x.device, dtype=x.dtype)
        self.cache_k[:B, start_pos:start_pos + L] = K
        self.cache_v[:B, start_pos:start_pos + L] = V

        keys = self.cache_k[:B, 0:start_pos + L]
        values = self.cache_v[:B, 0:start_pos + L]

        keys = repeat_kv(keys, self.n_rep)
        values = repeat_kv(values, self.n_rep)

        Q = Q.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        Q_compute = Q.float()
        keys_compute = keys.float()
        values_compute = values.float()
        
        attn_score = torch.matmul(Q_compute, keys_compute.transpose(2, 3)) / math.sqrt(self.head_dim)
        attn_score = torch.nn.functional.softmax(attn_score, dim=-1)

        out = torch.matmul(attn_score, values_compute)
        out = out.type_as(x)
        out = out.transpose(1, 2).contiguous().view(B, L, -1)

        return self.wo(out)  # (B, L, dim)






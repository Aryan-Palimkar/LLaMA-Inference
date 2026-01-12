from dataclasses import dataclass
from typing import Optional

@dataclass
class Config:
    dim: int = 4096
    n_layers: int = 32
    n_head: int = 32 # for Q
    n_kv_heads: int = 8 # for K and V
    vocab_size: int = -1 # set this later
    multiple_of: int = 256
    ffn_dim_multiplier: Optional[float] = None
    eps: float = 1e-5
    max_batch_size: int = 32
    max_seq_len: int = 2048
    device: str = None    
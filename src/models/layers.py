import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config

class RMSNorm(nn.Module):

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def _norm(self, x: torch.Tensor):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
    
    def forward(self, x: torch.Tensor):
        return self.weight * self._norm(x.float()).type_as(x)
    

class FFN(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        hidden_dim = 4 * config.dim
        hidden_dim = int(2 * hidden_dim / 3)
        if config.ffn_dim_multiplier is not None:
            hidden_dim = int(hidden_dim * config.ffn_dim_multiplier)

        hidden_dim = config.multiple_of * ((hidden_dim + config.multiple_of - 1) // config.multiple_of)

        self.w1 = nn.Linear(config.dim, hidden_dim, bias=False) # gate projection
        self.w2 = nn.Linear(config.dim, hidden_dim, bias=False) # value projection
        self.w3 = nn.Linear(hidden_dim, config.dim, bias=False) # output projection

    def forward(self, x: torch.Tensor):
        swish = F.silu(self.w1(x))
        value = self.w2(x)
        x = swish * value
        x = self.w3(x)
        return x
import torch
import torch.nn as nn


class RMSNorm(nn.Module):

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def _norm(self, x: torch.Tensor):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
    
    def forward(self, x: torch.Tensor):
        return self.weight * self._norm(x.float()).type_as(x)
    


def precompute_theta_pos_freq(head_dim: int, seq_len: int, device: str, theta: float = 10000.0):
    assert head_dim % 2 == 0, "Dimension should be divisible by 2"

    num = torch.arange(0, head_dim, 2).float()
    theta = 1.0 / (theta ** (num / head_dim)).to(device)
    pos = torch.arange(seq_len, device=device)

    freqs = torch.outer(pos, theta).float() # (seq_len, head_dim / 2)
    freqs_complex = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_complex


def apply_rotations(x: torch.Tensor, freqs_complex: torch.Tensor, device: str):
    x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2)) # (B, seq_len, N, head_dim / 2)
    # (seq_len, head_dim / 2) -> (1, seq_len, 1, head_dim / 2)
    freqs_complex = freqs_complex.unsqueeze(0).unsqueeze(2)
    output = torch.view_as_real(x_complex * freqs_complex) # (B, seq_len, N, head_dim / 2, 2)
    output = output.reshape(*x.shape)

    return output.type_as(x).to(device)

def repeat_kv(x: torch.Tensor, n_rep: int):
    B, L, N, D = x.shape
    if n_rep == 1:
        return x
    else:
        return x[:, :, :, None, :].expand(B, L, N, n_rep, D).reshape(B, L, n_rep * N, D)
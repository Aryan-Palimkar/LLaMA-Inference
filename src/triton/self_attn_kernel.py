import torch
import torch.nn as nn
import triton
import triton.language as tl
import math
from src.models.config import Config
from src.models.utils import precompute_theta_pos_freq


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 32}, num_warps=2, num_stages=2),
        triton.Config({'BLOCK_SIZE': 64}, num_warps=4, num_stages=2),
        triton.Config({'BLOCK_SIZE': 128}, num_warps=4, num_stages=3),
    ],
    key=['HEAD_DIM'],
)
@triton.jit
def fused_rope_cache_kernel(
    Q_ptr, K_ptr, V_ptr, Q_rot_ptr,
    Cache_K_ptr, Cache_V_ptr,
    Cos_ptr, Sin_ptr,
    stride_qh, stride_qd,
    stride_vh, stride_vd,
    stride_ckl, stride_ckh, stride_ckd,
    stride_cosl, stride_cosd,
    start_pos: tl.constexpr,
    N_Q_HEADS: tl.constexpr,
    N_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    head_idx = tl.program_id(0)
    is_q_head = head_idx < N_Q_HEADS
    kv_head_idx = head_idx - N_Q_HEADS if not is_q_head else (head_idx % N_KV_HEADS)
 
    offs_half = tl.arange(0, HALF_DIM)
    mask_half = offs_half < HALF_DIM
    
    cos_ptr_base = Cos_ptr + start_pos * stride_cosl
    sin_ptr_base = Sin_ptr + start_pos * stride_cosl
    cos = tl.load(cos_ptr_base + offs_half * stride_cosd, mask=mask_half, other=0.0)
    sin = tl.load(sin_ptr_base + offs_half * stride_cosd, mask=mask_half, other=0.0)
    
    if is_q_head:
        q_base = Q_ptr + head_idx * stride_qh
        q_rot_base = Q_rot_ptr + head_idx * stride_qh

        offs_real = offs_half * 2
        offs_imag = offs_real + 1
        
        mask_real = offs_real < HEAD_DIM
        mask_imag = offs_imag < HEAD_DIM
        
        q_real = tl.load(q_base + offs_real * stride_qd, mask=mask_real, other=0.0)
        q_imag = tl.load(q_base + offs_imag * stride_qd, mask=mask_imag, other=0.0)

        q_rot_real = q_real * cos - q_imag * sin
        q_rot_imag = q_real * sin + q_imag * cos

        tl.store(q_rot_base + offs_real * stride_qd, q_rot_real, mask=mask_real)
        tl.store(q_rot_base + offs_imag * stride_qd, q_rot_imag, mask=mask_imag)
    else:
        k_base = K_ptr + kv_head_idx * stride_qh
        v_base = V_ptr + kv_head_idx * stride_vh

        offs_real = offs_half * 2
        offs_imag = offs_real + 1
        
        mask_real = offs_real < HEAD_DIM
        mask_imag = offs_imag < HEAD_DIM
        
        k_real = tl.load(k_base + offs_real * stride_qd, mask=mask_real, other=0.0)
        k_imag = tl.load(k_base + offs_imag * stride_qd, mask=mask_imag, other=0.0)
        
        k_rot_real = k_real * cos - k_imag * sin
        k_rot_imag = k_real * sin + k_imag * cos

        cache_k_base = Cache_K_ptr + start_pos * stride_ckl + kv_head_idx * stride_ckh
        tl.store(cache_k_base + offs_real * stride_ckd, k_rot_real, mask=mask_real)
        tl.store(cache_k_base + offs_imag * stride_ckd, k_rot_imag, mask=mask_imag)

        offs_d = tl.arange(0, HEAD_DIM)
        mask_d = offs_d < HEAD_DIM
        v = tl.load(v_base + offs_d * stride_vd, mask=mask_d, other=0.0)
        cache_v_base = Cache_V_ptr + start_pos * stride_ckl + kv_head_idx * stride_ckh
        tl.store(cache_v_base + offs_d * stride_ckd, v, mask=mask_d)


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_N': 16}, num_warps=2, num_stages=2),
        triton.Config({'BLOCK_N': 32}, num_warps=2, num_stages=3),
        triton.Config({'BLOCK_N': 64}, num_warps=4, num_stages=3),
        triton.Config({'BLOCK_N': 128}, num_warps=4, num_stages=4),
        triton.Config({'BLOCK_N': 256}, num_warps=8, num_stages=3),
    ],
    key=['HEAD_DIM'],
)
@triton.jit
def gqa_attn_kernel(
    Q_ptr, K_cache_ptr, V_cache_ptr, Out_ptr,
    stride_qh, stride_qd,
    stride_ckl, stride_ckh, stride_ckd,
    stride_oh, stride_od,
    seq_len, scale,
    N_Q_HEADS: tl.constexpr,
    N_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    q_head_idx = tl.program_id(0)
    kv_head_idx = q_head_idx // GROUP_SIZE

    q_base = Q_ptr + q_head_idx * stride_qh
    offs_d = tl.arange(0, HEAD_DIM)
    mask_d = offs_d < HEAD_DIM
    q = tl.load(q_base + offs_d * stride_qd, mask=mask_d, other=0.0)

    m_i = float('-inf')
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    num_blocks = tl.cdiv(seq_len, BLOCK_N)
    for block_idx in range(num_blocks):
        block_start = block_idx * BLOCK_N
        offs_n = block_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < seq_len

        k_ptrs = K_cache_ptr + kv_head_idx * stride_ckh + offs_n[:, None] * stride_ckl + offs_d[None, :] * stride_ckd
        k = tl.load(k_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)

        qk = tl.sum(q[None, :] * k, axis=1) * scale
        qk = tl.where(mask_n, qk, float('-inf'))

        m_i_new = tl.maximum(m_i, tl.max(qk, axis=0))
        alpha = tl.exp(m_i - m_i_new)
        p = tl.exp(qk - m_i_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        
        v_ptrs = V_cache_ptr + kv_head_idx * stride_ckh + offs_n[:, None] * stride_ckl + offs_d[None, :] * stride_ckd
        v = tl.load(v_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_i_new

    acc = acc / l_i
    out_base = Out_ptr + q_head_idx * stride_oh
    tl.store(out_base + offs_d * stride_od, acc, mask=mask_d)


class FusedSelfAttention(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.n_heads_q = config.n_head
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.dim // config.n_head
        self.group_size = self.n_heads_q // self.n_kv_heads

        self.w_qkv = nn.Linear(
            config.dim,
            (self.n_heads_q + 2 * self.n_kv_heads) * self.head_dim,
            bias=False
        )
        self.wo = nn.Linear(config.n_head * self.head_dim, config.dim, bias=False)

        self.register_buffer(
            'cache_k',
            torch.zeros(
                config.max_batch_size,
                config.max_seq_len,
                config.n_kv_heads,
                self.head_dim
            )
        )
        self.register_buffer(
            'cache_v',
            torch.zeros(
                config.max_batch_size,
                config.max_seq_len,
                config.n_kv_heads,
                self.head_dim
            )
        )
        
        freqs_complex = precompute_theta_pos_freq(
            self.head_dim,
            config.max_seq_len * 2,
            device=config.device if config.device else 'cpu'
        )

        self.register_buffer('rope_cos', freqs_complex.real.contiguous())
        self.register_buffer('rope_sin', freqs_complex.imag.contiguous())
    
    def to(self, *args, **kwargs):
        self = super().to(*args, **kwargs)
        device = None
        if args and isinstance(args[0], (str, torch.device)):
            device = args[0]
        elif 'device' in kwargs:
            device = kwargs['device']
        
        if device is not None:
            self.rope_cos = self.rope_cos.to(device)
            self.rope_sin = self.rope_sin.to(device)
            self.cache_k = self.cache_k.to(device)
            self.cache_v = self.cache_v.to(device)
        
        return self
    
    def forward(self, x: torch.Tensor, start_pos: int):
        """
        Args:
            x: [batch, seq_len=1, dim]
            start_pos: current position in sequence
        Returns:
            [batch, seq_len=1, dim]
        """
        B, L, D = x.shape
        assert L == 1, "Fused kernel currently only supports single-token inference (L=1)"

        if self.rope_cos.device != x.device:
            self.rope_cos = self.rope_cos.to(x.device)
            self.rope_sin = self.rope_sin.to(x.device)
        
        if self.cache_k.device != x.device or self.cache_k.dtype != x.dtype:
            self.cache_k = self.cache_k.to(device=x.device, dtype=x.dtype)
            self.cache_v = self.cache_v.to(device=x.device, dtype=x.dtype)

        x_flat = x.view(-1)  # [dim]

        qkv = self.w_qkv(x_flat)  # [(n_q + 2*n_kv) * head_dim]
        q_dim = self.n_heads_q * self.head_dim
        k_dim = self.n_kv_heads * self.head_dim
        v_dim = self.n_kv_heads * self.head_dim
        
        Q = qkv[:q_dim].view(self.n_heads_q, self.head_dim).contiguous()
        K = qkv[q_dim:q_dim + k_dim].view(self.n_kv_heads, self.head_dim).contiguous()
        V = qkv[q_dim + k_dim:].view(self.n_kv_heads, self.head_dim).contiguous()

        Q_rot = torch.empty_like(Q)

        grid = (self.n_heads_q + self.n_kv_heads,)
        fused_rope_cache_kernel[grid](
            Q, K, V, Q_rot,
            self.cache_k[0], self.cache_v[0],
            self.rope_cos, self.rope_sin,
            Q.stride(0), Q.stride(1),
            V.stride(0), V.stride(1),
            self.cache_k[0].stride(0), self.cache_k[0].stride(1), self.cache_k[0].stride(2),
            self.rope_cos.stride(0), self.rope_cos.stride(1),
            start_pos=start_pos,
            N_Q_HEADS=self.n_heads_q,
            N_KV_HEADS=self.n_kv_heads,
            HEAD_DIM=self.head_dim,
            HALF_DIM=self.head_dim // 2,
        )

        seq_len = start_pos + 1
        attn_out = torch.empty(self.n_heads_q, self.head_dim, device=x.device, dtype=x.dtype)
        scale = 1.0 / math.sqrt(self.head_dim)
        
        grid = (self.n_heads_q,)
        gqa_attn_kernel[grid](
            Q_rot,
            self.cache_k[0], self.cache_v[0],
            attn_out,
            Q_rot.stride(0), Q_rot.stride(1),
            self.cache_k[0].stride(0), self.cache_k[0].stride(1), self.cache_k[0].stride(2),
            attn_out.stride(0), attn_out.stride(1),
            seq_len, scale,
            N_Q_HEADS=self.n_heads_q,
            N_KV_HEADS=self.n_kv_heads,
            HEAD_DIM=self.head_dim,
            GROUP_SIZE=self.group_size,
        )

        out_flat = self.wo(attn_out.view(-1))
        return out_flat.view(B, L, D)
    
    @property
    def q_heads(self):
        return self.n_heads_q
    
    @property
    def kv_heads(self):
        return self.n_kv_heads
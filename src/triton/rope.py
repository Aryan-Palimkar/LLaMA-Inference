import torch
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 128}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 256}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 512}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 1024}, num_warps=8),
    ],
    key=['L', 'D']
)
@triton.jit
def rope_kernel(
    X_ptr, cos_ptr, sin_ptr, X_out_ptr,
    stride_xb, stride_xl, stride_xh, stride_xd,
    stride_cb, stride_cl, stride_ch, stride_cd,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0)
    head_idx = tl.program_id(1)
    batch_idx = tl.program_id(2)

    x_row_start = X_ptr + batch_idx * stride_xb + token_idx * stride_xl + head_idx * stride_xh
    out_row_start = X_out_ptr + batch_idx * stride_xb + token_idx * stride_xl + head_idx * stride_xh
    cos_row_start = cos_ptr + token_idx * stride_cl
    sin_row_start = sin_ptr + token_idx * stride_cl

    for off in range(0, n_cols // 2, BLOCK_SIZE // 2):
        offsets = off + tl.arange(0, BLOCK_SIZE // 2)
        mask = offsets < (n_cols // 2)
        x_real = tl.load(x_row_start + (offsets * 2) * stride_xd, mask=mask, other=0.0)
        x_imag = tl.load(x_row_start + (offsets * 2 + 1) * stride_xd, mask=mask, other=0.0)
        cos = tl.load(cos_row_start + offsets * stride_cd, mask=mask, other=0.0)
        sin = tl.load(sin_row_start + offsets * stride_cd, mask=mask, other=0.0)
        out_real = x_real * cos - x_imag * sin
        out_imag = x_real * sin + x_imag * cos

        tl.store(out_row_start + (offsets * 2) * stride_xd, out_real, mask=mask)
        tl.store(out_row_start + (offsets * 2 + 1) * stride_xd, out_imag, mask=mask)
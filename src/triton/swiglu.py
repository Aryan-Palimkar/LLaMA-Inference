import torch
import triton
import triton.language as tl


@triton.jit
def swiglu_fwd(
    X,
    W1, W2,
    Y,
    G_ACTS, UP_ACTS,
    xb_stride, xm_stride, xk_stride,
    w1k_stride, w1n_stride,
    w2k_stride, w2n_stride,
    yb_stride, ym_stride, yn_stride,
    gb_stride, gm_stride, gn_stride,
    ub_stride, um_stride, un_stride,
    M, K, N,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_K: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
):
    """
    Computes Y = silu(X @ W1) * (X @ W2).
    - X: (B, M, K)
    - W1: (K, N)
    - W2: (K, N)
    - Y: (B, M, N)
    - G_ACTS: silu(X @ W1) (B, M, N)
    - UP_ACTS: X @ W2 (B, M, N)
    """
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    x_ptrs = X + pid_b * xb_stride + (offs_m[:, None] * xm_stride + offs_k[None, :] * xk_stride)
    w1_ptrs = W1 + (offs_k[:, None] * w1k_stride + offs_n[None, :] * w1n_stride)
    w2_ptrs = W2 + (offs_k[:, None] * w2k_stride + offs_n[None, :] * w2n_stride)

    acc_gate = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    acc_up = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    k = 0
    while k < K:
        k_offsets = k + offs_k

        a_mask = (offs_m[:, None] < M) & (k_offsets[None, :] < K)
        b_mask = (k_offsets[:, None] < K) & (offs_n[None, :] < N)

        x = tl.load(x_ptrs, mask=a_mask, other=0.0).to(tl.float16)
        w1 = tl.load(w1_ptrs, mask=b_mask, other=0.0).to(tl.float16)
        w2 = tl.load(w2_ptrs, mask=b_mask, other=0.0).to(tl.float16)

        acc_gate += tl.dot(x, w1)
        acc_up += tl.dot(x, w2)

        x_ptrs += BLOCK_SIZE_K * xk_stride
        w1_ptrs += BLOCK_SIZE_K * w1k_stride
        w2_ptrs += BLOCK_SIZE_K * w2k_stride
        k += BLOCK_SIZE_K

    gate = acc_gate * tl.sigmoid(acc_gate)
    res = gate * acc_up

    mn_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    gate_ptrs = G_ACTS + pid_b * gb_stride + offs_m[:, None] * gm_stride + offs_n[None, :] * gn_stride
    up_ptrs = UP_ACTS + pid_b * ub_stride + offs_m[:, None] * um_stride + offs_n[None, :] * un_stride
    y_ptrs = Y + pid_b * yb_stride + offs_m[:, None] * ym_stride + offs_n[None, :] * yn_stride

    tl.store(gate_ptrs, gate, mask=mn_mask)
    tl.store(up_ptrs, acc_up, mask=mn_mask)
    tl.store(y_ptrs, res, mask=mn_mask)









def swiglu_fwd_fused(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
): 
    B, M, K, N = x.shape[0], x.shape[1], x.shape[2], w1.shape[1]
    out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

    gate_acts = torch.empty_like(out)
    up_acts = torch.empty_like(out)

    grid = lambda META: (B, triton.cdiv(M, META["BLOCK_SIZE_M"]), triton.cdiv(N, META["BLOCK_SIZE_N"]))

    swiglu_fwd[grid](
        x,
        w1, w2,
        out,
        gate_acts, up_acts,
        x.stride(0), x.stride(1), x.stride(2),
        w1.stride(0), w1.stride(1),
        w2.stride(0), w2.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        gate_acts.stride(0), gate_acts.stride(1), gate_acts.stride(2),
        up_acts.stride(0), up_acts.stride(1), up_acts.stride(2),
        M, K, N,
        BLOCK_SIZE_M=32, BLOCK_SIZE_K=64, BLOCK_SIZE_N=32,
        num_warps=4, num_stages=2,
    )

    return out, gate_acts, up_acts


def triton_sigmoid_grad(x: torch.Tensor):
    return (x * (1.0 - x)).to(x.dtype)


class SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input: torch.Tensor, W1: torch.Tensor, W2: torch.Tensor, W3: torch.Tensor):
        out, gate_acts, up_acts = swiglu_fwd_fused(input, W1, W2)
        output = torch.matmul(out, W3)
        ctx.save_for_backward(input, W1, W2, W3, gate_acts, up_acts, out)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input, W1, W2, W3, gate_acts, up_acts, out = ctx.saved_tensors

        # compute in fp32 for stability
        go = grad_output.to(torch.float32)

        gate = gate_acts.to(torch.float32)  # SiLU(U)
        up = up_acts.to(torch.float32)
        W1f, W2f, W3f = W1.to(torch.float32), W2.to(torch.float32), W3.to(torch.float32)
        in_f = input.to(torch.float32)

        # dW3 and dO (O = gate * up)
        out_f = gate * up
        grad_w_down = torch.bmm(out_f.transpose(1, 2), go).sum(dim=0).to(W3.dtype)
        grad_out = go @ W3f.t()  # (B, M, N)

        # Backprop through O = G * V
        dG = grad_out * up
        dV = grad_out * gate

        # U = X @ W1, G = SiLU(U) = U * sigmoid(U)
        U = in_f @ W1f               # (B, M, N)
        S = torch.sigmoid(U)         # sigmoid(U)
        dU = dG * (S * (1.0 + U * (1.0 - S)))  # dSiLU/dU

        # Gradients wrt inputs and weights
        grad_input = (dU @ W1f.t()) + (dV @ W2f.t())
        grad_w_gate = torch.bmm(in_f.transpose(1, 2), dU).sum(dim=0)
        grad_w_up = torch.bmm(in_f.transpose(1, 2), dV).sum(dim=0)

        return (
            grad_input.to(input.dtype),
            grad_w_gate.to(W1.dtype),
            grad_w_up.to(W2.dtype),
            grad_w_down.to(W3.dtype),
        )



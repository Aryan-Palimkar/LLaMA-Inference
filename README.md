# LLaMA inference: PyTorch vs Triton

This repo is a small playground for **autoregressive inference** with a LLaMA-style Transformer. I kept two paths side-by-side:

- a plain PyTorch implementation: [`LLaMaPyTorch`](src/pytorch/inference_pytorch.py)
- a Triton-focused implementation that tries to fuse a few hot pieces: [`LLaMaTriton`](src/triton/inference_triton.py)

### Benchmark

I was limited by the hardware I tested on, and Triton performance will likely improve further with proper autotuning.

![Benchmark results](results/result.png)

## What’s in here

### PyTorch path
- Standard attention with KV cache + RoPE in PyTorch: [`pytorch.SelfAttention`](src/pytorch/selfattention.py)
- Encoder block wrapper: [`pytorch.EncoderBlock`](src/pytorch/encoder.py)
- End-to-end model wrapper: [`pytorch.TransformerPyTorch`](src/pytorch/inference_pytorch.py)

### Triton path
- Fused RoPE + KV cache write + grouped-query attention kernels: [`triton.FusedSelfAttention`](src/triton/self_attn_kernel.py)
  - [`triton.fused_rope_cache_kernel`](src/triton/self_attn_kernel.py)
  - [`triton.gqa_attn_kernel`](src/triton/self_attn_kernel.py)
- A fused SwiGLU forward + custom backward (mostly for experimentation): [`triton.SwiGLU`](src/triton/swiglu.py)
- RMSNorm Triton kernels: [`triton.rms_norm_fwd_fused`](src/triton/rms_norm_kernel.py)
- End-to-end model wrapper: [`triton.TransformerTriton`](src/triton/inference_triton.py)

## Setup

This expects:
- Python 3.10+
- PyTorch with CUDA
- Triton (CUDA-only)

Install deps however you prefer (pip/conda). Triton won’t run on CPU, so if you only have CPU you can still run the PyTorch code, but the Triton path will fail.

## Running the code

### PyTorch
Entry point: [src/pytorch/inference_pytorch.py](src/pytorch/inference_pytorch.py)

```bash
python -m src.pytorch.inference_pytorch
```

### Triton
Entry point: [src/triton/inference_triton.py](src/triton/inference_triton.py)

```bash
python -m src.triton.inference_triton
```

Both entrypoints currently just build the model (and don’t load checkpoints unless you pass paths/modify the script). If you want actual text generation, the generate loops live in:
- [`pytorch.LLaMaPyTorch.generate`](src/pytorch/inference_pytorch.py)
- [`triton.LLaMaTriton.generate`](src/triton/inference_triton.py)



#### Planned optimizations (beyond autotuning)

- **Increase attention occupancy**
  - Rignt now, gqa runs in a single reduction over seq_len inside [`triton.gqa_attn_kernel`](src/triton/self_attn_kernel.py), which can underutilize SMs.
  - Split-K idea: split the key/value sequence dimension into $K_s$ partitions, compute partial accumulators per partition, then reduce partials (similar to RMSNorm kernel, see [`triton.rms_norm_fwd_fused`](src/triton/rms_norm_kernel.py)).

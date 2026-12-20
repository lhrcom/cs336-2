# LLM Systems & Parallelism: Custom Triton Kernels and Distributed Training

Implementation, benchmarks, and profiling writeups for **Stanford CS336 (Language Modeling from Scratch) — Assignment 2: Systems**.

This repository builds on top of `cs336-basics` (Assignment 1) and focuses on the systems engineering behind large-scale Transformer training: **end-to-end profiling & mixed precision**, **Triton FlashAttention-2**, **Distributed Data Parallel (DDP)**, **ZeRO-1 optimizer state sharding**, and **ZeRO-3 / FSDP**.

---

## Highlights

- **Profiling & Mixed Precision**: NVTX-annotated Transformer LM benchmarking, Nsight Systems profiling, PyTorch memory snapshots (`bf16` vs. `fp32`), and eager vs. `torch.compile` attention benchmarks.
- **FlashAttention-2 (PyTorch & Triton)**: Pure-PyTorch tiled online-softmax prototype and an autotuned Triton forward kernel paired with a `torch.compile`-accelerated recomputation backward pass.
- **DDP Progression**: Step-by-step implementations from `NaiveDDP` (per-parameter synchronous `all_reduce`) to `MinimalDDP` (flattened tensor batching) and `OverlapDDP` (asynchronous backward computation–communication overlap).
- **ZeRO-1 & ZeRO-3 (FSDP)**:
  - `ZeRO_1`: Round-robin optimizer state sharding with post-step parameter broadcasting.
  - `ZeRO_3`: Full parameter sharding with FP32 master weights, Norm-layer replication, optional `compute_dtype` mixed-precision communication, forward (`i + 2`) & backward (`i - 1`) async `all_gather` prefetching, and async `reduce_scatter` gradient synchronization.

---

## Repository Structure

```text
.
├── cs336_systems/
│   ├── benchmarking_script.py                  # NVTX-annotated Transformer LM profiling script
│   ├── pytorch_attention.py                    # Eager PyTorch attention latency & memory benchmark
│   ├── torchcompile_attention.py               # torch.compile JIT attention benchmark
│   ├── flashattention_pytorch.py               # Pure-PyTorch tiled FlashAttention-2 forward prototype
│   ├── flashattention2_triton.py               # Autotuned Triton FlashAttention-2 fwd + compiled bwd
│   ├── flash_benchmarking.py                   # Triton FlashAttention-2 vs. PyTorch benchmark & LaTeX export
│   ├── distributed_communication_single_node.py# Single-node all_reduce communication benchmark
│   ├── naive_DDP.py                            # NaiveDDP (synchronous per-parameter all_reduce)
│   ├── minimal_DDP.py                          # MinimalDDP (flattened dense-tensor all_reduce)
│   ├── overlap_DDP.py                          # OverlapDDP (async post-accumulate grad hook overlap)
│   ├── zero_1.py                               # ZeRO-1 sharded optimizer wrapper
│   ├── fsdp.py                                 # ZeRO-3 / FSDP wrapper with prefetching & mixed precision
│   └── exp1_hooks.py                           # Single-process ToyNet hook-lifecycle prototype for FSDP
├── tests/
│   ├── adapters.py                             # Test adapter bindings to cs336_systems
│   ├── test_attention.py                       # FlashAttention-2 correctness tests (PyTorch & Triton)
│   ├── test_ddp.py                             # DDP equivalence & synchronization tests
│   ├── test_sharded_optimizer.py               # ZeRO-1 sharded optimizer tests
│   └── test_fsdp.py                            # ZeRO-3 / FSDP correctness & memory tests
├── write/
│   ├── *.pdf                                   # Profiling, mixed-precision, attention & all-reduce reports
│   ├── attention_comparison_results.tex        # Eager vs. torch.compile LaTeX table
│   ├── flash_benchmarking_results.tex          # FlashAttention-2 vs. PyTorch LaTeX table
│   └── pickle/                                 # PyTorch CUDA memory profiler snapshots (.pickle)
├── cs336_assignment2_systems.pdf               # Official assignment handout
├── pyproject.toml                              # uv / Python project configuration
└── test_and_make_submission.sh                 # Run test suite and package submission tarball
```

---

## Setup & Usage

### Prerequisites

- Python `>=3.12, <3.14`
- [`uv`](https://docs.astral.sh/uv/) package manager
- CUDA-enabled GPU for Triton, Nsight Systems, and CUDA memory profiling

`cs336-basics` is configured as an editable local dependency in `pyproject.toml`:

```toml
[tool.uv.sources]
cs336-basics = { path = "../assignment1-basics", editable = true }
```

Update this path if your Assignment 1 repository lives elsewhere.

### Verify Environment

```bash
uv run python -c "import cs336_basics, cs336_systems; print('OK')"
```

### Run Tests

```bash
# Run the full test suite
uv run pytest

# Or run individual modules
uv run pytest tests/test_attention.py
uv run pytest tests/test_ddp.py
uv run pytest tests/test_sharded_optimizer.py
uv run pytest tests/test_fsdp.py
```

### Run Benchmarks

```bash
# Eager vs. torch.compile attention
uv run python cs336_systems/pytorch_attention.py
uv run python cs336_systems/torchcompile_attention.py

# FlashAttention-2 (Triton) vs. PyTorch attention
uv run python cs336_systems/flash_benchmarking.py

# Single-node all_reduce benchmark
uv run python cs336_systems/distributed_communication_single_node.py

# FSDP hook lifecycle minimal demo (CPU/single-process)
uv run python cs336_systems/exp1_hooks.py
```

### Package Submission

```bash
./test_and_make_submission.sh
```

---

## Core Implementations

### 1. Benchmarking, Profiling & Mixed Precision
- **`benchmarking_script.py`**: Wraps `cs336_basics` Transformer layers with `torch.cuda.nvtx.range` (`ann_transformer_lm`) and `torch.autograd.profiler.emit_nvtx()` for Nsight Systems profiling across forward, backward, and optimizer steps.
- **`pytorch_attention.py` & `torchcompile_attention.py`**: Sweep `d_model ∈ {16, 32, 64, 128}` and `seq_len ∈ {256, 1024, 4096, 8192, 16384}` (batch size 8, 100 timed iterations) to measure forward/backward latency and pre-backward memory allocation.

### 2. FlashAttention-2 (PyTorch & Triton)
- **`FlashAttention2`** (`flashattention_pytorch.py`): Tiled online-softmax forward pass implemented in pure PyTorch (`torch.autograd.Function`), validating block-wise `m`, `l`, `O`, and logsumexp `L` updates.
- **`FlashAttention2_Triton`** (`flashattention2_triton.py`):
  - **Forward (`flash_fwd_kernel`)**: Uses `tl.make_block_ptr` for coalesced tiled loads/stores, FP32 accumulation, causal-mask tile pruning (`n_k_tiles` upper bound), and `@triton.autotune` over 8 tile/warp/stage configurations.
  - **Backward (`flashattention_backward_pytorch`)**: Recomputes attention probabilities from saved `(Q, K, V, O, L)` and `D = sum(O * dO)` inside a `@torch.compile`-fused function.

### 3. Distributed Communication & DDP
- **`NaiveDDP`** (`naive_DDP.py`): Broadcasts initial parameters/buffers from rank 0 and performs synchronous per-parameter `dist.all_reduce` after `loss.backward()`.
- **`MinimalDDP`** (`minimal_DDP.py`): Batches all gradients via `_flatten_dense_tensors` / `_unflatten_dense_tensors` into a single `dist.all_reduce` call to amortize launch latency.
- **`OverlapDDP`** (`overlap_DDP.py`): Registers `register_post_accumulate_grad_hook` on each trainable parameter to trigger `dist.all_reduce(..., async_op=True)` as soon as its gradient is ready, overlapping communication with backward computation.

### 4. ZeRO-1 & ZeRO-3 (FSDP)
- **`ZeRO_1`** (`zero_1.py`): Subclasses `torch.optim.Optimizer`, partitions parameters across ranks in round-robin fashion so each rank maintains optimizer states only for its owned parameters, and synchronizes updated weights via `dist.broadcast` after `step()`.
- **`ZeRO_3`** (`fsdp.py`): Full FSDP container supporting:
  - **1D FP32 Master Shards**: Pads and scatters parameters from rank 0 into 1D FP32 local shards directly compatible with `AdamW`. Normalization layers (`*Norm*`) remain replicated and use async `all_reduce`.
  - **Mixed-Precision Communication**: When `compute_dtype` is set, casts local shards to `compute_dtype` prior to `dist.all_gather_into_tensor` to save bandwidth, then converts reduced gradients back to FP32 for master weight updates.
  - **Async Prefetching & Memory Reclamation**: Coordinates `forward_pre_hook`, `forward_hook`, `full_backward_pre_hook`, and `post_accumulate_grad_hook` to prefetch layer `i + 2` in forward and `i - 1` in backward, immediately re-sharding parameters and launching async `dist.reduce_scatter_tensor` once gradients are accumulated.

---

## Selected Benchmark Results

### Eager vs. `torch.compile` Attention (`d_model = 128`, batch size 8, 100 iters)

| `seq_len` | Fwd Eager (s) | Fwd Compiled (s) | Speedup | Bwd Eager (s) | Bwd Compiled (s) | Speedup | Mem Eager / Compiled (GB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 0.0310 | 0.0297 | 1.04× | 0.0675 | 0.0524 | 1.29× | 0.0248 / 0.0247 |
| 1024 | 0.1862 | 0.0867 | 2.15× | 0.4460 | 0.2420 | 1.84× | 0.0999 / 0.0990 |
| 4096 | 3.9063 | 1.4188 | 2.75× | 8.1379 | 3.3138 | 2.46× | 1.1256 / 1.1101 |
| 8192 | 15.4305 | 5.9277 | 2.60× | 32.1746 | 13.3556 | 2.41× | 4.2979 / 4.2356 |
| 16384 | OOM | OOM | — | OOM | OOM | — | OOM |

*Full table: [`write/attention_comparison_results.tex`](./write/attention_comparison_results.tex)*

### FlashAttention-2 (Triton) vs. PyTorch Attention (`bfloat16`, `d = 128`, batch size 1, causal)

| `seq_len` | Triton Fwd (ms) | PyTorch Fwd (ms) | Fwd Speedup | Triton Bwd (ms) | PyTorch Bwd (ms) | Triton E2E (ms) | PyTorch E2E (ms) | E2E Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 0.052 | 0.090 | 1.73× | 0.098 | 0.149 | 0.140 | 0.211 | 1.51× |
| 4096 | 0.205 | 1.756 | 8.57× | 1.308 | 3.973 | 1.499 | 5.730 | 3.82× |
| 8192 | 0.484 | 10.150 | 20.97× | 5.391 | 19.826 | 5.962 | 29.913 | 5.02× |
| 16384 | 1.550 | 40.898 | 26.39× | 21.500 | 79.271 | 23.551 | 119.767 | 5.09× |
| 32768 | 5.851 | 163.781 | 27.99× | 83.271 | 312.407 | 90.464 | 476.643 | 5.27× |
| 65536 | 21.461 | OOM | — | OOM | OOM | OOM | OOM | — |

*Full table (`bfloat16` & `float32`, `d ∈ {16, 32, 64, 128}`): [`write/flash_benchmarking_results.tex`](./write/flash_benchmarking_results.tex)*

---

## Writeups & Artifacts

Detailed experiment reports and profiling traces are archived in [`write/`](./write):

- **Nsight & Mixed Precision**:
  - [`Problem (nsys_profile).pdf`](./write/Problem%20(nsys_profile).pdf)
  - [`Benchmarking Mixed Precision Problem.pdf`](./write/Benchmarking%20Mixed%20Precision%20Problem.pdf)
  - [`mix_precision_bf16_fp32.pdf`](./write/mix_precision_bf16_fp32.pdf)
- **Memory Profiling**:
  - [`Memory Profiling 实验报告与题目文档 (1).pdf`](./write/Memory%20Profiling%20%E5%AE%9E%E9%AA%8C%E6%8A%A5%E5%91%8A%E4%B8%8E%E9%A2%98%E7%9B%AE%E6%96%87%E6%A1%A3%20(1).pdf)
  - CUDA memory snapshots in [`write/pickle/`](./write/pickle) (`forward` / `forward_backward_optim` × `bf16` / `fp32` × `ctx256` / `ctx1024`)
- **Attention & FlashAttention-2**:
  - [`Benchmarking JIT-Compiled Attention.pdf`](./write/Benchmarking%20JIT-Compiled%20Attention.pdf)
  - [`FlashAttention-2 vs. PyTorch Attention 延迟基准测试表.pdf`](./write/FlashAttention-2%20vs.%20PyTorch%20Attention%20%E5%BB%B6%E8%BF%9F%E5%9F%BA%E5%87%86%E6%B5%8B%E8%AF%95%E8%A1%A8.pdf)
- **Distributed Communication**:
  - [`allreduce_report.pdf`](./write/allreduce_report.pdf)

---

## References

- [Stanford CS336 Assignment 2 Handout](./cs336_assignment2_systems.pdf)
- Dao, T. (2023). *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*.
- Rajbhandari, S. et al. (2020). *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*.
- Zhao, Y. et al. (2023). *PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel*.

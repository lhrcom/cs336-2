import argparse
import gc
import math
from pathlib import Path

import pandas as pd
import torch
import torch._dynamo
import triton

try:
    from cs336_systems.flashattention2_triton import flashattention_triton
except ImportError:
    from flashattention2_triton import flashattention_triton

torch._dynamo.config.cache_size_limit = 256
torch._dynamo.config.accumulated_cache_size_limit = 512


def softmax(scores: torch.Tensor, dim: int) -> torch.Tensor:
    exp_scores = torch.exp(scores - torch.max(scores, dim=dim, keepdim=True).values)
    return exp_scores / torch.sum(exp_scores, dim=dim, keepdim=True)


def pytorch_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, is_causal: bool = True) -> torch.Tensor:
    T = Q.shape[-2]
    scores = (Q @ K.transpose(-2, -1)) * (K.shape[-1] ** -0.5)
    if is_causal:
        causal_mask = torch.triu(torch.ones(T, T, device=scores.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask, float("-inf"))
    att = softmax(scores, dim=-1)
    return att @ V


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()


def _cleanup_cuda(*tensors: torch.Tensor) -> None:
    for t in tensors:
        if t is not None and t.grad is not None:
            t.grad = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def bench_forward(fn, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> float:
    try:
        def run_fwd():
            fn(Q, K, V)

        return float(triton.testing.do_bench(run_fwd))
    except RuntimeError as e:
        if _is_oom(e):
            return float("nan")
        raise
    finally:
        _cleanup_cuda(Q, K, V)


def bench_backward(fn, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, dout: torch.Tensor) -> float:
    out = None
    try:
        out = fn(Q, K, V)
        torch.cuda.synchronize()

        def run_bwd():
            out.backward(dout, retain_graph=True)

        return float(triton.testing.do_bench(run_bwd, grad_to_none=[Q, K, V]))
    except RuntimeError as e:
        if _is_oom(e):
            return float("nan")
        raise
    finally:
        del out
        _cleanup_cuda(Q, K, V)


def bench_end_to_end(fn, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, dout: torch.Tensor) -> float:
    try:
        def run_e2e():
            out = fn(Q, K, V)
            out.backward(dout)

        return float(triton.testing.do_bench(run_e2e, grad_to_none=[Q, K, V]))
    except RuntimeError as e:
        if _is_oom(e):
            return float("nan")
        raise
    finally:
        _cleanup_cuda(Q, K, V)


def benchmark_impl(fn, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, dout: torch.Tensor) -> tuple[float, float, float]:
    fwd_ms = bench_forward(fn, Q, K, V)
    if math.isnan(fwd_ms):
        return float("nan"), float("nan"), float("nan")
    bwd_ms = bench_backward(fn, Q, K, V, dout)
    e2e_ms = bench_end_to_end(fn, Q, K, V, dout)
    return fwd_ms, bwd_ms, e2e_ms


def _fmt(val: float) -> str:
    return "OOM" if math.isnan(val) else f"{val:.3f}"


def run_benchmarks(output_tex: Path) -> pd.DataFrame:
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch_size = 1
    is_causal = True
    seq_lens = [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
    d_models = [16, 32, 64, 128]
    dtypes = [("bfloat16", torch.bfloat16), ("float32", torch.float32)]

    triton_fn = lambda q, k, v: flashattention_triton(q, k, v, is_causal)
    pytorch_fn = lambda q, k, v: pytorch_attention(q, k, v, is_causal)

    rows = []
    total = len(dtypes) * len(d_models) * len(seq_lens)
    idx = 0

    for dtype_name, dtype in dtypes:
        for d_model in d_models:
            for seq_len in seq_lens:
                idx += 1
                _cleanup_cuda()

                # Randomly generate inputs before starting benchmarking
                Q = torch.randn(batch_size, seq_len, d_model, device=device, dtype=dtype, requires_grad=True)
                K = torch.randn(batch_size, seq_len, d_model, device=device, dtype=dtype, requires_grad=True)
                V = torch.randn(batch_size, seq_len, d_model, device=device, dtype=dtype, requires_grad=True)
                dout = torch.randn(batch_size, seq_len, d_model, device=device, dtype=dtype)
                torch.cuda.synchronize()

                triton_fwd, triton_bwd, triton_e2e = benchmark_impl(triton_fn, Q, K, V, dout)
                pt_fwd, pt_bwd, pt_e2e = benchmark_impl(pytorch_fn, Q, K, V, dout)

                print(
                    f"[{idx:2d}/{total}] dtype={dtype_name:8s} d={d_model:3d} seq={seq_len:5d} | "
                    f"Triton (fwd/bwd/e2e): {_fmt(triton_fwd):>8s} / {_fmt(triton_bwd):>8s} / {_fmt(triton_e2e):>8s} ms | "
                    f"PyTorch (fwd/bwd/e2e): {_fmt(pt_fwd):>8s} / {_fmt(pt_bwd):>8s} / {_fmt(pt_e2e):>8s} ms",
                    flush=True,
                )

                rows.append(
                    {
                        "Precision": dtype_name,
                        "Dim": d_model,
                        "Seq Len": seq_len,
                        "Triton Fwd (ms)": triton_fwd,
                        "PyTorch Fwd (ms)": pt_fwd,
                        "Triton Bwd (ms)": triton_bwd,
                        "PyTorch Bwd (ms)": pt_bwd,
                        "Triton E2E (ms)": triton_e2e,
                        "PyTorch E2E (ms)": pt_e2e,
                    }
                )

                del Q, K, V, dout
                _cleanup_cuda()

    df = pd.DataFrame(rows)
    latex_str = df.to_latex(
        index=False,
        na_rep="OOM",
        float_format="%.3f",
        caption="FlashAttention-2 (Triton) vs. Regular PyTorch Attention Latencies (batch size 1, causal masking).",
        label="tab:flash_benchmark",
        escape=True,
    )
    output_tex.parent.mkdir(parents=True, exist_ok=True)
    output_tex.write_text(latex_str, encoding="utf-8")
    print(f"\nSaved LaTeX table to {output_tex}", flush=True)
    return df


def main() -> None:
    default_out = Path(__file__).resolve().parent.parent / "flash_benchmarking_results.tex"
    parser = argparse.ArgumentParser(description="Benchmark Triton FlashAttention-2 vs. regular PyTorch attention.")
    parser.add_argument("--output", type=Path, default=default_out, help="Path to output .tex file.")
    args = parser.parse_args()
    run_benchmarks(args.output)


if __name__ == "__main__":
    main()

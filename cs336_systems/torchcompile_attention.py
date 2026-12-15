import timeit
import torch

torch.manual_seed(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def softmax(scores, dim):
    exp_scores = torch.exp(scores - torch.max(scores, dim=dim, keepdim=True).values)
    return exp_scores / torch.sum(exp_scores, dim=dim, keepdim=True)

@torch.compile
def attention(Q, K, V, causal_mask=None):
    scores = Q @ K.transpose(-2, -1) / (K.shape[-1] ** 0.5)
    if causal_mask is not None:
        scores = scores.masked_fill(~causal_mask, float("-inf"))
    att = softmax(scores, dim=-1)
    return att @ V

d_models = [16, 32, 64, 128]
seq_lens = [256, 1024, 4096, 8192, 16384]

for d in d_models:
    for s in seq_lens:
        Q = K = V = mask = out = grad_out = None
        try:
            Q = torch.randn(8, s, d, device=device, requires_grad=True)
            K = torch.randn(8, s, d, device=device, requires_grad=True)
            V = torch.randn(8, s, d, device=device, requires_grad=True)
            mask = torch.tril(torch.ones(s, s, dtype=torch.bool, device=device))
            grad_out = torch.randn(8, s, d, device=device)

            # 1. Warm up
            for _ in range(5):
                Q.grad = K.grad = V.grad = None
                out = attention(Q, K, V, mask)
                out.backward(grad_out)
                del out
            torch.cuda.synchronize()

            # 2. Time 100 forward passes
            forward_time = 0.0
            for _ in range(100):
                t0 = timeit.default_timer()
                out = attention(Q, K, V, mask)
                torch.cuda.synchronize()
                t1 = timeit.default_timer()
                forward_time += (t1 - t0)
                del out

            # 3. Measure memory before backward starts
            Q.grad = K.grad = V.grad = None
            out = attention(Q, K, V, mask)
            torch.cuda.synchronize()
            mem_gb = torch.cuda.memory_allocated() / (1024 ** 3)
            del out

           
            backward_time = 0.0
            for _ in range(100):
                Q.grad = K.grad = V.grad = None
                out = attention(Q, K, V, mask)
                torch.cuda.synchronize()

                t0 = timeit.default_timer()
                out.backward(grad_out)
                torch.cuda.synchronize()
                t1 = timeit.default_timer()
                backward_time += (t1 - t0)
                del out

            print(
                f"d_model={d:3d}, seq_len={s:5d} | "
                f"fwd={forward_time:.4f}s, bwd={backward_time:.4f}s, "
                f"mem_before_bwd={mem_gb:.4f} GB"
            )

        except torch.cuda.OutOfMemoryError:
            print(f"d_model={d:3d}, seq_len={s:5d} | OOM")
        finally:
            del Q, K, V, mask, out, grad_out
            torch.cuda.empty_cache()
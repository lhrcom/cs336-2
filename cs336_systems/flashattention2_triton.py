import os

import torch
# os.environ["TRITON_INTERPRET"] = "1"
import torch._dynamo
import triton

torch._dynamo.config.cache_size_limit = 256
torch._dynamo.config.accumulated_cache_size_limit = 512
import triton.language as tl

# DEVICE = triton.runtime.driver.active.get_active_torch_device()


@torch.compile
def flashattention_backward_pytorch(Q, K, V, O, L, grad_o, is_causal, scale, D):
    s = Q @ K.transpose(-1, -2) * scale
    if is_causal:
        q_idx = torch.arange(s.shape[-2], device=s.device)[:, None]
        k_idx = torch.arange(s.shape[-1], device=s.device)[None, :]
        s = torch.where(q_idx >= k_idx, s, -1e6)
    p = torch.exp(s.float() - L[..., None])
    grad_v = p.to(grad_o.dtype).transpose(-1, -2) @ grad_o
    grad_p = grad_o @ V.transpose(-1, -2)
    grad_s = (p * (grad_p.float() - D)).to(Q.dtype)
    grad_q = (grad_s @ K) * scale
    grad_k = (grad_s.transpose(-1, -2) @ Q) * scale

    return grad_q, grad_k, grad_v


@triton.autotune(
    configs=[
        triton.Config({'Q_TILE_SIZE': 16, 'K_TILE_SIZE': 16}, num_stages=2, num_warps=2),
        triton.Config({'Q_TILE_SIZE': 32, 'K_TILE_SIZE': 32}, num_stages=2, num_warps=4),
        triton.Config({'Q_TILE_SIZE': 64, 'K_TILE_SIZE': 32}, num_stages=2, num_warps=4),
        triton.Config({'Q_TILE_SIZE': 64, 'K_TILE_SIZE': 64}, num_stages=2, num_warps=4),
        triton.Config({'Q_TILE_SIZE': 64, 'K_TILE_SIZE': 64}, num_stages=3, num_warps=8),
        triton.Config({'Q_TILE_SIZE': 128, 'K_TILE_SIZE': 32}, num_stages=2, num_warps=4),
        triton.Config({'Q_TILE_SIZE': 128, 'K_TILE_SIZE': 64}, num_stages=2, num_warps=8),
        triton.Config({'Q_TILE_SIZE': 128, 'K_TILE_SIZE': 64}, num_stages=3, num_warps=8),
    ],
    key=['N_QUERIES', 'N_KEYS', 'D', 'is_causal'],
)
@triton.jit
def flash_fwd_kernel(
    Q_ptr, K_ptr, V_ptr,
    O_ptr, L_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    N_QUERIES, N_KEYS,
    scale,
    D: tl.constexpr,
    is_causal: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
):
    # Program indices
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)

    # Offset each pointer with the corresponding batch index
    # multiplied with the batch stride for each tensor
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )
    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )
    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )

    o_acc = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
    l = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
    m = tl.full((Q_TILE_SIZE,), float('-inf'), dtype=tl.float32)
    q = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")
    q_idx = query_tile_index * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)

    n_k_tiles = tl.cdiv(N_KEYS, K_TILE_SIZE)
    if is_causal:
        n_k_tiles = tl.minimum(n_k_tiles, tl.cdiv((query_tile_index + 1) * Q_TILE_SIZE, K_TILE_SIZE))

    for j in range(n_k_tiles):
        k = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
        v = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")

        # s: (Q_TILE_SIZE, K_TILE_SIZE)
        s = tl.dot(q, tl.trans(k)) * scale
        k_idx = j * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
        if is_causal:
            mask = q_idx[:, None] < k_idx[None, :]
            s = tl.where(mask, -1e6, s)
        s = tl.where(k_idx[None, :] < N_KEYS, s, float('-inf'))
        m_new = tl.maximum(m, tl.max(s, axis=-1))
        # p: (Q_TILE_SIZE, K_TILE_SIZE)
        p = tl.exp(s - m_new[:, None])

        l = tl.exp(m - m_new) * l + tl.sum(p, axis=-1)
        o_acc = tl.dot(p.to(v.dtype), v, acc=tl.exp(m - m_new)[:, None] * o_acc)
        m = m_new

        K_block_ptr = tl.advance(K_block_ptr, (K_TILE_SIZE, 0))
        V_block_ptr = tl.advance(V_block_ptr, (K_TILE_SIZE, 0))

    o_acc = o_acc / l[:, None]
    L = m + tl.log(l)
    o_acc = o_acc.to(O_ptr.dtype.element_ty)
    tl.store(O_block_ptr, o_acc, boundary_check=(0, 1))
    tl.store(L_block_ptr, L, boundary_check=(0,))


class FlashAttention2_Triton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=True):
        batch_size = Q.shape[0]
        N_QUERIES = Q.shape[-2]
        N_KEYS = K.shape[-2]
        D = Q.shape[-1]
        scale = D ** (-0.5)

        O = torch.empty_like(Q, device=Q.device)
        L = torch.empty((batch_size, N_QUERIES), device=Q.device, dtype=torch.float32)
        grid = lambda meta: (triton.cdiv(N_QUERIES, meta['Q_TILE_SIZE']), batch_size)

        flash_fwd_kernel[grid](
            Q, K, V,
            O, L,
            Q.stride(0), Q.stride(-2), Q.stride(-1),
            K.stride(0), K.stride(-2), K.stride(-1),
            V.stride(0), V.stride(-2), V.stride(-1),
            O.stride(0), O.stride(-2), O.stride(-1),
            L.stride(0), L.stride(-1),
            N_QUERIES, N_KEYS,
            scale,
            D,
            is_causal,
        )
        ctx.save_for_backward(L, Q, K, V, O)
        ctx.is_causal = is_causal

        return O

    @staticmethod
    def backward(ctx, grad_o):
        L, Q, K, V, O = ctx.saved_tensors
        is_causal = ctx.is_causal
        D = torch.sum(O.float() * grad_o.float(), dim=-1, keepdim=True)
        scale = Q.shape[-1] ** (-0.5)
        grad_q, grad_k, grad_v = flashattention_backward_pytorch(
            Q, K, V, O, L, grad_o, is_causal, scale, D
        )

        return grad_q, grad_k, grad_v, None


flashattention_triton = FlashAttention2_Triton.apply

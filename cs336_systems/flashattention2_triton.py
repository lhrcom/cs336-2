import os

import torch
os.environ["TRITON_INTERPRET"] = "1"
import triton
import triton.language as tl

DEVICE = triton.runtime.driver.active.get_active_torch_device()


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
                O_ptr + batch_index * stride_ob,
                shape=(N_QUERIES, D),
                strides=(stride_oq, stride_od),
                offsets=(query_tile_index * Q_TILE_SIZE, 0),
                block_shape=(Q_TILE_SIZE, D),
                order=(1, 0),
    )
    
    o_acc = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
    l = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
    m = tl.full((Q_TILE_SIZE,), float('-inf'), dtype=tl.float32)
    q = tl.load(Q_block_ptr)
    
    for j in range(tl.cdiv(N_KEYS, K_TILE_SIZE)):
        
        k = tl.load(K_block_ptr)
        v = tl.load(V_block_ptr)
        # s: (Q_TILE_SIZE,K_TILE_SIZE)
        s = tl.dot(q, tl.trans(k)) * scale
        # m_new: (Q_TILE_SIZE,)
        m_new = tl.maximum(m, tl.max(s, axis=-1))
        # p: (Q_TILE_SIZE, K_TILE_SIZE)
        p = tl.exp(s - m_new[:,None])
        
        l = tl.exp(m - m_new) * l + tl.sum(p, axis=-1)
        o_acc = tl.dot(p.to(v.dtype), v, acc=tl.exp(m - m_new)[:,None] * o_acc)
        m = m_new

        K_block_ptr = tl.advance(K_block_ptr, (K_TILE_SIZE, 0))
        V_block_ptr = tl.advance(V_block_ptr, (K_TILE_SIZE, 0))

    o_acc = o_acc / l[:,None]
    L = m + tl.log(l)
    tl.store(O_ptr + batch_index * stride_ob, o_acc)
    tl.store(L_ptr + batch_index * stride_lb, L)
       


class FlashAttention2_Triton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        # (𝑇𝑞,batch_size)
        Q_TILE_SIZE = 16
        K_TILE_SIZE = 16
        O = torch.empty_like(Q)
        L = torch.empty((batch_size, N_QUERIES), device=Q.device, dtype=Q.dtype)
        batch_size = Q.shape[0]
        N_QUERIES = Q.shape[-2]
        N_KEYS = K.shape[-2]
        T_q = triton.cdiv(N_QUERIES, Q_TILE_SIZE)
        D = Q.shape[-1]
        scale = D ** (-0.5)
        grid = (T_q, batch_size)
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
            Q_TILE_SIZE,
            K_TILE_SIZE,
)
        return O
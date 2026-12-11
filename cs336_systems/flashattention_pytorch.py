import torch
class FlashAttention2(torch.autograd.Function):
  @staticmethod
  def forward(ctx, Q, K, V, is_causal=False):
    B_q = Q.shape[-1]
    B_k = K.shape[-1]
    
    Q_blocks = torch.split(Q, B_q, dim=-2)
    K_blocks = torch.split(K, B_k, dim=-2)
    V_blocks = torch.split(V, B_k, dim=-2)
    O_blocks = []
    L_blocks = []
    scale = Q.shape[-1] ** (-0.5)
    for Q_i in Q_blocks:
      O_i = torch.zeros_like(Q_i)
      l_i = torch.zeros(Q_i.shape[:-1],dtype=Q.dtype)
      m_i = torch.full(Q_i.shape[:-1], float('-inf'))
      for K_j, V_j in zip(K_blocks,V_blocks):
        S_ij = (Q_i @ K_j.transpose(-1,-2)) * scale
        m_new = torch.max(m_i, S_ij.max(dim=-1).values) 
        P_ij = torch.exp(S_ij - m_new.unsqueeze(-1))
        l_i = torch.exp(m_i-m_new)*l_i+torch.sum(P_ij,dim=-1)
        O_i = torch.exp(m_i-m_new).unsqueeze(-1)*O_i + P_ij @ V_j
        m_i = m_new

      O_i = O_i / l_i.unsqueeze(-1)
      L_i = m_i + torch.log(l_i)

      O_blocks.append(O_i)
      L_blocks.append(L_i)

    O = torch.cat(O_blocks, dim=-2)  
    L = torch.cat(L_blocks, dim=-1)  

    ctx.save_for_backward(L, Q, K, V, O)
    return O
      

  @staticmethod
  def backward(ctx):
    raise NotImplementedError
import torch
import torch.nn as nn
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
import torch.distributed as dist
import torch.multiprocessing as mp

class MinimalDDP(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

        with torch.no_grad():
            for param in self.module.parameters():
                dist.broadcast(param, src=0)
            for buf in self.module.buffers():
                dist.broadcast(buf, src=0)

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self):
        world_size = dist.get_world_size()
        all_grads = [p.grad for p in self.module.parameters() if p.grad is not None]
        flat_all_grads = _flatten_dense_tensors(all_grads)
        with torch.no_grad():
            dist.all_reduce(flat_all_grads, op=dist.ReduceOp.SUM)
            flat_all_grads /= world_size

        for grad, synced_grad in zip(all_grads, _unflatten_dense_tensors(flat_all_grads, all_grads)):
            grad.copy_(synced_grad)

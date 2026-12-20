
import torch
import torch.nn as nn
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
import torch.distributed as dist
import torch.multiprocessing as mp


class OverlapDDP(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
        self.handles = []

        with torch.no_grad():
            for param in self.module.parameters():
                dist.broadcast(param, src=0)
            for buf in self.module.buffers():
                dist.broadcast(buf, src=0)

        for p in self.module.parameters():
            if p.requires_grad:
                p.register_post_accumulate_grad_hook(self.grad_hook)

    def grad_hook(self, param):
        handle = dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, async_op=True)
        self.handles.append((handle, param))

    
    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self):
        world_size = dist.get_world_size()
        for handle, param in self.handles:
            handle.wait()
            param.grad /= world_size
        self.handles.clear()



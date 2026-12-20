import os
import sys
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp

class NaiveDDP(nn.Module):
    """
    Returns a torch.nn.Module container that handles
    parameter broadcasting and gradient synchronization for
    distributed data parallel training.

    This container should overlaps communication with backprop computation
    by asynchronously communicating gradients as they are ready
    in the backward pass. The gradient for each parameter tensor
    is individually communicated.

    Args:
        module: torch.nn.Module
            Underlying model to wrap with DDP.
    Returns:
        Instance of a DDP class.
    """
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module
        # self.handles = []

        with torch.no_grad():
            for param in self.module.parameters():
                dist.broadcast(param, src=0)
            for buf in self.module.buffers():
                dist.broadcast(buf, src=0)

        # for param in self.module.parameters():
        #     if param.requires_grad:
        #         param.register_post_accumulate_grad_hook(self._grad_hook)


    # def _grad_hook(self, param: torch.Tensor):
    #     # 只要该参数的梯度一准备好，就立刻发起异步 all_reduce
    #     if param.grad is not None:
    #         handle = dist.all_reduce(
    #             param.grad, op=dist.ReduceOp.SUM, async_op=True
    #         )
    #         self.handles.append((handle, param))

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self):
        world_size = dist.get_world_size()
        with torch.no_grad():
            for param in self.module.parameters():
                if param.grad is not None:
                    dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
                    param.grad.div_(world_size)

        # self.handles.clear()
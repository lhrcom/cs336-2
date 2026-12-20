import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist


class ZeRO_3(nn.Module):
    def __init__(self, module: torch.nn.Module, compute_dtype: torch.dtype | None = None):
        super().__init__()
        self.module = module
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.compute_dtype = compute_dtype

        # 按顺序记录所有分片子模块，用于前向 (i + 2) 和反向 (i - 1) 预取调度
        self.sharded_modules: list[nn.Module] = []
        # 记录每个分片参数的元数据及 FP32 本地分片（同时用于共享权重去重）
        self.param_meta: dict[nn.Parameter, dict] = {}
        # 正在进行的异步 all_gather：{layer_idx: [(handle, param, full_buf, send_buf), ...]}
        self.all_gather_handles: dict[int, list] = {}
        # 待等待的异步梯度通信句柄
        self.sharded_grad_handles: list = []
        self.unsharded_grad_handles: list = []

        seen_unsharded: set[nn.Parameter] = set()

        for submodule in module.modules():
            own_params = list(submodule.parameters(recurse=False))
            if not own_params:
                continue

            is_norm = "Norm" in type(submodule).__name__

            if not is_norm:
                layer_idx = len(self.sharded_modules)
                self.sharded_modules.append(submodule)

                for p in own_params:
                    if p not in self.param_meta:
                        self._scatter_and_shard(p)
                        if p.requires_grad:
                            p.register_post_accumulate_grad_hook(self._sharded_grad_hook)

                self._register_fsdp_hooks(submodule, layer_idx)
            else:
                # Norm 等小层不分片：从 rank 0 广播同步初始权重，反向仅做异步 all_reduce
                with torch.no_grad():
                    for p in own_params:
                        if p in seen_unsharded:
                            continue
                        seen_unsharded.add(p)
                        dist.broadcast(p.data, src=0)
                        if p.requires_grad:
                            p.register_post_accumulate_grad_hook(self._unsharded_grad_hook)

    @torch.no_grad()
    def _scatter_and_shard(self, p: nn.Parameter) -> None:
        # Master weights 始终以 FP32 存储在本地分片中
        p_fp32 = p.data.detach().to(torch.float32)
        orig_shape = p_fp32.shape
        orig_numel = p_fp32.numel()
        pad_size = (self.world_size - orig_numel % self.world_size) % self.world_size
        shard_size = (orig_numel + pad_size) // self.world_size

        local_shard = torch.empty(shard_size, dtype=torch.float32, device=p.device)

        if self.rank == 0:
            flat = p_fp32.flatten()
            if pad_size > 0:
                flat = F.pad(flat, (0, pad_size))
            scatter_list = [c.contiguous() for c in torch.chunk(flat, self.world_size)]
        else:
            scatter_list = None

        dist.scatter(local_shard, scatter_list, src=0)

        self.param_meta[p] = {
            "orig_shape": orig_shape,
            "orig_numel": orig_numel,
            "pad_size": pad_size,
            "shard_size": shard_size,
            "local_shard": local_shard,
        }
        # 将参数替换为 1D FP32 本地分片，直接兼容 AdamW
        p.data = local_shard

    def _register_fsdp_hooks(self, submodule: nn.Module, layer_idx: int) -> None:
        submodule.register_forward_pre_hook(
            lambda mod, args, idx=layer_idx: self._forward_pre_hook(idx)
        )
        submodule.register_forward_hook(
            lambda mod, args, out, idx=layer_idx: self._forward_post_hook(idx)
        )
        submodule.register_full_backward_pre_hook(
            lambda mod, grad_out, idx=layer_idx: self._backward_pre_hook(idx)
        )

    @torch.no_grad()
    def _all_gather_async(self, layer_idx: int) -> None:
        if layer_idx in self.all_gather_handles:
            return

        submodule = self.sharded_modules[layer_idx]
        entries = []
        for p in submodule.parameters(recurse=False):
            meta = self.param_meta[p]
            local_shard = meta["local_shard"]
            # 通信前先转换到 compute_dtype 以节省带宽
            if self.compute_dtype is not None:
                send_buf = local_shard.to(self.compute_dtype).contiguous()
            else:
                send_buf = local_shard.contiguous()

            full_buf = torch.empty(
                meta["shard_size"] * self.world_size,
                dtype=send_buf.dtype,
                device=send_buf.device,
            )
            handle = dist.all_gather_into_tensor(full_buf, send_buf, async_op=True)
            # 保存 send_buf 和 full_buf 的引用，防止异步通信结束前被 GC 回收引发竞态
            entries.append((handle, p, full_buf, send_buf))

        self.all_gather_handles[layer_idx] = entries

    @torch.no_grad()
    def _wait_and_unshard(self, layer_idx: int) -> None:
        if layer_idx not in self.all_gather_handles:
            self._all_gather_async(layer_idx)

        entries = self.all_gather_handles.pop(layer_idx)
        for handle, p, full_buf, _ in entries:
            handle.wait()
            meta = self.param_meta[p]
            full_weight = full_buf[: meta["orig_numel"]].view(meta["orig_shape"])
            p.data = full_weight

    @torch.no_grad()
    def _free_full_weights(self, layer_idx: int) -> None:
        submodule = self.sharded_modules[layer_idx]
        for p in submodule.parameters(recurse=False):
            self._free_param_weight(p)

    @torch.no_grad()
    def _free_param_weight(self, p: nn.Parameter) -> None:
        p.data = self.param_meta[p]["local_shard"]

    def _forward_pre_hook(self, layer_idx: int) -> None:
        self._wait_and_unshard(layer_idx)

    def _forward_post_hook(self, layer_idx: int) -> None:
        # 当前层算完立刻释放完整权重，并为后两层启动预取
        self._free_full_weights(layer_idx)
        next_prefetch = layer_idx + 2
        if next_prefetch < len(self.sharded_modules):
            self._all_gather_async(next_prefetch)

    def _backward_pre_hook(self, layer_idx: int) -> None:
        # 恢复当前层完整权重供反向计算，同时预取前一层权重
        self._wait_and_unshard(layer_idx)
        prev_prefetch = layer_idx - 1
        if prev_prefetch >= 0:
            self._all_gather_async(prev_prefetch)

    @torch.no_grad()
    def _sharded_grad_hook(self, param: nn.Parameter) -> None:
        if param.grad is None:
            return

        meta = self.param_meta[param]
        flat_grad = param.grad.detach().flatten()
        if meta["pad_size"] > 0:
            flat_grad = F.pad(flat_grad, (0, meta["pad_size"]))
        else:
            flat_grad = flat_grad.contiguous()

        grad_shard_buf = torch.empty(
            meta["shard_size"], dtype=flat_grad.dtype, device=flat_grad.device
        )
        handle = dist.reduce_scatter_tensor(
            grad_shard_buf, flat_grad, op=dist.ReduceOp.SUM, async_op=True
        )
        # 保持 flat_grad 引用存活直至 wait() 完成
        self.sharded_grad_handles.append((handle, param, grad_shard_buf, flat_grad))

        # 必须先清掉完整梯度，再把 param.data 切回 1D 本地分片
        param.grad = None
        self._free_param_weight(param)

    @torch.no_grad()
    def _unsharded_grad_hook(self, param: nn.Parameter) -> None:
        if param.grad is None:
            return
        handle = dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, async_op=True)
        self.unsharded_grad_handles.append((handle, param))

    def forward(self, *inputs, **kwargs):
        # 预热前两层（第 0、1 层没有 i - 2 层，提前发起异步 all_gather）
        for idx in range(min(2, len(self.sharded_modules))):
            self._all_gather_async(idx)
        return self.module(*inputs, **kwargs)

    @torch.no_grad()
    def finish_gradient_synchronization(self) -> None:
        # 等待分片层梯度 reduce_scatter 完成，求平均并转回 FP32 写入 master weight 的 .grad
        for handle, param, grad_shard_buf, _ in self.sharded_grad_handles:
            handle.wait()
            grad_shard = grad_shard_buf.div_(self.world_size).to(torch.float32)
            if param.grad is None:
                param.grad = grad_shard
            else:
                param.grad.add_(grad_shard)
        self.sharded_grad_handles.clear()

        # 等待未分片层（Norm）梯度 all_reduce 完成并求平均
        for handle, param in self.unsharded_grad_handles:
            handle.wait()
            if param.grad is not None:
                param.grad.div_(self.world_size)
        self.unsharded_grad_handles.clear()

        # 清理可能残留的预取句柄
        for entries in self.all_gather_handles.values():
            for handle, _, _, _ in entries:
                handle.wait()
        self.all_gather_handles.clear()

    @torch.no_grad()
    def gather_full_params(self) -> dict[str, torch.Tensor]:
        full_params: dict[str, torch.Tensor] = {}
        for name, p in self.module.named_parameters():
            if p in self.param_meta:
                meta = self.param_meta[p]
                local_shard = meta["local_shard"].contiguous()
                full_buf = torch.empty(
                    meta["shard_size"] * self.world_size,
                    dtype=local_shard.dtype,
                    device=local_shard.device,
                )
                dist.all_gather_into_tensor(full_buf, local_shard)
                full_params[name] = full_buf[: meta["orig_numel"]].view(meta["orig_shape"]).clone()
            else:
                full_params[name] = p.data.detach().clone()
        return full_params

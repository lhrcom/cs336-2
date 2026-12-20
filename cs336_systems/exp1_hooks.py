import torch
import torch.nn as nn


class DummyFSDP(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module
        self.meta = {}

        for idx, layer in enumerate([module.fc1, module.fc2]):
            p = layer.weight
            # 模拟：保存一份“完整权重”用于假装 all_gather，同时把 p.data 切成 1D 分片
            full_copy = p.data.detach().clone()
            fake_shard = torch.zeros(p.numel() // 2, dtype=torch.float32)

            self.meta[p] = {
                "name": f"fc{idx + 1}",
                "full_copy": full_copy,
                "shard": fake_shard,
            }
            p.data = fake_shard  # 初始状态：只存 1D 分片

            # 1. 前向计算前：模拟等待 all_gather 并挂载 2D 完整权重
            layer.register_forward_pre_hook(
                lambda mod, args, p=p: self._on_fwd_pre(p)
            )
            # 2. 前向计算后：立刻切回 1D 分片释放显存
            layer.register_forward_hook(
                lambda mod, args, out, p=p: self._on_fwd_post(p)
            )
            # 3. 反向计算前：重新挂载 2D 完整权重供反传算梯度
            layer.register_full_backward_pre_hook(
                lambda mod, grad_out, p=p: self._on_bwd_pre(p)
            )
            # 4. 梯度写入 p.grad 后：模拟 reduce_scatter，清掉完整梯度并切回 1D 分片
            p.register_post_accumulate_grad_hook(self._on_grad_ready)

    def _on_fwd_pre(self, p):
        m = self.meta[p]
        p.data = m["full_copy"]
        print(f"[FWD PRE ] {m['name']} | 挂载完整权重 -> p.data.shape={tuple(p.data.shape)}")

    def _on_fwd_post(self, p):
        m = self.meta[p]
        p.data = m["shard"]
        print(f"[FWD POST] {m['name']} | 释放恢复分片 -> p.data.shape={tuple(p.data.shape)}")

    def _on_bwd_pre(self, p):
        m = self.meta[p]
        p.data = m["full_copy"]
        print(f"[BWD PRE ] {m['name']} | 反向重聚权重 -> p.data.shape={tuple(p.data.shape)}")

    def _on_grad_ready(self, p):
        m = self.meta[p]
        print(
            f"[GRAD OK ] {m['name']} | 拿到完整梯度 -> "
            f"p.grad.shape={tuple(p.grad.shape)}, 此时 p.data.shape={tuple(p.data.shape)}"
        )
        # 模拟异步 reduce_scatter 后，清理完整梯度并切回 1D 分片
        fake_grad_shard = p.grad.flatten()[: m["shard"].numel()].clone()
        p.grad = None
        p.data = m["shard"]
        # 模拟 finish_gradient_synchronization 回填 1D 梯度
        p.grad = fake_grad_shard
        print(
            f"[CLEANUP ] {m['name']} | 切回 1D 状态 -> "
            f"p.data.shape={tuple(p.data.shape)}, p.grad.shape={tuple(p.grad.shape)}"
        )

    def forward(self, x):
        return self.module(x)


class ToyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 4, bias=False)
        self.fc2 = nn.Linear(4, 2, bias=False)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


if __name__ == "__main__":
    model = DummyFSDP(ToyNet())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    x = torch.randn(3, 4)
    print("=== 开始前向传播 ===")
    loss = model(x).sum()
    print("=== 开始反向传播 ===")
    loss.backward()
    print("=== 开始优化器更新 ===")
    optimizer.step()
    print("更新成功！当前 fc1.weight.shape =", tuple(model.module.fc1.weight.shape))
import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import time

def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group("gloo", rank=rank, world_size=world_size)

def distributed_demo(rank, world_size):
    setup(rank, world_size)
    size_b = 1
    num_iter = 20
    n_elements = size_b * 1024 * 1024 // 4
    data = torch.randn(n_elements, dtype=torch.float32)

    # warmup:
    for _ in range(5):
        dist.all_reduce(data, async_op=False)
    # torch.cuda.synchronize()

    print(f"rank {rank} data (before all-reduce): {data}")

    start = time.perf_counter()
    for _ in range(num_iter):
        dist.all_reduce(data)
    # torch.cuda.synchronize()
    local_time = (time.perf_counter() - start) / num_iter

    gather_times = [None] * world_size
    dist.all_gather_object(gather_times, local_time)
    # print("gather_times:", gather_times)

    if rank == 0:
        avg_time = sum(gather_times) / len(gather_times)
        max_time = max(gather_times)

        print(f"avg_time:, {avg_time*1000}ms")
        print(f"max_time:, {max_time*1000}ms")



if __name__ == "__main__":
    world_size = 2
    mp.spawn(fn=distributed_demo, args=(world_size, ), nprocs=world_size, join=True)
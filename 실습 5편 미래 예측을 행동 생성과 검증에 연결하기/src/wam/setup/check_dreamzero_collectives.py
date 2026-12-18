"""Small one- or two-GPU transport check before loading the 14B model.

Run with torchrun --standalone --nproc_per_node=1; no model/data downloads.
"""
import os
from datetime import timedelta

import torch
import torch.distributed as dist


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=30))
    try:
        value = torch.full((1024,), rank + 1, device=f"cuda:{rank}", dtype=torch.float32)
        dist.all_reduce(value)
        torch.cuda.synchronize()
        world_size = dist.get_world_size()
        expected = world_size * (world_size + 1) // 2
        assert torch.all(value == expected).item(), f"Expected {world_size}-rank sum {expected}"
        dist.barrier()
        torch.cuda.synchronize()
        print(f"rank={rank} NCCL_COLLECTIVES_PASSED p2p_disable={os.getenv('NCCL_P2P_DISABLE', 'unset')}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

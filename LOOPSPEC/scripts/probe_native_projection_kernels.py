"""Print cuBLAS CUDA kernel names selected for Ouro's projection shapes."""

import argparse

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=9)
    args = parser.parse_args()
    torch.cuda.set_device(args.gpu)
    for name, inner, outer in (
        ("o_proj", 2048, 2048),
        ("down_proj", 5632, 2048),
    ):
        x = torch.randn((6, inner), device="cuda", dtype=torch.bfloat16)
        weight = torch.randn((outer, inner), device="cuda", dtype=torch.bfloat16)
        for rows in (1, 6):
            for _ in range(3):
                F.linear(x[:rows], weight)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
                F.linear(x[:rows], weight)
                torch.cuda.synchronize()
            kernels = sorted({
                event.name for event in trace.events()
                if event.device_type == torch.autograd.DeviceType.CUDA
            })
            print(name, "rows", rows, "kernels", kernels, flush=True)


if __name__ == "__main__":
    main()

"""Check row-count invariance and latency of the experimental projection."""

import argparse

import torch
import torch.nn.functional as F
import triton.testing

from sglang_recurrent.modeling.stable_projection import stable_projection


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=8)
    parser.add_argument("--no-bench", action="store_true")
    args = parser.parse_args()
    torch.cuda.set_device(args.gpu)
    torch.manual_seed(0)
    for name, inner, outer in (
        ("o_proj", 2048, 2048),
        ("down_proj", 5632, 2048),
    ):
        x = torch.randn((16, inner), device="cuda", dtype=torch.bfloat16)
        weight = torch.randn((outer, inner), device="cuda", dtype=torch.bfloat16)
        reference = stable_projection(x, weight)
        for rows in (1, 2, 3, 6, 10, 16):
            output = stable_projection(x[:rows], weight)
            ordinary = F.linear(x[:rows], weight)
            print(
                name, "rows", rows,
                "all_shared_rows_equal", torch.equal(reference[:rows], output),
                "vs_ordinary_max_abs",
                float((output.float() - ordinary.float()).abs().max()),
                flush=True,
            )
        for rows in (() if args.no_bench else (1, 6, 16)):
            stable_ms = triton.testing.do_bench(
                lambda: stable_projection(x[:rows], weight),
                warmup=100, rep=200,
            )
            ordinary_ms = triton.testing.do_bench(
                lambda: F.linear(x[:rows], weight),
                warmup=100, rep=200,
            )
            print(
                name, "rows", rows,
                "stable_ms", round(stable_ms, 5),
                "ordinary_ms", round(ordinary_ms, 5),
                flush=True,
            )


if __name__ == "__main__":
    main()

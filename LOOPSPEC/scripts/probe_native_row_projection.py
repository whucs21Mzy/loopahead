"""Compare native single-row cuBLAS output with multi-row projection choices.

The grouped/batched candidate is accepted only if it agrees bitwise with
F.linear on *every* row and repeated seeds; no kernel is patched into serving.
"""

import argparse

import torch
import torch.nn.functional as F
import triton.testing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=8)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    torch.cuda.set_device(args.gpu)
    for name, inner, outer in (
        ("o_proj", 2048, 2048),
        ("down_proj", 5632, 2048),
    ):
        for rows in (1, 2, 6, 16, 32):
            for seed in range(args.repetitions):
                torch.manual_seed(seed)
                x = torch.randn((rows, inner), device="cuda", dtype=torch.bfloat16)
                weight = torch.randn((outer, inner), device="cuda", dtype=torch.bfloat16)
                x32 = x.float()
                weight32 = weight.float()
                oracle = torch.cat(
                    [F.linear(x[row:row + 1], weight) for row in range(rows)]
                )
                previous_reduction_setting = (
                    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                )
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
                no_reduced_result = F.linear(x, weight)
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
                    previous_reduction_setting
                )
                if seed == 0:
                    print(
                        name, "rows", rows, "no_reduced_precision",
                        "bit_equal", torch.equal(no_reduced_result, oracle),
                        "changed", int(torch.count_nonzero(no_reduced_result != oracle)),
                        flush=True,
                    )
                alternatives = {
                    "wide_linear": lambda: F.linear(x, weight),
                    "bmm": lambda: torch.bmm(
                        x[:, None, :], weight.T.expand(rows, -1, -1)
                    )[:, 0, :],
                    "matmul_broadcast": lambda: torch.matmul(
                        x[:, None, :], weight.T
                    )[:, 0, :],
                    "fp32_linear": lambda: F.linear(x32, weight32).to(torch.bfloat16),
                    "native_row_loop": lambda: torch.cat(
                        [F.linear(x[row:row + 1], weight) for row in range(rows)]
                    ),
                }
                for label, function in alternatives.items():
                    output = function()
                    difference = (output.float() - oracle.float()).abs()
                    print(
                        name, "rows", rows, "seed", seed, label,
                        "bit_equal", torch.equal(output, oracle),
                        "changed", int(torch.count_nonzero(output != oracle)),
                        "max_abs", float(difference.max()),
                        "ms", round(triton.testing.do_bench(function, warmup=25, rep=70), 5)
                        if seed == 0 else "-",
                        "graph_ms", round(triton.testing.do_bench_cudagraph(function), 5)
                        if seed == 0 and rows in (6, 16) else "-",
                        flush=True,
                    )


if __name__ == "__main__":
    main()

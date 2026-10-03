"""Small architecture-local tile sweep for the row-stable projection."""

import argparse

import torch
import triton.testing

from sglang_recurrent.modeling.stable_projection import stable_projection


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    torch.cuda.set_device(args.gpu)
    torch.manual_seed(0)
    for name, inner, outer in (
        ("o_proj", 2048, 2048),
        ("down_proj", 5632, 2048),
    ):
        x = torch.randn((16, inner), device="cuda", dtype=torch.bfloat16)
        weight = torch.randn((outer, inner), device="cuda", dtype=torch.bfloat16)
        for rows in (1, 6):
            records = []
            for block_rows in (1, 2, 4):
                for block_cols in (16, 32):
                    for block_k in (128, 256):
                        fn = lambda: stable_projection(
                            x[:rows], weight,
                            block_rows=block_rows,
                            block_cols=block_cols,
                            block_k=block_k,
                        )
                        try:
                            fn()
                            elapsed = triton.testing.do_bench(
                                fn, warmup=30, rep=60,
                            )
                        except Exception as exc:
                            print(
                                name, rows,
                                (block_rows, block_cols, block_k),
                                type(exc).__name__, str(exc)[:160],
                                flush=True,
                            )
                            continue
                        records.append((elapsed, block_rows, block_cols, block_k))
            records.sort()
            print(name, "rows", rows, "fastest_ms", records[:8], flush=True)


if __name__ == "__main__":
    main()

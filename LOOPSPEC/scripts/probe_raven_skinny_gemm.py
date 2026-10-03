"""GPU-only microbenchmark; no models or serving processes, no graph padding."""
import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
import triton.testing

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sglang_recurrent.modeling.skinny_gemm import skinny_linear


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows', type=int, default=15)
    parser.add_argument('--splits', type=int, nargs='+', default=[4, 8, 16])
    args = parser.parse_args()
    torch.manual_seed(0)
    for name, n, k in [('gate_up', 35840, 5280), ('down', 5280, 17920),
                       ('qkv', 15840, 5280), ('adapter', 5280, 10560)]:
        x = torch.randn(args.rows, k, device='cuda', dtype=torch.bfloat16)
        w = torch.randn(n, k, device='cuda', dtype=torch.bfloat16) * .01
        ref = F.linear(x, w)
        native = triton.testing.do_bench_cudagraph(lambda: F.linear(x, w), rep=100)
        for splits in args.splits:
            candidate = skinny_linear(x, w, splits=splits)
            error = (candidate.float() - ref.float()).abs().max().item()
            elapsed = triton.testing.do_bench_cudagraph(lambda: skinny_linear(x, w, splits=splits), rep=100)
            print(json.dumps(dict(name=name, rows=args.rows, splits=splits, native_ms=native,
                                  candidate_ms=elapsed, speedup=native / elapsed, max_error=error)), flush=True)


if __name__ == '__main__':
    main()

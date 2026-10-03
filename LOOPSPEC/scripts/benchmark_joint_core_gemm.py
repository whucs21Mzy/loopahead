"""Real Huginn projection dimensions, row grouping only; not model throughput."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replays', type=int, default=50)
    args = parser.parse_args()
    if args.gpu == 6:
        parser.error('GPU6 is excluded')
    from run_q1_coverage_when_idle import assert_gpu_idle
    assert_gpu_idle(args.gpu, allowed_gpus=tuple(g for g in range(10) if g != 6))
    import os
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    import torch
    from benchmark_raven_invariant_gemm import measure
    from sglang_recurrent.modeling.invariant_gemm import small_invariant_mm
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = []
    with torch.inference_mode():
        torch.manual_seed(0)
        for name, k, n in (('adapter',10560,5280), ('qkv',5280,15840),
                          ('gate_up',5280,35840), ('down',17920,5280)):
            a = torch.randn(32, k, device='cuda', dtype=torch.bfloat16)
            b = torch.randn(n, k, device='cuda', dtype=a.dtype).T
            singleton = small_invariant_mm(a[:1], b).clone()
            for count in (8, 16, 20, 24, 32):
                old_ms, old = measure(lambda: small_invariant_mm(a[:count], b), args.replays)
                new_ms, new = measure(lambda: small_invariant_mm(a[:count], b, block_rows=32), args.replays)
                row = dict(projection=name, rows=count, m16_ms=old_ms, m32_ms=new_ms,
                           exact=torch.equal(old, new), singleton_exact=torch.equal(singleton, new[:1]))
                rows.append(row)
                print(json.dumps(row), flush=True)
            del a, b, old, new, singleton
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2))
    if not all(row['exact'] and row['singleton_exact'] for row in rows):
        raise SystemExit(2)


if __name__ == '__main__':
    main()

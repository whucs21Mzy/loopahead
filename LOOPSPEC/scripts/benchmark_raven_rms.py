"""Exact deterministic RMS microbenchmark; does not imply end-to-end speedup."""
import argparse
import json
from pathlib import Path

import torch
import triton.testing

from sglang.srt.batch_invariant_ops.batch_invariant_ops import mean_dim
from sglang_recurrent.modeling.raven_norm import raven_rmsnorm


def reference(x, weight, eps=1.e-5):
    xf = x.float()
    return weight * (xf * torch.rsqrt(mean_dim(xf.pow(2), -1, True) + eps)).to(x.dtype)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.manual_seed(3)
    stress = []
    for seed in range(100):
        x = torch.randn(64, 5280, dtype=torch.bfloat16, device='cuda') * (10. ** (seed % 9 - 4))
        weight = torch.randn(5280, dtype=x.dtype, device=x.device)
        expected, actual = reference(x, weight), raven_rmsnorm(x, weight, 1.e-5)
        differences = int((expected.view(torch.int16) != actual.view(torch.int16)).sum())
        if differences:
            stress.append(dict(seed=seed, elements=differences,
                               max_error=float((expected.float() - actual.float()).abs().max())))
    if stress:
        raise RuntimeError(f'Fused RMS stress has mismatches: {stress}')
    cases = []
    for rows in (1, 4, 8, 16, 24, 32, 64):
        x = torch.randn(rows, 5280, dtype=torch.bfloat16, device='cuda')
        weight = torch.randn(5280, dtype=x.dtype, device=x.device)
        assert torch.equal(reference(x, weight), raven_rmsnorm(x, weight, 1.e-5))
        timings = {}
        for name, operation in (('native', lambda: reference(x, weight)),
                                ('fused_tail', lambda: raven_rmsnorm(x, weight, 1.e-5))):
            timings[name + '_ms'] = triton.testing.do_bench_cudagraph(operation, rep=200)
        cases.append(dict(rows=rows, hidden=5280, dtype='bfloat16', **timings))
    result = dict(device=torch.cuda.get_device_name(), stress_seeds=100,
                  stress_elements=100 * 64 * 5280, bitwise_mismatches=0, cases=cases)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

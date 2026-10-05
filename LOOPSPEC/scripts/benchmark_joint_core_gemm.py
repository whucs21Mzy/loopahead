"""Checkpoint-sized projection width diagnosis, NOT a complete core benchmark.

Synthetic fixed inputs/weights isolate the actual GEMM kernel. Packed replays
avoid mistaking CPU enqueue gaps for small-kernel latency. Norm, attention,
KV staging and whole-model throughput are deliberately outside this probe.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def projection_dimensions(config=None):
    if config is None:
        return (('adapter', 10560, 5280), ('qkv', 5280, 15840),
                ('gate_up', 5280, 35840), ('down', 17920, 5280))
    hidden, intermediate = int(config['n_embd']), int(config['intermediate_size'])
    heads = int(config.get('n_heads', config.get('num_attention_heads', 0)))
    kv_heads = int(config.get('num_key_value_heads', heads))
    if (hidden < 1 or intermediate < 1 or heads < 1 or hidden % heads
            or kv_heads < 1 or heads % kv_heads):
        raise ValueError('invalid recurrent projection dimensions')
    return (('adapter', 2*hidden, hidden),
            ('qkv', hidden, hidden + 2*kv_heads*(hidden//heads)),
            ('o', hidden, hidden), ('gate_up', hidden, 2*intermediate),
            ('down', intermediate, hidden))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replays', type=int, default=50)
    parser.add_argument('--model', type=Path, help='Local recurrent checkpoint config for real matrix dimensions')
    parser.add_argument('--rows', type=int, nargs='+', default=[8, 16, 20, 24, 32])
    parser.add_argument('--packed', type=int, default=1,
                        help='Identical GEMMs per captured replay; use 16 to hide CPU enqueue gaps')
    args = parser.parse_args()
    if (args.gpu == 6 or args.replays < 10 or not 1 <= args.packed <= 32
            or any(not 1 <= count <= 64 for count in args.rows)):
        parser.error('GPU6 excluded; replays>=10, packed1..32 and rows1..64 required')
    from run_q1_coverage_when_idle import assert_gpu_idle
    assert_gpu_idle(args.gpu, allowed_gpus=tuple(g for g in range(10) if g != 6))
    import os
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    import torch
    from benchmark_raven_invariant_gemm import measure
    from sglang_recurrent.modeling.invariant_gemm import small_invariant_mm
    if args.output.exists():
        raise FileExistsError(args.output)
    config = json.loads((args.model/'config.json').read_text()) if args.model else None
    rows = []
    with torch.inference_mode():
        torch.manual_seed(0)
        for name, k, n in projection_dimensions(config):
            a = torch.randn(max(args.rows), k, device='cuda', dtype=torch.bfloat16)
            b = torch.randn(n, k, device='cuda', dtype=a.dtype).T
            singleton = small_invariant_mm(a[:1], b).clone()
            for count in args.rows:
                def packed(tile):
                    for _ in range(args.packed):
                        output = small_invariant_mm(a[:count], b, block_rows=tile)
                    return output
                old_ms, old = measure(lambda: packed(16), args.replays)
                new_ms, new = measure(lambda: packed(32), args.replays)
                old_ms, new_ms = old_ms/args.packed, new_ms/args.packed
                tile = 32 if 16 < count <= 32 else 16
                row = dict(projection=name, rows=count, k=k, n=n,
                           m16_ms=old_ms, m32_ms=new_ms,
                           deployed_adaptive32_ms=new_ms if tile == 32 else old_ms,
                           model_config=None if args.model is None else str(args.model/'config.json'),
                           packed_replay=args.packed, synthetic_inputs=True,
                           exact=torch.equal(old.view(torch.int16), new.view(torch.int16)),
                           singleton_exact=torch.equal(singleton.view(torch.int16), new[:1].view(torch.int16)))
                rows.append(row)
                print(json.dumps(row), flush=True)
            del a, b, old, new, singleton
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2))
    if not all(row['exact'] and row['singleton_exact'] for row in rows):
        raise SystemExit(2)


if __name__ == '__main__':
    main()

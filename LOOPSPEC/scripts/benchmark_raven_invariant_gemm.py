"""Check the small-M canonical GEMM against upstream and singleton rows."""
import argparse
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sglang_recurrent.modeling.invariant_gemm import small_invariant_mm
from sglang.srt.batch_invariant_ops.batch_invariant_ops import _matmul_persistent_triton


def measure(fn, replays):
    for _ in range(3):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / replays, output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replays", type=int, default=30)
    args = parser.parse_args()
    torch.manual_seed(0)
    records = []
    # Actual Huginn D=5280. Adapter takes concatenated embeddings/state.
    shapes = (("qkv", 5280, 15840), ("adapter", 10560, 5280),
              ("gate_up", 5280, 35840), ("down", 17920, 5280))
    with torch.inference_mode():
        for name, k, n in shapes:
            weight = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
            a_full = torch.randn(32, k, dtype=weight.dtype, device=weight.device)
            singleton = small_invariant_mm(a_full[:1], weight.T).clone()
            for m in (1, 4, 16, 32):
                a = a_full[:m]
                old_ms, old = measure(lambda: _matmul_persistent_triton(a, weight.T), args.replays)
                old = old.clone()
                ms, out = measure(lambda: small_invariant_mm(a, weight.T), args.replays)
                records.append({"projection": name, "m": m, "k": k, "n": n,
                                "upstream_ms": old_ms, "small_ms": ms,
                                "speedup": old_ms / ms, "upstream_exact": torch.equal(old, out),
                                "singleton_exact": torch.equal(singleton, out[:1]),
                                "max_abs_diff": float((old.float() - out.float()).abs().max())})
            del weight, a_full, old, out, singleton
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2))
    print(json.dumps(records, indent=2), flush=True)
    if not all(r["upstream_exact"] and r["singleton_exact"] for r in records):
        raise SystemExit(2)


if __name__ == "__main__":
    main()

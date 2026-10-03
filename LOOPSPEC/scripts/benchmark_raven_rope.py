"""Compare graph replay RoPE kernels without model/scheduler confounding."""
import argparse
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sglang_recurrent.modeling.raven_ops import HuginnRotaryEmbedding


def measure(function):
    for _ in range(5):
        function()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = function()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(200):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 200, output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(0)
    rows = []
    with torch.inference_mode():
        for width in (1, 3, 16, 32):
            rope = HuginnRotaryEmbedding(96, 4096, 50000).cuda()
            packed = torch.randn(width, 3 * 55 * 96, dtype=torch.bfloat16, device="cuda")
            q, k, _ = packed.chunk(3, -1)
            bias = torch.randn(2, 1, 55, 96, dtype=q.dtype, device=q.device)
            positions = (torch.arange(width, device=q.device) * 127) % 4096
            rope.fused = False
            old_ms, expected = measure(lambda: rope.forward_with_bias(positions, q, k, bias))
            expected = tuple(x.clone() for x in expected)
            rope.fused = True
            new_ms, result = measure(lambda: rope.forward_with_bias(positions, q, k, bias))
            exact = all(torch.equal(a, b) for a, b in zip(result, expected))
            rows.append({"width": width, "torch_ms": old_ms, "fused_ms": new_ms,
                         "speedup": old_ms / new_ms, "exact": exact})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))
    if not all(row["exact"] for row in rows):
        raise SystemExit(2)


if __name__ == "__main__":
    main()

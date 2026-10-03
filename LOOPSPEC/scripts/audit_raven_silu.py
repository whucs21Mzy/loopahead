"""Isolate BF16 SiLU/gate correctness from model, attention and scheduling."""
import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path,
                        help="saved first_block.pt; absent uses a deterministic CPU fixture")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--fail-on-instability", action="store_true")
    args = parser.parse_args()
    if args.rounds < 2:
        parser.error("use at least two rounds to check repeatability")
    if args.source is not None:
        stored = torch.load(args.source, weights_only=True, map_location="cpu")
        host = stored["native"]["mlp_fc"]
    else:
        generator = torch.Generator(device="cpu").manual_seed(0)
        host = torch.randn((9, 35840), generator=generator).bfloat16()
    d = host.shape[-1] // 2
    expected = F.silu(host[:, :d]) * host[:, d:]
    x = host.cuda()
    candidates = {
        "bf16_strided": lambda: F.silu(x[:, :d]) * x[:, d:],
        "bf16_contiguous": lambda: F.silu(x[:, :d].contiguous()) * x[:, d:],
        "fp32_silu_bf16_round": lambda: F.silu(x[:, :d].float()).to(x.dtype) * x[:, d:],
        "fp32_sigmoid_bf16_round": lambda: (x[:, :d].float() * torch.sigmoid(x[:, :d].float())).to(x.dtype) * x[:, d:],
    }
    report = {"torch": torch.__version__, "cuda": torch.version.cuda,
              "device": torch.cuda.get_device_name(), "rounds": args.rounds, "cases": {}}
    report["input_copy_exact"] = torch.equal(x.cpu(), host)
    with torch.inference_mode():
        for name, fn in candidates.items():
            snapshots = [fn().cpu() for _ in range(args.rounds)]
            diffs = [(y.float() - expected.float()).abs() for y in snapshots]
            report["cases"][name] = {
                "max_abs_cpu": max(float(delta.max()) for delta in diffs),
                "max_count_gt_0_01": max(int((delta > .01).sum()) for delta in diffs),
                "repeat_exact": all(torch.equal(snapshots[0], y) for y in snapshots[1:]),
                "max_repeat_abs": max(float((snapshots[0].float() - y.float()).abs().max()) for y in snapshots),
            }
        individual = {
            "silu_bf16_only": (lambda: F.silu(x[:, :d]), F.silu(host[:, :d])),
            "silu_fp32_only": (lambda: F.silu(x[:, :d].float()), F.silu(host[:, :d].float())),
            "multiply_only": (lambda: x[:, :d] * x[:, d:], host[:, :d] * host[:, d:]),
            "bf16_to_fp32": (lambda: x.float(), host.float()),
            "add_only": (lambda: x + x, host + host),
        }
        for name, (fn, cpu_value) in individual.items():
            snapshots = [fn().cpu() for _ in range(args.rounds)]
            diffs = [(y.float() - cpu_value.float()).abs() for y in snapshots]
            report["cases"][name] = {
                "max_abs_cpu": max(float(delta.max()) for delta in diffs),
                "max_count_gt_0_01": max(int((delta > .01).sum()) for delta in diffs),
                "repeat_exact": all(torch.equal(snapshots[0], y) for y in snapshots[1:]),
                "max_repeat_abs": max(float((snapshots[0].float() - y.float()).abs().max()) for y in snapshots),
            }
        report["input_unchanged_exact"] = torch.equal(x.cpu(), host)
    report["passed"] = (report["input_copy_exact"] and report["input_unchanged_exact"]
                        and all(case["repeat_exact"] and case["max_count_gt_0_01"] == 0
                                for case in report["cases"].values()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    if args.fail_on_instability and not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

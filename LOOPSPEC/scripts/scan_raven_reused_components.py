"""Re-test old fast scheduling components on the corrected Raven target.

GPU8 only; each variant gets a new server. Native reference IDs are reused,
but the no-K-graph fusion control is timed again in this run. This is a short
two-prompt ablation, not GSM8K or a 2k/3k benchmark.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=("off", "grouped", "carry"),
                        default=["off", "grouped", "carry"])
    args = parser.parse_args()
    manifest = json.loads((args.reference / "comparison.json").read_text())
    if (manifest["gpus"] != [8] or not manifest["output_parity_exact"]
            or manifest["K"] != 4 or manifest["q2_depth"] != 16
            or manifest["length"] != 128 or not manifest["deterministic_inference"]
            or not manifest["small_invariant_gemm"] or not manifest["fused_rope"]
            or not manifest["tree_decode_attention"]):
        parser.error("reference must be the verified GPU8 S32/K4/q2D16 128-token target")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"gpu": 8, "S": 32, "K": 4, "q2_depth": 16, "length": 128,
              "reference_ids_reused": True, "fresh_fusion_control": "off", "groups": []}
    for variant in args.variants:
        root = args.output / variant
        command = [sys.executable, "scripts/run_raven_parity_short.py", "--output", str(root),
                   "--worker", "fusion", "--gpu", "8", "--length", "128", "--first", "4",
                   "--second", "16", "--wide-rows", "64", "--fused-rope", "--tree-decode-attention",
                   "--deterministic-inference", "--small-invariant-gemm",
                   "--tree-parent-acceptance-floor", "0.65", "--ordinary-core-k", variant,
                   "--compare-worker-to", str(args.reference.resolve())]
        print(f"START {variant}", flush=True)
        with (args.output / f"{variant}.log").open("w") as log:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        group = {"variant": variant, "returncode": completed.returncode, "command": command,
                 "valid": False}
        path = root / "worker_comparison.json"
        if path.exists():
            data = json.loads(path.read_text())
            group.update({k: data.get(k) for k in ("tok_s", "mean_cycles", "output_parity_exact",
                                                 "repeatability_exact", "requests")})
            group["valid"] = (not completed.returncode and data["output_parity_exact"]
                              and data["repeatability_exact"] and data["eligible_performance_result"])
            records = json.loads((root / "fusion/online16/requests.json").read_text())
            for key in ("ordinary_core_graph_launches", "ordinary_core_fused_cycles", "recurrent_rows",
                        "q1_tree_calls", "q1_tree_reused_rows"):
                group[key] = sum(r["metrics"].get(key, 0) for r in records)
        report["groups"].append(group)
        (args.output / "scan.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(group), flush=True)
        if completed.returncode:
            raise SystemExit(completed.returncode)
    raise SystemExit(any(not g["valid"] for g in report["groups"]))


if __name__ == "__main__":
    main()

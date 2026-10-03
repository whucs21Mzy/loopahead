"""GPU8-only sequential K scan against the same canonical native target.

Run the matching parity short test first (deterministic + small GEMM + fused
RoPE). This reuses its native outputs, not its speed as a fresh timing sample.
Every K keeps S32 and q2 depth 16, and retains CUDA graphs/ordinary pipeline.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from run_raven_parity_short import first_difference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--depths", type=int, nargs="+", default=[2, 4, 8])
    args = parser.parse_args()
    ref_manifest = json.loads((args.reference / "comparison.json").read_text())
    required = (ref_manifest["gpus"] == [8] and ref_manifest["deterministic_inference"]
                and ref_manifest["small_invariant_gemm"] and ref_manifest["fused_rope"]
                and ref_manifest["tree_decode_attention"]
                and ref_manifest["ordinary_wavefront"] == "standard"
                and ref_manifest["output_parity_exact"])
    if not required or any(k not in (1, 2, 4, 8) for k in args.depths):
        parser.error("reference must be the matching successful GPU8 canonical parity run")
    length = ref_manifest["length"]
    native = json.loads((args.reference / "sglang/native_sglang/requests.json").read_text())
    reference = {(r["prompt_id"], r["round"]): r for r in native}
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"gpu": 8, "S": 32, "q2_depth": 16, "length": length,
              "reference": str(args.reference.resolve()), "canonical_target": True,
              "groups": []}
    for k in args.depths:
        root = args.output / f"k{k}"
        root.mkdir()
        for arm, mode in (("loopspec", "native"), ("fusion", "online16")):
            cmd = [sys.executable, "scripts/run_raven_parity_short.py", "--worker", arm,
                   "--gpu", "8", "--output", str(root), "--length", str(length),
                   "--first", str(k), "--fused-rope", "--tree-decode-attention",
                   "--ordinary-wavefront", "standard", "--deterministic-inference",
                   "--small-invariant-gemm"]
            print(f"START K={k} {arm}", flush=True)
            with (root / f"{arm}.log").open("w") as log:
                proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
            group = {"K": k, "arm": arm, "returncode": proc.returncode,
                     "command": cmd, "valid": False}
            records = root / arm / mode / "requests.json"
            if records.exists():
                rows = json.loads(records.read_text())
                diffs = [{"prompt_id": r["prompt_id"], "round": r["round"],
                          "first_difference": first_difference(
                              reference[(r["prompt_id"], r["round"])]["output_ids"], r["output_ids"])}
                         for r in rows]
                seconds = sum(r["metrics"]["decode_seconds"] for r in rows)
                tokens = sum(r["metrics"]["decode_tokens"] for r in rows)
                full = all(len(r["output_ids"]) == length for r in rows)
                valid = (not proc.returncode and len(rows) == len(reference) and full
                         and all(d["first_difference"] is None for d in diffs))
                cycles = sum(r["metrics"]["pipeline_cycles"] for r in rows) / len(rows)
                group.update(tok_s=tokens / seconds, mean_cycles=cycles,
                             parity=diffs, valid=valid,
                             tree_calls=sum(r["metrics"].get("q1_tree_calls", 0) for r in rows),
                             tree_reused=sum(r["metrics"].get("q1_tree_reused_rows", 0) for r in rows),
                             first_accept=sum(r["metrics"].get("first_accept", 0) for r in rows),
                             first_reject=sum(r["metrics"].get("first_reject", 0) for r in rows),
                             recurrent_rows=sum(r["metrics"].get("recurrent_rows", 0) for r in rows),
                             prompts=[{"prompt_id": r["prompt_id"], "round": r["round"],
                                       "tok_s": r["metrics"]["decode_tok_s"],
                                       "cycles": r["metrics"]["pipeline_cycles"]} for r in rows])
            report["groups"].append(group)
            (args.output / "scan.json").write_text(json.dumps(report, indent=2))
            print(json.dumps(group), flush=True)
    raise SystemExit(any(not g["valid"] for g in report["groups"]))


if __name__ == "__main__":
    main()

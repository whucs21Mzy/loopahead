"""Separate projection-backend cost from ECHO topology, on one free GPU.

No target recurrence reduction or attention split changes. This is a labelled
numerical-backend ablation; a fresh native reference is mandatory. It does not
modify or interrupt other workers' frozen serving sources.
"""
import argparse
import json
from pathlib import Path

from benchmark_chat_exploration import candidate, run_one, SCREEN_IDS, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=5)
    args = parser.parse_args()
    root = args.root.resolve()
    cap = json.loads((root/"manifest.json").read_text())["cap"]
    common = {"LOOPSPEC_RAVEN_SMALL_INVARIANT_GEMM": "0"}
    specs = [candidate("sglang_native_gemm", arm="sglang", env=common, updates=""),
             candidate("loopspec_native_gemm", arm="loopspec", env=common, updates=""),
             candidate("fusion8_native_gemm", mode="online8", nodes=8, depth=6, env=common),
             candidate("fusion16_native_gemm", env=common),
             candidate("fusion8_conservative_native_gemm", mode="online8", nodes=8, depth=6,
                       gate=4, warmup=128, env={**common, "LOOPSPEC_RAVEN_Q1_TREE_MIN_PARENT_ACCEPT": "0.85"})]
    records, reference = [], None
    for spec in specs:
        status, output = run_one(root, args.gpu, "wavefront", spec, "projection_probe", 1, SCREEN_IDS, cap, reference)
        records.append(status)
        if spec["arm"] == "sglang" and not status["returncode"]:
            reference = output
        write_json(root/f"gpu{args.gpu}_projection_probe.json", records)
    print(json.dumps([{k:r.get(k) for k in ("spec", "tok_s", "mean_cycles", "eligible", "parity_exact")} for r in records]), flush=True)


if __name__ == "__main__":
    main()

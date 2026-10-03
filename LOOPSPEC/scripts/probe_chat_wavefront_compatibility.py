"""Retry two rejected environment combinations without relaxing safety guards."""
import argparse
import json
from pathlib import Path

from benchmark_chat_exploration import candidate, run_one, SCREEN_IDS, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=8)
    args = parser.parse_args()
    root = args.root.resolve()
    control = root/f"gpu{args.gpu}_trees/screen/loopspec/native/requests.json"
    reference = json.loads(control.read_text())
    specs = [candidate("small_tree_wide24", mode="online8", nodes=8, depth=6,
                env={"LOOPSPEC_RAVEN_ORDINARY_CAUSAL_ROWS": "24"}),
             candidate("small_tree_two_cycle_compatible", mode="online8", nodes=8, depth=6,
                env={"LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE": "0",
                     "LOOPSPEC_RAVEN_ORDINARY_CAUSAL_ROWS": "0",
                     "LOOPSPEC_RAVEN_ORDINARY_TWO_CYCLE": "1"})]
    records = []
    for spec in specs:
        status, _ = run_one(root, args.gpu, "trees", spec, "compatibility_probe", 1,
                            SCREEN_IDS, json.loads((root/"manifest.json").read_text())["cap"], reference)
        records.append(status)
        write_json(root/f"gpu{args.gpu}_compatibility_probe.json", records)
    print(json.dumps([{k:r.get(k) for k in ("spec", "tok_s", "mean_cycles", "parity_exact")} for r in records]), flush=True)


if __name__ == "__main__":
    main()

"""Fresh-source, matched normal-EOS tree admission exploration.

Bound how many unresolved input tokens may precede a launched q1 tree. The
ordinary wavefront, target recurrence and q1 learning remain unchanged.
"""
import argparse
import json
from pathlib import Path
import shutil

from benchmark_chat_exploration import (candidate, run_one, source_digest,
    SCREEN_IDS, write_json)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--from-root", type=Path)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--nodes", type=int, choices=(4, 8, 16), default=8)
    parser.add_argument("--gaps", type=int, nargs="+", default=[-1, 0, 1, 2, 4])
    parser.add_argument("--confirmation", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.from_root:
        root.mkdir(parents=True, exist_ok=False)
        for filename in ("cases.json", "raven_prompts.json", "ouro_prompts.json", "ouro_normalized_prompts.json"):
            shutil.copyfile(args.from_root/filename, root/filename)
        write_json(root/"manifest.json", {"cap": 384, "source_digest": source_digest(),
            "normal_eos": True, "source_phase": str(args.from_root.resolve()),
            "not_full_benchmark_accuracy": True})
    reports, reference = [], None
    family = "admission4" if args.nodes == 4 else "admission"
    specs = [candidate("loopspec", arm="loopspec", updates="")]
    for gap in args.gaps:
        specs.append(candidate(f"tree{args.nodes}_gap{gap}", mode=f"online{args.nodes}",
            nodes=args.nodes, depth=min(args.nodes, 6) if args.nodes < 16 else 14,
            reserve=1 if args.nodes == 4 else 2,
            env={"LOOPSPEC_Q1_TREE_MAX_UNCOMMITTED_GAP": str(gap)}))
    for spec in specs:
        status, output = run_one(root, args.gpu, family, spec, "screen", 1,
                                 SCREEN_IDS, 384, reference)
        reports.append(status)
        if spec["arm"] == "loopspec" and not status["returncode"]:
            reference = output
        write_json(root/f"gpu{args.gpu}_{family}/screen.json", reports)
    choices = [row for row in reports if row.get("eligible") and row["spec"]["arm"] == "fusion"]
    if args.confirmation and choices and max(row["tok_s"] for row in choices) > reports[0]["tok_s"]:
        best = max(choices, key=lambda row: row["tok_s"])
        baseline, reference = run_one(root, args.gpu, family, specs[0], "confirmation", 2, None, 384)
        winner, _ = run_one(root, args.gpu, family, best["spec"], "confirmation", 2, None, 384, reference)
        write_json(root/f"gpu{args.gpu}_{family}/confirmation.json", {"baseline": baseline,
            "winner": winner, "speedup": winner.get("tok_s", 0)/baseline["tok_s"]})
    write_json(root/f"gpu{args.gpu}_{family}/done.json", {"state": "complete"})


if __name__ == "__main__":
    main()

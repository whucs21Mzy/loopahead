"""Separate q2 ranking, late descendant delivery and breadth in fresh-source runs."""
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
    env = {"LOOPSPEC_Q1_TREE_MAX_UNCOMMITTED_GAP": "2"}
    base = dict(mode="online8", nodes=8, depth=4, layout="breadth", reserve=0)
    specs = [candidate("sglang_fixed_projection", arm="sglang", updates=""),
             candidate("loopspec", arm="loopspec", updates=""),
             candidate("breadth_q1_gap2", **base, env=env),
             candidate("breadth_q1q2_gap2", **base, updates="q1,q2", env=env),
             candidate("breadth_q1q2_late_delivery", **base, updates="q1,q2",
                       env={**env, "LOOPSPEC_ECHO_Q2_OVERLAY_DESCENDANTS": "1"}),
             candidate("breadth_q1q2_interleave", **base, updates="q1,q2",
                       env={**env, "LOOPSPEC_ECHO_Q2_OVERLAY_DESCENDANTS": "1",
                            "LOOPSPEC_ECHO_DEEPER_TOPK_POLICY": "interleave"}),
             candidate("spine_q1q2_interleave", mode="online8", nodes=8, depth=6,
                       updates="q1,q2", env={**env, "LOOPSPEC_ECHO_Q2_OVERLAY_DESCENDANTS": "1",
                                            "LOOPSPEC_ECHO_DEEPER_TOPK_POLICY": "interleave"})]
    reports, reference = [], None
    for spec in specs:
        status, output = run_one(root, args.gpu, "deeper_overlay", spec, "screen", 1,
                                 SCREEN_IDS, 384, reference)
        reports.append(status)
        if spec["arm"] == "loopspec" and not status["returncode"]:
            reference = output
        write_json(root/f"gpu{args.gpu}_deeper_overlay/screen.json", reports)
    write_json(root/f"gpu{args.gpu}_deeper_overlay/done.json", {"state": "complete"})


if __name__ == "__main__":
    main()

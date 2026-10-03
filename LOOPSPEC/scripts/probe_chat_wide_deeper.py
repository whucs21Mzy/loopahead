"""Higher-coverage q2 update ablation, without strict prefix suppression."""
import argparse
import json
from pathlib import Path

from benchmark_chat_exploration import candidate, run_one, SCREEN_IDS, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=9)
    args = parser.parse_args()
    root = args.root.resolve()
    control = root/f"gpu{args.gpu}_admission/screen/loopspec/native/requests.json"
    reference = json.loads(control.read_text())
    base = dict(mode="online8", nodes=8, depth=4, layout="breadth", reserve=0)
    specs = [candidate("breadth_q1_unlimited", **base),
             candidate("breadth_q1q2_late_augment", **base, updates="q1,q2",
                       env={"LOOPSPEC_ECHO_Q2_OVERLAY_DESCENDANTS": "1"}),
             candidate("breadth_q1q2_late_interleave", **base, updates="q1,q2",
                       env={"LOOPSPEC_ECHO_Q2_OVERLAY_DESCENDANTS": "1",
                            "LOOPSPEC_ECHO_DEEPER_TOPK_POLICY": "interleave"})]
    reports = []
    for spec in specs:
        status, _ = run_one(root, args.gpu, "wide_deeper", spec, "screen", 1,
                            SCREEN_IDS, 384, reference)
        reports.append(status)
        write_json(root/f"gpu{args.gpu}_wide_deeper/screen.json", reports)
    write_json(root/f"gpu{args.gpu}_wide_deeper/done.json", {"state": "complete"})


if __name__ == "__main__":
    main()

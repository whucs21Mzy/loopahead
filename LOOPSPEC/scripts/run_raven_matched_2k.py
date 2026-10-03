"""Raven 2048-token SGLang / LoopSpec / spinefull168 comparison on GPU6/8/9."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from run_matched_raven_ouro_3k import ARMS, REPO, clean_env, run_suite, summarize


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", type=int, choices=(6, 8, 9))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--coordinate", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    if args.worker is not None:
        if args.arm is None:
            parser.error("worker requires --arm")
        try:
            status = run_suite(root, args.worker, "raven", args.arm, "arithmetic",
                               length=2048, mem_fraction=0.84)
            if status["state"] == "complete" or not status["capacity_failure"]:
                run_suite(root, args.worker, "raven", args.arm, "mixed",
                          length=2048, mem_fraction=0.84)
            else:
                skipped = root / "raven" / f"gpu{args.worker}" / "mixed" / args.arm
                skipped.mkdir(parents=True)
                (skipped / "status.json").write_text(json.dumps({"model": "raven",
                    "gpu": args.worker, "suite": "mixed", "arm": args.arm,
                    "state": "not_run", "reason": "2k arithmetic capacity check failed"}, indent=2))
        finally:
            (root / f"worker_gpu{args.worker}_done.json").write_text(json.dumps({"ended": time.time()}))
    elif args.coordinate:
        children = []
        manifest = json.loads((root / "manifest.json").read_text())
        for gpu, arm in zip((6, 8, 9), ARMS):
            with (root / f"worker_gpu{gpu}.log").open("w") as log:
                proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                    "--output", str(root), "--worker", str(gpu), "--arm", arm],
                    cwd=REPO, env=clean_env(), stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True)
            children.append(proc)
            manifest["workers"].append({"gpu": gpu, "arm": arm, "pid": proc.pid})
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
        for proc in children:
            proc.wait()
        summarize(root)
        (root / "complete.json").write_text(json.dumps({"ended": time.time(),
            "worker_returncodes": [proc.returncode for proc in children]}, indent=2))
    else:
        root.mkdir(parents=True, exist_ok=False)
        digest = hashlib.sha256()
        for file in sorted((REPO / "sglang_recurrent").rglob("*.py")):
            digest.update(str(file.relative_to(REPO)).encode())
            digest.update(file.read_bytes())
        manifest = {"created": time.time(), "output_tokens": 2048, "rounds": 2,
            "model": "models/huginn-0125", "dtype": "bfloat16", "ignore_eos": True,
            "seed": 0, "recurrence": 32, "first": 1, "second": 16,
            "mem_fraction_static": 0.84, "runtime_sha256": digest.hexdigest(),
            "workers": []}
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
        with (root / "coordinator.log").open("w") as log:
            proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                "--output", str(root), "--coordinate"], cwd=REPO, env=clean_env(),
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print(json.dumps({"output": str(root), "coordinator_pid": proc.pid}, indent=2))


if __name__ == "__main__":
    main()

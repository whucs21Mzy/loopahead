"""Bounded post-repair Raven comparison, with output IDs and runtime fingerprint."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from run_matched_raven_ouro_3k import ARMS, REPO, arm_spec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", choices=ARMS)
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    root = args.output.resolve()
    if args.worker:
        for suite in ("arithmetic", "mixed"):
            mode, env, opts = arm_spec("raven", args.worker)
            opts[opts.index("--mem-fraction-static") + 1] = "0.55"
            out = root / args.worker / suite
            out.mkdir(parents=True, exist_ok=False)
            cmd = [str(REPO / ".venv/bin/python"), "scripts/benchmark_q1_tree_memory.py",
                   "--gpu", str(args.gpu), "--port", str(48900 + args.gpu),
                   "--rounds", "2", "--lengths", "64", "--modes", mode,
                   "--prompt-set", suite, "--save-output-ids", "--server-timeout", "900",
                   "--request-timeout", "180", "--output", str(out / "benchmark"), *opts]
            status = {"gpu": args.gpu, "arm": args.worker, "suite": suite,
                      "mode": mode, "command": cmd, "started": time.time(),
                      "env": {k: v for k, v in env.items() if k.startswith("LOOPSPEC_")}}
            (out / "status.json").write_text(json.dumps(status, indent=2))
            with (out / "runner.log").open("w") as log:
                proc = subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
            status.update(returncode=proc.returncode, ended=time.time())
            (out / "status.json").write_text(json.dumps(status, indent=2))
            print(args.worker, suite, proc.returncode, flush=True)
            if proc.returncode:
                raise SystemExit(proc.returncode)
        return
    root.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256()
    for path in sorted((REPO / "sglang_recurrent").rglob("*.py")):
        digest.update(str(path.relative_to(REPO)).encode())
        digest.update(path.read_bytes())
    manifest = {"created": time.time(), "tokens": 64, "rounds": 2,
                "runtime_sha256": digest.hexdigest(), "checkpoint": "models/huginn-0125",
                "S": 32, "K": 1, "q2": 16, "dtype": "bfloat16",
                "ignore_eos": True, "cuda_graph_and_pipeline": True,
                "caveat": "Cross-GPU smoke test, not a statistically robust/lossless speedup claim",
                "workers": []}
    children = []
    for arm, gpu in zip(ARMS, (6, 8, 9)):
        with (root / f"{arm}.log").open("w") as log:
            proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                     "--output", str(root), "--worker", arm, "--gpu", str(gpu)],
                                    cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
        children.append(proc)
        manifest["workers"].append({"arm": arm, "gpu": gpu, "pid": proc.pid})
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    codes = [p.wait() for p in children]
    groups = []
    for arm in ARMS:
        for suite in ("arithmetic", "mixed"):
            mode = "native_sglang" if arm == "sglang" else "native" if arm == "loopspec" else "online16"
            path = root / arm / suite / "benchmark" / mode / "requests.json"
            if not path.exists():
                continue
            rows = json.loads(path.read_text())
            seconds = sum(r["metrics"]["decode_seconds"] for r in rows)
            tokens = sum(r["metrics"]["decode_tokens"] for r in rows)
            cycles = [r["metrics"]["pipeline_cycles"] for r in rows if "pipeline_cycles" in r["metrics"]]
            groups.append({"arm": arm, "suite": suite, "requests": len(rows),
                           "decode_tok_s": tokens / seconds,
                           "mean_pipeline_cycles": sum(cycles) / len(cycles) if cycles else None,
                           "output": str(path)})
    comparison = {"returncodes": codes, "groups": groups, "ended": time.time()}
    (root / "comparison.json").write_text(json.dumps(comparison, indent=2))
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == "__main__":
    main()

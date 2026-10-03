"""Detached, bounded 3k comparison; one worker per explicitly selected GPU.

Raven uses the best observed spinefull168 configuration, not target blocks.
Ouro reproduces the historical d14/g2/b6 configuration in the reference table.
Each worker writes status after each arm. Failed/short requests are never used
as valid 3k throughput results. No model runtime code is modified here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
ARMS = ("sglang", "loopspec", "fusion")
MODES = {"sglang": "native_sglang", "loopspec": "native"}


def clean_env() -> dict[str, str]:
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("LOOPSPEC_") and key.lower() not in
           {"http_proxy", "https_proxy", "all_proxy"}}
    env.update({"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
                "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                "FLASHINFER_WORKSPACE_BASE": "/tmp/echo-loopspec-flashinfer",
                "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
                "LOOPSPEC_FORCE_NATIVE_ROPE": "1", "LOOPSPEC_DISABLE_JIT_KVCACHE": "1"})
    return env


def arm_spec(model: str, arm: str) -> tuple[str, dict[str, str], list[str]]:
    env = clean_env()
    raven = model == "raven"
    mode = MODES.get(arm, "online16" if raven else "online16commitlogits")
    opts = ["--model", "models/huginn-0125" if raven else "models/Ouro-1.4B",
            "--model-dtype", "bfloat16", "--first", "1", "--second", "16" if raven else "2",
            "--mem-fraction-static", "0.80" if raven else "0.55"]
    if arm == "sglang":
        opts += ["--decode-graph-max-bs", "1"]
    if arm == "fusion":
        env["LOOPSPEC_Q1_TREE_REBALANCE16"] = "1"
        env["LOOPSPEC_Q1_TREE_SPINE_RESERVE"] = "2" if raven else "4"
        opts += ["--tree-depth", "14", "--breadth", "4", "--min-history-support",
                 "1" if raven else "3", "--min-mean-accepted", "2",
                 "--block-min-tokens", "6", "--history-span", "8", "--history-chain"]
        if raven:
            opts += ["--raven-parallel-tree"]
            env.update({"LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE": "1",
                        "LOOPSPEC_RAVEN_ORDINARY_CAUSAL_START": "always",
                        "LOOPSPEC_RAVEN_ORDINARY_CAUSAL_BIRTHS": "full",
                        "LOOPSPEC_RAVEN_ORDINARY_CAUSAL_ROWS": "0",
                        "LOOPSPEC_RAVEN_ORDINARY_PATCH_BATCHES": "0",
                        "LOOPSPEC_RAVEN_ORDINARY_COALESCED_PASSES": "0",
                        "LOOPSPEC_RAVEN_ORDINARY_CORE_K": "0",
                        "LOOPSPEC_RAVEN_ORDINARY_TWO_CYCLE": "0",
                        "LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_CYCLES": "0",
                        "LOOPSPEC_RAVEN_PRIVATE_DECODE_GRAPHS": "0",
                        "LOOPSPEC_RAVEN_BLOCK_CORE_GROUP": "0",
                        "LOOPSPEC_RAVEN_CONTINUOUS_WINDOW": "off",
                        "LOOPSPEC_ORDINARY_WAIT_AUDIT": "1"})
        else:
            opts += ["--block-bonus-prefetch", "--block-bonus-q2-overlap",
                     "--block-bonus-wavefront"]
            env["LOOPSPEC_Q1_BLOCK_STAGGERED"] = "1"
            env["LOOPSPEC_Q1_BLOCK_CAUSAL_GRAPH"] = "1"
    return mode, env, opts


def run_suite(root: Path, gpu: int, model: str, arm: str, suite: str,
              *, length: int = 3072, rounds: int = 2,
              mem_fraction: float | None = None) -> dict:
    mode, env, opts = arm_spec(model, arm)
    if mem_fraction is not None:
        opts[opts.index("--mem-fraction-static") + 1] = str(mem_fraction)
    out = root / model / f"gpu{gpu}" / suite / arm
    out.mkdir(parents=True, exist_ok=False)
    command = [str(REPO / ".venv/bin/python"), "scripts/benchmark_q1_tree_memory.py",
               "--gpu", str(gpu), "--port", str(48100 + gpu),
               "--server-timeout", "7200", "--request-timeout", "1200",
               "--rounds", str(rounds), "--lengths", str(length), "--modes", mode,
               "--prompt-set", suite, "--save-output-ids", "--output", str(out), *opts]
    status = {"model": model, "gpu": gpu, "arm": arm, "suite": suite,
              "mode": mode, "state": "running", "started": time.time(),
              "output_tokens": length, "rounds": rounds,
              "command": command, "explicit_environment": {
                  k: v for k, v in env.items() if k.startswith("LOOPSPEC_")}}
    status_file = out / "status.json"
    status_file.write_text(json.dumps(status, indent=2))
    print(f"START {model} gpu={gpu} {arm} {suite}", flush=True)
    with (out / "runner.log").open("w") as log:
        proc = subprocess.run(command, cwd=REPO, env=env, stdout=log,
                              stderr=subprocess.STDOUT)
    status.update(state="complete" if proc.returncode == 0 else "failed",
                  returncode=proc.returncode, ended=time.time())
    records_file = out / mode / "requests.json"
    if records_file.exists():
        records = json.loads(records_file.read_text())
        expected = rounds * (3 if suite == "mixed" else 1)
        status["full_requests"] = sum(r.get("completion_tokens") == length and
                                      len(r.get("output_ids") or []) == length for r in records)
        if len(records) != expected or status["full_requests"] != expected:
            status["state"] = "invalid_length"
    logs = (out / "runner.log").read_text(errors="replace")
    server_log = out / mode / "server.log"
    if server_log.exists():
        logs += server_log.read_text(errors="replace")
    status["capacity_failure"] = any(s in logs.lower() for s in (
        "out of memory", "outofmemoryerror", "kv slots", "not enough memory",
        "exceeds the max", "exceeds maximum", "not enough free", "kv pool exhausted",
        "ran out of kv cache slots"))
    status_file.write_text(json.dumps(status, indent=2))
    print(f"END {model} gpu={gpu} {arm} {suite}: {status['state']}", flush=True)
    return status


def worker(root: Path, gpu: int, index: int) -> None:
    # One Raven mode on each card. If even the shorter-prompt 3k run fails,
    # do not repeat the same failure on the longer mixed prompt set.
    raven_arm = ARMS[index]
    status = run_suite(root, gpu, "raven", raven_arm, "arithmetic")
    if status["state"] == "complete":
        run_suite(root, gpu, "raven", raven_arm, "mixed")
    else:
        skip = root / "raven" / f"gpu{gpu}" / "mixed" / raven_arm
        skip.mkdir(parents=True)
        (skip / "status.json").write_text(json.dumps({
            "state": "not_run", "reason": "Raven arithmetic 3k preflight failed; see sibling logs",
            "model": "raven", "gpu": gpu, "suite": "mixed", "arm": raven_arm,
        }, indent=2))
    # Rotate complete Ouro comparisons on identical hardware; all three
    # modes appear on each GPU, rather than binding one method to one card.
    order = ARMS[index:] + ARMS[:index]
    for suite in ("mixed", "arithmetic"):
        for arm in order:
            run_suite(root, gpu, "ouro14", arm, suite)
    (root / f"worker_gpu{gpu}_done.json").write_text(json.dumps({"ended": time.time()}))


def summarize(root: Path) -> None:
    manifest_file = root / "manifest.json"
    length = json.loads(manifest_file.read_text()).get("output_tokens", 3072) if manifest_file.exists() else 3072
    report: dict = {"output_tokens": length, "groups": [], "parity": []}
    for model in ("raven", "ouro14"):
        for suite in ("mixed", "arithmetic"):
            arm_records: dict = {}
            for arm in ARMS:
                rows = []
                states = []
                for path in sorted((root / model).glob(f"gpu*/{suite}/{arm}/status.json")):
                    status = json.loads(path.read_text())
                    states.append({"gpu": status["gpu"], "state": status["state"]})
                    records = path.parent / status.get("mode", "") / "requests.json"
                    if status["state"] == "complete" and records.exists():
                        for row in json.loads(records.read_text()):
                            if (row.get("full_length") and row.get("length") == length
                                    and len(row.get("output_ids") or []) == length):
                                rows.append((status["gpu"], row))
                arm_records[arm] = rows
                metrics = [row["metrics"] for _, row in rows]
                tokens = sum(m["decode_tokens"] for m in metrics)
                seconds = sum(m["decode_seconds"] for m in metrics)
                group = {"model": model, "suite": suite, "arm": arm,
                         "states": states, "valid_requests": len(rows),
                         "decode_tok_s": tokens / seconds if seconds else None,
                         "decode_seconds": seconds, "decode_tokens": tokens}
                for key in ("pipeline_cycles", "ordinary_core_graph_launches", "recurrent_rows",
                            "q1_tree_calls", "q1_tree_accepted", "q1_block_calls", "q1_block_accepted"):
                    group[f"mean_{key}"] = (sum(m[key] for m in metrics) / len(metrics)
                                             if metrics and all(key in m for m in metrics) else None)
                report["groups"].append(group)
            for reference_arm, arm in (("sglang", "loopspec"), ("sglang", "fusion"),
                                       ("loopspec", "fusion")):
                reference = {(r["round"], r["prompt_id"], r["length"]): r
                             for _, r in arm_records[reference_arm]}
                for gpu, row in arm_records[arm]:
                    # Prefer the same GPU when available; Raven only has one
                    # GPU per mode, so explicitly fall back to cross-GPU IDs.
                    ref = next((r for g, r in arm_records[reference_arm] if g == gpu and
                                (r["round"], r["prompt_id"], r["length"]) ==
                                (row["round"], row["prompt_id"], row["length"])), None)
                    same_gpu = ref is not None
                    if ref is None:
                        ref = reference.get((row["round"], row["prompt_id"], row["length"]))
                    if ref is not None:
                        mismatch = next((i for i, (a, b) in enumerate(zip(
                            ref["output_ids"], row["output_ids"])) if a != b), None)
                        report["parity"].append({"model": model, "suite": suite, "arm": arm,
                            "reference_arm": reference_arm,
                            "gpu": gpu, "round": row["round"], "prompt_id": row["prompt_id"],
                            "same_gpu_reference": same_gpu, "first_mismatch": mismatch})
    (root / "comparison.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["groups"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", type=int)
    parser.add_argument("--index", type=int)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--collect", action="store_true",
                        help="Wait for the existing workers to finish, then write final comparison")
    args = parser.parse_args()
    root = args.output.resolve()
    if args.collect:
        manifest = json.loads((root / "manifest.json").read_text())
        deadline = time.monotonic() + 21600
        while time.monotonic() < deadline:
            running = False
            for entry in manifest["workers"]:
                if (root / f"worker_gpu{entry['gpu']}_done.json").exists():
                    continue
                try:
                    os.kill(entry["pid"], 0)
                    running = True
                except ProcessLookupError:
                    pass
            if not running:
                break
            time.sleep(15)
        summarize(root)
    elif args.summarize:
        summarize(root)
    elif args.worker is not None:
        if args.index not in range(3):
            parser.error("worker index must be 0, 1, or 2")
        worker(root, args.worker, args.index)
    else:
        root.mkdir(parents=True, exist_ok=False)
        files = [*sorted((REPO / "sglang_recurrent").rglob("*.py")), Path(__file__),
                 REPO / "scripts/benchmark_q1_tree_memory.py"]
        fingerprint = hashlib.sha256()
        for file in files:
            fingerprint.update(str(file.relative_to(REPO)).encode())
            fingerprint.update(file.read_bytes())
        manifest = {"created": time.time(), "gpus": [6, 8, 9], "output_tokens": 3072,
                    "rounds": 2, "ignore_eos": True, "seed": 0, "dtype": "bfloat16",
                    "runtime_sha256": fingerprint.hexdigest(), "workers": []}
        for index, gpu in enumerate((6, 8, 9)):
            with (root / f"worker_gpu{gpu}.log").open("w") as log:
                process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                    "--output", str(root), "--worker", str(gpu), "--index", str(index)],
                    cwd=REPO, env=clean_env(), stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True)
            manifest["workers"].append({"gpu": gpu, "pid": process.pid})
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

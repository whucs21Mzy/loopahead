"""One bounded queue for the Raven continuous-coverage screen, GPUs 5/8/9.

Only nvidia-smi is used to inspect availability: no CUDA context is created.
The lock coordinates this wrapper's own jobs, not other users or schedulers.
No other process is stopped. GPU availability checks are advisory; they cannot
reserve a device against an unrelated job starting after the last check.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


REPO = Path(__file__).resolve().parents[1]
ALLOWED_GPUS = (5, 8, 9)


def _allowed_devices(devices):
    devices = tuple(devices)
    if not devices or len(set(devices)) != len(devices) or any(
            not isinstance(gpu, int) or gpu < 0 or gpu == 6 for gpu in devices):
        raise ValueError('GPU assignment must be nonempty, unique and exclude hardware-suspect GPU6')
    return devices


def parse_gpu_snapshot(gpu_csv, processes_csv, *, allowed_gpus=ALLOWED_GPUS):
    """Parse a complete pair of nvidia-smi snapshots; malformed data fails closed."""
    allowed_gpus = _allowed_devices(allowed_gpus)
    devices, by_uuid = {}, {}
    for line in gpu_csv.splitlines():
        if not line.strip():
            continue
        fields = [item.strip() for item in line.split(",")]
        if len(fields) != 4:
            raise ValueError("GPU query did not return index, UUID, memory and utilization")
        index, uuid, memory, utilization = fields
        index, memory, utilization = int(index), int(memory), int(utilization)
        if (index < 0 or memory < 0 or not 0 <= utilization <= 100
                or not uuid.startswith("GPU-") or len(uuid) <= 4
                or index in devices or uuid in by_uuid):
            raise ValueError("invalid or duplicate GPU identity/usage")
        devices[index] = dict(uuid=uuid, memory_mib=memory, utilization_pct=utilization,
                              compute_process=False)
        by_uuid[uuid] = index
    if not devices:
        raise ValueError("GPU query returned no identifiable devices")
    for line in processes_csv.splitlines():
        uuid = line.strip()
        if not uuid:
            continue
        if uuid not in by_uuid:
            raise ValueError("compute process has an unknown GPU UUID")
        devices[by_uuid[uuid]]["compute_process"] = True
    idle = {gpu for gpu in allowed_gpus if gpu in devices
            and devices[gpu]["memory_mib"] <= 512
            and devices[gpu]["utilization_pct"] <= 5
            and not devices[gpu]["compute_process"]}
    return idle, devices


def query_idle_gpus(*, runner=None, allowed_gpus=ALLOWED_GPUS):
    """Fail closed on unavailable/partial/failed device or process queries."""
    runner = subprocess.run if runner is None else runner
    allowed_gpus = _allowed_devices(allowed_gpus)
    selection = ','.join(map(str, allowed_gpus))
    try:
        gpu = runner(["nvidia-smi", "-i", selection, "--query-gpu=index,uuid,memory.used,utilization.gpu",
                      "--format=csv,noheader,nounits"], capture_output=True, text=True,
                     check=True, timeout=10)
        processes = runner(["nvidia-smi", "-i", selection, "--query-compute-apps=gpu_uuid",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True,
                           check=True, timeout=10)
        idle, devices = parse_gpu_snapshot(gpu.stdout, processes.stdout, allowed_gpus=allowed_gpus)
        return idle, dict(devices=devices, query_ok=True)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        return set(), dict(query_ok=False, error=str(error))


def assert_gpu_idle(gpu, *, settle_timeout=10, poll=0.5,
                    monotonic=time.monotonic, sleep=time.sleep, allowed_gpus=ALLOWED_GPUS):
    """Before each arm, tolerate only a stale utilization sampling window.

    The preceding server can have exited (no compute process, <=512 MiB)
    while nvidia-smi still reports its recent utilization. Allow at most ten
    seconds for that one metric to settle. Unknown data, any compute process,
    or a memory allocation is an immediate rejection, not a busy-device queue.
    """
    allowed_gpus = _allowed_devices(allowed_gpus)
    if gpu not in allowed_gpus:
        raise RuntimeError("only explicitly assigned GPUs may be used; GPU6 is excluded")
    if not 0 <= settle_timeout <= 10 or not 0.5 <= poll <= 1:
        raise ValueError("utilization settle timeout must be 0..10s and poll 0.5..1s")
    deadline = None
    while True:
        idle, details = (query_idle_gpus() if allowed_gpus == ALLOWED_GPUS
                         else query_idle_gpus(allowed_gpus=allowed_gpus))
        device = details.get("devices", {}).get(gpu)
        # query_idle_gpus validates each parsed identity/number. Require its
        # explicit success as well as the selected card's complete snapshot.
        if (details.get("query_ok") is not True or not device
                or device.get("compute_process") is not False
                or not isinstance(device.get("memory_mib"), int)
                or not 0 <= device["memory_mib"] <= 512
                or not isinstance(device.get("utilization_pct"), int)
                or not 0 <= device["utilization_pct"] <= 100):
            raise RuntimeError(f"GPU {gpu} is no longer verifiably idle; abort without stopping others: {details}")
        now = monotonic()
        if gpu in idle and device["utilization_pct"] <= 5:
            if deadline is None or now <= deadline:
                return details
        if deadline is not None and now >= deadline:
            raise RuntimeError(f"GPU {gpu} utilization did not settle before the idle-check deadline: {details}")
        if device["utilization_pct"] <= 5:
            # Contradictory idle set cannot be explained by a stale window.
            raise RuntimeError(f"GPU {gpu} is no longer verifiably idle; inconsistent snapshot: {details}")
        if deadline is None:
            deadline = now + settle_timeout
        remaining = deadline - now
        if remaining <= 0:
            raise RuntimeError(f"GPU {gpu} utilization did not settle before the idle-check deadline: {details}")
        sleep(min(poll, remaining))


class IdleStreak:
    def __init__(self, required=3):
        if required < 1:
            raise ValueError("at least one idle sample is required")
        self.required = required
        self.counts = dict.fromkeys(ALLOWED_GPUS, 0)

    def observe(self, idle):
        if not set(idle) <= set(ALLOWED_GPUS):
            idle = set()  # Unknown assignments must not authorize a GPU.
        for gpu in ALLOWED_GPUS:
            self.counts[gpu] = self.counts[gpu] + 1 if gpu in idle else 0
        return next((gpu for gpu in ALLOWED_GPUS if self.counts[gpu] >= self.required), None)


def wait_for_idle(*, timeout=7200, poll=20, idle_samples=3,
                  query=query_idle_gpus, check_frozen=lambda: None,
                  report=lambda state: None, monotonic=time.monotonic, sleep=time.sleep):
    """Require consecutive idle samples AND a fresh pre-dispatch confirmation."""
    if timeout <= 0 or not 0 < poll <= 60:
        raise ValueError("positive timeout and poll interval in (0, 60] required")
    streak = IdleStreak(idle_samples)
    started = monotonic()
    while monotonic() - started < timeout:
        check_frozen()
        idle, details = query()
        candidate = streak.observe(idle)
        report(dict(state="waiting", idle_gpus=sorted(idle), idle_streaks=dict(streak.counts),
                    elapsed_seconds=monotonic() - started, snapshot=details))
        if monotonic() - started >= timeout:
            break
        if candidate is not None:
            check_frozen()
            confirmed, confirmation = query()
            if candidate in confirmed:
                check_frozen()
                if monotonic() - started >= timeout:
                    break
                report(dict(state="selected", gpu=candidate, snapshot=confirmation))
                return candidate
            streak.observe(confirmed)
            report(dict(state="confirmation_lost", gpu=candidate, snapshot=confirmation))
        remaining = timeout - (monotonic() - started)
        if remaining > 0:
            sleep(min(poll, remaining))
    raise TimeoutError("no allowed GPU remained idle before the queue deadline")


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=7200,
                        help="Maximum queue wait in seconds; the benchmark has its own request timeouts.")
    parser.add_argument("--poll", type=float, default=20)
    parser.add_argument("--idle-samples", type=int, default=3)
    args = parser.parse_args()
    if args.timeout <= 0 or not 0 < args.poll <= 60 or args.idle_samples < 1:
        parser.error("positive timeout/samples and 0 < poll <= 60 required")
    root = args.root.resolve()
    if root.exists():
        parser.error("benchmark root already exists; use a new output directory")
    queue_dir = root.with_name(root.name + ".queue")
    queue_dir.mkdir(parents=True, exist_ok=False)
    status_path = queue_dir / "status.json"
    def report(state):
        _write_json(status_path, {**state, "pid": os.getpid(), "root": str(root),
                                 "updated": datetime.now(timezone.utc).isoformat()})
    lock_path = REPO / "results" / ".q1_continuous_coverage.queue.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            report(dict(state="cancelled", reason="another same-kind queue/benchmark owns the lock"))
            return 75
        # Lazy import: benchmark can import assert_gpu_idle without a cycle.
        from benchmark_q1_continuous_coverage import strict_source_digest
        digest = strict_source_digest()
        def check_frozen():
            if strict_source_digest() != digest:
                raise RuntimeError("serving/benchmark source changed while queued; cancel this revision")
        _write_json(queue_dir / "manifest.json", dict(root=str(root), queue_dir=str(queue_dir),
            pid=os.getpid(), created=datetime.now(timezone.utc).isoformat(),
            allowed_gpus=list(ALLOWED_GPUS), timeout_seconds=args.timeout,
            poll_seconds=args.poll, idle_samples=args.idle_samples,
            memory_limit_mib=512, utilization_limit_pct=5, require_no_compute_process=True,
            strict_source_digest=digest, lock_path=str(lock_path),
            benchmark=dict(cap=384, prompt_ids=[2, 3, 6], rounds=1, include_bonus=True),
            reservation_note="Advisory checks only; no exclusive scheduler reservation or process termination."))
        try:
            gpu = wait_for_idle(timeout=args.timeout, poll=args.poll, idle_samples=args.idle_samples,
                                check_frozen=check_frozen, report=report)
            check_frozen()
            command = [sys.executable, str(REPO / "scripts/benchmark_q1_continuous_coverage.py"),
                       "--root", str(root), "--gpu", str(gpu), "--cap", "384", "--ids", "2,3,6",
                       "--include-bonus", "--require-idle-before-arm", "--expected-source-digest", digest]
            # A final identity/load check happens in the child immediately
            # before every arm; we hold our own lock until the child exits.
            with (queue_dir / "benchmark.log").open("w") as log:
                child = subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
                report(dict(state="running", gpu=gpu, child_pid=child.pid, command=command,
                            strict_source_digest=digest, log=str(queue_dir / "benchmark.log")))
                returncode = child.wait()
            report(dict(state="complete" if returncode == 0 else "failed", gpu=gpu,
                        returncode=returncode, strict_source_digest=digest))
            return returncode
        except TimeoutError as error:
            report(dict(state="expired", reason=str(error)))
            return 124
        except Exception as error:
            report(dict(state="cancelled", reason=str(error)))
            return 1


if __name__ == "__main__":
    raise SystemExit(main())

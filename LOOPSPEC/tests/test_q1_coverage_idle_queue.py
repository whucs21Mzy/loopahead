"""Availability parsing and one-shot queue decisions without querying hardware."""
import importlib.util
from pathlib import Path
import subprocess
from types import SimpleNamespace as NS

import pytest


spec = importlib.util.spec_from_file_location("q1_idle_queue",
    Path(__file__).parents[1] / "scripts/run_q1_coverage_when_idle.py")
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


GPU_CSV = "5, GPU-five, 0, 0\n8, GPU-eight, 512, 5\n9, GPU-nine, 513, 0\n"


def test_explicit_expanded_assignment_still_excludes_six():
    csv = '0, GPU-zero, 0, 0\n7, GPU-seven, 18, 0\n6, GPU-six, 0, 0\n'
    assert queue.parse_gpu_snapshot(csv, '', allowed_gpus=(0, 7))[0] == {0, 7}
    with pytest.raises(ValueError, match='exclude'):
        queue.parse_gpu_snapshot(csv, '', allowed_gpus=(0, 6, 7))


def test_expanded_query_is_scoped_to_assignment():
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return NS(stdout='7, GPU-seven, 18, 0\n' if len(calls) == 1 else '')
    assert queue.query_idle_gpus(runner=run, allowed_gpus=(7,))[0] == {7}
    assert all(command[1:3] == ['-i', '7'] for command in calls)


def test_expanded_before_arm_guard(monkeypatch):
    def query(**kwargs):
        assert kwargs['allowed_gpus'] == (7, 8)
        return {7}, dict(query_ok=True, devices={7: dict(memory_mib=18,
            utilization_pct=0, compute_process=False)})
    monkeypatch.setattr(queue, 'query_idle_gpus', query)
    assert queue.assert_gpu_idle(7, allowed_gpus=(7, 8))['query_ok']


def test_limits_allowed_devices_and_compute_processes():
    idle, devices = queue.parse_gpu_snapshot(GPU_CSV + "6, GPU-six, 0, 0\n", "GPU-eight\n")
    assert idle == {5}
    assert devices[8]["compute_process"]
    assert not devices[5]["compute_process"]


def test_missing_card_is_never_assumed_idle():
    assert queue.parse_gpu_snapshot("6, GPU-six, 0, 0\n", "")[0] == set()


@pytest.mark.parametrize("gpu_csv,processes", [
    ("", ""), ("5, GPU-five, N/A, 0", ""), ("5, GPU-five, 0", ""),
    ("5, GPU-five, 0, 101", ""), ("5, GPU-five, -1, 0", ""),
    ("5, [Unknown], 0, 0", ""), (GPU_CSV, "GPU-unknown"),
    (GPU_CSV, "[N/A]"), (GPU_CSV + "5, GPU-other, 0, 0", ""),
    (GPU_CSV + "7, GPU-five, 0, 0", ""),
])
def test_malformed_or_unknown_snapshot_is_rejected(gpu_csv, processes):
    with pytest.raises(ValueError):
        queue.parse_gpu_snapshot(gpu_csv, processes)


@pytest.mark.parametrize("error", [FileNotFoundError("missing"),
    subprocess.CalledProcessError(1, "nvidia-smi"),
    subprocess.TimeoutExpired("nvidia-smi", 10)])
def test_query_failure_is_closed(error):
    def fail(*args, **kwargs):
        raise error
    idle, details = queue.query_idle_gpus(runner=fail)
    assert idle == set() and not details["query_ok"]


def test_process_query_failure_does_not_accept_successful_memory_query():
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        if len(calls) == 1:
            return NS(stdout=GPU_CSV)
        raise subprocess.CalledProcessError(1, command)
    assert queue.query_idle_gpus(runner=run)[0] == set()
    assert len(calls) == 2


def test_only_nvidia_smi_queries_and_no_cuda_or_mutation():
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        assert kwargs == dict(capture_output=True, text=True, check=True, timeout=10)
        return NS(stdout=GPU_CSV if len(calls) == 1 else "")
    assert queue.query_idle_gpus(runner=run)[0] == {5, 8}
    assert calls == [
        ["nvidia-smi", "-i", "5,8,9", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        ["nvidia-smi", "-i", "5,8,9", "--query-compute-apps=gpu_uuid", "--format=csv,noheader,nounits"],
    ]


def test_three_consecutive_samples_then_selection():
    state = queue.IdleStreak(3)
    assert state.observe({5}) is None
    assert state.observe({5, 8}) is None
    assert state.observe({5, 8}) == 5


def test_busy_unknown_and_query_failure_reset_streaks():
    state = queue.IdleStreak(3)
    assert state.observe({5}) is None
    assert state.observe({5}) is None
    assert state.observe({5, 6}) is None  # Unknown assignment fails closed.
    assert state.counts[5] == 0
    assert state.observe({5}) is None
    assert state.observe(set()) is None
    assert state.counts[5] == 0


class Clock:
    def __init__(self):
        self.now = 0
    def time(self):
        return self.now
    def sleep(self, seconds):
        self.now += seconds


def test_queue_confirms_again_after_required_samples():
    clock, calls, reports = Clock(), [], []
    def query():
        calls.append(None)
        return {8}, {"query_ok": True}
    assert queue.wait_for_idle(timeout=100, poll=20, idle_samples=3, query=query,
        monotonic=clock.time, sleep=clock.sleep, report=reports.append) == 8
    assert len(calls) == 4 and clock.now == 40
    assert reports[-1]["state"] == "selected"


def test_lost_confirmation_waits_for_new_consecutive_samples():
    clock, count = Clock(), 0
    samples = iter([{9}, {9}, {9}, set(), {9}, {9}, {9}, {9}])
    def query():
        nonlocal count
        count += 1
        return next(samples), {}
    assert queue.wait_for_idle(timeout=200, poll=20, query=query,
        monotonic=clock.time, sleep=clock.sleep) == 9
    assert count == 8


def test_timeout_stops_without_selecting_or_launching():
    clock = Clock()
    with pytest.raises(TimeoutError):
        queue.wait_for_idle(timeout=45, poll=20, query=lambda: (set(), {}),
            monotonic=clock.time, sleep=clock.sleep)
    assert clock.now == 45


def test_source_drift_cancels_before_any_device_query():
    def changed():
        raise RuntimeError("revision changed")
    def forbidden():
        pytest.fail("source change must cancel before querying/dispatch")
    with pytest.raises(RuntimeError, match="revision changed"):
        queue.wait_for_idle(query=forbidden, check_frozen=changed)


def test_before_arm_check_rejects_busy_or_unassigned_device(monkeypatch):
    idle, devices = queue.parse_gpu_snapshot(GPU_CSV, "GPU-eight\n")
    details = dict(query_ok=True, devices=devices)
    monkeypatch.setattr(queue, "query_idle_gpus", lambda: (idle, details))
    assert queue.assert_gpu_idle(5) == details
    with pytest.raises(RuntimeError, match="no longer verifiably idle"):
        queue.assert_gpu_idle(8)
    with pytest.raises(RuntimeError, match="explicitly assigned"):
        queue.assert_gpu_idle(6)


def _snapshot(utilization=55, *, memory=18, process=False):
    idle, devices = queue.parse_gpu_snapshot(f"8, GPU-eight, {memory}, {utilization}",
                                             "GPU-eight" if process else "")
    return idle, dict(query_ok=True, devices=devices)


def test_before_arm_utilization_can_settle_after_two_empty_samples(monkeypatch):
    clock, seen = Clock(), []
    samples = iter([_snapshot(55), _snapshot(37), _snapshot(0)])
    def query():
        seen.append(clock.now)
        return next(samples)
    monkeypatch.setattr(queue, "query_idle_gpus", query)
    result = queue.assert_gpu_idle(8, monotonic=clock.time, sleep=clock.sleep)
    assert result["devices"][8]["utilization_pct"] == 0
    assert seen == [0, 0.5, 1.0]


@pytest.mark.parametrize("intrusion", [
    _snapshot(55, process=True), _snapshot(0, memory=513),
    (set(), dict(query_ok=False, error="query failed")),
    (set(), dict(query_ok=True, devices={})),
])
def test_before_arm_settle_rejects_external_use_or_unknown_immediately(monkeypatch, intrusion):
    clock, seen = Clock(), []
    samples = iter([_snapshot(), intrusion, _snapshot(0)])
    def query():
        seen.append(clock.now)
        return next(samples)
    monkeypatch.setattr(queue, "query_idle_gpus", query)
    with pytest.raises(RuntimeError, match="no longer verifiably idle"):
        queue.assert_gpu_idle(8, monotonic=clock.time, sleep=clock.sleep)
    assert seen == [0, 0.5]  # Never wait for the newly busy GPU to become free.


def test_before_arm_busy_initial_snapshot_never_waits(monkeypatch):
    monkeypatch.setattr(queue, "query_idle_gpus", lambda: _snapshot(process=True))
    def forbidden(seconds):
        pytest.fail("must not wait for another compute process")
    with pytest.raises(RuntimeError, match="no longer verifiably idle"):
        queue.assert_gpu_idle(8, sleep=forbidden)


def test_before_arm_utilization_settle_deadline_is_bounded(monkeypatch):
    clock, calls = Clock(), []
    def query():
        calls.append(clock.now)
        return _snapshot()
    monkeypatch.setattr(queue, "query_idle_gpus", query)
    with pytest.raises(RuntimeError, match="did not settle"):
        queue.assert_gpu_idle(8, monotonic=clock.time, sleep=clock.sleep)
    assert clock.now == 10 and len(calls) == 21


def test_before_arm_rejects_idle_arriving_after_deadline(monkeypatch):
    clock, calls = Clock(), []
    def query():
        calls.append(clock.now)
        if len(calls) == 1:
            return _snapshot()
        clock.now += 11  # Slow/late query cannot authorize an expired check.
        return _snapshot(0)
    monkeypatch.setattr(queue, "query_idle_gpus", query)
    with pytest.raises(RuntimeError, match="did not settle"):
        queue.assert_gpu_idle(8, monotonic=clock.time, sleep=clock.sleep)


@pytest.mark.parametrize("kwargs", [dict(settle_timeout=-1), dict(settle_timeout=11),
                                    dict(poll=0.1), dict(poll=2)])
def test_before_arm_rejects_unbounded_settle_configuration(kwargs):
    with pytest.raises(ValueError, match="settle timeout"):
        queue.assert_gpu_idle(8, **kwargs)

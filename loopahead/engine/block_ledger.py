"""Opt-in, per-request accounting for the q1-tree block pipeline.

No CUDA events or output files are created when the ledger is disabled.  The
ordinary executor owns the events; this module only reads *completed* events
and writes one JSON file after a request finishes.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Sequence


def _digest_tokens(tokens: Sequence[int]) -> str:
    return hashlib.sha256(
        ",".join(map(str, tokens)).encode("ascii")
    ).hexdigest()[:16]


def _merged_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    result: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result


def _intersection_ms(
    phases: list[tuple[float, float]], roles: list[tuple[float, float]]
) -> float:
    return sum(
        max(0.0, min(phase_end, role_end) - max(phase_start, role_start))
        for phase_start, phase_end in phases
        for role_start, role_end in _merged_intervals(roles)
    )


def completed_block_timeline(pending: Any) -> dict[str, Any]:
    """Read completed CUDA events without synchronizing or launching kernels.

    `uncovered_vs_role_ms` is a timeline proxy, not proven critical-path time:
    other GPU work may overlap the same interval. Host waits are recorded
    separately by the executor at the point where a block gates commitment.
    """
    origin = pending.started

    def offset(event: Any | None) -> float | None:
        if event is None:
            return None
        try:
            return float(origin.elapsed_time(event))
        except RuntimeError:
            # A discarded block can finish before an unrelated ordinary role
            # window closes. Do not add a synchronization for diagnostics.
            return None

    phases: dict[str, dict[str, float]] = {}
    for name, start, end in (
        ("q2_suffix", pending.started, pending.stage1_done),
        ("q3", pending.stage2_started, pending.stage2_done),
        ("q4", pending.stage3_started, pending.done if pending.stage3_queued else None),
    ):
        lo, hi = offset(start), offset(end)
        if lo is not None and hi is not None:
            phases[name] = {
                "start_ms": lo,
                "end_ms": hi,
                "gpu_ms": max(0.0, hi - lo),
            }

    role_windows: list[tuple[float, float]] = []
    for start, end in (
        (pending.stage1_role_started, pending.stage1_role_done),
        (pending.stage2_role_started, pending.stage2_role_done),
        (pending.role_started, pending.role_done),
    ):
        lo, hi = offset(start), offset(end)
        if lo is not None and hi is not None and hi > lo:
            role_windows.append((lo, hi))
    merged_roles = _merged_intervals(role_windows)
    phase_windows = [
        (phase["start_ms"], phase["end_ms"]) for phase in phases.values()
    ]
    active_windows = _merged_intervals(phase_windows)
    stage_sum_ms = sum(phase["gpu_ms"] for phase in phases.values())
    active_ms = sum(end - start for start, end in active_windows)
    overlap_ms = _intersection_ms(active_windows, merged_roles)
    parent_start = offset(getattr(pending, "final_parent_started", None))
    parent_done = offset(getattr(pending, "final_parent_done", None))
    block_done = offset(pending.done) if pending.stage3_queued else None
    return {
        "gpu_origin": "q2_suffix_start",
        "phases": phases,
        "ordinary_role_windows_ms": [list(pair) for pair in merged_roles],
        "block_stage_gpu_sum_ms": stage_sum_ms,
        "block_active_ms": active_ms,
        "overlap_with_recorded_roles_ms": overlap_ms,
        "uncovered_vs_recorded_roles_ms": max(0.0, active_ms - overlap_ms),
        "final_stage_queued": bool(pending.stage3_queued),
        # Separate from block_stage_gpu_sum_ms to keep prior ledger comparisons
        # meaningful: split mode computes this parent row on another stream.
        "split_parent_final_gpu_ms": (
            max(0.0, parent_done - parent_start)
            if parent_start is not None and parent_done is not None else None
        ),
        "split_parent_ready_before_block_ms": (
            max(0.0, block_done - parent_done)
            if parent_done is not None and block_done is not None else None
        ),
    }


class BlockPipelineLedger:
    """Collect one JSON-serializable row per offered block path."""

    schema_version = 1

    def __init__(
        self, output_dir: str, prompt_ids: Sequence[int], max_new_tokens: int
    ) -> None:
        self.output_dir = Path(output_dir)
        self.request_id = f"{os.getpid()}_{time.time_ns()}_{uuid.uuid4().hex[:8]}"
        self.prompt_digest = _digest_tokens(prompt_ids)
        self.prompt_tokens = len(prompt_ids)
        self.max_new_tokens = max_new_tokens
        self.rows: dict[int, dict[str, Any]] = {}
        self.ordinary_final_batches: list[dict[str, Any]] = []

    def ordinary_final(self, lane: Any, result: Any, cycle: int) -> None:
        """CPU-only, actual ordered commits; never rejected speculative finals."""
        if not self.ordinary_final_batches or self.ordinary_final_batches[-1]['cycle'] != cycle:
            self.ordinary_final_batches.append({'cycle': cycle, 'rows': []})
        self.ordinary_final_batches[-1]['rows'].append({
            'index': lane.index, 'branch': lane.branch, 'parent_branch': lane.parent_branch,
            'token': lane.token, 'prediction': result.prediction,
            'accepted_stage': result.accepted_stage})

    def offer(
        self, *, branch: int, parent_branch: int | None, index: int,
        tokens: Sequence[int], tree_path_length: int, tree_node_count: int,
        cycle: int,
    ) -> None:
        if branch in self.rows:
            raise ValueError(f"block branch {branch} was offered twice")
        self.rows[branch] = {
            "branch": branch,
            "parent_branch": parent_branch,
            "index": index,
            "tokens": list(map(int, tokens)),
            "width": len(tokens),
            "tree_path_length": tree_path_length,
            "tree_node_count": tree_node_count,
            "offered_cycle": cycle,
            "status": "offered",
        }

    def mark(self, branch: int, **fields: Any) -> None:
        row = self.rows.get(branch)
        if row is not None:
            row.update(fields)

    def mark_if_open(self, branch: int, **fields: Any) -> None:
        row = self.rows.get(branch)
        if row is not None and row["status"] not in {
            "committed", "stopped", "shadow_verified", "fallback", "discarded",
            "skipped_singleton", "skipped_short", "skipped_gate",
            "ordinary_causal_final_reused",
            "skipped_cohort",
            "skipped_frontier",
        }:
            row.update(fields)

    def capture_timeline(self, branch: int, pending: Any, **fields: Any) -> None:
        self.mark(branch, timeline=completed_block_timeline(pending), **fields)

    def write(self, output_ids: Sequence[int], metrics: dict[str, Any]) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / f"q1_block_ledger_{self.request_id}.json"
        rows = sorted(self.rows.values(), key=lambda row: (row["offered_cycle"], row["branch"]))
        payload = {
            "schema_version": self.schema_version,
            "request_id": self.request_id,
            "prompt_digest": self.prompt_digest,
            "prompt_tokens": self.prompt_tokens,
            "max_new_tokens": self.max_new_tokens,
            "output_digest": _digest_tokens(output_ids),
            "output_tokens": len(output_ids),
            "metrics": {
                name: metrics[name] for name in (
                    "pipeline_cycles", "q1_tree_calls", "q1_block_calls",
                    "q1_block_final_full_accept_calls", "q1_block_accepted",
                    "q1_block_prefix_gpu_seconds", "q1_block_host_wait_seconds",
                    "q1_block_bonus_promotions",
                ) if name in metrics
            },
            "blocks": rows,
            "ordinary_final_batches": self.ordinary_final_batches,
        }
        with path.open("x", encoding="utf-8") as output:
            json.dump(payload, output, ensure_ascii=False, separators=(",", ":"))
            output.write("\n")
        return path

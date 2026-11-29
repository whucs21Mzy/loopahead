"""CPU-only observations of Raven's post-block causal wavefront.

Cursor metadata describes enqueued KV work, not CUDA-event completion. These
observations never read tensors, synchronize CUDA, or authorize publication.
"""

from __future__ import annotations

from typing import Any, Sequence

from .raven_block_policy import remaining_pipeline_cycles
from .ordinary_causal import causal_stage_ready, equal_stage_edge


def refill_catchup_target(stage: int, *, stages: int, step_size: int,
                          endpoints: Sequence[int], cycles: int) -> int:
    """A probe may advance one final-authorized head, never cross a readout.

    Stop before the final cycle and only run after all intermediate readouts;
    otherwise publishing the hidden alone would lose q1/q2 decision state.
    """
    if stages <= 0 or step_size <= 0 or stages % step_size:
        raise ValueError("invalid Raven schedule")
    if cycles < 0 or not 0 <= stage < stages or stage % step_size:
        raise ValueError("invalid catch-up budget or stage")
    prior_readout = max((value for value in endpoints if value < stages - 1), default=-1)
    if not cycles or stage <= prior_readout:
        return stage
    return max(stage, min(stage + cycles * step_size, stages - step_size))


def refill_dependency_snapshot(
    lane: Any, lanes: Sequence[Any], parents: dict[int, int | None],
    manager: Any, *, prefill_len: int, stages: int, step_size: int,
    proposal_stage: int, endpoints: Sequence[int],
    causal_wide: bool = False,
) -> dict[str, Any]:
    live = {item.branch: item for item in lanes}
    blockers = []
    ancestor = parents.get(lane.branch)
    seen = set()
    while ancestor is not None and ancestor not in seen:
        seen.add(ancestor)
        item = live.get(ancestor)
        if item is not None and item.stage <= lane.stage:
            blockers.append({"branch": item.branch, "index": item.index,
                             "stage": item.stage})
        ancestor = parents.get(ancestor)
    causal_ready = causal_wide and causal_stage_ready(lane, live, parents, proposal_stage)
    peer_ancestors = blockers if causal_ready else []
    if causal_ready:
        blockers = []

    # A materialized stage-zero q1 cache skips the early roles in forward().
    start = proposal_stage + 1 if lane.stage == 0 and lane.prefetched_q1 else lane.stage
    end = min(max(start, lane.stage + step_size), stages)
    roles = [("core", stage) for stage in range(start, end)]
    if lane.stage == 0 and lane.prefetched_q1 is None:
        roles.insert(0, ("pre", 0))
    if end > start and end - 1 in endpoints:
        roles.append(("post", end - 1))
    private = getattr(lane, "raven_private_row", None)
    physical_branch = private.alias if private is not None and not private.published else lane.branch
    physical_parent = private.parent if private is not None and not private.published else lane.parent_branch
    node = manager._branch_nodes.get(physical_branch)
    parent = manager._branch_nodes.get(physical_parent)
    expected = prefill_len + lane.index
    required = []
    for role, stage in roles:
        cursor = None if node is None else getattr(node, f"{role}_cursors").get(stage)
        parent_cursor = (None if parent is None else
                         getattr(parent, f"{role}_cursors").get(stage))
        source = ("self" if cursor is not None and cursor.seq_len == expected
                  else "parent" if parent_cursor is not None and parent_cursor.seq_len == expected
                  else None)
        live_parent = live.get(lane.parent_branch)
        if (source is None and causal_ready and live_parent is not None
                and role in ('core', 'post') and equal_stage_edge(live_parent, lane, proposal_stage)):
            source = 'same_batch_parent'
        required.append({
            "role": role, "stage": stage, "expected_prefix": expected,
            "lane_seq_len": None if cursor is None else cursor.seq_len,
            "parent_seq_len": None if parent_cursor is None else parent_cursor.seq_len,
            "pending_parent_row": None if cursor is None else cursor.pending_parent_req_pool_idx,
            "prefix_source": source,
        })
    return {
        "branch": lane.branch, "index": lane.index, "token": lane.token,
        "kv_branch": physical_branch, "kv_parent_branch": physical_parent,
        "private_quarantined": physical_branch != lane.branch,
        "stage": lane.stage, "parent_branch": lane.parent_branch,
        "parent_live_stage": None if lane.parent_branch not in live else live[lane.parent_branch].stage,
        "remaining_cycles": remaining_pipeline_cycles(stages, step_size, lane.stage),
        "ancestor_holds": blockers,
        "same_batch_ancestors": peer_ancestors,
        "next_roles": required,
        "missing_next_roles": [f"{row['role']}-{row['stage']}" for row in required
                               if row["prefix_source"] is None],
        "has_q1_block": lane.q1_block is not None,
    }


class RavenRefillWatch:
    """Track the same input token/index/context through commit or rejection."""

    def __init__(self, ledger: Any):
        self.ledger = ledger
        self.active: list[dict[str, Any]] = []

    def register(self, block_branch: int, lane: Any, kind: str, cycle: int) -> None:
        target = {"kind": kind, "branch": lane.branch, "index": lane.index,
                  "token": lane.token, "initial_stage": lane.stage,
                  "registered_cycle": cycle, "observations": []}
        row = self.ledger.rows.get(block_branch)
        if row is None:
            return
        row.setdefault("refill_targets", []).append(target)
        self.active.append({"target": target, "context": lane.context})

    def observe(self, lanes: Sequence[Any], runnable: Sequence[Any], cycle: int,
                parents: dict[int, int | None], manager: Any, **schedule: Any) -> None:
        runnable_ids = {lane.branch for lane in runnable}
        for watch in self.active[:]:
            target = watch["target"]
            lane = next((item for item in lanes if item.branch == target["branch"]
                         and item.index == target["index"] and item.token == target["token"]
                         and item.context == watch["context"]), None)
            if lane is None:
                target.update(status="pruned", closed_cycle=cycle)
                self.active.remove(watch)
                continue
            snapshot = refill_dependency_snapshot(lane, lanes, parents, manager, **schedule)
            snapshot.update(cycle=cycle, runnable=lane.branch in runnable_ids)
            target["observations"].append(snapshot)

    def committed(self, lane: Any, prediction: int, cycle: int) -> None:
        for watch in self.active[:]:
            target = watch["target"]
            # Tail commitment constructs a synthetic lane with another branch
            # ID; absolute input index and full context identify its computation.
            if (lane.index == target["index"] and lane.token == target["token"]
                    and lane.context == watch["context"]):
                target.update(status="committed", closed_cycle=cycle,
                              elapsed_cycles=cycle - target["registered_cycle"],
                              final_prediction=prediction)
                self.active.remove(watch)

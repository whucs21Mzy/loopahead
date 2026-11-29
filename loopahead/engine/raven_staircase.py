"""Private Raven wavefront: causal computation is not final publication.

Logical lanes may report provisional progress while their role mappings and
state live on private physical branches. Only a matching parent final permits
installing those mappings on the logical branch. Rejection restores ownership
of borrowed ordinary slots before freeing private allocations.
"""

from __future__ import annotations

import os
import time
from copy import copy
from dataclasses import dataclass, field, replace
from typing import Any, Sequence

import torch

from .draft_tree import DraftTree
from .pipeline import PipelineLane
from .raven_private_task import PrivateLaneSnapshot, PrivateStaircaseTask
from .raven_critical_root import (
    find_critical_corridor, minimal_deadline_batch, minimal_horizon_batch,
    minimal_wavefront_batch, ordinary_chain_finish, close_wavefront_gap, wavefront_projection,
    critical_goal_limit,
)


def staircase_targets(starts: Sequence[int], stages: int, stride: int, cycles: int) -> tuple[int, ...]:
    if stages <= 0 or stride <= 0 or stages % stride or cycles < 1:
        raise ValueError("invalid private staircase schedule")
    result = []
    ceiling = stages - stride
    for start in starts:
        if not 0 <= start < stages or start % stride:
            raise ValueError("private staircase start is not K-aligned")
        target = max(start, min(start + cycles * stride, ceiling))
        result.append(target)
        ceiling = target - stride
    return tuple(result)


def staircase_windows(starts: Sequence[int], stops: Sequence[int], width: int):
    """Stage-ordered contiguous causal windows; no graph padding."""
    if len(starts) != len(stops) or width < 1:
        raise ValueError("invalid private staircase widths")
    for stage in range(min(starts, default=0), max(stops, default=0)):
        active = [i for i, (start, stop) in enumerate(zip(starts, stops)) if start <= stage < stop]
        while active:
            first = active.pop(0)
            end = first + 1
            while active and active[0] == end and end - first < width:
                active.pop(0)
                end += 1
            yield stage, first, end


def staircase_decode_batches(starts: Sequence[int], stops: Sequence[int], stride: int, width: int,
                              parent_indexes: Sequence[int | None] | None = None):
    """Mixed-depth DECODE batches whose parents already own every input KV.

    Equal-depth young rows cannot run together: unlock them only after the
    preceding row has advanced. This is computation gating, not final commit.
    """
    progress = list(starts)
    if len(progress) != len(stops) or width < 1 or stride < 1:
        raise ValueError("invalid private decode schedule")
    if any(stop < start or start % stride or stop % stride for start, stop in zip(starts, stops)):
        raise ValueError("private decode targets must be monotone and K-aligned")
    parents = tuple(parent_indexes) if parent_indexes is not None else tuple(
        index - 1 if index else None for index in range(len(starts)))
    if len(parents) != len(starts) or any(parent is not None and
                                        (not 0 <= parent < len(starts) or parent == index)
                                        for index, parent in enumerate(parents)):
        raise ValueError("invalid private decode parent indexes")
    while progress != list(stops):
        ready = [i for i, stage in enumerate(progress) if stage < stops[i]
                 and (parents[i] is None or progress[parents[i]] >= stage + stride)]
        if not ready:
            raise ValueError("private decode staircase has an unresolved parent dependency")
        for begin in range(0, len(ready), width):
            selected = ready[begin:begin + width]
            yield tuple((row, progress[row]) for row in selected)
            for row in selected:
                progress[row] += stride


def private_decode_parent_indexes(rows: Sequence[Any]) -> tuple[int | None, ...]:
    """Sparse rows retain their real ancestry; adjacency is not a dependency.

    A parent outside this batch is checked by the launch's physical role-KV
    checks/producer fences, not by a made-up neighboring row in this list.
    """
    indexes = {row.logical.branch: index for index, row in enumerate(rows)}
    if len(indexes) != len(rows):
        raise ValueError("duplicate private logical branch in batch")
    return tuple(indexes.get(row.logical.parent_branch) for row in rows)


@dataclass
class PrivateRow:
    logical: PipelineLane
    alias: int
    parent: int | None
    original_stage: int
    original_state: int | None
    state: int | None
    borrowed: dict[tuple[str, int], list[int]] = field(default_factory=dict)
    original_cursors: dict[tuple[str, int], Any] = field(default_factory=dict)
    second_token: int | None = None
    published: bool = False
    signature: tuple = ()
    pending_task: int | None = None


class RavenPrivateStaircase:
    def __init__(self, executor: Any, cycles: int):
        self.executor = executor
        self.request = executor.request
        self.manager = self.request.branch_manager
        self.graph = self.request.runner.decode_cuda_graph_runner
        self.cycles = cycles
        self.rows: dict[int, PrivateRow] = {}
        self.serial = 0
        self.builds = self.promotions = self.rejections = self.core_rows = self.launches = 0
        self.advance_stages = self.max_rows = 0
        self.q1_births = 0
        self.build_seconds = 0.0
        self.no_copy = os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_NO_COPY", "0") == "1"
        self.phase_seconds: dict[str, float] = {}
        self.last_phases: dict[str, float] = {}
        self.snapshot_copies = self.writeback_copies = 0
        self.lifecycle = os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_LIFECYCLE", "0") == "1"
        self.compact_readback = os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_COMPACT_READBACK", "0") == "1"
        self.active_task: PrivateStaircaseTask | None = None
        self.task_serial = 0
        self.task_counts = {key: 0 for key in ("prepared", "enqueued", "completed", "discarded", "stale")}
        self.readback_batches = 0
        self.async_k = os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_ASYNC_K", "0") == "1"
        if self.async_k and (not hasattr(self.graph, "raven_private_decode") or not self.no_copy):
            raise ValueError("async K-step Raven requires private DECODE graphs and NO_COPY")
        self.async_goals = {}
        self.rolling_targets = os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_ROLLING_TARGETS", "0") == "1"
        if self.rolling_targets and not self.async_k:
            raise ValueError("rolling private targets require ASYNC_K")
        self.rolling_anchor = None
        self.critical_policy = os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_CRITICAL_POLICY", "all")
        self.critical_tail_guard = int(os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_CRITICAL_TAIL_GUARD", "0"))
        self.critical_keep_gap = os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_CRITICAL_KEEP_GAP", "0") == "1"
        self.critical_headroom = int(os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_CRITICAL_HEADROOM", "0"))
        if (self.critical_policy not in ("all", "corridor", "deadline", "horizon", "wave", "budget")
                or self.critical_tail_guard < 0 or self.critical_headroom < 0):
            raise ValueError("invalid critical-root policy or tail guard")
        if self.critical_policy != "all" and not self.rolling_targets:
            raise ValueError("critical-root advancement requires ROLLING_TARGETS")
        self.critical_anchor = None
        self.async_job = None
        self.async_retired = []
        self.role_ready_events = {}
        self.async_counts = dict.fromkeys(("jobs", "rows", "consumed", "kv_waits", "state_waits", "q2_deferred"), 0)
        self.async_timing = os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_ASYNC_TIMING", "0") == "1"
        self.async_split = os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_ASYNC_SPLIT", "0") == "1"
        self.async_q2 = os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_ASYNC_Q2", "0") == "1"
        self.block_window = os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_BLOCK_WINDOW", "0") == "1"
        self.window_extra_k = os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_BLOCK_WINDOW_EXTRA_K", "0") == "1"
        self.role_window = os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_ROLE_WINDOW", "0") == "1"
        self.late_q2 = os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_Q2_LATE_READ", "0") == "1"
        if self.block_window and not self.async_k:
            raise ValueError("block-window private advancement requires ASYNC_K")
        if self.role_window and not self.block_window:
            raise ValueError("role-window advancement requires BLOCK_WINDOW")
        if self.late_q2 and not (self.async_k and self.async_q2):
            raise ValueError("late q2 readback requires ASYNC_K and ASYNC_Q2")
        self.async_readouts = []
        self.async_counts.update(q2_batches=0, q2_rows=0, q2_births=0, q2_stale=0)
        self.async_counts.update(block_window_jobs=0, block_window_rows=0, block_window_no_kv=0,
                                 block_window_extra_jobs=0, role_window_jobs=0, role_window_rows=0,
                                 role_window_skipped=0, late_q2_birth_rows=0)
        self.async_counts.update(rolling_replans=0, rolling_goal_rows=0, rolling_goal_stages=0,
                                 rolling_capacity_deferred=0)
        self.async_counts.update(critical_plans=0, critical_no_root=0, critical_filtered_rows=0,
                                 critical_slack_rows=0, critical_predicted_gain=0,
                                 critical_gain_batches=0, critical_selected_rows=0,
                                 critical_gap_added_rows=0, critical_gap_deferred=0)
        self.async_window_signature = None
        self.async_window_cycle = self.async_window_committed_cycle = self.async_window_extra_cycle = -1
        self.async_gpu_seconds = self.async_overlap_seconds = self.async_consumer_wait_seconds = 0.0
        self.async_overlap_normal_seconds = self.async_overlap_tree_seconds = 0.0
        self.async_overlap_block_seconds = 0.0
        self.async_normal_extra_launches = 0
        self.private_ring_launches = 0
        self.async_last_cycle = -1
        self.request._raven_private_controller = self

    def _check_idle(self) -> None:
        if getattr(self, "active_task", None) is not None:
            raise RuntimeError("private staircase task owns shared DECODE buffers; complete/discard it first")

    def _phase(self, name: str, seconds: float) -> None:
        # Host elapsed / enqueue costs, not GPU kernel timings. Never insert a
        # diagnostic CUDA synchronization just to populate these counters.
        if not hasattr(self, "phase_seconds"):
            self.phase_seconds, self.last_phases = {}, {}
        self.phase_seconds[name] = self.phase_seconds.get(name, 0.0) + seconds
        self.last_phases[name] = self.last_phases.get(name, 0.0) + seconds

    def _id(self) -> int:
        self.serial += 1
        return -(1 << 54) - self.serial

    def _new_row(self, lane: PipelineLane) -> PrivateRow:
        self._check_idle()
        if getattr(self, "async_k", False) and (lane.state is not None or lane.branch in self.rows):
            self._consume_async()
        previous = self.rows.get(lane.branch)
        if previous is not None and previous.published:
            self.manager.discard_branches((previous.alias,))
        parent_row = self.rows.get(lane.parent_branch)
        parent = parent_row.alias if parent_row is not None and not parent_row.published else lane.parent_branch
        row = PrivateRow(lane, self._id(), parent, lane.stage, lane.state, None,
                         second_token=lane.second_token,
                         signature=(lane.index, lane.token, lane.context))
        node = self.manager._get_or_create_branch(row.alias, parent)
        original = self.manager._branch_nodes.get(lane.branch)
        mapping = self.request.runner.req_to_token_pool.req_to_token
        if original is not None:
            for role in ("pre", "core", "post"):
                for stage, source in getattr(original, f"{role}_cursors").items():
                    if source.pending_parent_req_pool_idx is not None:
                        mapping[source.req_pool_idx, :source.seq_len].copy_(
                            mapping[source.pending_parent_req_pool_idx, :source.seq_len])
                        source.pending_parent_req_pool_idx = None
                    target = self.manager._timeline_manager.fork(source)
                    extent = min(mapping.shape[1], source.seq_len + len(lane.prefetched_q1_suffix) + 2)
                    mapping[target.req_pool_idx, :extent].copy_(mapping[source.req_pool_idx, :extent])
                    target.pending_parent_req_pool_idx = None
                    # Quarantine ownership, not model state. Borrowed ordinary
                    # slots are restored on rejection and are never freed twice.
                    borrowed = list(source.owned_kv_slots)
                    target.owned_kv_slots.extend(borrowed)
                    source.owned_kv_slots.clear()
                    getattr(node, f"{role}_cursors")[stage] = target
                    row.borrowed[(role, stage)] = borrowed
                    row.original_cursors[(role, stage)] = source
        if lane.state is not None:
            row.state = self.executor._state_slots.acquire()
            self.graph.recurrent_hidden_bank[row.state].copy_(self.graph.recurrent_hidden_bank[lane.state])
            self.graph.recurrent_injected_bank[row.state].copy_(self.graph.recurrent_injected_bank[lane.state])
        self.rows[lane.branch] = row
        lane.raven_private_row = row
        # A later block can quarantine an already-published head again. Its
        # surviving private children must follow the new physical prefix;
        # otherwise missing deeper roles fork from the old public head.
        for child in self.rows.values():
            if not child.published and child is not row and child.parent == lane.branch:
                self.manager.reparent_branch(child.alias, row.alias)
                child.parent = row.alias
                self.executor._branch_parents[child.alias] = row.alias
        return row

    def view(self, lane: PipelineLane, *, block_source: bool = False) -> PipelineLane:
        self._check_idle()
        row = self.rows.get(lane.branch)
        if row is None or row.published:
            return lane
        result = copy(lane)
        result.branch, result.parent_branch = row.alias, row.parent
        result.state = row.state
        result.second_token = row.second_token
        if result.prefetched_q1 is not None and row.state is not None:
            # Consume the immutable q1 result from our private hidden copy,
            # rather than letting forward return the original public slot.
            result.prefetched_q1 = replace(result.prefetched_q1, state=row.state)
        if not block_source:
            result.q1_block = None  # A root is published before its block runs.
        return result

    def runtime_views(self, lanes: Sequence[PipelineLane]) -> list[PipelineLane]:
        for lane in lanes:
            parent = self.rows.get(lane.parent_branch)
            if lane.branch not in self.rows and parent is not None and not parent.published:
                self._new_row(lane)
        return [self.view(lane) for lane in lanes]

    def finish_runtime(self, logical: Sequence[PipelineLane], runtime: Sequence[PipelineLane], results: Sequence[Any]):
        for lane, physical, result in zip(logical, runtime, results, strict=True):
            row = self.rows.get(lane.branch)
            if row is None or row.published:
                continue
            row.state = result.state
            if physical.stage + self.executor.schedule.step_size - 1 == self.executor.schedule.second_stage:
                row.second_token = result.prediction if result.proposed else None
            # Tree and logit bookkeeping stays keyed to the logical context.
            for name in ("q1_topk", "final_topk", "prefetched_q1", "prefetched_q1_suffix",
                         "q1_block_bonus_nodes", "q1_tree_path_length", "pending_q1_tree_max_accept",
                         "q1_block_original_width"):
                setattr(lane, name, getattr(physical, name))
            lane.raven_continuous_q1_nodes = physical.raven_continuous_q1_nodes
            if physical.q1_block is not None:
                lane.q1_block = physical.q1_block

    def block_views(self, lanes: Sequence[PipelineLane]) -> tuple[PipelineLane, ...]:
        return tuple(self.view(lane, block_source=True) for lane in lanes)

    def publish(self, lane: PipelineLane, parent: int, prediction: int) -> bool:
        started = time.perf_counter()
        result = self._publish(lane, parent, prediction)
        self._phase("publish", time.perf_counter() - started)
        return result

    def _publish(self, lane: PipelineLane, parent: int, prediction: int) -> bool:
        self._check_idle()
        if getattr(self, "async_k", False):
            # Publishing a parent reparents its private children too. Fence the
            # whole in-flight batch before changing any of those KV mappings.
            self._consume_async()
        row = self.rows.get(lane.branch)
        if row is None or row.published:
            return False
        if (lane.token != prediction or lane.parent_branch != parent
                or row.signature != (lane.index, lane.token, lane.context) or row.state is None):
            return False
        expected = self.request.prefill_len + lane.index
        node = self.manager._branch_nodes.get(row.alias)
        parent_node = self.manager._branch_nodes.get(parent)
        target_node = self.manager._branch_nodes.get(lane.branch)
        if node is None or parent_node is None or target_node is None:
            return False
        transfers = []
        for role in ("pre", "core", "post"):
            for stage, source in getattr(node, f"{role}_cursors").items():
                p = getattr(parent_node, f"{role}_cursors").get(stage)
                if source.seq_len != expected + 1 or p is None or p.seq_len != expected:
                    return False
                transfers.append((role, stage, source))
        required = {("pre", 0), *(("core", stage) for stage in range(lane.stage))}
        required.update(("post", stage) for stage in self.request.endpoint_stages if stage < lane.stage)
        if not required.issubset({(role, stage) for role, stage, _ in transfers}):
            return False
        mapping = self.request.runner.req_to_token_pool.req_to_token
        # Validate every role before installing any. All slots retain one owner.
        for role, stage, source in transfers:
            target = getattr(target_node, f"{role}_cursors").get(stage)
            if target is None:
                target = self.manager.get_or_create_cursors(role, [stage], [lane.branch], [parent])[0]
            extent = min(mapping.shape[1], source.seq_len + len(lane.prefetched_q1_suffix) + 2)
            mapping[target.req_pool_idx, :extent].copy_(mapping[source.req_pool_idx, :extent])
            target.owned_kv_slots.extend(source.owned_kv_slots)
            source.owned_kv_slots.clear()
            target.seq_len, target.pending_parent_req_pool_idx = source.seq_len, None
        lane.state = row.state
        lane.second_token = row.second_token
        row.published = True
        lane.raven_private_row = None
        self.promotions += 1
        # A child's later, not-yet-created role forks from the now-authorized
        # ordinary parent. Eager copies on existing roles already refer to the
        # exact same physical slots transferred above.
        for child in self.rows.values():
            if child.parent == row.alias:
                self.manager.reparent_branch(child.alias, lane.branch)
                child.parent = lane.branch
                self.executor._branch_parents[child.alias] = lane.branch
        return True

    def build(self, head: PipelineLane, following: Sequence[PipelineLane]) -> dict:
        started = time.perf_counter()
        self.last_phases = {}
        plan = self._prepare_rows(head, following, started)
        if isinstance(plan, dict):
            return plan
        rows, starts, stops, cap = plan
        if self.async_k:
            for row, stop in zip(rows, stops, strict=True):
                self.async_goals[row.logical.branch] = stop
            # Preserve the same desired S/K staircase, but do NOT enqueue six
            # boost batches at this final-selection boundary. Cycle-end launches
            # one K batch, with a per-role event fence on its first consumer.
            self.builds += 1
            self.max_rows = max(self.max_rows, len(rows))
            return {"rows": len(rows), "starts": list(starts), "stops": list(stops),
                    "reason": "async_k_planned", "q2_crossed": []}
        if os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_DECODE", "0") == "1":
            if self.lifecycle:
                task = self._prepare_task(rows, starts, stops, started)
                self.enqueue(task)
                return self.complete(task, wait=True)
            return self._build_decode(rows, starts, stops, started)
        return self._build_causal(rows, starts, stops, cap, started)

    def roll_targets(self, lanes: Sequence[PipelineLane], committed_index: int,
                     committed_context: tuple[int, ...]) -> dict | None:
        """Rebase *budgets*, only after the pipeline's authoritative selection.

        Lane.index is the next output index; its input token is already the
        last committed token. Consequently the head's full context must equal
        committed_context, not committed_context + (head.token,). A published
        private head has also passed the existing final/token/role-KV checks.

        Do not allocate aliases, consume a GPU job, mutate progress, or add new
        descendants here. In particular, pruning a speculative sibling cannot
        masquerade as a committed parent. The ordinary/async launch paths still
        enforce parent-stage and physical KV readiness, q2 birth capacity and
        the existing per-cycle K-batch quota.
        """
        if not getattr(self, "rolling_targets", False):
            return None
        if not committed_context:
            return None
        candidates = [lane for lane in lanes
                      if lane.index == committed_index and lane.context == committed_context
                      and lane.token == committed_context[-1]
                      and lane.stage > 0 and lane.state is not None
                      and lane.branch in self.async_goals and lane.branch in self.rows
                      and self.rows[lane.branch].logical is lane
                      and self.rows[lane.branch].published
                      and self.rows[lane.branch].signature == (lane.index, lane.token, lane.context)]
        if not candidates:
            return None
        if len(candidates) != 1:
            raise RuntimeError("rolling targets require one final-authorized private head")
        head = candidates[0]
        anchor = (head.index, head.branch, head.context)
        previous = self.rolling_anchor
        if previous == anchor or (previous is not None and committed_index < previous[0]):
            return None
        self.critical_anchor = anchor
        chain = [head]
        while len(chain) < int(os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_MAX_LANES", "32")):
            parent = chain[-1]
            children = [lane for lane in lanes
                        if lane.parent_branch == parent.branch and lane.index == parent.index + 1
                        and lane.context == parent.context + (lane.token,)
                        and lane.stage > 0 and lane.state is not None
                        and lane.branch in self.async_goals and lane.branch in self.rows
                        and self.rows[lane.branch].logical is lane
                        and self.rows[lane.branch].signature == (lane.index, lane.token, lane.context)]
            if not children:
                break
            # Same chain-selection rule as _prepare_rows, not critical-root
            # prioritization or an extra speculative branch policy.
            chain.append(max(children, key=lambda lane: lane.stage))
        starts = tuple(lane.stage for lane in chain)
        old = tuple(self.async_goals[lane.branch] for lane in chain)
        cycles = self.cycles
        while cycles:
            targets = staircase_targets(starts, self.executor.schedule.stages,
                                        self.executor.schedule.step_size, cycles)
            stops = tuple(max(goal, target) for goal, target in zip(old, targets, strict=True))
            second = self.executor.schedule.second_stage
            crosses = sum(second is not None and start <= second < stop
                          for start, stop in zip(starts, stops, strict=True))
            if len(lanes) + crosses <= self.executor.schedule.max_rows:
                break
            cycles -= 1
        if not cycles:
            self.async_counts["rolling_capacity_deferred"] += 1
            return None  # Retry this authorized frontier when capacity clears.
        self.rolling_anchor = anchor
        updates = [(lane, goal, stop) for lane, goal, stop in zip(chain, old, stops, strict=True)
                   if stop > goal]
        for lane, _, stop in updates:
            self.async_goals[lane.branch] = stop
        self.async_counts["rolling_replans"] += 1
        self.async_counts["rolling_goal_rows"] += len(updates)
        self.async_counts["rolling_goal_stages"] += sum(stop - goal for _, goal, stop in updates)
        return {"anchor_branch": head.branch, "anchor_index": head.index,
                "cycle": self.executor.metrics["pipeline_cycles"],
                "branches": [lane.branch for lane in chain], "starts": list(starts),
                "old_goals": list(old), "new_goals": list(stops), "raised_rows": len(updates),
                "budget_cycles": cycles}

    def _prepare_rows(self, head, following, started):
        self._check_idle()
        if head.stage == 0 or head.state is None:
            # Its q1/pre cache is consumed on the next normal cycle. Boosting
            # stage zero before that would recompute or omit the pre role.
            return {"rows": 0, "reason": "stage_zero_birth"}
        chain = [head]
        while len(chain) < int(os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_MAX_LANES", "32")):
            parent = chain[-1]
            children = [lane for lane in following if lane.parent_branch == parent.branch
                        and lane.index == parent.index + 1
                        and lane.context == parent.context + (lane.token,)
                        and lane.state is not None and lane.stage > 0]
            if not children:
                break
            chain.append(max(children, key=lambda lane: lane.stage))
        starts = tuple(lane.stage for lane in chain)
        cycles = self.cycles
        while cycles:
            stops = staircase_targets(starts, self.executor.schedule.stages,
                                      self.executor.schedule.step_size, cycles)
            second = self.executor.schedule.second_stage
            # Reserve room for every q2 alternative the accelerated readouts
            # might produce. Do not silently discard an alternative or exceed
            # the exact-width ordinary graph capacity after boosting.
            crosses = sum(second is not None and start <= second < stop
                          for start, stop in zip(starts, stops))
            if len(following) + crosses <= self.executor.schedule.max_rows:
                break
            cycles -= 1
        if not cycles:
            return {"rows": 0, "reason": "q2_capacity"}
        widths = {width for role, stage, width in self.graph.raven_q1_role_graphs
                  if role == "core" and stage == 0}
        cap = max(width for width in widths if width <= self.executor.draft_q1_tree_depth)
        for lane in chain:
            if lane.branch not in self.rows or self.rows[lane.branch].published:
                self._new_row(lane)
        rows = [self.rows[lane.branch] for lane in chain]
        self._phase("prepare", time.perf_counter() - started)
        return rows, starts, stops, cap

    def _build_causal(self, rows, starts, stops, cap, started):
        bank, injected_bank = self.graph.recurrent_hidden_bank, self.graph.recurrent_injected_bank
        hidden = [bank[row.state].clone() for row in rows]
        injected = [injected_bank[row.state].clone() for row in rows]
        choices = []
        work_rows = work_launches = post_rows = 0
        for stage, begin, end in staircase_windows(starts, stops, cap):
            active = rows[begin:end]
            tokens = [row.logical.token for row in active]
            tree = DraftTree.from_chain(tokens)
            ids = torch.tensor(tokens, dtype=self.graph.input_ids.dtype, device=bank.device)
            roles = [("core", stage)]
            if stage in self.request.endpoint_stages:
                roles.append(("post", stage))
            for role, role_stage in roles:
                shadow_id = self._id()
                item = self.request._prepare_raven_q1_block_role(
                    role, role_stage, active[0].parent, shadow_id, tree)
                shadow, prefix, reserved, positions, mask, cache_locs, _ = item
                output = self.graph.execute_raven_q1_role(
                    role, role_stage, end - begin, ids, positions, mask,
                    shadow.req_pool_idx, prefix, cache_locs,
                    torch.stack(hidden[begin:end]), torch.stack(injected[begin:end]))
                shadow.seq_len = prefix + end - begin
                mapping = self.request.runner.req_to_token_pool.req_to_token
                for offset, row in enumerate(active):
                    target = self.manager.get_or_create_cursors(
                        role, [role_stage], [row.alias], [row.parent])[0]
                    position = self.request.prefill_len + row.logical.index
                    if prefix + offset != position or target.seq_len != position:
                        raise RuntimeError("private staircase role has nonmatching causal prefix")
                    mapping[target.req_pool_idx, :position].copy_(mapping[shadow.req_pool_idx, :position])
                    mapping[target.req_pool_idx, position].fill_(reserved[offset])
                    target.seq_len, target.pending_parent_req_pool_idx = position + 1, None
                    shadow.owned_kv_slots.remove(reserved[offset])
                    target.owned_kv_slots.append(reserved[offset])
                if role == "core":
                    hidden[begin:end] = [value.clone() for value in output[0]]
                    injected[begin:end] = [value.clone() for value in output[1]]
                    work_rows += end - begin
                    work_launches += 1
                else:
                    choices.append((begin, end, output.argmax(-1).clone()))
                    post_rows += end - begin
                self.manager.discard_branches((shadow_id,))
        return self._finish_build(rows, starts, stops, hidden, injected, choices,
                                  work_rows, work_launches, post_rows, started)

    def _build_decode(self, rows, starts, stops, started):
        """Reuse captured ordinary mixed-stage graphs on the private aliases."""
        return self._finish_build(rows, starts, stops, *self._enqueue_decode(rows, starts, stops), started)

    def _enqueue_decode(self, rows, starts, stops):
        if hasattr(self.graph, "raven_private_decode"):
            return self._enqueue_private_decode(rows, starts, stops)
        enqueue_started = time.perf_counter()
        core_cap = max(self.graph.role_batch_sizes["recurrent"])
        post_cap = max(self.graph.role_batch_sizes["post"])
        choices = []
        work_rows = work_launches = post_rows = 0
        # Keep separate staging uploads through the whole private generation.
        self.request.begin_decode_cycle()
        for batch in staircase_decode_batches(starts, stops, self.executor.schedule.step_size, core_cap,
                                              private_decode_parent_indexes(rows)):
            indexes, stages = zip(*batch)
            active = [rows[i] for i in indexes]
            tokens = [row.logical.token for row in active]
            aliases = [row.alias for row in active]
            parents = [row.parent for row in active]
            slots = [row.state for row in active]
            for offset in range(self.executor.schedule.step_size):
                forward_batch = self.request.recurrent(
                    [stage + offset for stage in stages], tokens, aliases, parents, slots)
                work_rows += len(active)
                work_launches += 1
            post_indexes = [i for i, stage in enumerate(stages)
                            if stage + self.executor.schedule.step_size - 1 in self.request.endpoint_stages]
            for begin in range(0, len(post_indexes), post_cap):
                selected = post_indexes[begin:begin + post_cap]
                output = self.request.post(
                    forward_batch, selected,
                    [stages[i] + self.executor.schedule.step_size - 1 for i in selected],
                    [aliases[i] for i in selected], [parents[i] for i in selected], slots)
                prediction = output.next_token_logits.argmax(-1).clone()
                choices.extend((indexes[i], indexes[i] + 1, prediction[j:j + 1])
                               for j, i in enumerate(selected))
                post_rows += len(selected)
        self._phase("enqueue", time.perf_counter() - enqueue_started)
        snapshot_started = time.perf_counter()
        bank, injected = self.graph.recurrent_hidden_bank, self.graph.recurrent_injected_bank
        hidden = None if self.no_copy else [bank[row.state].clone() for row in rows]
        injected_rows = None if self.no_copy else [injected[row.state].clone() for row in rows]
        self.snapshot_copies += 0 if self.no_copy else 2 * len(rows)
        self._phase("snapshot", time.perf_counter() - snapshot_started)
        return hidden, injected_rows, choices, work_rows, work_launches, post_rows

    def _enqueue_private_decode(self, rows, starts, stops, *, asynchronous=False, dependencies=()):
        """Reserve on ordinary stream, execute on isolated private stream."""
        started = time.perf_counter()
        private = self.graph.raven_private_decode
        private.begin()
        plans = []
        work_rows = work_launches = post_rows = 0
        for batch in staircase_decode_batches(starts, stops, self.executor.schedule.step_size, private.max_width,
                                              private_decode_parent_indexes(rows)):
            indexes, stages = zip(*batch)
            active = [rows[index] for index in indexes]
            tokens = [row.logical.token for row in active]
            aliases, parents, slots = ([row.logical.branch if row.published else row.alias for row in active],
                                      [row.logical.parent_branch if row.published else row.parent for row in active],
                                      [row.logical.state if row.published else row.state for row in active])
            if private.fused_k:
                role_stages = tuple(tuple(stage + offset for stage in stages)
                                    for offset in range(self.executor.schedule.step_size))
                cursors = [self.manager.get_or_create_cursors("core", step, aliases, parents) for step in role_stages]
                plan = private.reserve_k(cursors, tokens, slots)
                plans.append(("core_k", tuple(indexes), role_stages, plan))
                self.private_ring_launches += 1
                work_rows += len(active) * self.executor.schedule.step_size
                work_launches += 1
            else:
                for offset in range(self.executor.schedule.step_size):
                    role_stages = [stage + offset for stage in stages]
                    cursors = self.manager.get_or_create_cursors("core", role_stages, aliases, parents)
                    plan = private.reserve("recurrent", cursors, tokens, slots)
                    plans.append(("core", tuple(indexes), tuple(role_stages), plan))
                    self.private_ring_launches += 1
                    work_rows += len(active)
                    work_launches += 1
            selected = [i for i, stage in enumerate(stages)
                        if stage + self.executor.schedule.step_size - 1 in self.request.endpoint_stages]
            post_cap = max(width for role, width in private.shapes if role == "post")
            for begin in range(0, len(selected), post_cap):
                subset = selected[begin:begin + post_cap]
                cursors = self.manager.get_or_create_cursors(
                    "post", [stages[i] + self.executor.schedule.step_size - 1 for i in subset],
                    [aliases[i] for i in subset], [parents[i] for i in subset])
                plan = private.reserve("post", cursors, [tokens[i] for i in subset], [slots[i] for i in subset])
                plans.append(("post", tuple(indexes[i] for i in subset), (), plan))
                self.private_ring_launches += bool(self.request.has_post_attention)
                post_rows += len(subset)
        ready, done = torch.cuda.Event(), torch.cuda.Event()
        ready.record(torch.cuda.current_stream(private.device))
        private.stream.wait_event(ready)
        for event in dependencies:
            private.stream.wait_event(event)
        job = {"rows": tuple(rows), "ready": ready, "done": done,
               "spans": [], "signatures": (), "started": None, "ended": None,
               "consumer_wait": None}
        choices = []
        with torch.cuda.stream(private.stream):
            if asynchronous and self.async_timing:
                job["started"], job["ended"] = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                job["started"].record(private.stream)
            for role, indexes, role_stages, plan in plans:
                output = private.replay_k(plan) if role == "core_k" else private.replay(plan)
                if asynchronous:
                    event = torch.cuda.Event()
                    event.record(private.stream)
                    # A fused graph conservatively marks every internal role
                    # ready at K completion; never promise an earlier KV write.
                    steps = role_stages if role == "core_k" else (role_stages,)
                    for step in steps:
                        for index, stage in zip(indexes, step):
                            row = rows[index]
                            branch = row.logical.branch if row.published else row.alias
                            self.role_ready_events[(branch, "core" if role == "core_k" else role, stage)] = event
                if role == "post":
                    prediction = output.next_token_logits.argmax(-1).clone()
                    choices.extend((index, index + 1, prediction[i:i + 1]) for i, index in enumerate(indexes))
            hidden = None if self.no_copy else [self.graph.recurrent_hidden_bank[row.state].clone() for row in rows]
            injected = None if self.no_copy else [self.graph.recurrent_injected_bank[row.state].clone() for row in rows]
            if job["ended"] is not None:
                job["ended"].record(private.stream)
            if asynchronous and choices:
                job["readout_indexes"] = tuple(index for index, _, _ in choices)
                job["readout_device"] = torch.cat([prediction.reshape(-1) for _, _, prediction in choices])
                job["readout_host"] = torch.empty_like(job["readout_device"], device="cpu", pin_memory=True)
                job["readout_host"].copy_(job["readout_device"], non_blocking=True)
                job["readout_identities"] = tuple(
                    self._readout_identity(rows[index]) for index in job["readout_indexes"])
            done.record(private.stream)
        if not asynchronous:
            torch.cuda.current_stream(private.device).wait_event(done)
        self.snapshot_copies += 0 if self.no_copy else 2 * len(rows)
        self._phase("enqueue", time.perf_counter() - started)
        work = hidden, injected, choices, work_rows, work_launches, post_rows
        if asynchronous:
            job["work"] = work  # Keep outputs / prediction slices until done.
            return job
        return work

    @staticmethod
    def _async_identity(row):
        lane = row.logical
        return (lane.branch, lane.parent_branch, lane.index, lane.token, lane.context,
                lane.stage, lane.state, row.state, row.alias, row.parent, row.published)

    @staticmethod
    def _readout_identity(row):
        lane = row.logical
        return lane.branch, lane.parent_branch, lane.index, lane.token, lane.context, lane.first_token

    def take_async_q2(self, lanes):
        """Consume compact q2 only at its birth boundary, never authorize final.

        q2 has already advanced the parent's hidden. Its alternative must be
        born before the next normal cycle; ignoring it would change LoopAhead's
        branch semantics. Pruned identities do not create replacement children.
        """
        if not getattr(self, "async_q2", False):
            return ()
        live = {lane.branch: lane for lane in lanes}
        result = []
        for job in self.async_readouts:
            selected = []
            for index, identity in zip(job["readout_indexes"], job["readout_identities"], strict=True):
                row = job["rows"][index]
                if live.get(row.logical.branch) is not row.logical:
                    self.async_counts["q2_stale"] += 1
                    selected.append(False)
                    continue
                if (self._readout_identity(row) != identity
                        or row.logical.stage <= self.executor.schedule.second_stage):
                    raise RuntimeError("async q2 identity / progress changed before birth")
                selected.append(True)
            if any(selected):
                if self.async_job is job:
                    self._consume_async()
                # This is the first CPU consumer of predictions, not a state
                # diagnostic wait. D2H is queued on the private producer stream.
                waited = time.perf_counter()
                job["done"].synchronize()
                self._phase("async_q2_wait", time.perf_counter() - waited)
                self.async_counts["q2_batches"] += 1
                for index, token, valid in zip(job["readout_indexes"], job["readout_host"].tolist(), selected, strict=True):
                    if not valid:
                        continue
                    row = job["rows"][index]
                    row.second_token = int(token) if int(token) != row.logical.first_token else None
                    row.logical.second_token = row.second_token
                    self.async_counts["q2_rows"] += 1
                    result.append(row.logical)
        self.async_readouts.clear()
        return tuple(result)

    def prepare_block_window(self, block_lane, lanes):
        """One safe K batch before full block selection, with private ownership.

        Only roles already complete on each physical parent are eligible. Do
        not guess future block-shadow KV or advance/publish on q1 agreement.
        The same final-parent publication/rejection protocol owns these rows.
        """
        block = block_lane.q1_block
        if not self.block_window or block is None or self.async_job is not None:
            return None
        tokens = tuple(node.token for node in block.nodes[1:])
        token = block.nodes[-1].prediction
        expected = block_lane.context + tokens + (token,)
        head = max((lane for lane in lanes if lane.index == block_lane.index + len(block.nodes)
                    and lane.token == token and lane.context == expected and lane.stage > 0
                    and lane.state is not None), key=lambda lane: lane.stage, default=None)
        if head is None:
            return None
        result = self.build(head, lanes)
        if not result.get("rows"):
            return result
        if self.launch_async_step(lanes, block_window=True, block_window_head=head.branch):
            self.async_window_cycle = self.executor.metrics["pipeline_cycles"]
            self.async_window_signature = (head.branch, head.index, head.token, head.context)
            self.async_counts["block_window_jobs"] += 1
            self.async_counts["block_window_rows"] += len(self.async_job["rows"])
            result.update(window_launched=True, branches=[row.logical.branch for row in self.async_job["rows"]],
                          enqueued_stops=[row.logical.stage for row in self.async_job["rows"]])
        else:
            result.update(window_launched=False)
        return result

    def authorize_block_window_extra(self, head):
        """Called only after full block selection and strict role-KV publication."""
        cycle = self.executor.metrics["pipeline_cycles"]
        row = self.rows.get(head.branch)
        if (getattr(self, "window_extra_k", False) and cycle == self.async_window_cycle
                and self.async_window_signature == (head.branch, head.index, head.token, head.context)
                and row is not None and row.published):
            self.async_window_committed_cycle = cycle

    def prepare_role_window(self, block_lane, pending, lanes):
        """Borrow the completed block-tail prefix, not its ownership or final.

        Planned mappings may be read early only behind their producer events.
        The block owns those slots until this private consumer is fenced.
        """
        cycle = self.executor.metrics["pipeline_cycles"]
        if (not getattr(self, "role_window", False) or cycle != self.async_window_cycle
                or cycle == self.async_window_extra_cycle or pending.lane_branch != block_lane.branch):
            return False
        head = next((lane for lane in lanes if
                     (lane.branch, lane.index, lane.token, lane.context) == self.async_window_signature), None)
        if head is None or head.branch not in self.rows:
            return False
        row = self.rows[head.branch]
        focus = self._critical_corridor(lanes, head.branch)
        if row.published or head.stage + self.executor.schedule.step_size > self._critical_goal(head.branch, focus):
            return False
        if head.stage + self.executor.schedule.step_size - 1 == self.executor.schedule.second_stage:
            # This head is the one logical lane rebased at block selection.
            # Do not create unused future cursors before deferring its q2.
            self.async_counts["role_window_skipped"] += 1
            return False
        expected = self.request.prefill_len + head.index
        sources = []
        node = self.manager._branch_nodes[row.alias]
        for stage in range(head.stage, head.stage + self.executor.schedule.step_size):
            record = next((record for record in pending.records if record[0:2] == ("core", stage)
                           and record[3] is not None), None)
            event = (pending.block_role_events or {}).get(("core", stage))
            target = node.core_cursors.get(stage)
            if (record is None or event is None or record[4] + len(record[5]) != expected
                    or record[3].seq_len != expected or (target is not None and target.owned_kv_slots)):
                self.async_counts["role_window_skipped"] += 1
                return False
            sources.append((stage, record[3], event))
        # Retire the first K producer without a CPU synchronization. Its state
        # bank and the new graph metadata remain independently stream-ordered.
        self._consume_async()
        for stage, source, _ in sources:
            target = node.core_cursors.get(stage)
            if target is None:
                target = self.manager._timeline_manager.fork(source)
                node.core_cursors[stage] = target
            target.seq_len = expected
            target.pending_parent_req_pool_idx = source.req_pool_idx
        if not self.launch_async_step(lanes, block_window=True, block_window_head=head.branch,
                                      role_window=tuple(event for _, _, event in sources)):
            raise RuntimeError("prepared role-window head failed to enqueue")
        pending.private_window_job = self.async_job
        span = getattr(pending, "role_window_span", None)
        if span is not None:
            self.async_job["spans"].append(("block", *span))
        self.async_counts["role_window_jobs"] += 1
        self.async_counts["role_window_rows"] += len(self.async_job["rows"])
        return True

    def before_block_kv_release(self, pending):
        job = getattr(pending, "private_window_job", None)
        if job is None:
            return
        if self.async_job is job:
            self._consume_async()
        else:
            torch.cuda.current_stream(self.graph.recurrent_hidden_bank.device).wait_event(job["done"])

    def _critical_corridor(self, lanes, head_branch):
        if getattr(self, "critical_policy", "all") == "all":
            return None
        live = {lane.branch: lane for lane in lanes}
        if head_branch is not None:
            head = live.get(head_branch)
        else:
            anchor = self.critical_anchor
            head = live.get(anchor[1]) if anchor is not None else None
            if head is not None and (head.index, head.branch, head.context) != anchor:
                head = None
        tracked = {branch for branch in self.async_goals if branch in live and branch in self.rows
                   and self.rows[branch].logical is live[branch]
                   and self.rows[branch].signature == (live[branch].index, live[branch].token, live[branch].context)}
        guards = (len(lanes) if self.critical_policy in ("wave", "budget") else self.critical_tail_guard)
        focus = (find_critical_corridor(lanes, head, tracked, self.executor.shallow_verify_min_tokens,
                                        guards) if head is not None else None)
        if focus is None:
            self.async_counts["critical_no_root"] += 1
        return focus  # No known block: retain the legacy birth/refill behavior.

    def _critical_goal(self, branch, focus):
        goal = self.async_goals.get(branch, 0)
        if focus is None or branch not in focus.branches:
            return goal
        return critical_goal_limit(goal, self.executor.schedule.stages,
                                   self.executor.schedule.step_size,
                                   getattr(self, "critical_headroom", 0))

    def _select_critical_batch(self, active, focus, mandatory_branch):
        if focus is None:
            return active
        path = (*focus.chain, *focus.guards) if self.critical_policy in ("wave", "budget") else focus.chain
        positions = {lane.branch: index for index, lane in enumerate(path)}
        starts = tuple(lane.stage for lane in path)
        candidates = [positions[row.logical.branch] for row in active if row.logical.branch in positions]
        stride = self.executor.schedule.step_size
        root_position = len(focus.chain) - 1
        base = ordinary_chain_finish(starts, self.executor.schedule.stages, stride)[root_position]
        extra_projection = {}
        if self.critical_policy in ("deadline", "horizon", "wave"):
            mandatory = ([positions[mandatory_branch]]
                         if mandatory_branch in positions and positions[mandatory_branch] in candidates else [])
            expensive = [index for index in candidates
                         if starts[index] + stride - 1 == self.executor.schedule.second_stage]
            if self.critical_policy == "wave":
                bonus_index = len(focus.chain) - 1 + len(focus.root.q1_block.nodes)
                # A finite known-chain forecast cannot see the next tree root
                # before its q1 birth. Protect the actual bonus and youngest
                # staged boundary now, not just their optimistic later ETA.
                protected = {bonus_index} if bonus_index < len(path) else set()
                if self.critical_tail_guard:
                    protected.update(range(max(bonus_index + 1, len(path) - self.critical_tail_guard), len(path)))
                mandatory = sorted(set(mandatory) | (protected & set(candidates)))
                chosen, before_projection, after_projection = minimal_wavefront_batch(
                    starts, [self._critical_goal(lane.branch, focus) for lane in path], candidates,
                    self.executor.schedule.stages, stride, self.cycles, len(focus.chain) - 1,
                    len(focus.root.q1_block.nodes), self.critical_tail_guard, mandatory, expensive)
                if getattr(self, "critical_keep_gap", False):
                    original = set(chosen)
                    chosen, deferred = close_wavefront_gap(starts, chosen, candidates,
                                                          self.executor.schedule.stages, stride)
                    self.async_counts["critical_gap_added_rows"] += len(set(chosen) - original)
                    self.async_counts["critical_gap_deferred"] += deferred
                    after_projection = wavefront_projection(
                        starts, [self._critical_goal(lane.branch, focus) for lane in path],
                        self.executor.schedule.stages, stride, self.cycles, len(focus.chain) - 1,
                        len(focus.root.q1_block.nodes), self.critical_tail_guard, chosen)
                base, after = before_projection[0], after_projection[0]
                extra_projection = {"bonus_finish_before": before_projection[1],
                                    "bonus_finish_after": after_projection[1],
                                    "tail_progress_before": list(before_projection[2]),
                                    "tail_progress_after": list(after_projection[2]),
                                    "protected_indices": [path[index].index for index in mandatory],
                                    "keep_gap": getattr(self, "critical_keep_gap", False)}
            elif self.critical_policy == "horizon":
                chosen, base, after = minimal_horizon_batch(
                    starts, [self._critical_goal(lane.branch, focus) for lane in focus.chain], candidates,
                    self.executor.schedule.stages, stride, self.cycles, mandatory, expensive)
            else:
                chosen, base, after = minimal_deadline_batch(
                    starts, candidates, self.executor.schedule.stages, stride, mandatory, expensive)
            chosen_branches = {path[index].branch for index in chosen}
            result = [row for row in active if row.logical.branch not in positions
                      or row.logical.branch in chosen_branches]
            self.async_counts["critical_slack_rows"] += len(active) - len(result)
        else:
            after = ordinary_chain_finish(tuple(start + (stride if index in candidates else 0)
                                                  for index, start in enumerate(starts)),
                                           self.executor.schedule.stages, stride)[root_position]
            result = active
        self.async_counts["critical_plans"] += 1
        self.async_counts["critical_selected_rows"] += len(result)
        self.async_counts["critical_predicted_gain"] += base - after
        self.async_counts["critical_gain_batches"] += after < base
        ledger = getattr(self.executor, "_block_ledger", None)
        if ledger is not None and focus.root.branch in ledger.rows:
            ledger.rows[focus.root.branch].setdefault("private_critical_plans", []).append({
                "cycle": self.executor.metrics["pipeline_cycles"], "policy": self.critical_policy,
                "root_index": focus.root.index, "chain_indices": [lane.index for lane in path],
                "starts": list(starts), "eligible_indices": [row.logical.index for row in active],
                "selected_indices": [row.logical.index for row in result],
                "root_finish_before": base, "root_finish_after": after,
                "mandatory_branch": mandatory_branch, "tail_guard": self.critical_tail_guard,
                "base_goals": [self.async_goals[lane.branch] for lane in path],
                "effective_goals": [self._critical_goal(lane.branch, focus) for lane in path],
                "headroom_batches": getattr(self, "critical_headroom", 0),
                "schedule_stages": self.executor.schedule.stages, "stride": stride,
                **extra_projection,
            })
        return result

    def launch_async_step(self, lanes, *, block_window=False, block_window_head=None, role_window=()):
        if not getattr(self, "async_k", False):
            return False
        self._collect_async()
        if self.async_job is not None:
            return False
        cycle = self.executor.metrics["pipeline_cycles"]
        extra = bool(role_window) or (not block_window and getattr(self, "window_extra_k", False)
                 and cycle == getattr(self, "async_window_committed_cycle", -1)
                 and cycle != getattr(self, "async_window_extra_cycle", -1))
        if cycle == self.async_last_cycle and not extra:
            return False
        live = {lane.branch: lane for lane in lanes}
        self.async_goals = {branch: goal for branch, goal in self.async_goals.items() if branch in live}
        priority_started = time.perf_counter() if getattr(self, "critical_policy", "all") != "all" else None
        focus = self._critical_corridor(lanes, block_window_head)
        if priority_started is not None:
            self._phase("critical_plan", time.perf_counter() - priority_started)
        corridor = focus.branches if focus is not None else None
        active = []
        q2_budget = self.executor.schedule.max_rows - len(lanes)
        # Total live rows alone do not bound the next exact-width pre graph.
        # Reserve room for the worst-case stage-zero q2 alternative too.
        pre_sizes = getattr(self.graph, "role_batch_sizes", {}).get("pre", (self.executor.schedule.max_rows,))
        pre_budget = max(pre_sizes) - sum(lane.stage == 0 for lane in lanes)
        stride = self.executor.schedule.step_size
        for branch, goal in self.async_goals.items():
            row = self.rows.get(branch)
            lane = live[branch]
            if focus is not None:
                goal = self._critical_goal(branch, focus)
            if row is None or lane.stage == 0 or lane.state is None or lane.stage + stride > goal:
                continue
            if corridor is not None and branch not in corridor:
                self.async_counts["critical_filtered_rows"] += 1
                continue
            parent = live.get(lane.parent_branch)
            shadow_head = bool(role_window) and branch == block_window_head
            if parent is not None and parent.stage < lane.stage + stride and not shadow_head:
                continue
            if lane.stage + stride - 1 == self.executor.schedule.second_stage:
                # Only the block's direct continuation is logically rebased
                # at block commit. Its q2 identity cannot survive that rebase.
                # Descendants retain their logical parents; their q2 readouts
                # use the existing next-cycle identity/pruning/birth protocol.
                rebased_readout = block_window and (block_window_head is None or branch == block_window_head)
                if rebased_readout or not getattr(self, "async_q2", False) or min(q2_budget, pre_budget) <= 0:
                    self.async_counts["q2_deferred"] += 1
                    continue
                q2_budget -= 1
                pre_budget -= 1
            if block_window and not shadow_head:
                physical_parent = lane.parent_branch if row.published else row.parent
                node = self.manager._branch_nodes.get(physical_parent)
                expected = self.request.prefill_len + lane.index
                if node is None or any(node.core_cursors.get(lane.stage + offset) is None
                                       or node.core_cursors[lane.stage + offset].seq_len != expected
                                       for offset in range(stride)):
                    self.async_counts["block_window_no_kv"] += 1
                    continue
            active.append(row)
        if focus is not None:
            # Retain the block-window head even when its short-term deadline
            # has slack: role-window shadow borrowing requires this consumer.
            if block_window_head is not None:
                active.sort(key=lambda row: row.logical.branch != block_window_head)
            active = active[:self.graph.raven_private_decode.max_width]
            priority_started = time.perf_counter()
            active = self._select_critical_batch(active, focus, block_window_head)
            self._phase("critical_plan", time.perf_counter() - priority_started)
        if not active:
            return False
        if role_window:
            active.sort(key=lambda row: row.logical.branch != block_window_head)
        active = active[:self.graph.raven_private_decode.max_width]
        starts = tuple(row.logical.stage for row in active)
        stops = tuple(start + stride for start in starts)
        options = {"dependencies": role_window} if role_window else {}
        job = self._enqueue_private_decode(active, starts, stops, asynchronous=True, **options)
        if job["work"][2] and not getattr(self, "async_q2", False):
            raise RuntimeError("async K batch unexpectedly crossed an endpoint")
        # CPU progress is provisional: state/KV consumers below must use the
        # GPU readiness event. This is NOT authorization to output these tokens.
        for row, stop in zip(active, stops, strict=True):
            row.logical.stage = stop
        job["signatures"] = tuple(self._async_identity(row) for row in active)
        self.async_job = job
        if job["work"][2]:
            self.async_readouts.append(job)
        self.async_last_cycle = cycle
        if extra:
            self.async_window_extra_cycle = cycle
            self.async_counts["block_window_extra_jobs"] += 1
        _, _, _, work_rows, launches, post_rows = job["work"]
        self.async_counts["jobs"] += 1
        self.async_counts["rows"] += len(active)
        self.core_rows += work_rows
        self.launches += launches
        self.advance_stages += sum(stop - start for start, stop in zip(starts, stops))
        self.executor.raven_block_target_core_rows += work_rows
        self.executor.raven_block_target_core_launches += launches
        self.executor.raven_block_target_post_rows += post_rows
        return True

    def before_state_use(self, branches):
        job = getattr(self, "async_job", None)
        if job is not None and set(branches) & {row.logical.branch for row in job["rows"]}:
            self._consume_async()

    def _consume_async(self):
        job = getattr(self, "async_job", None)
        if job is None:
            return
        if tuple(self._async_identity(row) for row in job["rows"]) != job["signatures"]:
            raise RuntimeError("async private K task identity changed before consumption")
        stream = torch.cuda.current_stream(self.graph.recurrent_hidden_bank.device)
        if self.async_timing:
            before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            before.record(stream)
            stream.wait_event(job["done"])
            after.record(stream)
            job["consumer_wait"] = before, after
        else:
            stream.wait_event(job["done"])
        self.async_counts["state_waits"] += 1
        self.async_counts["consumed"] += 1
        self.async_job = None
        self.async_retired.append(job)

    def wait_kv(self, role, stage, branches):
        if not getattr(self, "async_k", False):
            return
        stream = torch.cuda.current_stream(self.graph.recurrent_hidden_bank.device)
        events = {self.role_ready_events.get((branch, role, stage)) for branch in branches}
        for event in events - {None}:
            stream.wait_event(event)
            self.async_counts["kv_waits"] += 1

    def normal_span_start(self):
        if not getattr(self, "async_timing", False):
            return None
        jobs = [job for job in (self.async_job, *self.async_retired) if job is not None and not job["done"].query()]
        if not jobs:
            return None
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(self.graph.recurrent_hidden_bank.device))
        return jobs, event

    def normal_span_end(self, token, kind="ordinary"):
        if token is None:
            return
        jobs, start = token
        end = torch.cuda.Event(enable_timing=True)
        end.record(torch.cuda.current_stream(self.graph.recurrent_hidden_bank.device))
        for job in jobs:
            job["spans"].append((kind, start, end))

    def external_span(self, start, end):
        if not self.async_timing:
            return
        for job in (self.async_job, *self.async_retired):
            if job is not None:
                job["spans"].append(("tree", start, end))

    def independent_rows(self, branches, parents, stages):
        job = getattr(self, "async_job", None)
        if job is None:
            return tuple(range(len(branches)))
        states_inflight = {row.logical.branch if row.published else row.alias for row in job["rows"]}
        result = []
        for index, (branch, parent, stage) in enumerate(zip(branches, parents, stages, strict=True)):
            if branch in states_inflight:
                continue
            if any((parent, "core", stage + offset) in self.role_ready_events
                   and not self.role_ready_events[(parent, "core", stage + offset)].query()
                   for offset in range(self.executor.schedule.step_size)):
                continue
            result.append(index)
        return tuple(result)

    def _collect_async(self):
        pending = []
        for job in self.async_retired:
            if (not job["done"].query() or any(not end.query() for _, _, end in job["spans"])
                    or (job["consumer_wait"] is not None and not job["consumer_wait"][1].query())):
                pending.append(job)
                continue
            if job["started"] is not None:
                length = job["started"].elapsed_time(job["ended"])
                def overlap_for(kind=None):
                    intervals = sorted((max(0.0, job["started"].elapsed_time(start)),
                                        min(length, job["started"].elapsed_time(end)))
                                       for label, start, end in job["spans"] if kind is None or label == kind)
                    overlap, previous = 0.0, 0.0
                    for begin, end in intervals:
                        overlap += max(0.0, end - max(begin, previous))
                        previous = max(previous, end)
                    return overlap / 1000
                self.async_gpu_seconds += length / 1000
                self.async_overlap_seconds += overlap_for()
                self.async_overlap_normal_seconds += overlap_for("ordinary")
                self.async_overlap_tree_seconds += overlap_for("tree")
                self.async_overlap_block_seconds += overlap_for("block")
                if job["consumer_wait"] is not None:
                    self.async_consumer_wait_seconds += job["consumer_wait"][0].elapsed_time(job["consumer_wait"][1]) / 1000
        self.async_retired = pending
        self.role_ready_events = {key: event for key, event in self.role_ready_events.items() if not event.query()}

    def _snapshot(self, row: PrivateRow) -> PrivateLaneSnapshot:
        lane = row.logical
        node = self.manager._branch_nodes.get(row.alias)
        if node is None or row.published:
            raise RuntimeError("private task lost its unpublished physical branch")
        cursors = tuple((role, stage, cursor.req_pool_idx, cursor.seq_len,
                         cursor.pending_parent_req_pool_idx)
                        for role in ("pre", "core", "post")
                        for stage, cursor in sorted(getattr(node, role + "_cursors").items()))
        return PrivateLaneSnapshot(
            (lane.branch, lane.parent_branch, lane.index, lane.token, lane.context,
             lane.stage, lane.state, lane.first_token, row.alias, row.parent, row.state), cursors)

    def prepare(self, head: PipelineLane, following: Sequence[PipelineLane]):
        """Freeze and quarantine one generation; do not advance logical stages."""
        if os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_DECODE", "0") != "1":
            raise RuntimeError("private task lifecycle currently requires ordinary DECODE graphs")
        started = time.perf_counter()
        self.last_phases = {}
        plan = self._prepare_rows(head, following, started)
        if isinstance(plan, dict):
            return plan
        rows, starts, stops, _ = plan
        return self._prepare_task(rows, starts, stops, started)

    def _prepare_task(self, rows, starts, stops, started):
        self._check_idle()
        stream = torch.cuda.current_stream(self.graph.recurrent_hidden_bank.device)
        ready = torch.cuda.Event()
        ready.record(stream)
        self.task_serial += 1
        task = PrivateStaircaseTask(
            self.task_serial, tuple(rows), tuple(starts), tuple(stops),
            tuple(self._snapshot(row) for row in rows), started, stream.cuda_stream, ready)
        self.active_task = task
        for row in rows:
            row.pending_task = task.generation
        self.task_counts["prepared"] += 1
        return task

    def _check_task(self, task):
        if self.active_task is not task:
            raise RuntimeError("private task is not the active generation")

    def _task_stream(self, task):
        stream = torch.cuda.current_stream(self.graph.recurrent_hidden_bank.device)
        if stream.cuda_stream != task.producer_stream:
            raise RuntimeError("private DECODE graph buffers are not safe on a second stream")
        return stream

    def _validate_task(self, task, snapshots):
        try:
            valid = all(self.rows.get(row.logical.branch) is row
                        and row.pending_task == task.generation
                        and self._snapshot(row) == snapshot
                        for row, snapshot in zip(task.rows, snapshots, strict=True))
        except RuntimeError:
            valid = False
        if not valid:
            task.status = "failed"
            self.task_counts["stale"] += 1
            raise RuntimeError("stale private staircase identity / stage / KV cursor; discard without publication")

    def enqueue(self, task: PrivateStaircaseTask) -> None:
        """Submit without readback; shared graph buffers still allow ONE producer.

        A second CUDA stream is deliberately rejected until independent graph
        and BatchPool buffers exist. An event alone cannot make them reentrant.
        """
        self._check_task(task)
        if task.status != "prepared":
            raise RuntimeError("private task can only be enqueued once")
        stream = self._task_stream(task)
        self._validate_task(task, task.snapshots)
        stream.wait_event(task.ready)
        try:
            task.work = self._enqueue_decode(task.rows, task.starts, task.stops)
            task.enqueued_snapshots = tuple(self._snapshot(row) for row in task.rows)
            if self.compact_readback and task.work[2]:
                choices = task.work[2]
                task.packed_indexes = tuple(i for begin, end, _ in choices for i in range(begin, end))
                task.packed_device = torch.cat([prediction.reshape(-1) for _, _, prediction in choices])
                task.packed_host = torch.empty(task.packed_device.shape,
                                               dtype=task.packed_device.dtype, pin_memory=True)
                task.packed_host.copy_(task.packed_device, non_blocking=True)
            task.done = torch.cuda.Event()
            task.done.record(stream)
            task.status = "enqueued"
            self.task_counts["enqueued"] += 1
        except Exception:
            # Even partial graph submission may still reference aliases/slots.
            task.done = torch.cuda.Event()
            task.done.record(stream)
            task.status = "failed"
            raise

    def complete(self, task: PrivateStaircaseTask, *, wait: bool = False):
        """Poll or wait on this task's event, then install provisional progress."""
        if task.status in ("completed", "discarded"):
            return task.result
        self._check_task(task)
        self._task_stream(task)
        if task.status == "discard_pending":
            return self._complete_discard(task, wait=wait)
        if task.status != "enqueued":
            raise RuntimeError("only an enqueued private task can complete")
        if not wait and not task.done.query():
            return None
        # Logical inputs and the post-enqueue cursor topology must stay frozen.
        # Metadata is synchronous CPU state; validate before waiting/installation.
        self._validate_task(task, task.enqueued_snapshots)
        task.result = self._finish_build(
            task.rows, task.starts, task.stops, *task.work, task.started,
            ready_event=task.done, packed_host=task.packed_host, packed_indexes=task.packed_indexes)
        task.phases = dict(self.last_phases)
        task.status = "completed"
        self.task_counts["completed"] += 1
        self._release_task(task)
        if task.deferred_live is not None:
            self.retain(task.deferred_live)
            live = {lane.branch for lane in task.deferred_live}
            task.result["q2_crossed"] = [branch for branch in task.result["q2_crossed"] if branch in live]
        return task.result

    def _release_task(self, task):
        for row in task.rows:
            row.pending_task = None
        self.active_task = None
        # Graph outputs / pinned staging need only survive their completion event.
        task.work = task.packed_device = task.packed_host = None

    def discard(self, task: PrivateStaircaseTask, live_lanes: Sequence[PipelineLane], *, wait=False):
        """Cancel a fully pruned generation; defer KV reclamation until GPU done.

        In-place private hidden writes cannot be rolled back onto a live lane.
        Therefore discard requires every task row to have left the live frontier.
        """
        self._check_task(task)
        self._task_stream(task)
        if {row.logical.branch for row in task.rows} & {lane.branch for lane in live_lanes}:
            raise RuntimeError("cannot discard a private generation that still has live consumers")
        task.deferred_live = tuple(live_lanes)
        task.status = "discard_pending"
        return self._complete_discard(task, wait=wait)

    def _complete_discard(self, task, *, wait):
        event = task.done if task.done is not None else task.ready
        if not wait and not event.query():
            return None
        if wait:
            event.synchronize()
        task.result = {"rows": 0, "reason": "discarded", "generation": task.generation}
        task.status = "discarded"
        self.task_counts["discarded"] += 1
        self._release_task(task)
        self.retain(task.deferred_live or ())
        return task.result

    def _finish_build(self, rows, starts, stops, hidden, injected, choices,
                      work_rows, work_launches, post_rows, started, *, ready_event=None,
                      packed_host=None, packed_indexes=()):
        bank, injected_bank = self.graph.recurrent_hidden_bank, self.graph.recurrent_injected_bank
        # One readiness boundary for the complete private generation. No row
        # is published merely because its speculative q1 input matches.
        wait_started = time.perf_counter()
        if ready_event is None:
            torch.cuda.current_stream(bank.device).synchronize()
        else:
            ready_event.synchronize()
        self._phase("wait", time.perf_counter() - wait_started)
        read_started = time.perf_counter()
        if packed_host is not None:
            readings = ((rows[index], token) for index, token in
                        zip(packed_indexes, packed_host.tolist(), strict=True))
            self.readback_batches += 1
        else:
            readings = ((row, token) for begin, end, prediction in choices
                        for row, token in zip(rows[begin:end], prediction.tolist(), strict=True))
        for row, token in readings:
            row.second_token = int(token) if int(token) != row.logical.first_token else None
        self._phase("readback", time.perf_counter() - read_started)
        install_started = time.perf_counter()
        if hidden is not None:
            for row, value, inj in zip(rows, hidden, injected, strict=True):
                bank[row.state].copy_(value)
                injected_bank[row.state].copy_(inj)
            self.writeback_copies += 2 * len(rows)
        for row, stop in zip(rows, stops, strict=True):
            row.logical.stage, row.logical.state = stop, row.state
            row.logical.second_token = row.second_token
        self._phase("install", time.perf_counter() - install_started)
        self.builds += 1
        self.core_rows += work_rows
        self.launches += work_launches
        self.advance_stages += sum(stop - start for start, stop in zip(starts, stops))
        self.max_rows = max(self.max_rows, len(rows))
        elapsed = time.perf_counter() - started
        self.build_seconds += elapsed
        self.executor.raven_block_target_core_rows += work_rows
        self.executor.raven_block_target_core_launches += work_launches
        self.executor.raven_block_target_post_rows += post_rows
        return {"starts": list(starts), "stops": list(stops), "rows": len(rows),
                "core_rows": work_rows, "core_launches": work_launches,
                "host_seconds": elapsed, "branches": [row.logical.branch for row in rows],
                "host_phases": dict(self.last_phases),
                "q2_crossed": [row.logical.branch for row, start, stop in zip(rows, starts, stops)
                               if self.executor.schedule.second_stage is not None
                               and start <= self.executor.schedule.second_stage < stop]}

    def metrics(self):
        if self.async_k:
            self._collect_async()
        return {"raven_private_staircase_" + key: value for key, value in {
            "builds": self.builds, "promotions": self.promotions,
            "rejections": self.rejections, "core_rows": self.core_rows,
            "launches": self.launches, "advance_stages": self.advance_stages,
            "max_rows": self.max_rows, "build_seconds": self.build_seconds,
            "q1_births": self.q1_births,
            "snapshot_copies": self.snapshot_copies, "writeback_copies": self.writeback_copies,
            **{"tasks_" + key: value for key, value in self.task_counts.items()},
            "readback_batches": self.readback_batches,
            **{"async_" + key: value for key, value in self.async_counts.items()},
            "async_gpu_seconds": self.async_gpu_seconds,
            "async_overlap_seconds": self.async_overlap_seconds,
            "async_consumer_wait_seconds": self.async_consumer_wait_seconds,
            "async_overlap_normal_seconds": self.async_overlap_normal_seconds,
            "async_overlap_tree_seconds": self.async_overlap_tree_seconds,
            "async_overlap_block_seconds": self.async_overlap_block_seconds,
            "async_normal_extra_launches": self.async_normal_extra_launches,
            "private_ring_launches": self.private_ring_launches,
            **{key + "_host_seconds": value for key, value in self.phase_seconds.items()},
        }.items()}

    def retain(self, lanes: Sequence[PipelineLane]):
        protected = set()
        if getattr(self, "async_k", False):
            live_ids = {lane.branch for lane in lanes}
            if self.async_job is not None and not live_ids.intersection(row.logical.branch for row in self.async_job["rows"]):
                # All task rows rejected: retire their resources even when no
                # surviving state consumer will ever insert a fence.
                self._consume_async()
            if not lanes:
                # Request close / pool reset is an explicit lifetime boundary,
                # unlike hot-path consumption (which only inserts GPU waits).
                self._consume_async()
                for job in self.async_retired:
                    job["done"].synchronize()
                    for _, _, end in job["spans"]:
                        end.synchronize()
                    if job["consumer_wait"] is not None:
                        job["consumer_wait"][1].synchronize()
                self.async_readouts.clear()
            self._collect_async()
            for job in (self.async_job, *self.async_retired):
                if job is not None:
                    protected.update(row.logical.branch for row in job["rows"])
            for job in self.async_readouts:
                protected.update(row.logical.branch for row in job["rows"])
            live_async = {lane.branch for lane in lanes}
            self.async_goals = {branch: goal for branch, goal in self.async_goals.items() if branch in live_async}
        task = getattr(self, "active_task", None)
        if task is not None:
            # No borrowed slot, public source slot or private hidden slot is
            # reclaimed while a graph or async D2H may still reference it.
            task.deferred_live = tuple(lanes)
            if not {row.logical.branch for row in task.rows} & {lane.branch for lane in lanes}:
                self.discard(task, lanes)
            return self.holds()
        live = {lane.branch for lane in lanes}
        for branch, row in reversed(tuple(self.rows.items())):
            if branch in protected or (branch in live and (not row.published or branch in getattr(self, "async_goals", {}))):
                continue
            node = self.manager._branch_nodes.get(row.alias)
            if node is not None and node.child_count:
                continue
            if not row.published and node is not None:
                for key, borrowed in row.borrowed.items():
                    role, stage = key
                    source = getattr(node, f"{role}_cursors").get(stage)
                    target = row.original_cursors[key]
                    if source is not None:
                        for slot in borrowed:
                            if slot in source.owned_kv_slots:
                                source.owned_kv_slots.remove(slot)
                                target.owned_kv_slots.append(slot)
                self.rejections += 1
            if node is not None:
                self.manager.discard_branches((row.alias,))
            del self.rows[branch]
        return self.holds()

    def holds(self) -> tuple[PipelineLane, ...]:
        result = []
        for row in self.rows.values():
            for branch, parent in ((row.alias, row.parent),
                                   (row.logical.branch, row.logical.parent_branch)):
                if branch in self.manager._branch_nodes:
                    result.append(PipelineLane(stage=0, index=0, token=0, branch=branch, parent_branch=parent))
        return tuple(result)

    def state_slots(self):
        for row in self.rows.values():
            if row.state is not None:
                yield row.state
            if row.original_state is not None:
                yield row.original_state

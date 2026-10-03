"""CPU-only priority hints; never authorize tokens or bypass KV dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


def critical_goal_limit(goal: int, stages: int, stride: int, extra_batches: int) -> int:
    """Non-cumulative computational headroom; private final remains forbidden.

    This changes only eligibility. Real parent stage, per-role KV readiness,
    q2 capacity, job quotas and final publication must still be checked by the
    caller. It is deliberately computed from the stored rolling goal, never
    written back to that goal on every launch.
    """
    if (stages <= 0 or stride <= 0 or stages % stride or extra_batches < 0
            or not 0 <= goal < stages or goal % stride):
        raise ValueError("invalid critical headroom")
    return min(stages - stride, goal + extra_batches * stride)


@dataclass(frozen=True)
class CriticalCorridor:
    chain: tuple[Any, ...]
    guards: tuple[Any, ...] = ()

    @property
    def root(self):
        return self.chain[-1]

    @property
    def branches(self):
        return {lane.branch for lane in (*self.chain, *self.guards)}


def find_critical_corridor(lanes: Sequence[Any], head: Any, tracked: set[int],
                           minimum_width: int, tail_guard: int = 0) -> CriticalCorridor | None:
    """Select the nearest actual block root with exact contiguous ancestry.

    Matching token/index alone is insufficient. A q2 sibling or an unrelated
    same-token cache must not inherit another branch's priority corridor.
    ``head`` can be a final-authorized frontier or the separately validated
    block-window continuation. This chooses *computation*, not publication.
    """
    if minimum_width < 2 or tail_guard < 0:
        raise ValueError("invalid critical corridor width/guard")
    live = {lane.branch: lane for lane in lanes}
    if live.get(head.branch) is not head or head.branch not in tracked:
        return None
    roots = sorted((lane for lane in lanes if lane.branch in tracked
                    and lane.index >= head.index and lane.q1_block is not None
                    and len(lane.q1_block.nodes) >= minimum_width
                    and lane.stage > 0 and lane.state is not None),
                   key=lambda lane: (lane.index, -lane.stage))
    for root in roots:
        path = [root]
        while path[-1] is not head:
            child = path[-1]
            parent = live.get(child.parent_branch)
            if (parent is None or parent.branch not in tracked or parent.stage <= 0
                    or parent.state is None or parent.index + 1 != child.index
                    or child.context != parent.context + (child.token,)):
                break
            path.append(parent)
        if path[-1] is not head:
            continue
        chain = tuple(reversed(path))
        guards, parent = [], root
        for _ in range(tail_guard):
            children = [lane for lane in lanes if lane.branch in tracked
                        and lane.parent_branch == parent.branch and lane.index == parent.index + 1
                        and lane.context == parent.context + (lane.token,)
                        and lane.stage > 0 and lane.state is not None]
            if not children:
                break
            parent = max(children, key=lambda lane: lane.stage)
            guards.append(parent)
        return CriticalCorridor(chain, tuple(guards))
    return None


def ordinary_chain_finish(starts: Sequence[int], stages: int, stride: int) -> tuple[int, ...]:
    """Optimistic ordinary-wavefront final deadlines for a matching chain.

    A child needs the parent's same-role KV from an earlier DECODE batch.
    Hence T[i] = max(remaining core batches[i], T[i-1] + 1), NOT merely its
    own remaining batches. Initial prefix is assumed ready, q2 matches q1,
    and no new private work is assumed after this candidate batch. These are
    priority estimates, not proof of GPU time or accepted token identities.
    """
    if stages <= 0 or stride <= 0 or stages % stride:
        raise ValueError("invalid critical schedule")
    result = []
    for start in starts:
        if not 0 <= start < stages or start % stride:
            raise ValueError("critical stage must be live and K-aligned")
        remaining = (stages - start) // stride
        result.append(max(remaining, result[-1] + 1 if result else 0))
    return tuple(result)


def minimal_deadline_batch(starts: Sequence[int], eligible: Sequence[int], stages: int,
                           stride: int, mandatory: Sequence[int] = (),
                           expensive: Sequence[int] = ()) -> tuple[tuple[int, ...], int, int]:
    """Remove rows while preserving the all-eligible root's projected deadline.

    All candidates must already pass the real launch checks. The final batch
    is never advanced here; core final/readout still belongs to ordinary final.
    Deletion is greedy, not a globally optimal future multi-cycle controller.
    Prefer removing q2 readouts, then young downstream rows on equivalent ties.
    """
    base = ordinary_chain_finish(starts, stages, stride)
    if not base:
        return (), 0, 0
    selected = set(eligible)
    forced = set(mandatory)
    if (any(not 0 <= index < len(starts) for index in selected)
            or not forced.issubset(selected)
            or any(starts[index] + stride > stages - stride for index in selected)):
        raise ValueError("invalid critical candidates or final-stage boost")

    def finish(mask):
        return ordinary_chain_finish(tuple(start + (stride if index in mask else 0)
                                           for index, start in enumerate(starts)), stages, stride)[-1]

    best = finish(selected)
    costly = set(expensive)
    for index in sorted(selected - forced, key=lambda index: (index in costly, index), reverse=True):
        trial = selected - {index}
        if finish(trial) <= best:
            selected = trial
    return tuple(sorted(selected)), base[-1], finish(selected)


def accelerated_root_finish(starts: Sequence[int], goals: Sequence[int], stages: int,
                             stride: int, budget_cycles: int,
                             current_batch: Sequence[int] = ()) -> int:
    """Forecast the selected chain with future ordinary + private K batches.

    Unlike ordinary_chain_finish, this anticipates a lagging root catching its
    parents: an ancestor that looks slack *now* can become a bottleneck after
    future boosts. Rebase goals only when an ordinary parent reaches final.
    Assume q1/final match and sufficient q2 capacity; do not model GPU costs,
    unknown future tree roots, or additional block-window batches.
    """
    ordinary_chain_finish(starts, stages, stride)  # Validate the schedule.
    if len(starts) != len(goals) or not starts or budget_cycles < 1:
        raise ValueError("invalid accelerated forecast")
    if any(not 0 <= goal < stages or goal % stride for goal in goals):
        raise ValueError("invalid accelerated goal")
    progress, limits = list(starts), list(goals)
    for index in set(current_batch):
        if (not 0 <= index < len(progress) or progress[index] + stride > limits[index]
                or progress[index] + stride > stages - stride
                or (index > 0 and starts[index - 1] < starts[index] + stride)):
            raise ValueError("invalid accelerated current batch")
        progress[index] += stride
    frontier = 0
    for cycle in range(1, stages // stride + len(starts) + 2):
        old = progress[:]
        for index, stage in enumerate(old):
            if stage < stages and (index == 0 or old[index - 1] >= stage + stride):
                progress[index] += stride
        if progress[-1] == stages:
            return cycle
        head = next(index for index, stage in enumerate(progress) if stage < stages)
        if head != frontier:
            ceiling = stages - stride
            for index in range(head, len(progress)):
                target = max(progress[index], min(progress[index] + budget_cycles * stride, ceiling))
                limits[index] = max(limits[index], target)
                ceiling = target - stride
            frontier = head
        ready = [index for index, stage in enumerate(progress) if stage + stride <= limits[index]
                 and stage + stride <= stages - stride
                 and (index == 0 or progress[index - 1] >= stage + stride)]
        for index in ready:
            progress[index] += stride
    raise RuntimeError("critical forecast did not finish")


def minimal_horizon_batch(starts: Sequence[int], goals: Sequence[int], eligible: Sequence[int],
                          stages: int, stride: int, budget_cycles: int,
                          mandatory: Sequence[int] = (), expensive: Sequence[int] = ()):
    selected, forced = set(eligible), set(mandatory)
    if not forced.issubset(selected):
        raise ValueError("mandatory horizon rows are not eligible")
    memo = {}
    def finish(mask):
        key = tuple(sorted(mask))
        if key not in memo:
            memo[key] = accelerated_root_finish(starts, goals, stages, stride, budget_cycles, key)
        return memo[key]
    base, best = finish(()), finish(selected)
    costly = set(expensive)
    for index in sorted(selected - forced, key=lambda index: (index in costly, index), reverse=True):
        trial = selected - {index}
        if finish(trial) <= best:
            selected = trial
    return tuple(sorted(selected)), base, finish(selected)


def wavefront_projection(starts: Sequence[int], goals: Sequence[int], stages: int, stride: int,
                          budget_cycles: int, root: int, block_width: int, tail_guard: int,
                          current_batch: Sequence[int] = ()) -> tuple[int, int, tuple[int, ...]]:
    """Forecast root + bonus deadlines AND refill progress at block selection.

    On the assumed fully matching path, the block consumes its own suffix;
    advancing those rows has no independent publication-cycle benefit. The
    existing post-block lanes, especially the youngest cached-q1 boundary,
    must still keep their lead. All results are optimistic scheduling hints.
    """
    ordinary_chain_finish(starts, stages, stride)
    if (len(starts) != len(goals) or budget_cycles < 1 or tail_guard < 0
            or not 0 <= root < len(starts) or block_width < 2):
        raise ValueError("invalid wavefront projection")
    progress, limits = list(starts), list(goals)
    bonus = root + block_width
    for index in set(current_batch):
        if (not 0 <= index < len(progress) or progress[index] + stride > limits[index]
                or progress[index] + stride > stages - stride
                or (index > 0 and starts[index - 1] < starts[index] + stride)):
            raise ValueError("invalid wavefront candidate")
        progress[index] += stride
    frontier, root_cycle, suffix_progress = 0, None, ()
    for cycle in range(1, stages // stride + len(starts) + 2):
        old = progress[:]
        for index, stage in enumerate(old):
            if stage < stages and (index == 0 or old[index - 1] >= stage + stride):
                progress[index] += stride
        root_selected = root_cycle is None and progress[root] == stages
        if root_selected:
            root_cycle = cycle
            for index in range(root + 1, min(bonus, len(progress))):
                progress[index] = stages  # Assume final block acceptance, not a real write.
        if root_cycle is not None and (bonus >= len(progress) or progress[bonus] == stages):
            return root_cycle, cycle, suffix_progress
        head = next(index for index, stage in enumerate(progress) if stage < stages)
        if head != frontier:
            ceiling = stages - stride
            for index in range(head, len(progress)):
                target = max(progress[index], min(progress[index] + budget_cycles * stride, ceiling))
                limits[index] = max(limits[index], target)
                ceiling = target - stride
            frontier = head
        ready = [index for index, stage in enumerate(progress) if stage + stride <= limits[index]
                 and stage + stride <= stages - stride
                 and (index == 0 or progress[index - 1] >= stage + stride)]
        for index in ready:
            progress[index] += stride
        if root_selected:
            # Preserve the replenishment boundary, not the soon-to-be-consumed
            # body. Bonus has its own deadline; youngest guards keep q1 births.
            begin = max(bonus + 1, len(progress) - tail_guard)
            suffix_progress = tuple(progress[begin:]) if tail_guard else ()
    raise RuntimeError("wavefront projection did not finish")


def minimal_wavefront_batch(starts, goals, eligible, stages, stride, budget_cycles,
                            root, block_width, tail_guard, mandatory=(), expensive=()):
    selected, forced = set(eligible), set(mandatory)
    if not forced.issubset(selected):
        raise ValueError("mandatory wavefront rows are not eligible")
    memo = {}
    def project(mask):
        key = tuple(sorted(mask))
        if key not in memo:
            memo[key] = wavefront_projection(starts, goals, stages, stride, budget_cycles,
                                             root, block_width, tail_guard, key)
        return memo[key]
    base, best = project(()), project(selected)
    costly = set(expensive)
    for index in sorted(selected - forced, key=lambda index: (index in costly, index), reverse=True):
        trial = selected - {index}
        candidate = project(trial)
        if (candidate[0] <= best[0] and candidate[1] <= best[1]
                and all(stage >= wanted for stage, wanted in zip(candidate[2], best[2], strict=True))):
            selected = trial
    return tuple(sorted(selected)), base, project(selected)


def close_wavefront_gap(starts: Sequence[int], selected: Sequence[int], eligible: Sequence[int],
                        stages: int, stride: int) -> tuple[tuple[int, ...], int]:
    """Back-propagate a consumer's next-cycle K-gap demand to real producers.

    A valid private step can still catch its live parent, blocking the next
    ordinary DECODE. Add the eligible producer's K step too, recursively.
    Parents already at S-K are an unavoidable final boundary, not candidates
    for private final. If a needed producer is ineligible, defer the consumer;
    never bypass q2 capacity, static goals, or a physical-KV launch check.
    Input rows are the exact contiguous corridor, not arbitrary batch neighbors.
    """
    ordinary_chain_finish(starts, stages, stride)
    candidates = set(eligible)
    if not set(selected).issubset(candidates):
        raise ValueError("gap closure requires eligible consumers")
    result, deferred = set(), 0
    for seed in selected:
        required, current = {seed}, seed
        while current > 0:
            parent = current - 1
            if starts[parent] > starts[current] + stride or starts[parent] == stages - stride:
                break
            if parent not in candidates or starts[parent] < starts[current] + stride:
                required = None
                break
            required.add(parent)
            current = parent
        if required is None:
            deferred += 1
        else:
            result.update(required)
    return tuple(sorted(result)), deferred

"""One outstanding bonus replay; immutable identity, no speculative commit.

The q1 graph arena is leased until consumption/cancellation. The owner lane
pins its role KV, but only an exact stage-zero descendant may use the result.
"""
from dataclasses import dataclass
from dataclasses import replace
from .ordinary_causal import causal_stage_ready


def bonus_q2_join_eligible(lane, lanes, parents, schedule, maximum_accept):
    """Pure planning: test the prospective q1-complete row before any wait.

    Missing same-stage ancestors cannot be made ready by waiting for q1.
    Reserve room for the whole bounded bonus path and its normal q1 child.
    Actual hidden/KV are installed only after the private result completes.
    """
    reserve = min(8, schedule.max_rows // 4)
    if len(lanes) + reserve + maximum_accept >= schedule.max_rows:
        return False
    if any(row is not lane and row.stage == 0 and row.prefetched_q1 is not None for row in lanes):
        return False
    if any(row.parent_branch == lane.branch for row in lanes):
        return False
    candidate = replace(lane, stage=schedule.proposal_stage + 1, state=-1)
    by_branch = {row.branch: row for row in lanes}
    by_branch[lane.branch] = candidate
    return causal_stage_ready(candidate, by_branch, parents, schedule.proposal_stage)


def bonus_work_totals(tree_calls, tree_rows, tree_model_seconds, counts):
    """Normalize appended and separately consumed bonus accounting.

    Existing q1 counters include appended rows but a deferred replay has its
    own call and event span. Never add that same replay twice. Discarded work
    is real GPU work even though it never becomes a survival cohort.
    """
    main_calls = tree_calls - counts.get('bonus_deferred_consumed', 0)
    main_model = tree_model_seconds - counts.get('bonus_deferred_consumed_model_seconds', 0.)
    return dict(q1_tree_main_calls=main_calls,
        q1_total_forward_passes=main_calls + counts.get('bonus_probe_calls', 0),
        q1_total_target_rows=tree_rows + counts.get('bonus_deferred_discarded_rows', 0),
        q1_main_model_event_seconds=main_model,
        q1_total_model_event_seconds=main_model + counts.get('bonus_probe_model_seconds', 0.))


@dataclass
class DeferredQ1Bonus:
    owner: object
    pending: object
    index: int
    context: tuple[int, ...]
    launch_cycle: int

    def match(self, lanes, parents):
        matches = []
        for lane in lanes:
            if (lane.stage != 0 or lane.state is not None
                    or lane.prefetched_q1 is not None or lane.index != self.index
                    or tuple(lane.context) != self.context
                    or lane.token != self.context[-1]):
                continue
            branch, seen = lane.parent_branch, set()
            while branch is not None and branch not in seen:
                if branch == self.owner.branch:
                    matches.append(lane)
                    break
                seen.add(branch)
                branch = parents.get(branch)
        if len(matches) > 1:
            raise RuntimeError('multiple consumers of one private q1 bonus')
        return matches[0] if matches else None

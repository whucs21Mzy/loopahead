"""CPU-only q2-conflict parking policy for the ordinary causal wavefront.

q2 is a scheduling hint, never final authorization. We can temporarily park
q1 descendants when an observed parent q2 disagrees, retaining all state
and KV. Direct children are protected by default; an explicit experiment
may include them. Final still selects a branch
normally; parked rows resume rather than being reset or committed early.
"""
from dataclasses import dataclass

from .ordinary_causal import causal_stage_ready


@dataclass(frozen=True)
class ConflictParkingPlan:
    candidate_branches: frozenset
    would_hold_branches: frozenset
    held_branches: frozenset
    dependency_branches: frozenset


@dataclass
class _Exposure:
    parent_branch: int
    parent_index: int
    parent_context: tuple
    q1_token: int
    lane_branch: int
    lane_index: int
    lane_context: tuple
    events: int = 0
    core_rows: int = 0
    actual_events: int = 0
    actual_core_rows: int = 0


def _branch_ids(items):
    """Accept branch IDs or lane objects for original held/suspended inputs."""
    return {int(getattr(item, 'branch', item)) for item in items}


class OrdinaryConflictParking:
    """Plan and audit parking without tensor reads, mutation or GPU work.

    Call plan with the entire current frontier and the *original* causally held
    rows. Its result contains only newly held rows, including dependency closure.
    Root integration can repartition original runnable rows using held_branches.
    ``early`` releases before the trigger parent's final cycle; ``until_final``
    includes that cycle. Both stop once the parent commits/prunes.

    Settlement counts parent-final q1-selected/rejected exposures, not proof
    that each deep token itself will commit. A selected branch's lost lead is a
    possible cost; a later descendant can still fail its own final verification.
    """

    def __init__(self, stages, step_size, proposal_stage, second_stage, *,
                 mode='shadow', hold_mode='early', maximum_receipts=4096, include_births=False,
                 include_direct=False):
        if (stages < 1 or step_size < 1 or stages % step_size
                or not 0 <= proposal_stage < stages
                or (second_stage is not None and not proposal_stage < second_stage < stages - 1)):
            raise ValueError('invalid conflict parking schedule')
        if mode not in ('shadow', 'park_deep'):
            raise ValueError('conflict mode must be shadow or park_deep')
        if hold_mode not in ('early', 'until_final'):
            raise ValueError('conflict hold mode must be early or until_final')
        if maximum_receipts < 1:
            raise ValueError('conflict receipt capacity must be positive')
        self.stages, self.step_size = stages, step_size
        self.proposal_stage, self.second_stage = proposal_stage, second_stage
        self.mode, self.hold_mode = mode, hold_mode
        self.include_births = bool(include_births)
        self.include_direct = bool(include_direct)
        self.maximum_receipts = maximum_receipts
        self.active = {}
        self.counts = dict(plans=0, conflict_parents=0, candidate_rows=0,
            would_hold_rows=0, would_hold_core_rows=0, dependency_rows=0,
            held_rows=0, held_core_rows=0, invalid_identity_rows=0,
            final_cycle_released_parents=0, settled_q1_selected_rows=0,
            settled_q1_selected_core_rows=0, settled_q1_rejected_rows=0,
            settled_q1_rejected_core_rows=0, settled_ancestor_pruned_rows=0,
            settled_ancestor_pruned_core_rows=0, settled_actual_q1_selected_rows=0,
            settled_actual_q1_rejected_rows=0, settled_actual_ancestor_pruned_rows=0,
            censored_rows=0, censored_core_rows=0, censored_actual_rows=0,
            capacity_evicted_rows=0, capacity_evicted_core_rows=0,
            capacity_evicted_actual_rows=0, peak_receipts=0)
        self.counts.update(would_hold_birth_rows=0, held_birth_rows=0,
            would_hold_pending_tree_roots=0, held_pending_tree_roots=0)
        self._last_cycle = None
        self._last_plan = None

    @staticmethod
    def _ancestry(lane, by_branch, parents):
        """Return exact logical (child,parent) edges, rejecting inconsistent IDs."""
        edges, seen, child = [], {lane.branch}, lane
        if not lane.context or lane.context[-1] != lane.token:
            return None
        while True:
            if child.branch not in parents:
                return None
            branch = parents[child.branch]
            if branch is None:
                # Logical pruning roots the selected live branch at None;
                # parent_branch intentionally retains its old physical KV
                # lineage. That ancestor is committed and absent from the
                # frontier, not a contradictory live speculative dependency.
                if child.parent_branch in by_branch:
                    return None
                break
            if child.parent_branch != branch or branch in seen:
                return None
            seen.add(branch)
            parent = by_branch.get(branch)
            if parent is None:
                break  # Already committed prefix, not speculative evidence.
            if (child.index != parent.index + 1
                    or not parent.context or parent.context[-1] != parent.token
                    or not child.context or child.context[-1] != child.token
                    or child.context != parent.context + (child.token,)):
                return None
            edges.append((child, parent))
            child = parent
        return edges

    def plan(self, lanes, parents, *, cycle, already_held=(), suspended=()):
        """Return new policy holds; no currently blocked row is counted twice.

        A cycle can be planned only once, to keep opportunity accounting tied
        to actual K batches. All frontier branch IDs must be unique.
        """
        if self._last_cycle is not None and cycle <= self._last_cycle:
            raise ValueError('conflict parking cycles must strictly increase')
        self._last_cycle = cycle
        self.counts['plans'] += 1
        lanes = tuple(lanes)
        by_branch = {lane.branch: lane for lane in lanes}
        if len(by_branch) != len(lanes):
            raise ValueError('duplicate conflict frontier branch')
        old_held = _branch_ids(already_held) | _branch_ids(suspended)
        if not old_held.issubset(by_branch):
            raise ValueError('held conflict branch is absent from frontier')
        # Most cycles have no distinct q2 proposal. Do not walk/copy full
        # contexts merely to return an empty scheduling decision. This scan
        # is only an exclusion fast path: every actual trigger below still
        # passes causal readiness and full ancestry validation.
        possible = (self.second_stage is not None and any(
            parent.branch not in old_held and parent.state is not None
            and self.second_stage < parent.stage < self.stages
            and parent.first_token is not None and parent.second_token is not None
            and parent.first_token != parent.second_token for parent in lanes))
        if not possible:
            self._last_plan = ConflictParkingPlan(frozenset(), frozenset(), frozenset(), frozenset())
            return self._last_plan
        valid_edges = {}
        for lane in lanes:
            edges = self._ancestry(lane, by_branch, parents)
            if edges is None:
                self.counts['invalid_identity_rows'] += 1
            else:
                valid_edges[lane.branch] = edges
        base_ready = {lane.branch for lane in lanes if lane.branch not in old_held
            and lane.branch in valid_edges
            and causal_stage_ready(lane, by_branch, parents, self.proposal_stage, old_held)}
        triggers = {}
        if self.second_stage is not None:
            for parent in lanes:
                if (parent.branch not in base_ready or parent.state is None
                        or not self.second_stage < parent.stage < self.stages
                        or parent.first_token is None or parent.second_token is None
                        or parent.first_token == parent.second_token):
                    continue
                self.counts['conflict_parents'] += 1
                if self.hold_mode == 'early' and parent.stage + self.step_size >= self.stages:
                    self.counts['final_cycle_released_parents'] += 1
                    continue
                triggers[parent.branch] = parent
        candidate_owner = {}
        for lane in lanes:
            birth = (self.include_births and lane.stage == 0
                     and self.proposal_stage == self.step_size - 1)
            if (lane.branch not in base_ready or (lane.state is None and not birth)
                    or not (self.proposal_stage < lane.stage < self.stages or birth)
                    or getattr(lane, 'prefetched_q1', None) is not None):
                continue
            edges = valid_edges[lane.branch]
            # Default: choose the nearest conflict with an intervening lane.
            # Explicit direct mode also holds its q1 child, never its q2 child.
            for distance, (child, parent) in enumerate(edges, start=1):
                if (distance >= (1 if self.include_direct else 2) and parent.branch in triggers
                        and child.token == parent.first_token
                        and child.origin_stage == self.proposal_stage):
                    candidate_owner[lane.branch] = parent
                    break
        candidates = set(candidate_owner)
        would_hold = set(candidates)
        # Equal-stage dependencies must not run against a parked producer's
        # unwritten KV. Lower-stage rows may still use already-completed roles.
        while True:
            extra = {branch for branch in base_ready - would_hold
                if not causal_stage_ready(by_branch[branch], by_branch, parents,
                    self.proposal_stage, old_held | would_hold)}
            if not extra:
                break
            for branch in extra:
                edges = valid_edges.get(branch)
                if edges is None:
                    # Invalid identities are a caller correctness issue, not
                    # grounds to manufacture a reusable/parked state receipt.
                    raise RuntimeError('conflict dependency has invalid ancestry')
                owner = next((candidate_owner[parent.branch] for _, parent in edges
                              if parent.branch in candidate_owner), None)
                if owner is None:
                    raise RuntimeError('conflict dependency has no parked producer')
                candidate_owner[branch] = owner
            would_hold.update(extra)
        dependency = would_hold - candidates
        # At least a highest ancestor continues. If future policy changes
        # violate this, fail before the caller changes its runnable partition.
        if base_ready and not base_ready - would_hold:
            raise RuntimeError('conflict parking would deadlock the wavefront')
        actual = would_hold if self.mode == 'park_deep' else set()
        core_work = {branch: self.step_size if getattr(by_branch[branch], 'prefetched_q1', None) is None
                     else 0 for branch in would_hold}
        self.counts['candidate_rows'] += len(candidates)
        self.counts['dependency_rows'] += len(dependency)
        self.counts['would_hold_rows'] += len(would_hold)
        self.counts['would_hold_core_rows'] += sum(core_work.values())
        self.counts['held_rows'] += len(actual)
        self.counts['held_core_rows'] += sum(core_work[branch] for branch in actual)
        self.counts['would_hold_birth_rows'] += sum(by_branch[b].stage == 0 for b in would_hold)
        self.counts['held_birth_rows'] += sum(by_branch[b].stage == 0 for b in actual)
        self.counts['would_hold_pending_tree_roots'] += sum(bool(by_branch[b].pending_q1_tree_max_accept) for b in would_hold)
        self.counts['held_pending_tree_roots'] += sum(bool(by_branch[b].pending_q1_tree_max_accept) for b in actual)
        for branch in sorted(would_hold):
            lane, parent = by_branch[branch], candidate_owner[branch]
            key = (parent.branch, lane.branch)
            receipt = self.active.get(key)
            identity = (parent.index, tuple(parent.context), int(parent.first_token),
                        lane.index, tuple(lane.context))
            if receipt is None:
                receipt = _Exposure(parent.branch, *identity[:3], lane.branch, *identity[3:])
                self.active[key] = receipt
            elif identity != (receipt.parent_index, receipt.parent_context, receipt.q1_token,
                              receipt.lane_index, receipt.lane_context):
                raise RuntimeError('conflict receipt identity changed')
            receipt.events += 1
            receipt.core_rows += core_work[branch]
            receipt.actual_events += branch in actual
            receipt.actual_core_rows += core_work[branch] * (branch in actual)
        while len(self.active) > self.maximum_receipts:
            self._discard(next(iter(self.active)), 'capacity_evicted')
        self.counts['peak_receipts'] = max(self.counts['peak_receipts'], len(self.active))
        self._last_plan = ConflictParkingPlan(frozenset(candidates), frozenset(would_hold),
                                             frozenset(actual), frozenset(dependency))
        return self._last_plan

    def settle(self, parent, final_token, *, cycle=None):
        """Settle only from ordered final commits, never speculative readouts."""
        actual = tuple(parent.context) + (int(final_token),)
        for key, receipt in tuple(self.active.items()):
            reason = None
            if parent.branch == receipt.parent_branch:
                if (parent.index != receipt.parent_index
                        or tuple(parent.context) != receipt.parent_context):
                    raise RuntimeError('conflict final parent identity changed')
                reason = 'q1_selected' if int(final_token) == receipt.q1_token else 'q1_rejected'
            elif parent.index < receipt.parent_index:
                # A committed earlier ancestor may invalidate the trigger
                # before it ever receives its own ordered final decision.
                common = min(len(actual), len(receipt.parent_context))
                if actual[:common] != receipt.parent_context[:common]:
                    reason = 'ancestor_pruned'
            if reason is not None:
                self.counts['settled_' + reason + '_rows'] += receipt.events
                self.counts['settled_' + reason + '_core_rows'] += receipt.core_rows
                self.counts['settled_actual_' + reason + '_rows'] += receipt.actual_events
                del self.active[key]

    def _discard(self, key, reason):
        receipt = self.active.pop(key)
        self.counts[reason + '_rows'] += receipt.events
        self.counts[reason + '_core_rows'] += receipt.core_rows
        self.counts[reason + '_actual_rows'] += receipt.actual_events

    def retain(self, lanes):
        """Bound receipts when cleanup prunes branches; missing is censored.

        Call settle before retain so known final rejection is classified as
        such. Missing branches without an ordered decision are not successes.
        """
        live = _branch_ids(lanes)
        for key, receipt in tuple(self.active.items()):
            if receipt.parent_branch not in live or receipt.lane_branch not in live:
                self._discard(key, 'censored')

    def close(self):
        self.retain(())

    def metrics(self):
        values = dict(self.counts)
        values['pending_receipts'] = len(self.active)
        values['pending_rows'] = sum(row.events for row in self.active.values())
        values['pending_core_rows'] = sum(row.core_rows for row in self.active.values())
        return {'ordinary_conflict_' + key: value for key, value in values.items()}

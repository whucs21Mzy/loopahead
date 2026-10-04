"""Bounded early correction rows in the ordinary causal wavefront.

The extra input comes from an actual own-context q1 top-k readout. It runs
all normal roles, not a private verifier. The default keeps dormant leaves;
an optional bounded span prewarms their actual own-context q1 continuation.
Neither variant authorizes a token before the ordinary ordered FINAL.
"""
from collections import Counter
from dataclasses import replace

from .ordinary_prewarm import CriticalPrewarm
from .ordinary_rejection import RejectionAccounting


def resolve_ordinary_repair_mode(configured, *, supported):
    """Default on only for compatible Raven causal trees; explicit off wins."""
    mode = configured if configured is not None else ('top2_critical' if supported else 'off')
    if mode not in ('off', 'top2', 'shadow', 'top2_q2_gate', 'top2_critical', 'block_critical'):
        raise ValueError('ordinary repair mode must be off/top2/shadow/top2_q2_gate/top2_critical/block_critical')
    if mode != 'off' and not supported:
        raise ValueError('ordinary repair requires greedy Raven causal q1 trees and existing top-k; no private/block/patch')
    return mode


def ordinary_repair_defaults(mode, *, second_loop, max_leaves=4):
    """Measured selective policy defaults; explicit runtime overrides win."""
    return (min(2, max_leaves), .10 if second_loop is None else .025) if (
        mode in ('top2_critical', 'block_critical')) else (1, .05)


def ordinary_repair_lifecycle_defaults(mode, *, stages, step_size, second_loop, span):
    """Enable the measured q2=24 strategy, not untested loop schedules."""
    return ('keep', 'spare') if (mode == 'top2_critical' and
        (stages, step_size, second_loop) == (32, 8, 24) and span >= 2) else ('off', 'off')


def matching_child(parent, token, rows):
    return [row for row in rows if row.parent_branch == parent.branch
            and row.index == parent.index + 1 and row.token == token
            and row.context == parent.context + (token,)]


class OrdinaryRepairPolicy:
    def __init__(self, *, step_size, max_leaves=4, mode='top2', span=1,
                 stages=None, second_loop=None, min_gain=0.05, continuation='off',
                 early_successors='off', boundary='off', boundary_q2_support=0,
                 boundary_tail='off'):
        if (step_size < 1 or max_leaves < 1 or span < 1 or span > max_leaves
                or mode not in ('top2', 'shadow', 'top2_q2_gate', 'top2_critical')):
            raise ValueError('invalid ordinary repair policy')
        self.step, self.maximum, self.mode, self.span = step_size, max_leaves, mode, span
        if early_successors not in ('off', 'spare', 'tails'):
            raise ValueError('early successors must be off/spare/tails')
        if early_successors != 'off' and (mode != 'top2_critical'
                or second_loop is None or stages is None or span < 2):
            raise ValueError('early successors require critical q2 repair and span >= 2')
        self.early_successors = early_successors
        # Parked inputs own real state/KV but consume no new ordinary core.
        # Bound that extra storage too; this is NOT eight active repair rows.
        self.resident_maximum = max_leaves * (2 if early_successors != 'off' else 1)
        self.counts = Counter()
        self.receipts = {}
        self.q2_tokens = {}
        self.critical = None
        self._plans, self._offered_plans, self._admitted_plans = {}, {}, {}
        self._parents_stage = {}
        self.rejection = RejectionAccounting(stages) if stages is not None else None
        self.wavefront = None
        self.boundary = None
        if boundary_tail not in ('off', 'spare', 'first', 'chain') or (
                boundary_tail != 'off' and boundary not in ('aligned', 'both')):
            raise ValueError('boundary tail requires aligned/both and off/spare/first/chain')
        if boundary_tail == 'chain' and span < 3:
            raise ValueError('boundary tail chain requires span >= 3 within the same active cap')
        self.boundary_tail = boundary_tail
        self._boundary_tail_plans, self._boundary_tail_offers = set(), set()
        self._boundary_tail_receipts = {}
        if boundary_q2_support not in (0,2,4) or (boundary_q2_support and boundary not in ('aligned','both')):
            raise ValueError('boundary q2 support requires aligned/both and width 0/2/4')
        if boundary != 'off':
            if mode != 'top2_critical' or early_successors == 'off' or continuation == 'off':
                raise ValueError('repair boundary requires critical repair, parking and retained wavefront')
            from .repair_boundary import RepairBoundary
            self.boundary = RepairBoundary(boundary,q2_support=boundary_q2_support)
        if continuation != 'off':
            if second_loop is None or stages is None:
                raise ValueError('repair continuation requires q2 and total loop count')
            from .repair_wavefront import RepairWavefront
            self.wavefront = RepairWavefront(continuation)
        if mode == 'top2_critical':
            if stages is None:
                raise ValueError('critical repair requires total loop count')
            self.critical = CriticalPrewarm(stages=stages, step_size=step_size,
                second_loop=second_loop, counts=self.counts, q2_tokens=self.q2_tokens,
                min_gain=min_gain)

    def candidates(self, rows, committed):
        if self.critical is not None:
            return self._critical_candidates(rows, committed)
        # Earlier full-prefix inputs receive the bounded leaf budget first.
        return sorted((row for row in rows if row.stage == self.step
            and row.first_token is not None and not row.q1_repair_parked
            and ((not row.q1_repair_dormant and row.branch not in self.receipts)
                 or (row.q1_repair_dormant and row.branch in self.receipts
                     and row.q1_repair_depth + 1 < self.span))
            and not row.q1_repair_offered and row.index >= committed),
            key=lambda row: (row.index, not row.q1_repair_dormant, row.branch))

    def _critical_candidates(self, rows, committed):
        self._plans = {}
        self._boundary_tail_plans.clear()
        self._parents_stage = {row.branch: row.stage for row in rows}
        for row in rows:
            continuation = row.q1_repair_dormant and row.branch in self.receipts
            if (row.stage < self.step or row.stage >= self.critical.stages
                    or row.first_token is None or row.q1_repair_parked
                    or row.q1_repair_offered or row.index < committed
                    or (continuation and row.q1_repair_depth + 1 >= self.span)
                    or (not continuation and (row.q1_repair_dormant
                                              or row.branch in self.receipts))):
                continue
            token = row.first_token if continuation else self.critical.alternate(row)
            if self.boundary is not None:
                if not self.boundary.eligible(row, continuation=continuation, committed=committed):
                    self.boundary.counts['frontier_skipped'] += 1
                    continue
                self.boundary.counts['frontier_candidates'] += 1
            self.counts['critical_evaluations'] += 1
            if token is None:
                row.q1_repair_offered = True
                self.counts['missing_top2'] += 1
                continue
            preserved = self.boundary is not None and row.branch in self.boundary.preserved
            chain = (self.boundary_tail == 'chain' and continuation
                     and self.boundary.aligned_ancestor(row, rows, step=self.step))
            plan = (self.critical.estimate(row, token, rows, allow_dormant_q2=True)
                    if chain else self.critical.estimate(row, token, rows))
            ready_tail = (chain or (self.boundary_tail != 'off' and continuation
                          and preserved and row.q1_repair_computed_causal
                          and row.state is not None))
            eligible_tail = ready_tail and plan.lead >= 1 and plan.reason in ('', 'risk')
            if eligible_tail:
                # Preserve a *real own-q1* continuation's K-cycle head start.
                # The legacy risk prior for q2-unselected heads can otherwise
                # block their tails until FINAL, undoing aligned preservation.
                # Relax only the heuristic risk gate: existing dependency,
                # exact-child, lead, span and active-row caps still apply.
                self._boundary_tail_plans.add(row.branch)
                if plan.reason == 'risk':
                    self.counts['boundary_tail_risk_relaxed'] += 1
                    plan = replace(plan, reason='')
            if plan.reason:
                self.counts['critical_' + plan.reason + '_skips'] += 1
                # A known existing exact successor needs no extra row. Other
                # failures may become eligible after real q2/ancestor progress;
                # keep the CPU receipt rather than issuing a speculative graph.
                if plan.reason == 'already_live':
                    row.q1_repair_offered = True
                continue
            self._plans[row.branch] = plan
        return sorted((row for row in rows if row.branch in self._plans),
            key=lambda row: (row.branch not in self._boundary_tail_plans
                             if self.boundary_tail in ('first', 'chain') else False,
                             not row.q1_repair_dormant if self.early_successors == 'tails' else False,
                             -self._plans[row.branch].gain, row.index,
                             not row.q1_repair_dormant, row.branch))

    def offer(self, parent, rows):
        if self.critical is not None:
            plan = self._plans.get(parent.branch)
            if plan is None or matching_child(parent, plan.token, rows):
                return None
            self.counts['offers'] += 1
            dormant = [row for row in rows if row.q1_repair_dormant]
            if (sum(not row.q1_repair_parked for row in dormant) >= self.maximum
                    if self.early_successors != 'off' else len(dormant) >= self.maximum):
                self.counts['capacity_skips'] += 1
                return None
            if len(dormant) >= self.resident_maximum:
                self.counts['early_resident_capacity_skips'] += 1
                return None
            # No static root/tail reservation: a low-yield tail may not evict
            # a critical correction root. Both compete on the same gain score.
            parent.q1_repair_offered = True
            self.counts['q1_rows'] += 1
            self._offered_plans[parent.branch] = plan
            if parent.branch in self._boundary_tail_plans:
                self._boundary_tail_offers.add(parent.branch)
                self.counts['boundary_tail_offers'] += 1
            return plan.token
        parent.q1_repair_offered = True
        self.counts['q1_rows'] += 1
        # A continuation is an actual readout from this speculative prefix,
        # never an automaton guess or a borrowed parent's hidden state.
        continuation = parent.q1_repair_dormant
        if continuation:
            if parent.branch not in self.receipts or parent.q1_repair_depth + 1 >= self.span:
                return None
            candidates = (parent.first_token,)
        else:
            # top-k may contain duplicates or use a different first item from
            # the actual prediction. Never infer the argmax from topk[0].
            candidates = tuple(dict.fromkeys(int(t) for t in parent.q1_topk[:2]
                                            if int(t) != parent.first_token))
        if not candidates:
            self.counts['missing_top2'] += 1
            return None
        token = candidates[0]
        if matching_child(parent, token, rows):
            self.counts['already_live'] += 1
            return None
        self.counts['offers'] += 1
        if self.mode == 'shadow':
            return None
        if sum(row.q1_repair_dormant for row in rows) >= self.maximum:
            self.counts['capacity_skips'] += 1
            return None
        if (not continuation and self.span > 1 and sum(
                row.q1_repair_dormant and row.q1_repair_depth == 0 for row in rows)
                >= max(1, self.maximum // self.span)):
            # Reserve the SAME total ordinary-row budget for narrow tails,
            # rather than spending all of it on disconnected top-2 roots.
            self.counts['root_reserve_skips'] += 1
            return None
        return token

    def born(self, lane):
        self.receipts[lane.branch] = (lane.index, lane.token, lane.context)
        if lane.parent_branch in self._boundary_tail_offers:
            self._boundary_tail_offers.remove(lane.parent_branch)
            self._boundary_tail_receipts[lane.branch] = self.receipts[lane.branch]
            self.counts['boundary_tail_births'] += 1
        self.counts['births'] += 1
        self.counts['continuation_births' if lane.q1_repair_depth else 'root_births'] += 1
        plan = self._offered_plans.pop(lane.parent_branch, None)
        if plan is not None:
            self._admitted_plans[lane.branch] = plan
            self.counts['critical_births'] += 1
            self.counts['critical_late_births'] += int(
                self._parents_stage.get(lane.parent_branch, self.step) > self.step)
            self.counts['critical_estimated_lead_cycles'] += plan.lead
            self.counts['critical_estimated_gain_milli'] += round(1000 * plan.gain)
            self.counts['critical_estimated_survival_milli'] += round(1000 * plan.risk)
        if self.early_successors != 'off' and lane.q1_repair_depth:
            self.counts['early_tail_births'] += 1

    def observe_q2(self, parent, token, rows, *, completed_stages=None):
        self.q2_tokens[parent.branch] = int(token)
        if self.early_successors != 'off':
            self._park_q2_rejected_subtrees(parent, token, rows, completed_stages=completed_stages)
            return
        if self.mode != 'top2_q2_gate':
            return
        # q2 is NOT final authority: preserve a mismatching leaf's q1 state
        # and role KV for a possible final reversal. Only pause extra core.
        for row in rows:
            if row.parent_branch == parent.branch and row.q1_repair_dormant:
                if row.index != parent.index+1 or row.context != parent.context+(row.token,):
                    raise RuntimeError('ordinary repair q2 gate prefix changed')
                if row.token != token and not row.q1_repair_parked:
                    row.q1_repair_parked = True
                    self.counts['q2_parked'] += 1

    def _park_q2_rejected_subtrees(self, parent, token, rows, *, completed_stages=None):
        """Suspend unmatched speculative work, never discard FINAL fallback."""
        by_branch = {row.branch: row for row in rows}
        rejected = {row.branch for row in rows if row.q1_repair_dormant
            and row.parent_branch == parent.branch and row.token != token
            and not (self.boundary is not None and self.boundary.keep_aligned(
                parent, row, stages=self.critical.stages,
                completed_stage=None if completed_stages is None else completed_stages.get(row.branch)))}
        for row in rows:
            if not row.q1_repair_dormant or row.q1_repair_parked:
                continue
            current, visited = row, set()
            while current is not None:
                if current.branch in visited:
                    raise RuntimeError('ordinary repair parking ancestry cycle')
                visited.add(current.branch)
                identity = self.receipts.get(current.branch)
                if current.q1_repair_dormant and identity != (
                        current.index, current.token, current.context):
                    raise RuntimeError('ordinary repair parked input identity changed')
                owner = by_branch.get(current.parent_branch)
                if owner is not None and (current.index != owner.index + 1
                        or current.context != owner.context + (current.token,)):
                    raise RuntimeError('ordinary repair parking prefix changed')
                if current.branch in rejected:
                    row.q1_repair_parked = True
                    self.counts['q2_parked'] += 1
                    self.counts['early_subtree_parked'] += 1
                    break
                current = owner

    def observe_ordinary_budget(self, rows):
        if self.early_successors == 'off':
            return
        dormant = [row for row in rows if row.q1_repair_dormant]
        active = sum(not row.q1_repair_parked for row in dormant)
        if active > self.maximum or len(dormant) > self.resident_maximum:
            raise RuntimeError('ordinary early successor budget exceeded')
        self.counts['early_active_peak'] = max(self.counts['early_active_peak'], active)
        self.counts['early_resident_peak'] = max(self.counts['early_resident_peak'], len(dormant))

    def reuse(self, parent, token, rows, *, kind, cycle):
        choices = [row for row in matching_child(parent, token, rows)
                   if row.q1_repair_dormant]
        if not choices:
            return None
        chosen = max(choices, key=lambda row: (row.stage, row.state is not None,
                                              -row.branch))
        if self.receipts.get(chosen.branch) != (chosen.index, chosen.token, chosen.context):
            raise RuntimeError('ordinary repair changed full input identity')
        chosen.q1_repair_dormant = False
        self.counts[kind + '_revived'] += int(chosen.q1_repair_parked)
        chosen.q1_repair_parked = False
        if self.wavefront is not None:
            self.wavefront.selected(parent, chosen, kind=kind)
        self.counts[kind + '_reused'] += 1
        self.counts[kind + '_stage_' + str(chosen.stage)] += 1
        if self.early_successors != 'off' and chosen.q1_repair_depth:
            self.counts['early_tail_' + kind + '_reused'] += 1
            self.counts['early_tail_' + kind + '_stage_' + str(chosen.stage)] += 1
        return chosen

    def committed(self, lane, token=None, *, cycle=None):
        tail = self._boundary_tail_receipts.pop(lane.branch, None)
        if tail is not None:
            if tail != (lane.index, lane.token, lane.context):
                raise RuntimeError('boundary tail identity changed before FINAL')
            self.counts['boundary_tail_final_used'] += 1
        if self.boundary is not None and token is not None:
            self.boundary.committed(lane, token)
        if self.wavefront is not None:
            self.wavefront.committed(lane)
        if self.rejection is not None:
            self.rejection.committed(lane, cycle)
        q2 = self.q2_tokens.pop(lane.branch, None)
        if token is not None:
            self.counts['canonical_positions'] += 1
            q1_match = lane.first_token == token
            self.counts['canonical_q1_compared'] += int(lane.first_token is not None)
            self.counts['canonical_q1_matched'] += int(q1_match)
            if q2 is not None:
                self.counts['canonical_q2_compared'] += 1
                self.counts['canonical_q2_matched'] += int(q2 == token)
                self.counts['canonical_q2_corrections'] += int(not q1_match and q2 == token)
                self.counts['canonical_both_missed'] += int(not q1_match and q2 != token)
                if q2 != lane.first_token and lane.first_token is not None:
                    self.counts['canonical_q2_disagreed'] += 1
                    self.counts['canonical_q2_disagree_q1_matched'] += int(q1_match)
            top2 = CriticalPrewarm.alternate(lane)
            if top2 is not None:
                self.counts['canonical_top2_compared'] += 1
                self.counts['canonical_top2_matched'] += int(top2 == token)
                if q2 is not None and q2 != top2:
                    condition = 'q2_agreed' if q2 == lane.first_token else 'q2_other'
                    self.counts['canonical_top2_' + condition + '_compared'] += 1
                    self.counts['canonical_top2_' + condition + '_matched'] += int(top2 == token)
        receipt = self.receipts.pop(lane.branch, None)
        if receipt is not None:
            if receipt != (lane.index, lane.token, lane.context):
                raise RuntimeError('ordinary repair receipt changed before FINAL')
            self.counts['final_used'] += 1
            self.counts['continuation_final_used' if lane.q1_repair_depth else 'root_final_used'] += 1
            if self.early_successors != 'off' and lane.q1_repair_depth:
                self.counts['early_tail_final_used'] += 1
            plan = self._admitted_plans.pop(lane.branch, None)
            if plan is not None:
                self.counts['critical_final_used'] += 1
                self.counts['critical_used_estimated_lead_cycles'] += plan.lead

    def retain(self, rows):
        if self.boundary is not None:
            self.boundary.retain(rows)
        if self.wavefront is not None:
            self.wavefront.retain(rows)
        if self.rejection is not None:
            self.rejection.retain(rows)
        alive = {row.branch for row in rows}
        for branch in tuple(self.receipts):
            if branch not in alive:
                del self.receipts[branch]
                if self._boundary_tail_receipts.pop(branch, None) is not None:
                    self.counts['boundary_tail_pruned'] += 1
                self.counts['pruned_or_unconsumed'] += 1
                self._admitted_plans.pop(branch, None)
        # Keep dictionary identity: the estimator holds this existing readout
        # map by reference and must see real q2 changes across cycles.
        for branch in tuple(self.q2_tokens):
            if branch not in alive:
                del self.q2_tokens[branch]
        if not rows:
            self._plans.clear()
            self._parents_stage.clear()
            self._offered_plans.clear()
            self._boundary_tail_plans.clear()
            self._boundary_tail_offers.clear()

    def metrics(self):
        required = ('q1_rows', 'offers', 'births', 'capacity_skips', 'already_live',
            'missing_top2', 'q2_reused', 'final_reused', 'final_used',
            'pruned_or_unconsumed', 'dormant_core_rows', 'q2_parked',
            'parked_row_cycles', 'final_revived', 'q2_revived',
            'root_births', 'continuation_births', 'root_reserve_skips',
            'root_final_used', 'continuation_final_used',
            'canonical_positions', 'canonical_q1_compared', 'canonical_q1_matched',
            'canonical_q2_compared', 'canonical_q2_matched',
            'canonical_q2_corrections', 'canonical_both_missed',
            'canonical_top2_compared', 'canonical_top2_matched',
            'canonical_q2_disagreed', 'canonical_q2_disagree_q1_matched',
            'critical_evaluations', 'critical_births', 'critical_late_births',
            'critical_risk_skips', 'critical_no_lead_skips',
            'critical_dependency_skips', 'critical_prefix_skips',
            'critical_already_live_skips', 'critical_owner_missing_skips',
            'critical_estimated_lead_cycles', 'critical_estimated_gain_milli',
            'critical_estimated_survival_milli', 'critical_final_used',
            'critical_used_estimated_lead_cycles', 'early_tail_births', 'early_tail_final_used',
            'early_subtree_parked', 'early_resident_capacity_skips', 'early_active_peak',
            'early_resident_peak', 'early_tail_readout_reused')
        values = {**dict.fromkeys(required, 0), **self.counts}
        return {**{'ordinary_repair_' + k: v for k, v in values.items()},
                **(self.boundary.metrics() if self.boundary is not None else {}),
                **(self.rejection.metrics() if self.rejection is not None else {}),
                **(self.wavefront.metrics() if self.wavefront is not None else {}),
                'ordinary_repair_unsettled': len(self.receipts),
                'ordinary_repair_q2_unsettled': len(self.q2_tokens),
                'ordinary_repair_critical_unsettled': len(self._admitted_plans),
                'ordinary_repair_boundary_tail_pending': len(self._boundary_tail_receipts)}

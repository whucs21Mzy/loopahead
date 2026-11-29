"""Rejection-cost-aware, bounded alternatives in normal causal batches.

Correcting an early block token can discard several already-advanced rows.
This policy competes real own-context top-2/top-3 heads and narrow readout
tails on one row budget. The cost multiplier is a scheduling proxy, NOT a
promise to recover discarded work or permission to skip any final/KV role.
"""
from dataclasses import dataclass
from math import isfinite

from .ordinary_prewarm import CriticalPrewarm
from .ordinary_rejection import q1_suffix_cost
from .ordinary_repair import OrdinaryRepairPolicy, matching_child


def alternatives(parent, rank_limit):
    return tuple(t for t in dict.fromkeys(int(t) for t in parent.q1_topk)
                 if t >= 0 and t != parent.first_token)[:rank_limit - 1]


def candidate_rank(parent, token):
    if token == parent.first_token:
        return 1
    options = alternatives(parent, 3)
    return options.index(token) + 2 if token in options else 0


class BlockPrewarm(CriticalPrewarm):
    def token_risk(self, parent, token):
        q2 = self.q2.get(parent.branch)
        if q2 == token or token == parent.first_token:
            return super().token_risk(parent, token)
        rank = candidate_rank(parent, token)
        if rank not in (2, 3):
            return .005
        key = 'block_rank_' + str(rank)
        if q2 is not None:
            key += '_q2_agreed' if q2 == parent.first_token else '_q2_other'
            prior = .01 if rank == 2 else .005
        else:
            prior = .08 if rank == 2 else .025
        return self._rate(key + '_matched', key + '_compared', prior)


@dataclass(frozen=True)
class BlockRepairCandidate:
    parent: object
    plan: object
    rank: int
    lost_rows: int
    lost_iterations: int
    score: float
    continuation: bool


class BlockRepairPolicy(OrdinaryRepairPolicy):
    def __init__(self, *, step_size, stages, second_loop, max_leaves=4, span=2,
                 min_gain=.025, rank_limit=3, loss_weight=1., continuation='off'):
        if (rank_limit not in (2, 3) or not isfinite(loss_weight) or loss_weight < 0
                or not isfinite(min_gain) or min_gain < 0):
            raise ValueError('block repair requires rank 2/3 and finite nonnegative cost/gain')
        super().__init__(step_size=step_size, stages=stages, second_loop=second_loop,
            max_leaves=max_leaves, span=span, min_gain=min_gain, mode='top2_critical',
            continuation=continuation)
        self.mode = 'block_critical'
        self.critical = BlockPrewarm(stages=stages, step_size=step_size,
            second_loop=second_loop, counts=self.counts, q2_tokens=self.q2_tokens,
            min_gain=0.)
        self.min_gain, self.rank_limit, self.loss_weight = min_gain, rank_limit, loss_weight
        self.offered_tokens, self._offered_meta, self._block_admitted = {}, {}, {}

    def candidates(self, rows, committed):
        self._parents_stage = {row.branch: row.stage for row in rows}
        candidates = []
        for parent in rows:
            continuation = parent.q1_repair_dormant and parent.branch in self.receipts
            if (parent.stage < self.step or parent.stage >= self.critical.stages
                    or parent.first_token is None or parent.q1_repair_parked
                    or parent.index < committed
                    or (continuation and parent.q1_repair_depth + 1 >= self.span)
                    or (not continuation and (parent.q1_repair_dormant
                                               or parent.branch in self.receipts))):
                continue
            tokens = (parent.first_token,) if continuation else alternatives(parent, self.rank_limit)
            loss_rows, loss_steps = q1_suffix_cost(parent, rows, self.critical.stages)
            # Cap influence: a long speculative path must not justify an
            # arbitrarily unlikely branch. All new rows still start at stage0.
            multiplier = 1 + self.loss_weight * min(3., loss_steps / self.critical.stages)
            done = self.offered_tokens.get(parent.branch, ())
            for token in tokens:
                if token in done:
                    continue
                self.counts['critical_evaluations'] += 1
                plan = self.critical.estimate(parent, token, rows)
                if plan.reason:
                    self.counts['critical_' + plan.reason + '_skips'] += 1
                    if plan.reason == 'already_live':
                        self.offered_tokens.setdefault(parent.branch, set()).add(token)
                    continue
                score = plan.gain * multiplier
                if score < self.min_gain:
                    self.counts['critical_risk_skips'] += 1
                    continue
                candidates.append(BlockRepairCandidate(parent, plan,
                    candidate_rank(parent, token), loss_rows, loss_steps, score, continuation))
        return sorted(candidates, key=lambda c: (-c.score, -c.plan.gain,
            c.parent.index, c.continuation, c.rank, c.parent.branch))

    def offer(self, candidate, rows):
        parent, plan = candidate.parent, candidate.plan
        if (plan.token in self.offered_tokens.get(parent.branch, ())
                or matching_child(parent, plan.token, rows)):
            return None
        self.counts['offers'] += 1
        if sum(row.q1_repair_dormant for row in rows) >= self.maximum:
            self.counts['capacity_skips'] += 1
            return None
        self.offered_tokens.setdefault(parent.branch, set()).add(plan.token)
        self.counts['q1_rows'] += 1
        self._offered_plans[parent.branch] = plan
        self._offered_meta[parent.branch] = candidate
        return plan.token

    def born(self, lane):
        super().born(lane)
        candidate = self._offered_meta.pop(lane.parent_branch)
        self._block_admitted[lane.branch] = candidate
        c = self.counts
        c['block_births'] += 1
        c['block_tail_births' if candidate.continuation else
          'block_rank_' + str(candidate.rank) + '_births'] += 1
        c['block_protected_suffix_rows_proxy'] += candidate.lost_rows
        c['block_protected_suffix_iterations_proxy'] += candidate.lost_iterations
        c['block_weighted_gain_milli'] += round(1000 * candidate.score)

    def committed(self, lane, token=None, *, cycle=None):
        q2 = self.q2_tokens.get(lane.branch)
        if token is not None:
            for rank, alternate in enumerate(alternatives(lane, 3), start=2):
                keys = ['block_rank_' + str(rank)]
                if q2 is not None and q2 != alternate:
                    keys.append(keys[0] + ('_q2_agreed' if q2 == lane.first_token else '_q2_other'))
                for key in keys:
                    self.counts[key + '_compared'] += 1
                    self.counts[key + '_matched'] += alternate == token
        super().committed(lane, token, cycle=cycle)
        self.offered_tokens.pop(lane.branch, None)
        candidate = self._block_admitted.pop(lane.branch, None)
        if candidate is not None:
            self.counts['block_final_used'] += 1
            self.counts['block_tail_final_used' if candidate.continuation else
                        'block_rank_' + str(candidate.rank) + '_final_used'] += 1

    def retain(self, rows):
        super().retain(rows)
        alive = {row.branch for row in rows}
        for branch in tuple(self._block_admitted):
            if branch not in alive:
                del self._block_admitted[branch]
                self.counts['block_pruned_or_unconsumed'] += 1
        for branch in tuple(self.offered_tokens):
            if branch not in alive:
                del self.offered_tokens[branch]
        if not rows:
            self._offered_meta.clear()

    def metrics(self):
        required = ('block_births', 'block_final_used', 'block_pruned_or_unconsumed',
            'block_rank_2_births', 'block_rank_3_births', 'block_tail_births',
            'block_rank_2_final_used', 'block_rank_3_final_used', 'block_tail_final_used',
            'block_protected_suffix_rows_proxy', 'block_protected_suffix_iterations_proxy',
            'block_weighted_gain_milli')
        return {**super().metrics(), **{'ordinary_repair_' + k: self.counts[k]
            for k in required}, 'ordinary_repair_block_unsettled': len(self._block_admitted)}

"""FINAL-settled calibration of extra ordinary repair work (CPU only).

Credit is the reduction in the selected successor's remaining FINAL wait,
not its stage or the number of local q1 accepts. A normal q2 birth is credited
to the counterfactual, too. This is a scheduling estimate, NOT a measured
end-to-end speedup or token/KV authorization. No existing lane is parked.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import ceil, isfinite


@dataclass(frozen=True)
class FinalGainDecision:
    group: str
    score: float
    predicted: float
    launch: bool
    reason: str


@dataclass
class _Receipt:
    index: int
    token: int
    context: tuple
    owner: int
    group: str
    predicted: float
    cold_birth: int | None = None
    selected_cycle: int | None = None
    baseline_wait: int | None = None
    stage: int = 0
    cached_credit: int = 0
    paid_steps: int = 0


class RepairFinalGain:
    def __init__(self, *, stages, step_size, mode='audit', minimum=.025,
                 warmup=8, probe_interval=8, prior_count=8):
        if (mode not in ('audit', 'rank', 'gate') or type(stages) is not int
                or type(step_size) is not int or step_size < 1
                or stages <= step_size or stages % step_size
                or not isfinite(minimum) or minimum < 0
                or any(type(x) is not int or x < 1 for x in (warmup, probe_interval, prior_count))):
            raise ValueError('invalid FINAL gain schedule/admission settings')
        self.stages, self.step, self.mode = stages, step_size, mode
        self.minimum, self.warmup, self.interval, self.prior = minimum, warmup, probe_interval, prior_count
        self.counts, self.groups = Counter(), defaultdict(Counter)
        self.pending, self.attempts = {}, {}

    def decide(self, parent, plan, *, committed, q2):
        if parent.index < committed or not isfinite(plan.gain) or plan.gain < 0:
            raise ValueError('FINAL gain requires a valid current frontier estimate')
        kind = 'tail' if parent.q1_repair_dormant else 'head'
        scope = 'frontier' if parent.index == committed else 'speculative'
        phase = 'q1' if q2 is None else 'q2_agree' if q2 == parent.first_token else 'q2_other'
        group = f'{kind}_{scope}_{phase}'
        history = self.groups[group]
        # Bayesian-style shrinkage to the existing heuristic, not a claim
        # that its prior (or a candidate rank) is a calibrated probability.
        score = self.calibrated_score(group, plan)
        self.counts['checked'] += 1
        reason = 'warmup' if history['settled'] < self.warmup else 'positive'
        launch = True
        if reason != 'warmup' and score < self.minimum:
            self.counts['would_skip'] += 1
            # Probe by distinct proposed input, not every retry of a stalled
            # offer. A capacity denial may retry the SAME authorized probe.
            key = (parent.branch, plan.token)
            if key not in self.attempts:
                history['negative_offers'] += 1
                self.attempts[key] = history['negative_offers'] % self.interval == 0
            probe = self.attempts[key]
            reason = 'probe' if probe else 'skip'
            launch = self.mode != 'gate' or probe
        self.counts[reason] += 1
        self.counts['allowed' if launch else 'blocked'] += 1
        return FinalGainDecision(group, score, plan.gain, launch, reason)

    def calibrated_score(self, group, plan):
        """Read-only score for a concrete runnable input; no new probe offer."""
        history = self.groups[group]
        prior = self.prior * max(plan.gain, self.minimum, 1e-9)
        return min(plan.lead, plan.gain * (history['saved_cycles'] + prior)
                   / (history['predicted_gain'] + prior))

    def born(self, lane, decision):
        if lane.branch in self.pending or lane.stage != 0:
            raise RuntimeError('FINAL gain receipt requires a new stage-zero repair')
        self.pending[lane.branch] = _Receipt(lane.index, lane.token, tuple(lane.context),
            lane.parent_branch, decision.group, decision.predicted)
        self.counts['births'] += 1

    @staticmethod
    def _identity(receipt, lane):
        if (lane.index, lane.token, tuple(lane.context), lane.parent_branch) != (
                receipt.index, receipt.token, receipt.context, receipt.owner):
            raise RuntimeError('FINAL gain input changed its complete identity')

    def observe_q2(self, parent, token, *, cycle):
        if type(cycle) is not int or cycle < 0:
            raise ValueError('FINAL gain q2 needs its actual pipeline cycle')
        # Dormant heads do not automatically birth ordinary q2 children.
        # Nor does a q2=q1 readout create a second q1 copy in greedy mode.
        if parent.q1_repair_dormant or token == parent.first_token:
            return
        for receipt in self.pending.values():
            if (receipt.owner == parent.branch and receipt.token == int(token)
                    and receipt.index == parent.index + 1
                    and receipt.context == tuple(parent.context) + (int(token),)):
                if receipt.cold_birth is None:
                    receipt.cold_birth = cycle
                    self.counts['ordinary_q2_births_credited'] += 1

    def observe_readout_births(self, head, *, cycle):
        """Activation also restores a head's existing own-context readouts.

        A dormant repair's q1 tail would start at that activation even WITHOUT
        prewarming the tail. Credit this to the conditional ordinary baseline,
        not to the tail's supposed FINAL lead. No new logits/state is inferred.
        """
        if type(cycle) is not int or cycle < 0:
            raise ValueError('FINAL gain readout restoration needs its actual cycle')
        if head.state is None or head.stage < self.step:
            return
        tokens = {int(t) for t in (head.first_token, head.second_token) if t is not None}
        for receipt in self.pending.values():
            if (receipt.owner == head.branch and receipt.token in tokens
                    and receipt.index == head.index + 1
                    and receipt.context == tuple(head.context) + (receipt.token,)
                    and (receipt.cold_birth is None or cycle < receipt.cold_birth)):
                receipt.cold_birth = cycle
                self.counts['restored_readout_births_credited'] += 1

    def progress(self, rows, *, final_ready, cycle):
        """Count only the repair row's paid ordinary roles, never padded work."""
        if type(cycle) is not int or cycle < 0:
            raise ValueError('FINAL gain progress needs its actual pipeline cycle')
        for lane in rows:
            receipt = self.pending.get(lane.branch)
            if receipt is None:
                continue
            self._identity(receipt, lane)
            stage = self.stages if lane.branch in final_ready else lane.stage
            if stage < receipt.stage or stage > self.stages or stage % self.step:
                raise RuntimeError('FINAL gain ordinary progress is not monotone K steps')
            delta = stage - receipt.stage
            # A real cached q1 endpoint is not paid ordinary work. Give the
            # same endpoint to a hypothetical later birth conservatively;
            # do not call cache installation itself a critical-path win.
            if receipt.stage == 0 and stage >= self.step and (
                    lane.q1_repair_computed_causal or lane.prefetched_q1 is not None):
                receipt.cached_credit = self.step
                delta -= self.step
                self.counts['cached_q1_steps'] += self.step
            receipt.paid_steps += delta
            self.counts['paid_core_steps'] += delta
            receipt.stage = stage

    def selected(self, parent, lane, *, cycle, final_ready=False):
        self.observe_readout_births(lane, cycle=cycle)
        receipt = self.pending.get(lane.branch)
        if receipt is None:
            return
        self._identity(receipt, lane)
        if (lane.parent_branch != parent.branch or lane.index != parent.index + 1
                or tuple(lane.context) != tuple(parent.context) + (lane.token,)
                or type(cycle) is not int or cycle < 0):
            raise RuntimeError('FINAL gain selection requires the actual complete-prefix successor')
        if receipt.selected_cycle is not None:
            raise RuntimeError('FINAL gain successor was selected more than once')
        age = 0 if receipt.cold_birth is None else cycle - receipt.cold_birth
        if age < 0:
            raise RuntimeError('FINAL gain selection precedes q2 birth')
        baseline_stage = min(self.stages, receipt.cached_credit + age * self.step)
        receipt.selected_cycle = cycle
        receipt.baseline_wait = ceil((self.stages - baseline_stage) / self.step)
        self.counts['selections'] += 1
        self.counts['final_ready_selections'] += bool(final_ready)
        self.counts['baseline_wait_cycles'] += receipt.baseline_wait

    def committed(self, lane, token, *, cycle):
        receipt = self.pending.pop(lane.branch, None)
        if receipt is not None:
            self._identity(receipt, lane)
            if receipt.selected_cycle is None:
                # Missing consumption evidence must not create phantom credit.
                self.counts['unselected_final'] += 1
                self.counts['censored'] += 1
            else:
                wait = cycle - receipt.selected_cycle
                if wait < 0:
                    raise RuntimeError('FINAL gain committed before ordered parent selection')
                saved = max(0, receipt.baseline_wait - wait)
                self.counts['actual_wait_cycles'] += wait
                self.counts['final_used'] += 1
                self.counts['zero_gain_final_used'] += saved == 0
                self._settle(receipt, saved, 'final')
        # ONLY an ordered FINAL invalidates speculative prefixes. Eviction,
        # EOS and request limits are censored, not false negative training.
        actual = tuple(lane.context) + (int(token),)
        for branch, entry in tuple(self.pending.items()):
            common = min(len(actual), len(entry.context))
            if actual[:common] != entry.context[:common]:
                del self.pending[branch]
                self._settle(entry, 0, 'pruned')

    def _settle(self, receipt, saved, outcome):
        history = self.groups[receipt.group]
        history['settled'] += 1
        history[outcome] += 1
        history['predicted_gain'] += receipt.predicted
        history['saved_cycles'] += saved
        history['paid_core_steps'] += receipt.paid_steps
        self.counts['settled'] += 1
        self.counts[outcome + '_outcomes'] += 1
        self.counts['saved_cycles_proxy'] += saved

    def retain(self, rows):
        alive = {row.branch for row in rows}
        for branch in tuple(self.pending):
            if branch not in alive:
                del self.pending[branch]
                self.counts['censored'] += 1
        self.attempts = {key: probe for key, probe in self.attempts.items() if key[0] in alive}

    def metrics(self):
        required = ('checked', 'births', 'settled', 'final_used', 'zero_gain_final_used',
            'pruned_outcomes', 'censored', 'unselected_final', 'saved_cycles_proxy',
            'paid_core_steps', 'cached_q1_steps', 'ordinary_q2_births_credited',
            'restored_readout_births_credited',
            'selections', 'baseline_wait_cycles', 'actual_wait_cycles', 'would_skip',
            'blocked', 'probe')
        return {**{'ordinary_repair_final_gain_' + k: self.counts[k]
                   for k in set(required) | self.counts.keys()},
                'ordinary_repair_final_gain_pending': len(self.pending),
                'ordinary_repair_final_gain_groups': {g: dict(v) for g, v in self.groups.items()}}

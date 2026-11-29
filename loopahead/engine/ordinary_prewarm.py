"""Cheap admission estimates for ordinary, FINAL-authorized repair inputs.

These are scheduling heuristics, not calibrated per-input probabilities and
not authority to accept a token. All evidence is existing CPU readouts or
ordered FINAL receipts. There are no tensors, extra forwards or waits here.
"""
from dataclasses import dataclass
from math import ceil, isfinite


@dataclass(frozen=True)
class PrewarmEstimate:
    token: int
    risk: float  # Estimated chance this entire speculative input survives.
    warm_cycles: int
    cold_cycles: int
    reason: str = ''

    @property
    def lead(self):
        return max(0, self.cold_cycles - self.warm_cycles)

    @property
    def gain(self):
        return self.risk * self.lead


class CriticalPrewarm:
    def __init__(self, *, stages, step_size, second_loop, counts, q2_tokens,
                 min_gain=0.05):
        if (step_size < 1 or stages <= step_size or stages % step_size or not isfinite(min_gain)
                or min_gain < 0 or (second_loop is not None and (
                    second_loop <= step_size or second_loop >= stages
                    or second_loop % step_size))):
            raise ValueError('critical repair requires valid S/K/q2 and finite nonnegative gain')
        self.stages, self.step, self.second = stages, step_size, second_loop
        self.counts, self.q2, self.min_gain = counts, q2_tokens, min_gain

    def _rate(self, hits, trials, prior):
        # Light smoothing keeps short, normal-EOS requests usable. Updating
        # only on ordered FINAL excludes predictions on subsequently pruned
        # prefixes. A rank is evidence, never a softmax probability.
        return (self.counts[hits] + 16 * prior) / (self.counts[trials] + 16)

    @staticmethod
    def alternate(parent):
        return next((int(t) for t in dict.fromkeys(parent.q1_topk[:2])
                     if int(t) >= 0 and int(t) != parent.first_token), None)

    def token_risk(self, parent, token):
        q2 = self.q2.get(parent.branch)
        if q2 == token:
            return self._rate('canonical_q2_matched', 'canonical_q2_compared', .96)
        if q2 is None:
            if token == parent.first_token:
                return self._rate('canonical_q1_matched', 'canonical_q1_compared', .86)
            if token == self.alternate(parent):
                return self._rate('canonical_top2_matched', 'canonical_top2_compared', .08)
            return .005
        if token == parent.first_token:
            return self._rate('canonical_q2_disagree_q1_matched',
                              'canonical_q2_disagreed', .08)
        if token == self.alternate(parent):
            condition = 'q2_agreed' if q2 == parent.first_token else 'q2_other'
            return self._rate('canonical_top2_' + condition + '_matched',
                              'canonical_top2_' + condition + '_compared', .01)
        return .005

    def estimate(self, parent, token, rows, *, allow_dormant_q2=False):
        levels = ceil(self.stages / self.step)
        existing = [row for row in rows if row.parent_branch == parent.branch
            and row.index == parent.index + 1 and row.token == token
            and row.context == parent.context + (token,)]
        if existing:
            # The existing row already advances in ordinary batches. Starting
            # another stage-0 copy cannot finish a K cycle earlier than it.
            best = max(existing, key=lambda row: row.stage)
            return PrewarmEstimate(token, 0., levels,
                ceil((self.stages-best.stage)/self.step), 'already_live')
        by_branch = {row.branch: row for row in rows}
        risk = self.token_risk(parent, token)
        current = parent
        seen = {current.branch}
        while current.parent_branch in by_branch:
            owner = by_branch[current.parent_branch]
            if (owner.branch in seen or current.index != owner.index + 1
                    or current.context != owner.context + (current.token,)):
                return PrewarmEstimate(token, 0., levels, levels, 'prefix')
            # An unready ancestor cannot supply the ordinary role KV needed
            # for this new row's lead; do not move the cost into a held lane.
            if owner.stage < self.step:
                return PrewarmEstimate(token, 0., levels, levels, 'dependency')
            risk *= self.token_risk(owner, current.token)
            seen.add(owner.branch)
            current = owner
        if parent.q1_repair_dormant:
            # A warmed alternate's q1 child would otherwise be born when that
            # alternate is selected by its owner (q2, or ultimately FINAL).
            owner = by_branch.get(parent.parent_branch)
            if owner is None:
                return PrewarmEstimate(token, 0., levels, levels, 'owner_missing')
            if self.q2.get(owner.branch) == parent.token:
                if not (allow_dormant_q2 and owner.q1_repair_dormant):
                    return PrewarmEstimate(token, risk, levels, levels, 'no_lead')
                # A dormant owner does NOT run the ordinary child-birth path
                # at q2. Its real q2 match is useful evidence, not proof that
                # this continuation was born or that the ancestor is final.
                self.counts['critical_dormant_q2_tail_windows'] += 1
            deadline = (self.second if self.second is not None
                        and owner.stage < self.second else self.stages)
            wait = ceil((deadline-owner.stage)/self.step)
        else:
            # q1 already births its argmax normally; the alternative can be
            # born at the real q2 endpoint, or on a later FINAL correction.
            if self.q2.get(parent.branch) == token:
                return PrewarmEstimate(token, risk, levels, levels, 'no_lead')
            deadline = (self.second if self.second is not None
                        and parent.stage < self.second else self.stages)
            wait = ceil((deadline-parent.stage)/self.step)
        estimate = PrewarmEstimate(token, risk, levels, levels+max(0, wait))
        reason = ('no_lead' if estimate.lead < 1 else
                  'risk' if estimate.gain < self.min_gain else '')
        return PrewarmEstimate(token, risk, estimate.warm_cycles,
                               estimate.cold_cycles, reason)

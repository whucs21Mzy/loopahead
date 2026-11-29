"""Bound proposal work using delayed FINAL conversion, not q1 acceptance.

No tensor reads, new forwards, changed target iterations, or KV decisions.
Keep a periodically probed full tree so low-yield contexts cannot permanently
starve deeper continuations. EOS-censored cohorts do not count as failures.
"""
from collections import Counter, deque
from math import isfinite


class FinalYieldTreeBudget:
    def __init__(self, maximum, widths, *, minimum=4, window=12, warmup=6,
                 probe_interval=8, threshold=1.25):
        if (not 2 <= minimum < maximum or window < warmup or warmup < 1
                or probe_interval < 1 or not isfinite(threshold) or threshold < 0):
            raise ValueError('invalid FINAL-yield tree budget settings')
        if minimum not in widths or maximum not in widths:
            raise ValueError('FINAL-yield budget requires captured minimum/maximum widths')
        self.maximum, self.minimum = maximum, minimum
        self.window = deque(maxlen=window)
        self.warmup, self.interval, self.threshold = warmup, probe_interval, threshold
        self.capped_calls = 0
        self.counts = Counter()

    def budget(self, requested):
        # Other controllers may already request less. Never expand that budget.
        if requested != self.maximum or len(self.window) < self.warmup:
            self.counts['full_calls'] += 1
            return requested
        if sum(self.window) / len(self.window) >= self.threshold:
            self.counts['full_calls'] += 1
            return requested
        self.capped_calls += 1
        if self.capped_calls % self.interval == 0:
            self.counts['probe_calls'] += 1
            self.counts['full_calls'] += 1
            return requested
        self.counts['capped_calls'] += 1
        self.counts['proposal_rows_avoided'] += requested - self.minimum
        return self.minimum

    def settled(self, cohort):
        self.counts['settled'] += 1
        if cohort.outcome == 'censored':
            self.counts['censored_ignored'] += 1
            return
        # Only full-tree observations drive the cap. Small trees are not
        # unfairly judged against a deeper tree's absolute yield threshold.
        if cohort.width != self.maximum:
            self.counts['small_observations'] += 1
            return
        extra = max(0, cohort.final_nodes - 1)
        self.window.append(extra)
        self.counts['full_observations'] += 1
        self.counts['full_final_nonroot_inputs'] += extra
        self.counts['ancestor_failures'] += cohort.outcome == 'ancestor_lost'

    def metrics(self):
        return {'q1_tree_final_yield_' + k: v for k, v in self.counts.items()}

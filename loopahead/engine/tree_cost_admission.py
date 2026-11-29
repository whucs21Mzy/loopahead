"""CPU-only, measured-width admission; never token/KV acceptance authority.

The cost table compares a full q1 tree with its singleton root at the SAME
live normal inputs/roles. FINAL-settled cached inputs estimate useful work;
local q1 acceptance alone is not the reward. Unknown costs keep the existing
policy, and periodic probes prevent a rejected proposal class staying cold.
"""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from math import ceil, isfinite


def context_bucket(prefix):
    if type(prefix) is not int or prefix < 0:
        raise ValueError('prefix must be a nonnegative integer')
    return 1 << max(0, (max(1, prefix) - 1).bit_length())


@dataclass(frozen=True)
class TreeCostDecision:
    launch: bool
    reason: str
    benefit_ms: float = 0.
    cost_ms: float = 0.


class TreeCostAdmission:
    def __init__(self, profile, *, identity, mode='net', stages, step_size,
                 warmup=8, probe_interval=8, margin=.10, window=32, reward='row_share'):
        if (mode not in ('audit', 'net') or step_size < 1 or stages <= step_size
                or stages % step_size or warmup < 1 or probe_interval < 1
                or window < warmup or not isfinite(margin) or margin < 0
                or reward not in ('row_share', 'wavefront')):
            raise ValueError('invalid measured tree admission configuration')
        if profile.get('schema') != 'raven_tree_cost_v1':
            raise ValueError('unknown tree cost table schema')
        expected = profile['identity']
        for key in ('model_path', 'model_config_sha256', 'S', 'K', 'gpu', 'capability', 'numeric_env'):
            if key == 'model_path' and expected.get(key) == '@checkpoint':
                continue
            if expected.get(key) != identity.get(key):
                raise ValueError('tree cost profile identity mismatch: ' + key)
        if (expected['S'], expected['K']) != (stages, step_size):
            raise ValueError('tree cost profile recurrence schedule mismatch')
        self.mode, self.levels = mode, ceil(stages / step_size)
        self.reward = reward
        self.warmup, self.interval, self.margin = warmup, probe_interval, margin
        self.samples = defaultdict(lambda: deque(maxlen=window))
        self.counts, self.table = Counter(), {}
        for row in profile['costs']:
            key = row['normal'], row['tree'], row['prefix_upper']
            if (key in self.table or any(type(v) is not int or v < 1 for v in key)
                    or key[1] <= 1 or context_bucket(key[2]) != key[2]
                    or not row.get('live_state_restored_exact') or row['rounds'] < 3
                    or row['samples_per_round'] < 3):
                raise ValueError('invalid/duplicate/unrestored measured cost cell')
            root, full = row['root_lower_ms'], row['tree_upper_ms']
            if any(not isfinite(v) or v <= 0 for v in (root, full)):
                raise ValueError('positive finite measured GPU costs required')
            self.table[key] = root, max(0., full - root)

    def settled(self, cohort):
        if cohort.outcome == 'censored':
            self.counts['censored'] += 1
            return
        # Root input is computed with and without a tree; never count it as
        # tree gain. Only actually consumed q1 caches followed by FINAL count.
        root_reused = int(0 in cohort.reused)
        useful = max(0, cohort.final_reused - int(root_reused and cohort.final_nodes > 0))
        provisional = len(cohort.reused - {0})
        wasted = max(0, provisional - useful)
        self.samples[cohort.width].append((useful, wasted))
        self.counts['settled'] += 1
        self.counts['final_cached_nonroot'] += useful
        self.counts['wasted_cached_nonroot'] += wasted

    def decide(self, *, normal, tree, prefix, root_k_available=True):
        if type(normal) is not int or normal < 0 or type(tree) is not int or tree < 1:
            raise ValueError('actual nonnegative normal/positive tree width required')
        self.counts['checked'] += 1
        if not root_k_available:
            # A rejected tree would add its root to the ordinary batch. If
            # that width has no captured K-step graph, the measured singleton
            # cost does not describe the production per-step fallback.
            self.counts['missing_root_width_' + str(normal + 1)] += 1
            return self._answer(True, 'fallback_width_unsupported')
        if tree == 1:
            return self._answer(True, 'singleton')
        measured = self.table.get((normal, tree, context_bucket(prefix)))
        if measured is None:
            self.counts[f'missing_cost_n{normal}_t{tree}_p{context_bucket(prefix)}'] += 1
            return self._answer(True, 'unknown_cost')
        samples = self.samples[tree]
        if len(samples) < self.warmup:
            return self._answer(True, 'warmup')
        root_ms, delta_ms = measured
        useful = sum(v[0] for v in samples) / len(samples)
        wasted = sum(v[1] for v in samples) / len(samples)
        # Explicit scheduling proxy, NOT a measured end-to-end saving:
        # q1 supplies only K/S of a token's total target work. A speculative
        # non-final cache can also spend the remaining S/K-1 normal stages.
        # The original row-work proxy credits only K/S of target work. A
        # causal wide pipeline can instead retire several FINAL inputs in one
        # period. Explicit wavefront experiments credit one potential ordinary
        # birth opportunity per FINAL-reused nonroot input. This is still a
        # scheduling estimate, not a measured/guaranteed cycle saving.
        benefit = useful * root_ms / (self.levels if self.reward == 'row_share' else 1)
        cost = delta_ms * (1 + wasted * (self.levels - 1) / (tree - 1))
        self.counts['benefit_us_sum'] += round(1000 * benefit)
        self.counts['cost_us_sum'] += round(1000 * cost)
        if benefit > cost * (1 + self.margin):
            return self._answer(True, 'net_positive', benefit, cost)
        self.counts['net_negative'] += 1
        probe = self.counts['net_negative'] % self.interval == 0
        return self._answer(self.mode == 'audit' or probe,
                            'probe' if probe else 'would_skip' if self.mode == 'audit' else 'skip',
                            benefit, cost)

    def _answer(self, launch, reason, benefit=0., cost=0.):
        self.counts[reason] += 1
        self.counts['launch' if launch else 'skipped'] += 1
        return TreeCostDecision(launch, reason, benefit, cost)

    def metrics(self):
        return {**{'q1_tree_cost_' + key: value for key, value in self.counts.items()},
                'q1_tree_cost_wavefront_reward': int(self.reward == 'wavefront')}

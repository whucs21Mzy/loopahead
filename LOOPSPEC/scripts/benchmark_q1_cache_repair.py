"""Validate retained-context pruning and cached-root publication, normal EOS.

Every arm uses the repaired code. This is not a same-revision legacy/fixed
A/B; old throughput may only be shown as historical context, not causal proof.
The bonus arm exercises the existing late/early consumption lifecycle; it is
not a new model path or an enabled-by-default optimization.
"""
from benchmark_q1_continuous_coverage import arms as coverage_arms
from benchmark_q1_tail_sources import main as run_matched, summarize as summarize_tail


def arms():
    choices = coverage_arms(include_bonus=True)
    baseline, base, bonus = choices[0], choices[1], choices[-2]
    common = {**base['env'], 'LOOPSPEC_Q1_TREE_BONUS_PROBE': '0',
              'LOOPSPEC_Q1_TREE_FUTURE_LOGITS': 'off',
              'LOOPSPEC_Q1_TREE_TAIL_BRIDGE_NODES': '0',
              'LOOPSPEC_Q1_TREE_TAIL_SOURCE': 'off'}
    return [
        baseline,
        {**base, 'name': 'tree_repaired', 'env': dict(common)},
        *[{**base, 'name': 'future_' + mode, 'env': {
            **common, 'LOOPSPEC_Q1_TREE_FUTURE_LOGITS': mode}}
          for mode in ('accepted', 'all')],
        {**bonus, 'name': 'bonus_waitjoin_repaired', 'env': {
            **common, **bonus['env']}},
    ]


def summarize(status, records, reference, *, cap):
    report = summarize_tail(status, records, reference, cap=cap)
    prefix = 'q1_tree_coverage_'
    keys = {key for row in records for key in row['metrics'] if key.startswith(prefix)
            and ('future_' in key or 'bonus_' in key or 'cached_root_overlay_' in key)}
    report['repair_counters'] = {
        key: sum(row['metrics'].get(key, 0) for row in records) for key in sorted(keys)}
    report['notes'].extend([
        'All arms contain both repairs; old runs are historical references, not paired repair A/B.',
        'preserved_after_prune sums rows surviving each commit, not unique final coverage.',
        'Cached root publication reuses CPU top-k; bonus_waitjoin alone enables the existing extra q1 work.',
    ])
    return report


def main(argv=None):
    return run_matched(argv, arm_builder=arms, family='raven_cache_repair_K8',
        report_builder=summarize, scope='future pruning and cached q1 root publication repair')


if __name__ == '__main__':
    main()

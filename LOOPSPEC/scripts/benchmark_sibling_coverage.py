"""Same-budget reserve allocation, cache cost and FINAL-realized coverage."""
from __future__ import annotations
import sys

from benchmark_sibling_reuse import arms as previous_arms, summarize as previous_summary
from benchmark_q1_tail_sources import main as run_matched


def arms():
    old = {s['name']: s for s in previous_arms()}
    result = []
    def variant(base, name, policy='breadth', store='0', profile='0', check='0'):
        return {**base, 'name': name, 'env': {**base['env'],
            'LOOPSPEC_Q1_TREE_RESERVE_POLICY': policy,
            'LOOPSPEC_RAVEN_Q1_SIBLING_STORE_ONLY': store,
            'LOOPSPEC_RAVEN_Q1_SIBLING_PROFILE': profile,
            'LOOPSPEC_RAVEN_Q1_SIBLING_CHECK': check}}
    for name in ('loopspec', 'loopspec_rms', 'fusion_previous'):
        result.append(variant(old[name], name))
    base = old['fusion_sibling_suffix']
    result.append(variant(base, 'cache_store_only', store='1'))
    for policy in ('breadth', 'spread', 'continuation'):
        result.append(variant(base, 'cache_' + policy, policy))
        result.append(variant(base, 'profile_' + policy, policy, profile='1'))
        result.append(variant(base, 'check_' + policy, policy, check='1'))
    return result


def summarize(status, records, reference, *, cap):
    report = previous_summary(status, records, reference, cap=cap)
    if report['spec']['env']['LOOPSPEC_RAVEN_Q1_SIBLING_PROFILE'] == '1':
        report['timing_eligible'] = False
    report['notes'].extend([
        'GPU spans include enqueue gaps/stream contention; host and GPU spans overlap and must not be added as critical-path cost.',
        'PROFILE events resolve at request reporting only; throughput uses separate uninstrumented arms.',
        'Same maximum node budget, protected q1 spine, depth and gate; actual row counts may differ. Cache final_used requires ordered submission of the promoted lane.',
    ])
    return report


if __name__ == '__main__':
    run_matched(['--cap', '384', '--ids', '2,3,6', '--arms',
        'fusion_previous,cache_store_only,cache_breadth,cache_spread,cache_continuation', *sys.argv[1:]],
        arm_builder=arms, family='raven_sibling_coverage', report_builder=summarize,
        scope='Fixed-budget q1 reserve selection and separate snapshot/install cost, chat/normal EOS')

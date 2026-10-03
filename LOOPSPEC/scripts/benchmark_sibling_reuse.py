"""Same-target bounded reuse of computed q1 off-path state; no new forwards."""
from __future__ import annotations

import sys

from benchmark_core_wait import arms as core_arms, summarize as core_summary
from benchmark_q1_tail_sources import main as run_matched


def arms():
    base = {s['name']: s for s in core_arms()}
    result = []
    for old, name, reuse, check in (
        ('loopspec', 'loopspec', '0', '0'),
        ('loopspec_rms', 'loopspec_rms', '0', '0'),
        ('fusion_rms', 'fusion_previous', '0', '0'),
        ('fusion_rms', 'fusion_sibling', '1', '0'),
        ('fusion_rms', 'fusion_sibling_check', '1', '1'),
    ):
        spec = base[old]
        result.append({**spec, 'name': name, 'env': {**spec['env'],
            'LOOPSPEC_RAVEN_Q1_SIBLING_REUSE': reuse,
            'LOOPSPEC_RAVEN_Q1_SIBLING_CHECK': check,
            'LOOPSPEC_RAVEN_Q1_SIBLING_SUFFIX': '0'}})
    head = next(s for s in result if s['name'] == 'fusion_sibling')
    for name, check in (('fusion_sibling_suffix', '0'), ('fusion_sibling_suffix_check', '1')):
        result.append({**head, 'name': name, 'env': {**head['env'],
            'LOOPSPEC_RAVEN_Q1_SIBLING_SUFFIX': '1', 'LOOPSPEC_RAVEN_Q1_SIBLING_CHECK': check}})
    return result


def summarize(status, records, reference, *, cap):
    report = core_summary(status, records, reference, cap=cap)
    keys = {k for r in records for k in r['metrics'] if k.startswith('q1_sibling_cache_')}
    report['sibling_cache'] = {k: sum(r['metrics'].get(k, 0) for r in records) for k in keys}
    if report['spec']['env']['LOOPSPEC_RAVEN_Q1_SIBLING_CHECK'] == '1':
        report['timing_eligible'] = False
    report['notes'].append('Sibling reuse keeps independently-owned physical q1 roles and cloned state; only parent FINAL authorizes continuation. CHECK checks transfer, not a fresh full q1 recomputation.')
    return report


if __name__ == '__main__':
    run_matched(['--cap', '384', '--ids', '2,3,6', '--arms',
                 'fusion_previous,fusion_sibling', *sys.argv[1:]],
        arm_builder=arms, family='raven_sibling_reuse', report_builder=summarize,
        scope='Reusing already-computed off-path q1 states for exact q2 children, official chat/normal EOS')

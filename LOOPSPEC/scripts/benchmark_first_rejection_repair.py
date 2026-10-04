"""First-rejection effective coverage: computed correction heads vs own-q1 tails.

Fixed Raven S32/K8/q2=16, tree8/depth6/gate2, four active ordinary repairs and
four retained correction states. No independent verifier. Optional CPU coverage
ledger is diagnostic; timing confirmation should omit it. Official chat/EOS and
full-ID parity against a fresh same-card, same-kernel native LoopSpec control.
"""
import argparse
from collections import Counter
from pathlib import Path
import sys

from benchmark_selective_q1_repair import arms as previous_arms, summarize as previous_summary
from benchmark_ordinary_repair import finalize
from benchmark_q1_tail_sources import main as run_matched


def arms(*, diagnostic=False):
    previous = previous_arms()
    native = previous[0]
    base = next(s for s in previous if s['name'] == 'repair_computed_gain_0125')
    env = {**base['env'], 'LOOPSPEC_RAVEN_Q1_SIBLING_LAYOUT': 'heads',
           'LOOPSPEC_RAVEN_Q1_REPAIR_COVERAGE': '1' if diagnostic else '0',
           'LOOPSPEC_RAVEN_Q1_REPAIR_COVERAGE_RECORDS': '1' if diagnostic else '0'}
    control = dict(base, name='repair_first_control', env=env)
    heads = dict(control, name='repair_first_heads2', env={**env,
        'LOOPSPEC_RAVEN_Q1_SIBLING_PER_TREE': '2'})
    chain = dict(heads, name='repair_first_chain2', env={**heads['env'],
        'LOOPSPEC_RAVEN_Q1_SIBLING_LAYOUT': 'chain'})
    continuation = dict(chain, name='repair_first_chain_budget', env={**chain['env'],
        'LOOPSPEC_Q1_TREE_RESERVE_POLICY': 'continuation'})
    return [native, control, heads, chain, continuation]


def summarize(status, records, reference, *, cap):
    report = previous_summary(status, records, reference, cap=cap)
    env = status['spec']['env']
    totals = Counter()
    for r in records:
        m = r['metrics']
        totals.update({k: v for k, v in m.items()
                       if k.startswith('q1_repair_coverage_') and not k.endswith('_records')})
        if env.get('LOOPSPEC_RAVEN_Q1_REPAIR_COVERAGE') != '1':
            continue
        p = 'q1_repair_coverage_'
        if (any(m.get(p+k, 1) for k in ('unsettled', 'unselected', 'wait_unsettled'))
                or m.get(p+'trees') != sum(m.get(p+k, 0) for k in (
                    'first_rejections', 'ancestor_lost', 'no_rejection', 'censored', 'evicted'))
                or m.get(p+'first_rejections') != m.get(p+'first_selected', 0) + m.get(p+'selection_censored', 0)
                or m.get(p+'selected_events') != m.get(p+'selected_finalized', 0) + m.get(p+'selected_censored', 0)
                or m.get(p+'canonical_positions') != m.get('decode_tokens')):
            report['eligible'] = report['timing_eligible'] = False
            report['notes'].append('First-rejection canonical/cohort/wait accounting failed to close.')
    report['first_rejection_coverage'] = dict(totals)
    if env.get('LOOPSPEC_RAVEN_Q1_REPAIR_COVERAGE') == '1':
        report['timing_eligible'] = False
        report['notes'].append('CPU-instrumented screening: cycles/coverage are usable; confirm uninstrumented throughput separately.')
    report['notes'].append('Heads and own-argmax tails share the same four-state retention cap; cohort coverage is not unique token savings.')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', '--output', dest='root', type=Path, required=True)
    parser.add_argument('--diagnostic', action='store_true')
    local, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    try:
        run_matched(['--root', str(local.root), *remaining], family='raven_pipeline_depth',
            arm_builder=lambda: arms(diagnostic=local.diagnostic), report_builder=summarize, scope=__doc__)
    finally:
        if (local.root / 'summary.json').exists():
            finalize(local.root)


if __name__ == '__main__':
    main()

"""Selective ordinary Raven repair prewarming, fixed four-level chat workload.

Compare the legacy top2/4/span1 and blind span2/4, against a dynamic
four-row budget using existing q1/q2 rejection evidence, exact successor
progress, and at least one predicted K-cycle lead. No independent forward,
no tree-budget change, no speculative acceptance. Normal EOS, full-ID parity.
"""
import argparse
import sys
from pathlib import Path

from benchmark_ordinary_fallback import arms as fallback_arms, summarize as fallback_summary
from benchmark_ordinary_repair import FLAG, finalize
from benchmark_q1_tail_sources import main as run_matched


def arms(second=16):
    kernels, base, default, blind, _ = fallback_arms(second)
    choices = [kernels, base, default, blind]
    for suffix, gain in (('025', '0.025'), ('05', '0.05'), ('10', '0.10')):
        choices.append(dict(default, name='repair_critical_' + suffix,
            env={**default['env'], FLAG: 'top2_critical',
                 'LOOPSPEC_RAVEN_ORDINARY_REPAIR_SPAN': '2',
                 'LOOPSPEC_RAVEN_ORDINARY_REPAIR_MIN_GAIN': gain}))
    return choices


def summarize(status, records, reference, *, cap):
    # A critical strategy may intentionally issue no narrow tails. Do not
    # confuse that valid admission decision with a disabled span experiment.
    checked = status
    if status['spec']['env'][FLAG] == 'top2_critical':
        checked = {**status, 'spec': {**status['spec'], 'env': {
            **status['spec']['env'], 'LOOPSPEC_RAVEN_ORDINARY_REPAIR_SPAN': '1'}}}
    report = fallback_summary(checked, records, reference, cap=cap)
    report['spec'] = status['spec']
    if status['spec']['env'][FLAG] == 'top2_critical':
        for row in records:
            m = row['metrics']
            if (m.get('ordinary_repair_critical_unsettled', 1) != 0
                    or m.get('ordinary_repair_critical_births') != m.get('ordinary_repair_births')
                    or m.get('ordinary_repair_critical_final_used') != m.get('ordinary_repair_final_used')
                    or m.get('ordinary_repair_critical_estimated_lead_cycles', 0)
                        < m.get('ordinary_repair_critical_births', 0)):
                report['eligible'] = report['timing_eligible'] = False
                report['notes'].append('Critical admission/FINAL ownership or predicted K-lead accounting did not close.')
    report['notes'].extend([
        'Rejection estimates use real q1/q2 readouts and ordered FINAL counts, not calibrated softmax probabilities.',
        'Expected gain is a heuristic in logical K cycles, not a measured GPU latency saving.',
        'Compare observed empty cycles, actual core batches and throughput against the unchanged default.',
        'No static root/tail reservation in critical mode; four dormant rows are the total shared budget.',
    ])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', '--output', dest='root', type=Path, required=True)
    parser.add_argument('--q2-depth', type=int, choices=(0, 16, 24), default=16)
    local, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    try:
        run_matched(['--root', str(local.root), *remaining], family='raven_pipeline_depth',
            arm_builder=lambda: arms(local.q2_depth or None), report_builder=summarize, scope=__doc__)
    finally:
        if (local.root / 'summary.json').exists():
            finalize(local.root)


if __name__ == '__main__':
    main()

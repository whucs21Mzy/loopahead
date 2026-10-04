"""Early real repair tails in existing ordinary K batches, q2=16/24.

Fixed tree8/depth6/gate2. Four active dormant rows; experimental parking also
retains at most eight dormant input states. No independent forward or larger
tree. Compare parking alone and own-q1 tail priority, normal EOS/full-ID parity.
"""
import argparse
import sys
from pathlib import Path

from benchmark_repair_wavefront import arms as continuation_arms, summarize as continuation_summary
from benchmark_ordinary_repair import finalize
from benchmark_q1_tail_sources import main as run_matched

FLAG = 'LOOPSPEC_RAVEN_ORDINARY_REPAIR_EARLY_SUCCESSORS'


def arms(second=24):
    previous = continuation_arms(second)
    baseline = dict(previous[0], env={**previous[0]['env'], FLAG: 'off'})
    control = next(s for s in previous if s['name'] == 'repair_continuation_keep')
    control = dict(control, name='repair_selective_default', env={**control['env'], FLAG: 'off'})
    return [baseline, control, *[dict(control, name='repair_early_' + mode,
        env={**control['env'], FLAG: mode}) for mode in ('spare', 'tails')]]


def summarize(status, records, reference, *, cap):
    report = continuation_summary(status, records, reference, cap=cap)
    enabled = status['spec']['env'][FLAG] != 'off'
    if enabled:
        for row in records:
            m = row['metrics']
            if (m.get('ordinary_repair_early_active_peak', 100) > 4
                    or m.get('ordinary_repair_early_resident_peak', 100) > 8):
                report['eligible'] = report['timing_eligible'] = False
                report['notes'].append('Early-tail active/resident budget exceeded.')
        report['notes'].append('Four active ordinary repairs; up to eight retained dormant states, explicitly distinct budgets.')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', '--output', dest='root', type=Path, required=True)
    parser.add_argument('--q2-depth', type=int, choices=(16, 24), default=24)
    local, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    try:
        run_matched(['--root', str(local.root), *remaining], family='raven_pipeline_depth',
            arm_builder=lambda: arms(local.q2_depth), report_builder=summarize, scope=__doc__)
    finally:
        if (local.root / 'summary.json').exists():
            finalize(local.root)


if __name__ == '__main__':
    main()

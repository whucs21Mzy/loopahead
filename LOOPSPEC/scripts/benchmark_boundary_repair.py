"""Boundary heads and phase-aligned repair FINAL, without extra target batches.

Fixed S32/K8/q2=16, tree8/depth6/gate2, four active repairs/eight retained
parked rows/four sibling snapshots. Official chat, normal EOS, fresh same-card
LoopSpec ID reference. Diagnostic timings must not be used as speed evidence.
"""
import argparse
from pathlib import Path
import sys

from benchmark_first_rejection_repair import arms as previous_arms, summarize as previous_summary
from benchmark_ordinary_repair import finalize
from benchmark_q1_tail_sources import main as run_matched

FLAG = 'LOOPSPEC_RAVEN_ORDINARY_REPAIR_BOUNDARY'


def arms(*, diagnostic=False):
    previous = previous_arms(diagnostic=diagnostic)
    native = dict(previous[0], env={**previous[0]['env'], FLAG: 'off'})
    base = next(s for s in previous if s['name'] == 'repair_first_control')
    control = dict(base, env={**base['env'], FLAG: 'off'})
    variants = [dict(control, name='repair_boundary_tree', env={**control['env'],
        'LOOPSPEC_Q1_TREE_RESERVE_POLICY': 'boundary'})]
    for mode in ('frontier', 'aligned', 'both'):
        variants.append(dict(control, name='repair_boundary_' + mode,
            env={**control['env'], FLAG: mode}))
    combined = dict(variants[-1], name='repair_boundary_combined',
        env={**variants[-1]['env'], 'LOOPSPEC_Q1_TREE_RESERVE_POLICY': 'boundary'})
    return [native, control, *variants, combined]


def summarize(status, records, reference, *, cap):
    report = previous_summary(status, records, reference, cap=cap)
    enabled = status['spec']['env'].get(FLAG, 'off') != 'off'
    if enabled:
        for row in records:
            m = row['metrics']
            p = 'ordinary_repair_boundary_'
            if (m.get(p + 'pending', 1) or m.get(p + 'unsettled', 1)
                    or m.get(p + 'aligned_preserved', 0) != m.get(p + 'aligned_final_used', 0)
                    + m.get(p + 'aligned_pruned', 0)):
                report['eligible'] = report['timing_eligible'] = False
                report['notes'].append('Boundary input/FINAL ownership did not close.')
    report['notes'].append('Boundary is a causal work heuristic, not oracle FINAL coverage; no additional target forward.')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', '--output', dest='root', type=Path, required=True)
    parser.add_argument('--diagnostic', action='store_true')
    args, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    try:
        run_matched(['--root', str(args.root), *remaining], family='raven_pipeline_depth',
            arm_builder=lambda: arms(diagnostic=args.diagnostic), report_builder=summarize, scope=__doc__)
    finally:
        if (args.root / 'summary.json').exists():
            finalize(args.root)


if __name__ == '__main__':
    main()

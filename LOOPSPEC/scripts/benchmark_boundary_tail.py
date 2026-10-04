"""Own-q1 tails of aligned repair heads, sharing existing ordinary row budgets.

The q2-only readback remains separate from automaton updates. Compare the
prior control, aligned heads, spare tail admission and first-tail admission.
No target path, K catchup batch or new model forward is introduced.
"""
import argparse
from pathlib import Path
import sys

from benchmark_boundary_q2_support import arms as support_arms
from benchmark_boundary_repair import summarize
from benchmark_ordinary_repair import finalize
from benchmark_q1_tail_sources import main as run_matched

TAIL = 'LOOPSPEC_RAVEN_REPAIR_BOUNDARY_TAIL'


def arms(*, diagnostic=False):
    previous = support_arms(diagnostic=diagnostic)
    names = ('loopspec_kernels', 'repair_first_control', 'repair_boundary_supported2')
    controls = [dict(s, env={**s['env'], TAIL: 'off'})
                for name in names for s in previous if s['name'] == name]
    aligned = controls[-1]
    variants = [dict(aligned, name='repair_boundary_tail_' + mode,
                     env={**aligned['env'], TAIL: mode}) for mode in ('spare', 'first')]
    return [*controls, *variants]


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', '--output', dest='root', type=Path, required=True)
    parser.add_argument('--diagnostic', action='store_true')
    args, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    try:
        run_matched(['--root', str(args.root), *remaining], family='raven_pipeline_depth',
                    arm_builder=lambda: arms(diagnostic=args.diagnostic),
                    report_builder=summarize, scope=__doc__)
    finally:
        if (args.root / 'summary.json').exists():
            finalize(args.root)


if __name__ == '__main__':
    main()

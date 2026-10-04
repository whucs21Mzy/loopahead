"""Three-stage repair continuation under the SAME four active ordinary rows.

Separate a plain span increase from corrected dormant-q2 admission. Only
own-q1, exact-context states below a physically retained aligned head qualify.
No final token is guessed or accepted before ordered FINAL.
"""
import argparse
from pathlib import Path
import sys

from benchmark_boundary_tail import TAIL, arms as tail_arms
from benchmark_boundary_repair import summarize
from benchmark_ordinary_repair import finalize
from benchmark_q1_tail_sources import main as run_matched

SPAN = 'LOOPSPEC_RAVEN_ORDINARY_REPAIR_SPAN'


def arms(*, diagnostic=False):
    controls = tail_arms(diagnostic=diagnostic)[:3]
    base = controls[-1]
    span = dict(base, name='repair_boundary_span3', env={**base['env'], SPAN: '3'})
    first = dict(span, name='repair_boundary_span3_first', env={**span['env'], TAIL: 'first'})
    chain = dict(span, name='repair_boundary_chain3', env={**span['env'], TAIL: 'chain'})
    return [*controls, span, first, chain]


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

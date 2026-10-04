"""Keep repair heads AND already-computed own-q1 tails phase aligned.

Combine bounded connected q1 retention with aligned ordinary wavefronts.
Tree8/depth6/gate2, four snapshots and four active rows remain unchanged.
Separate span-2 and span-3; normal EOS and full serving IDs are mandatory.
"""
import argparse
from pathlib import Path
import sys

from benchmark_boundary_tail import TAIL, arms as tail_arms
from benchmark_boundary_repair import summarize
from benchmark_ordinary_repair import finalize
from benchmark_q1_tail_sources import main as run_matched


def arms(*, diagnostic=False):
    controls = tail_arms(diagnostic=diagnostic)[:3]
    base = controls[-1]
    env = {**base['env'], 'LOOPSPEC_RAVEN_Q1_SIBLING_LAYOUT': 'chain',
           'LOOPSPEC_RAVEN_Q1_SIBLING_PER_TREE': '2', TAIL: 'off'}
    chain2 = dict(base, name='repair_boundary_cached_chain2', env=env)
    chain3 = dict(base, name='repair_boundary_cached_chain3', env={**env,
                   'LOOPSPEC_RAVEN_ORDINARY_REPAIR_SPAN': '3'})
    return [*controls, chain2, chain3]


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

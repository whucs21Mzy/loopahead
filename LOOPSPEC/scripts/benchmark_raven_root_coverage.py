"""Actual-root sibling coverage before tails; same Raven S32/K8, chat/EOS.

First isolate root-first allocation from the old breadth-three allocator.
Then isolate forbidding single-token/unknown suffix continuations. Root
siblings remain eligible under all row sources; no new model readout occurs.
"""
import argparse
from pathlib import Path
import sys

from benchmark_q1_tail_sources import main as run_matched
from benchmark_raven_context_repair import (
    arms as old_arms, finalize as finalize_results, summarize as old_summary,
)

FAMILY = 'raven_root_coverage_K8'
CONTROLS = {'uniform8_b3': 'current8_b4', 'root3_all': 'uniform8_b3',
            'root3_context': 'root3_all', 'root2_all': 'root3_all',
            'root2_context': 'root2_all'}


def arms(*, timing_only=False):
    old = {spec['name']: spec for spec in old_arms(timing_only=timing_only)}
    base = old['uniform8_b3']
    def variant(name, breadth, weak_tail):
        return {**base, 'name': name, 'env': {**base['env'],
            'LOOPSPEC_Q1_TREE_RESERVE_POLICY': 'root_cover',
            'LOOPSPEC_Q1_TREE_EXPANSION_BREADTH': str(breadth),
            'LOOPSPEC_Q1_TREE_ROOT_WEAK_TAIL': weak_tail}}
    return [old['loopspec_kernels'], old['current8_b4'], base,
        variant('root3_all', 3, 'all'), variant('root3_context', 3, 'context'),
        variant('root2_all', 2, 'all'), variant('root2_context', 2, 'context')]


def summarize(status, records, reference, *, cap):
    report = old_summary(status, records, reference, cap=cap)
    report['notes'] = [note for note in report['notes']
        if not note.startswith('Context support gates candidate rank three')]
    report['notes'].extend([
        'Root top-2/top-3 coverage precedes continuation spending; no minimum-tail gate applies to root siblings.',
        'Full retained-context origin, bounded context-key hit, multi-token suffix and single-token suffix are distinct proposal evidence.',
        'The context arm suppresses one-token/unknown suffix tails, not root alternatives or ordinary final verification.',
    ])
    return report


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', '--output', dest='root', type=Path, required=True)
    parser.add_argument('--timing-only', action='store_true')
    local, remaining = parser.parse_known_args(arguments)
    try:
        run_matched(['--root', str(local.root), *remaining],
            arm_builder=lambda: arms(timing_only=local.timing_only), family=FAMILY,
            report_builder=summarize,
            scope='Raven root top-2/3 first and matched-span provenance tail allocation; identical graph budget, full loops, chat/EOS')
    finally:
        if (local.root / 'summary.json').exists():
            finalize_results(local.root, family=FAMILY, controls=CONTROLS)


if __name__ == '__main__':
    main()

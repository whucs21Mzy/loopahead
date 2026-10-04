"""Completed q1 input anchors, unchanged fresh-successor graph budget.

The cached anchor remains in its ordinary lane; only successors enter q1
verification. Separate actual cache consumption from future-input logits and
from actual saved core batches. All output IDs need same-card FINAL parity.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from benchmark_q1_tail_sources import main as run_matched
from benchmark_raven_computed_q1 import arms as computed_arms, summarize as computed_summary
from benchmark_raven_context_repair import finalize as finalize_results


FAMILY = 'raven_q1_completed_anchor_K8'
FLAG = 'LOOPSPEC_Q1_TREE_COMPUTED_ANCHOR'
CONTROLS = {'completed_anchor_prefer': 'computed_control',
            'completed_anchor_only': 'computed_control'}


def arms(*, timing_only=False):
    previous = {spec['name']: spec for spec in computed_arms(timing_only=timing_only)}
    base = previous['current_computed_available']
    def variant(name, mode):
        return {**base, 'name': name, 'env': {**base['env'], FLAG: mode}}
    baseline = previous['loopspec_kernels']
    return [{**baseline, 'env': {**baseline['env'], FLAG: 'off'}},
            variant('computed_control', 'off'),
            variant('completed_anchor_prefer', 'prefer'),
            variant('completed_anchor_only', 'only')]


def counters(records):
    total = Counter()
    for row in records:
        total.update({key: value for key, value in row['metrics'].items()
            if key.startswith(('q1_tree_anchor_', 'q1_tree_coverage_computed_'))})
    values = dict(total)
    # Counts here are cache access sites, not newly computed future rows.
    values['non_anchor_cache_hits'] = (total['q1_tree_coverage_computed_hits']
                                      - total['q1_tree_anchor_consumed'])
    return values


def summarize(status, records, reference, *, cap):
    report = computed_summary(status, records, reference, cap=cap)
    report['anchor'] = counters(records)
    report['notes'].extend([
        'Virtual completed anchors are excluded from GPU node budgets, local q1 acceptance and physical nonroot FINAL coverage.',
        'An anchor cache hit is not a child own-context cache hit, nor evidence of a saved core batch; compare the actual-core work and final coverage.',
        'Parent hidden/KV/stage stay in their live ordinary lane; successors still complete all remaining loops and ordered FINAL authorization.',
    ])
    if status['spec']['env'][FLAG] != 'off' and not report['anchor'].get('q1_tree_anchor_launches'):
        report['eligible'] = report['timing_eligible'] = False
        report['notes'].append('No validated completed anchor was actually launched.')
    return report


def finalize(root):
    finalize_results(root, family=FAMILY, controls=CONTROLS)
    root = Path(root)
    records = json.loads((root / 'model_outputs.json').read_text())
    summary = json.loads((root / 'context_repair_summary.json').read_text())
    for arm in summary['arms']:
        rows = [row for row in records if row['arm'] == arm['name']]
        arm['anchor_mode'] = arm['spec']['env'][FLAG]
        arm['anchor'] = counters(rows)
    (root / 'q1_anchor_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', '--output', dest='root', type=Path, required=True)
    parser.add_argument('--timing-only', action='store_true')
    local, remaining = parser.parse_known_args(arguments)
    try:
        run_matched(['--root', str(local.root), *remaining],
            arm_builder=lambda: arms(timing_only=local.timing_only), family=FAMILY,
            report_builder=summarize, scope=__doc__)
    finally:
        if (local.root / 'summary.json').exists():
            finalize(local.root)


if __name__ == '__main__':
    main()

"""Bounded real q1 continuations at the same eight-row ceiling, chat/EOS.

Compare an eight-row main tree, a four-row tree without rollouts, and that
four-row tree with one/two actual singleton own-context q1 continuations.
Every real pass is charged. Cached inputs join the ordinary remaining loops
at K, with existing parents and full ordered FINAL authorization intact.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from benchmark_q1_tail_sources import main as run_matched
from benchmark_raven_computed_q1 import arms as computed_arms, summarize as computed_summary
from benchmark_raven_context_repair import finalize as finalize_results


FAMILY = 'raven_native_q1_tail_K8'
FLAG = 'LOOPSPEC_Q1_TREE_NATIVE_TAIL_STEPS'
CONTROLS = {'tree4_control': 'tree8_control',
            'tree4_native1': 'tree4_control', 'tree4_native2': 'tree4_control'}


def arms(*, timing_only=False):
    previous = {spec['name']: spec for spec in computed_arms(timing_only=timing_only)}
    base = previous['current_computed_available']
    common = {'LOOPSPEC_Q1_TREE_COMPUTED_ANCHOR': 'off', FLAG: '0',
        'LOOPSPEC_Q1_TREE_BONUS_PROBE': '0',
        'LOOPSPEC_Q1_TREE_BONUS_OVERLAP': '0',
        'LOOPSPEC_Q1_TREE_BONUS_CORE_GROUP': '0',
        'LOOPSPEC_Q1_TREE_BONUS_CAPTURE_CORE_GROUP': '1',
        'LOOPSPEC_Q1_TREE_BONUS_CAPTURE_NODES': '4',
        'LOOPSPEC_Q1_TREE_BONUS_CROSS_CYCLE': '0',
        'LOOPSPEC_Q1_TREE_BONUS_JOIN_Q2': 'off',
        'LOOPSPEC_Q1_TREE_BONUS_NODES': '1',
        'LOOPSPEC_Q1_TREE_BONUS_MIN_CANDIDATE_PATH': '1',
        'LOOPSPEC_Q1_TREE_BONUS_PROBE_MIN_ACCEPT': '2',
        'LOOPSPEC_RAVEN_JOINT_Q1_TILE_BUDGET': 'off',
        'LOOPSPEC_RAVEN_JOINT_Q1_BASE_BUDGET': '0'}

    def variant(name, budget=0, steps=0):
        return {**base, 'name': name, 'env': {**base['env'], **common,
            'LOOPSPEC_RAVEN_JOINT_Q1_BASE_BUDGET': str(budget), FLAG: str(steps),
            'LOOPSPEC_Q1_TREE_BONUS_PROBE': str(int(bool(steps))),
            'LOOPSPEC_Q1_TREE_BONUS_OVERLAP': str(int(bool(steps))),
            'LOOPSPEC_Q1_TREE_BONUS_CORE_GROUP': str(int(bool(steps)))}}

    baseline = previous['loopspec_kernels']
    return [{**baseline, 'env': {**baseline['env'], **common}},
        variant('tree8_control'), variant('tree4_control', budget=4),
        variant('tree4_native1', budget=4, steps=1),
        variant('tree4_native2', budget=4, steps=2)]


def counters(records):
    totals = Counter()
    for row in records:
        totals.update({key: value for key, value in row['metrics'].items()
            if key.startswith(('q1_tree_coverage_native_', 'q1_tree_coverage_bonus_probe_',
                'q1_tree_coverage_computed_', 'q1_total_'))})
    return dict(totals)


def summarize(status, records, reference, *, cap):
    report = computed_summary(status, records, reference, cap=cap)
    report['native_continuation'] = totals = counters(records)
    report['notes'] = [note for note in report['notes'] if not note.startswith((
        'Main q1 tree shares ordinary core steps; no new bonus',
        'Computed row publication is CPU-only;',
        'Eight- and sixteen-node budgets are separate'))]
    report['notes'].extend([
        'All fusion arms capture identical arenas and retain the eight-row ceiling; native arms spend four main rows plus one/two real singleton passes, not a free cache hit.',
        'The four-row no-rollout control isolates budget shrinkage from own-context continuation; compare with eight-row best separately.',
        'Each own-context input is unlocked by the preceding actual native q1 prediction, not top-k tie order or stale suffix logits.',
        'Main and tail stage-K states enter ordinary remaining loops together; only complete ordered FINAL verification commits tokens.',
        'Additional model passes, CPU readback and uncovered event spans remain charged; more local q1 inputs do not alone demonstrate acceleration.',
    ])
    if int(status['spec']['env'][FLAG]):
        prefixes = 'q1_tree_coverage_native_wavefront_'
        for row in records:
            m = row['metrics']
            if (m.get(prefixes + 'pending', 0) or m.get(prefixes + 'births', 0) !=
                    m.get(prefixes + 'final_used', 0) + m.get(prefixes + 'pruned_or_stopped', 0)):
                report['eligible'] = report['timing_eligible'] = False
                report['notes'].append('Native wavefront receipts failed final conservation.')
        if not totals.get('q1_tree_coverage_native_tail_passes', 0):
            report['eligible'] = report['timing_eligible'] = False
            report['notes'].append('Requested real native continuation never executed.')
    return report


def finalize(root):
    finalize_results(root, family=FAMILY, controls=CONTROLS)
    root = Path(root)
    records = json.loads((root / 'model_outputs.json').read_text())
    summary = json.loads((root / 'context_repair_summary.json').read_text())
    # The inherited generic report predates this separately charged rollout.
    summary['notes'] = [note for note in summary['notes']
        if not note.startswith('No independent bonus forward')]
    summary['notes'].append('Native variants include real, separately charged q1-tail forwards; no extra target-block/q2/final executor is enabled.')
    for arm in summary['arms']:
        rows = [row for row in records if row['arm'] == arm['name']]
        total = lambda key: sum(row['metrics'].get(key, 0) for row in rows)
        arm.update(native_steps=int(arm['spec']['env'][FLAG]),
            native_continuation=counters(rows),
            actual_core_row_iterations=total('recurrent_rows') + arm['spec']['K'] * total('q1_total_target_rows'),
            no_commit_cycles=total('q1_tree_continuous_no_commit_cycles'),
            q1_total_forward_passes=total('q1_total_forward_passes'))
    (root / 'native_tail_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))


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

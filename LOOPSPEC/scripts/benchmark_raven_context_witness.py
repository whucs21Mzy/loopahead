"""Full-source-context q1 candidate retrieval, with no independent forward.

Fixed eight-row/depth-six trees, K8 joint core, ordinary remaining loops,
official chat/normal EOS. A shadow arm records counterfactual candidates but
must leave the baseline tree/cycle/output sequence unchanged.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from benchmark_q1_tail_sources import main as run_matched
from benchmark_raven_native_tail import arms as previous_arms
from benchmark_raven_computed_q1 import summarize as previous_summary
from benchmark_raven_context_repair import finalize as finalize_results


FAMILY = 'raven_context_witness_K8'
FLAG = 'LOOPSPEC_Q1_TREE_CONTEXT_WITNESS'
PREFIX = 'q1_tree_coverage_witness_'
CONTROLS = {name: 'tree8_control' for name in
    ('witness_shadow', 'witness_context', 'witness_mix', 'witness_repair')}


def arms(*, timing_only=False):
    previous = {item['name']: item for item in previous_arms(timing_only=timing_only)}
    control = previous['tree8_control']
    baseline = previous['loopspec_kernels']
    return [{**baseline, 'env': {**baseline['env'], FLAG: 'off'}},
        {**control, 'env': {**control['env'], FLAG: 'off'}}, *[
        {**control, 'name': 'witness_' + mode, 'env': {**control['env'], FLAG: mode}}
        for mode in ('shadow', 'context', 'mix', 'repair')]]


def counters(records):
    total = Counter()
    for record in records:
        total.update({key: value for key, value in record['metrics'].items()
                      if key.startswith(PREFIX)})
    return dict(total)


def summarize(status, records, reference, *, cap):
    report = previous_summary(status, records, reference, cap=cap)
    report['witness'] = counters(records)
    report['notes'].extend([
        'Source q1 rows retain complete input identity; an ancestor suffix match is approximate, not the new input\'s own logits.',
        'Counterfactual candidates are frozen BEFORE the queried input\'s actual q1 readout; only subsequently computed inputs can be scored.',
        'Context/witness retrieval is CPU-only, with no added model forward, top-k tensor readback, private target-block or bonus rollout.',
    ])
    if status['spec']['arm'] == 'fusion':
        for record in records:
            metrics = record['metrics']
            if (metrics.get('q1_total_forward_passes', 0) != metrics.get('q1_tree_calls', 0)
                    or metrics.get('q1_tree_coverage_bonus_probe_calls', 0)
                    or metrics.get('q1_block_calls', 0)):
                report['eligible'] = report['timing_eligible'] = False
                report['notes'].append('Unexpected independent forward/block work.')
        if status['spec']['env'][FLAG] != 'off' and not report['witness'].get(PREFIX + 'publications'):
            report['eligible'] = report['timing_eligible'] = False
            report['notes'].append('Witness memory received no existing q1 rows.')
    return report


def finalize(root):
    root = Path(root)
    finalize_results(root, family=FAMILY, controls=CONTROLS)
    records = json.loads((root / 'model_outputs.json').read_text())
    summary = json.loads((root / 'context_repair_summary.json').read_text())
    for arm in summary['arms']:
        rows = [row for row in records if row['arm'] == arm['name']]
        total = lambda key: sum(row['metrics'].get(key, 0) for row in rows)
        arm.update(witness_mode=arm['spec']['env'][FLAG], witness=counters(rows),
            actual_core_row_iterations=total('recurrent_rows') + arm['spec']['K'] * total('q1_total_target_rows'),
            no_commit_cycles=total('q1_tree_continuous_no_commit_cycles'),
            q1_total_forward_passes=total('q1_total_forward_passes'))
    indexed = {(row['arm'], row['round'], row['prompt_id']): row for row in records}
    comparisons = []
    for key, row in indexed.items():
        if key[0] != 'witness_shadow':
            continue
        control = indexed.get(('tree8_control', *key[1:]))
        if control is None:
            continue
        same = (row['output_ids'] == control['output_ids'] and all(
            row['metrics'].get(metric) == control['metrics'].get(metric) for metric in
            ('pipeline_cycles', 'q1_tree_calls', 'q1_tree_nodes', 'q1_tree_accepted',
             'q1_tree_continuous_grouped_extra_tokens', 'recurrent_rows', 'ordinary_core_model_batches')))
        comparisons.append(dict(round=key[1], prompt_id=key[2], same=same))
    summary['shadow_control_parity'] = comparisons
    (root / 'context_witness_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    if any(not row['same'] for row in comparisons):
        raise RuntimeError('shadow retrieval changed baseline execution')


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', '--output', dest='root', type=Path, required=True)
    parser.add_argument('--timing-only', action='store_true')
    local, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    try:
        run_matched(['--root', str(local.root), *remaining],
            arm_builder=lambda: arms(timing_only=local.timing_only), family=FAMILY,
            report_builder=summarize, scope=__doc__)
    finally:
        if (local.root / 'summary.json').exists():
            finalize(local.root)


if __name__ == '__main__':
    main()

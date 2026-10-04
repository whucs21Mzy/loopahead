"""Same-budget CPU proposal attribution at the first q1 miss on FINAL's path.

Official chat/normal EOS, fixed eight-node/depth-six main tree. The frontier
arm never sends alternative candidates to a GPU. Candidate opportunity is
an upper bound, not measured token/cycle savings; audit CPU overhead too.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from benchmark_q1_tail_sources import main as run_matched
from benchmark_raven_context_witness import arms as witness_arms, summarize as witness_summary
from benchmark_raven_context_repair import finalize as finalize_results


FAMILY = 'raven_q1_frontier_K8'
FLAG = 'LOOPSPEC_Q1_TREE_FRONTIER_LEDGER'
RECORDS = 'LOOPSPEC_Q1_TREE_FRONTIER_RECORDS'
PREFIX = 'q1_tree_coverage_frontier_'
CONTROLS = {'witness_shadow': 'tree8_control', 'frontier_shadow': 'witness_shadow'}
WORK = ('pipeline_cycles', 'q1_tree_calls', 'q1_tree_nodes', 'q1_tree_accepted',
    'q1_tree_continuous_grouped_extra_tokens', 'recurrent_rows', 'ordinary_core_model_batches',
    'q1_total_target_rows', 'q1_total_forward_passes', 'joint_core_model_batches_saved')


def arms(*, timing_only=False):
    chosen = [spec for spec in witness_arms(timing_only=timing_only)
              if spec['name'] in ('loopspec_kernels', 'tree8_control', 'witness_shadow')]
    chosen = [{**spec, 'env': {**spec['env'], FLAG: '0', RECORDS: str(int(not timing_only))}}
              for spec in chosen]
    shadow = chosen[-1]
    return [*chosen, {**shadow, 'name': 'frontier_shadow', 'env': {**shadow['env'], FLAG: '1'}}]


def counters(records):
    total = Counter()
    for row in records:
        total.update({key: value for key, value in row['metrics'].items()
                      if key.startswith(PREFIX) and isinstance(value, (int, float))})
    return dict(total)


def summarize(status, records, reference, *, cap):
    report = witness_summary(status, records, reference, cap=cap)
    report['frontier'] = counters(records)
    if status['spec']['env'][FLAG] == '1':
        # Four extra CPU metadata builds per tree are diagnostics, not the
        # deployed algorithm. This arm measures ledger overhead, NOT speedup.
        report['timing_eligible'] = False
        for row in records:
            m = row['metrics']
            calls = m.get(PREFIX + 'calls', 0)
            if (calls != m['q1_tree_calls']
                    or m.get(PREFIX + 'finished', 0) != calls
                    or m.get(PREFIX + 'selected', 0) != calls
                    or m.get(PREFIX + 'pending') != 0 or m.get(PREFIX + 'records_dropped', 0)
                    or m.get(PREFIX + 'cache_use_missing_owner', 0)):
                report['eligible'] = False
                report['notes'].append('Frontier cohort conservation failed.')
    report['notes'].append('Candidate trees are frozen pre-verification CPU metadata. Only live FINAL-authorized first-miss inputs qualify; no future-label oracle or cycle-speedup claim.')
    return report


def finalize(root):
    root = Path(root)
    finalize_results(root, family=FAMILY, controls=CONTROLS)
    records = json.loads((root / 'model_outputs.json').read_text())
    summary = json.loads((root / 'context_repair_summary.json').read_text())
    detailed = []
    for arm in summary['arms']:
        rows = [row for row in records if row['arm'] == arm['name']]
        arm['frontier'] = counters(rows)
        for row in rows:
            detailed.extend(dict(arm=row['arm'], round=row['round'], prompt_id=row['prompt_id'], **cohort)
                for cohort in row['metrics'].get(PREFIX + 'records', []))
    indexed = {(row['arm'], row['round'], row['prompt_id']): row for row in records}
    comparisons = []
    for (name, round_id, prompt), row in indexed.items():
        if name not in CONTROLS:
            continue
        control = indexed.get((CONTROLS[name], round_id, prompt))
        control_name = CONTROLS[name]
        if control is None and name == 'frontier_shadow':
            control_name = 'tree8_control'
            control = indexed.get((control_name, round_id, prompt))
        if control is not None:
            differences = [key for key in WORK if row['metrics'].get(key) != control['metrics'].get(key)]
            comparisons.append(dict(arm=name, control=control_name, round=round_id, prompt_id=prompt,
                output_equal=row['output_ids'] == control['output_ids'], changed_work_metrics=differences))
    summary['shadow_execution_parity'] = comparisons
    summary['notes'].extend([
        'Shadow arms must keep exact output IDs, cycles, tree topology totals, and model work identical.',
        'Eligible candidate opportunities are deduplicated input positions, not measured cycle savings.',
        'Counterfactual losses are physically used baseline cached FINAL inputs absent from an alternative tree.',
        'Censored/ancestor-lost/earlier-rejected branches cannot earn candidate reward.',
    ])
    (root / 'frontier_cohorts.json').write_text(json.dumps(detailed, ensure_ascii=False, indent=2))
    (root / 'frontier_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    if any(not row['output_equal'] or row['changed_work_metrics'] for row in comparisons):
        raise RuntimeError('read-only frontier changed baseline execution')


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', '--output', dest='root', type=Path, required=True)
    parser.add_argument('--timing-only', action='store_true')
    local, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    try:
        run_matched(['--root', str(local.root), *remaining], family=FAMILY,
            arm_builder=lambda: arms(timing_only=local.timing_only), report_builder=summarize, scope=__doc__)
    finally:
        if (local.root / 'summary.json').exists():
            finalize(local.root)


if __name__ == '__main__':
    main()

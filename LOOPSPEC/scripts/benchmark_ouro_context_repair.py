"""Context-gated top-3 with narrow repair bundles, fixed depth 6/budget 16.

Compare ungated bundles with one/two-token continuation gates, while keeping
stored q1 top-k, all FINAL authority, graph/pipeline and model kernels fixed.
"""
import argparse
import json
from pathlib import Path
import sys

from benchmark_ouro_joint_core import main as core_main
from benchmark_ouro_q1_realization import finalize as realization_finalize
from benchmark_ouro_shallow_cover import arms as shallow_arms
from benchmark_ouro_shallow_repair import compare_output_subset


def arms(root, *, timing_only=False):
    old = {spec['name']: spec for spec in shallow_arms(root, timing_only=timing_only)}
    base = old['shallow16_b3']
    def repair(name, min_tail):
        return {**base, 'name': name, 'env': {**base['env'],
            'LOOPSPEC_Q1_TREE_RESERVE_POLICY': 'context_repair',
            'LOOPSPEC_Q1_TREE_REPAIR_SPAN': '3',
            'LOOPSPEC_Q1_TREE_REPAIR_MIN_TAIL': str(min_tail)}}
    return [old['loopspec_rope_kv'], old['q1_suffix2_compact_b2'],
        old['uniform16_b3'], old['shallow16_b3'], repair('repair_all', 0),
        repair('repair_tail1', 1), repair('repair_tail2', 2)]


def finalize(root):
    realization_finalize(root)
    records = json.loads((root / 'model_outputs.json').read_text())
    reports = json.loads((root / 'realization_summary.json').read_text())['arms']
    specs = {spec['name']: spec for spec in json.loads((root / 'manifest.json').read_text())['specs']}
    rows = []
    for report in reports:
        name = report['name']
        values = [row for row in records if row['arm'] == name]
        total = lambda key: sum(row['metrics'].get(key, 0) for row in values)
        counters = {key: total(key) for key in {key for row in values for key in row['metrics']
            if key.startswith('q1_tree_coverage_repair_')}}
        if counters:
            get = lambda key: counters.get('q1_tree_coverage_repair_' + key, 0)
            if (get('third_considered') != get('third_eligible') + get('third_short')
                    or get('third_eligible') != get('third_opened') + get('third_budget_skipped')):
                raise ValueError('context repair gate counter inconsistency: ' + name)
        comparisons = {control: compare_output_subset(values,
            [row for row in records if row['arm'] == control]) for control in
            ('q1_suffix2_compact_b2', 'uniform16_b3', 'shallow16_b3', 'repair_all')}
        rows.append(dict(**report, context_repair_counters=counters,
            min_tail=specs[name]['env'].get('LOOPSPEC_Q1_TREE_REPAIR_MIN_TAIL'),
            equal_output_comparisons=comparisons,
            history_prepare_seconds=total('q1_tree_coverage_history_prepare_seconds'),
            refill_prepare_seconds=total('q1_tree_coverage_refill_prepare_seconds'),
            refill_ms_per_tree=1000 * total('q1_tree_coverage_refill_prepare_seconds')
                / report['tree_calls'] if report['tree_calls'] else None,
            mean_q1_accept_including_root=report['q1_accepted_inputs'] / report['tree_calls']
                if report['tree_calls'] else None,
            candidate_nodes=total('q1_tree_nodes')))
    (root / 'context_repair_summary.json').write_text(json.dumps(dict(arms=rows,
        notes=[
            'Six-node main spine includes the mandatory root; repairs open only at its first two parent positions.',
            'A third candidate is gated by evidence-backed continuation length under its own context, not by invented probabilities.',
            'Span three means the repair token plus up to two initial narrow-tail tokens; spare slots extend admitted tails.',
            'Missing q1 rows may follow existing historical edges, never invent a token or authorize hidden/KV reuse.',
            'Every accepted input still traverses ordinary remaining loops and ordered FINAL parent checks.',
            'Prepare times are CPU wall times without GPU synchronization; throughput excludes no hidden validation cost.',
            'Output IDs, natural EOS and repetition are retained; only equal-output subsets qualify as strict speedups.']), indent=2))


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', '--output', dest='root', type=Path, required=True)
    parser.add_argument('--timing-only', action='store_true')
    args, _ = parser.parse_known_args()
    original_argv = sys.argv
    sys.argv = [arg for arg in original_argv if arg != '--timing-only']
    try:
        core_main(arm_builder=lambda: arms(args.root, timing_only=args.timing_only))
    finally:
        sys.argv = original_argv
        if (args.root / 'summary.json').exists():
            finalize(args.root)


if __name__ == '__main__':
    main()

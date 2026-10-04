"""Keep a depth-6 spine; widen only layers 1/2 at the same 16-node budget.

Uniform breadth controls separate shallow allocation from simply proposing
more cached tokens. Stored q1 top-k stays four, while expansion is 2/3/4.
All nodes still require q1 and all remaining FINAL loops, with natural EOS.
"""
import argparse
import json
from pathlib import Path
import sys

from benchmark_ouro_joint_core import main as core_main
from benchmark_ouro_q1_realization import arms as realization_arms, finalize as realization_finalize
from benchmark_ouro_shallow_repair import compare_output_subset, finalize as repair_finalize


def arms(root, *, timing_only=False):
    previous = {spec['name']: spec for spec in realization_arms(root)}
    base = previous['q1_suffix2_compact_b2']
    diagnostics = dict(LOOPSPEC_Q1_TREE_STRUCTURE_LEDGER=str(int(not timing_only)),
                       LOOPSPEC_Q1_TREE_SURVIVAL_RECORDS=str(int(not timing_only)))

    def variant(name, breadth=2, *, priority=True, shallow=False):
        return {**base, 'name': name, 'env': {**base['env'], **diagnostics,
            'LOOPSPEC_Q1_TREE_Q1_PRIORITY': str(int(priority)),
            'LOOPSPEC_Q1_TREE_RESERVE_POLICY': 'shallow' if shallow else 'breadth',
            'LOOPSPEC_Q1_TREE_SHALLOW_DEPTH': '2',
            'LOOPSPEC_Q1_TREE_EXPANSION_BREADTH': str(breadth)}}

    return [previous['loopspec_rope_kv'],
        variant('q1_suffix2_compact_b2', priority=False),
        variant('priority16_d6'), variant('uniform16_b3', 3),
        variant('uniform16_b4', 4), variant('shallow16_b2', 2, shallow=True),
        variant('shallow16_b3', 3, shallow=True),
        variant('shallow16_b4', 4, shallow=True)]


def finalize(root):
    repair_finalize(root)
    records = json.loads((root / 'model_outputs.json').read_text())
    reports = json.loads((root / 'shallow_repair_summary.json').read_text())['arms']
    structures = {row['arm']: row for row in json.loads(
        (root / 'tree_structure_summary.json').read_text())['arms']}
    manifest = json.loads((root / 'manifest.json').read_text())
    specs = {spec['name']: spec for spec in manifest['specs']}
    rows = []
    for report in reports:
        name = report['name']
        detail = structures[name]
        spec = specs[name]
        values = [row for row in records if row['arm'] == name]
        paired_control = ('priority16_d6' if name == 'shallow16_b2' else
            'uniform16_b' + name[-1] if name.startswith('shallow16_b') else None)
        paired = compare_output_subset(values, [row for row in records
            if row['arm'] == paired_control]) if paired_control else None
        violations = []
        shape_calls = full_depth_calls = 0
        for request in values:
            for cohort in request['metrics'].get('q1_tree_survival_records', []):
                for selection in cohort['structure']['selections']:
                    if selection['segment'] != 'main':
                        continue
                    shape_calls += 1
                    nodes = selection['candidate_nodes']
                    by_id = {node['node_index']: node for node in nodes}
                    child_counts = {}
                    for node in nodes:
                        parent = node['parent_node_index']
                        if parent is not None:
                            child_counts[parent] = child_counts.get(parent, 0) + 1
                    full_depth_calls += int(any(node['depth'] == 5 for node in nodes))
                    if spec['env'].get('LOOPSPEC_Q1_TREE_RESERVE_POLICY') == 'shallow':
                        breadth = int(spec['env']['LOOPSPEC_Q1_TREE_EXPANSION_BREADTH'])
                        for parent, count in child_counts.items():
                            allowed = breadth if by_id[parent]['depth'] < 2 else 1
                            if count > allowed:
                                violations.append(dict(prompt_id=request['prompt_id'],
                                    round=request['round'], branch=cohort['branch'],
                                    parent_depth=by_id[parent]['depth'], children=count))
        if violations:
            raise ValueError(f'shallow tree violated depth-limited fanout: {name}: {violations[:3]}')
        rows.append(dict(**report,
            expansion_breadth=int(spec['env'].get('LOOPSPEC_Q1_TREE_EXPANSION_BREADTH', '2')),
            shallow_fanout_checks=dict(calls=shape_calls, violations=violations),
            depth6_available_calls=full_depth_calls,
            depth6_available_fraction=full_depth_calls / shape_calls if shape_calls else None,
            equal_breadth_control=paired_control,
            equal_breadth_control_comparison=paired,
            first_q1_miss_cached_rank=detail['first_q1_miss_cached_rank'],
            q1_miss_cache_coverage=detail['q1_miss_cache_coverage'],
            first_q1_miss_depth_rank=detail['first_q1_miss_depth_rank']))
    (root / 'shallow_cover_summary.json').write_text(json.dumps(dict(arms=rows,
        scope='depth-6, 16-node, layers-1/2 widening screening',
        notes=[
            'Depth 6 includes mandatory root depth 0; later parent depths >=2 have at most one child in shallow arms.',
            'The cached top-1 main spine is protected when causal proposal evidence exists; missing evidence is not invented.',
            'Uniform and shallow arms share expansion breadth, node budget, gate, memory updates and remaining FINAL authority.',
            'Miss ranks snapshot the builder row before current verification; in-cache misses are proposal selection losses.',
            'Leaf and acceptance-limit stops remain censored, not q1 rejections.',
            'Natural-EOS outputs, repetition fractions and exact-output comparisons remain visible.']), indent=2))


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', '--output', dest='root', type=Path, required=True)
    parser.add_argument('--timing-only', action='store_true',
        help='Disable detailed CPU accounting/records; keep aggregated coverage and outputs.')
    args, _ = parser.parse_known_args()
    original_argv = sys.argv
    # core_main owns the shared benchmark arguments, not this local flag.
    sys.argv = [arg for arg in original_argv if arg != '--timing-only']
    try:
        core_main(arm_builder=lambda: arms(args.root, timing_only=args.timing_only))
    finally:
        sys.argv = original_argv
        if (args.root / 'summary.json').exists():
            (realization_finalize if args.timing_only else finalize)(args.root)


if __name__ == '__main__':
    main()

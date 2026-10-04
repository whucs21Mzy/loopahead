"""Ouro shallow backups vs reduced unused depth, normal EOS, fresh controls.

Use existing spread allocation, not a new verifier: protect the same q1
spine, then prefer backup rank and shallow spine position over deep backups.
Priority-only controls isolate history eviction from off-spine allocation.
Compact buckets track each semantic node budget. All FINAL loops still run.
"""
import argparse
import json
from pathlib import Path

from benchmark_ouro_joint_core import main as core_main
from benchmark_ouro_q1_realization import arms as realization_arms, finalize as realization_finalize


def compare_output_subset(values, reference):
    refs = {(row['round'], row['prompt_id']): row for row in reference}
    pairs = [(row, refs.get((row['round'], row['prompt_id']))) for row in values]
    exact = [(row, ref) for row, ref in pairs if ref is not None
        and row['prompt_token_ids'] == ref['prompt_token_ids'] and row['output_ids'] == ref['output_ids']]
    def totals(rows):
        tokens = sum(row['metrics']['decode_tokens'] for row in rows)
        seconds = sum(row['metrics']['decode_seconds'] for row in rows)
        cycles = sum(row['metrics']['pipeline_cycles'] for row in rows)
        return dict(tokens=tokens, seconds=seconds, cycles=cycles,
                    tok_s=tokens / seconds if seconds else None)
    left, right = totals([ref for _, ref in exact]), totals([row for row, _ in exact])
    return dict(exact_requests=len(exact), requests=len(values),
        reference_present=bool(reference), strict_reference=left, strict_matched=right,
        strict_speedup=right['tok_s'] / left['tok_s'] if left['tok_s'] else None,
        strict_cycle_reduction=1-right['cycles']/left['cycles'] if left['cycles'] else None)


def arms(root):
    previous = {spec['name']: spec for spec in realization_arms(root)}
    current = previous['q1_suffix2_compact_b2']
    diagnostics = dict(LOOPSPEC_Q1_TREE_STRUCTURE_LEDGER='1',
                       LOOPSPEC_Q1_TREE_SURVIVAL_RECORDS='1')
    def variant(name, *, nodes=16, depth=6, priority=False, policy='breadth'):
        return {**current, 'name': name, 'nodes': nodes, 'depth': depth,
            'block_min': min(6, depth), 'mode': 'online' + str(nodes),
            'env': {**current['env'], **diagnostics,
                'LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS': '4,8' if nodes == 8 else '4,8,16',
                'LOOPSPEC_Q1_TREE_Q1_PRIORITY': str(int(priority)),
                'LOOPSPEC_Q1_TREE_RESERVE_POLICY': policy}}
    return [previous['loopspec_rope_kv'], variant('q1_suffix2_compact_b2'),
        variant('budget16_d4', depth=4),
        variant('budget8_d6', nodes=8), variant('budget8_d4', nodes=8, depth=4),
        variant('priority16_d6', priority=True),
        variant('repair16_d6', priority=True, policy='spread'),
        variant('priority8_d4', nodes=8, depth=4, priority=True),
        variant('repair8_d4', nodes=8, depth=4, priority=True, policy='spread'),
        variant('priority8_d6', nodes=8, priority=True),
        variant('repair8_d6', nodes=8, priority=True, policy='spread')]


def finalize(root):
    realization_finalize(root)
    records = json.loads((root / 'model_outputs.json').read_text())
    manifest = json.loads((root / 'manifest.json').read_text())
    specs = {spec['name']: spec for spec in manifest['specs']}
    realization = json.loads((root / 'realization_summary.json').read_text())
    structure = json.loads((root / 'tree_structure_summary.json').read_text())
    structure_by_name = {row['arm']: row for row in structure['arms']}
    rows = []
    for arm in realization['arms']:
        selected = [r for r in records if r['arm'] == arm['name']]
        count = lambda key: sum(r['metrics'].get(key, 0) for r in selected)
        calls = arm['tree_calls']
        candidate_nodes = count('q1_tree_nodes')
        reachable = count('q1_tree_survival_structure_reachable_nodes')
        graph_rows = arm['tree_rows']
        spec = specs[arm['name']]
        detail = structure_by_name[arm['name']]
        priority_name = 'priority' + arm['name'][len('repair'):] if arm['name'].startswith('repair') else None
        priority_compare = compare_output_subset(selected, [r for r in records if r['arm'] == priority_name]) if priority_name else None
        rows.append(dict(**arm, nodes=spec['nodes'] if spec['arm'] == 'fusion' else 0,
            depth=spec['depth'] if spec['arm'] == 'fusion' else None,
            protected_spine=spec['env'].get('LOOPSPEC_Q1_TREE_Q1_PRIORITY') == '1',
            allocation=spec['env'].get('LOOPSPEC_Q1_TREE_RESERVE_POLICY', 'breadth'),
            candidate_nodes=candidate_nodes, reachable_candidate_nodes=reachable,
            logically_unvisited_candidate_nodes=candidate_nodes-reachable,
            padding_graph_rows=graph_rows-candidate_nodes,
            mean_candidate_nodes=candidate_nodes/calls if calls else None,
            mean_graph_width=graph_rows/calls if calls else None,
            nonroot_finals_per_100_graph_rows=100*arm['nonroot_final_positions']/graph_rows if graph_rows else None,
            mean_q1_accept_including_root=arm['q1_accepted_inputs']/calls if calls else None,
            priority_only_control_comparison=priority_compare,
            no_repetitive_requests=all(row['repeated_8gram_fraction'] < .03 for row in arm['per_prompt']),
            depth_rows=detail['depth_rows'], cached_q1_rank_rows=detail['cached_q1_rank_rows'],
            first_q1_miss_depth=detail['first_q1_miss_depth'],
            final_exact_length=detail['final_exact_length']))
    (root / 'shallow_repair_summary.json').write_text(json.dumps(dict(
        arms=rows, interpretation=[
            'All tree arms have identical q1 memory/update settings, gate 2, full remaining loops, and generic model kernels.',
            'Compare priority with repair at equal depth/budget to isolate spread allocation; current vs priority also changes history admission.',
            'Node/depth reductions deliberately change graph width and can change BF16 trajectories; exact-output subsets are shown separately.',
            'Logically unvisited means the parent was absent from the q1 selected path, not that its GPU computation was skipped.',
            'Padding and real off-path nodes have separate cost counters; FINAL node coverage is not identical to cycles saved.',
            'This is a fixed six-prompt screening, not a full benchmark accuracy result.']), indent=2))


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', '--output', dest='root', type=Path, required=True)
    args, _ = parser.parse_known_args()
    try:
        core_main(arm_builder=lambda: arms(args.root))
    finally:
        if (args.root / 'summary.json').exists():
            finalize(args.root)


if __name__ == '__main__':
    main()

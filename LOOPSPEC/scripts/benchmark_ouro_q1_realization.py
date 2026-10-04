"""Non-repetitive q1-to-FINAL coverage, with matched generic kernels.

Short suffix logits are proposals, never exact-context hidden/KV reuse.
Use natural EOS and save every output, including numerical trajectory changes.
The committed/local pair isolates early branch-local q1 evidence. All tree
arms retain the same 16-node graph, depth 6, acceptance gate 2 and FINAL loops.
"""
import argparse
import json
from pathlib import Path

from benchmark_ouro_joint_core import main as core_main
from benchmark_ouro_rope_kv import arms as kv_arms
from benchmark_ouro_core_gain import finalize as export_results
from benchmark_chat_exploration import repetition


def arms(root):
    specs = {s['name']: s for s in kv_arms(root)}
    base = specs['joint_rope_kv']
    def variant(name, **env):
        return {**base, 'name': name, 'env': {**base['env'], **env}}
    def suffix(name, length, *, early, min_path=3):
        return variant(name, **{
            'LOOPSPEC_Q1_TREE_SUFFIX_BACKOFF': str(length),
            'LOOPSPEC_Q1_TREE_SUFFIX_SUPPORT': '1',
            'LOOPSPEC_Q1_TREE_SUFFIX_LONGEST': '1',
            'LOOPSPEC_Q1_TREE_SUFFIX_LOCAL': str(int(early)),
            'LOOPSPEC_Q1_TREE_LOGIT_ONLY_MIN_PATH': str(min_path),
        })
    def ranked(name, length):
        spec = suffix(name, length, early=True)
        return {**spec, 'env': {**spec['env'], 'LOOPSPEC_Q1_TREE_SUFFIX_CROSS_TIER': '1'}}
    def compact(name, *, early=True, breadth=None):
        spec = suffix(name, 2, early=early)
        env = {**spec['env'], 'LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS': '4,8,16'}
        if breadth is not None:
            env['LOOPSPEC_Q1_TREE_EXPANSION_BREADTH'] = str(breadth)
        return {**spec, 'env': env}
    priority = suffix('q1_suffix2_priority', 2, early=True)
    structure = compact('q1_suffix2_structure', breadth=2)
    return [specs['loopspec_rope_kv'], base,
        suffix('q1_suffix2_committed', 2, early=False),
        suffix('q1_suffix2_early', 2, early=True),
        suffix('q1_suffix1_early', 1, early=True),
        ranked('q1_suffix2_ranked', 2), ranked('q1_suffix1_ranked', 1),
        suffix('q1_suffix2_min4', 2, early=True, min_path=4),
        {**priority, 'env': {**priority['env'],
            'LOOPSPEC_Q1_TREE_Q1_PRIORITY': '1'}},
        {**base, 'name': 'joint_compact', 'env': {
            **base['env'], 'LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS': '4,8,16'}},
        compact('q1_suffix2_compact_committed', early=False),
        compact('q1_suffix2_compact_early'),
        compact('q1_suffix2_compact_b2', breadth=2),
        {**structure, 'env': {**structure['env'],
            'LOOPSPEC_Q1_TREE_STRUCTURE_LEDGER': '1',
            'LOOPSPEC_Q1_TREE_SURVIVAL_RECORDS': '1'}},
        variant('q1_future_all', LOOPSPEC_Q1_TREE_FUTURE_LOGITS='all',
                LOOPSPEC_Q1_TREE_FUTURE_MIN_PATH='3')]


def finalize(root):
    export_results(root)
    rows = json.loads((root / 'model_outputs.json').read_text())
    reports = json.loads((root / 'summary.json').read_text())
    def key(row):
        return row['round'], row['prompt_id']
    references = {name: {key(r): r for r in rows if r['arm'] == name}
                  for name in ('loopspec_rope_kv', 'joint_rope_kv', 'q1_suffix2_compact_b2')}
    def totals(values):
        tokens = sum(r['metrics']['decode_tokens'] for r in values)
        seconds = sum(r['metrics']['decode_seconds'] for r in values)
        cycles = sum(r['metrics']['pipeline_cycles'] for r in values)
        return dict(tokens=tokens, seconds=seconds, cycles=cycles,
                    tok_s=tokens / seconds if seconds else None,
                    cycles_per_token=cycles / tokens if tokens else None)
    summary = []
    for report in reports:
        values = [r for r in rows if r['arm'] == report['name']]
        count = lambda name: sum(r['metrics'].get(name, 0) for r in values)
        total = totals(values)
        covered = count('q1_tree_continuous_covered_positions')
        nonroot = count('q1_tree_continuous_covered_nonroot_positions')
        calls = count('q1_tree_calls')
        comparisons = {}
        for name, reference in references.items():
            matched = [r for r in values if key(r) in reference
                       and r['prompt_token_ids'] == reference[key(r)]['prompt_token_ids']
                       and r['output_ids'] == reference[key(r)]['output_ids']]
            left = totals([reference[key(r)] for r in matched])
            right = totals(matched)
            comparisons[name] = dict(exact_requests=len(matched), requests=len(values),
                all_ids_exact=bool(values) and len(matched) == len(values),
                strict_matched=right, strict_reference=left,
                strict_speedup=right['tok_s'] / left['tok_s'] if left['tok_s'] else None)
        summary.append(dict(name=report['name'], **total, requests=len(values),
            natural_eos_requests=sum(r['finish_reason'].get('type') == 'stop' for r in values),
            tree_calls=calls, q1_accepted_inputs=count('q1_tree_accepted'),
            covered_final_positions=covered, nonroot_final_positions=nonroot,
            coverage_ratio=covered / total['tokens'] if total['tokens'] else None,
            nonroot_finals_per_call=nonroot / calls if calls else None,
            grouped_extra_tokens=count('q1_tree_continuous_grouped_extra_tokens'),
            actual_core_batches=report.get('actual_core_model_batches'),
            tree_rows=count('q1_tree_target_rows'), comparisons=comparisons,
            cross_tier_committed_wins=count('q1_tree_coverage_suffix_cross_tier_committed_wins'),
            cross_tier_local_wins=count('q1_tree_coverage_suffix_cross_tier_local_wins'),
            future_bonus_present=count('q1_tree_coverage_future_bonus_present'),
            future_bonus_missing=count('q1_tree_coverage_future_bonus_missing'),
            per_prompt=[dict(prompt_id=r['prompt_id'], round=r['round'], **totals([r]),
                repeated_8gram_fraction=repetition(r['output_ids']),
                covered_final_positions=r['metrics'].get('q1_tree_continuous_covered_positions', 0),
                nonroot_final_positions=r['metrics'].get('q1_tree_continuous_covered_nonroot_positions', 0))
                for r in values]))
    (root / 'realization_summary.json').write_text(json.dumps(dict(
        arms=summary, scope='official-chat normal-EOS non-repetitive input screening',
        notes=['Different output trajectories are not strict lossless speedup comparisons.',
               'Covered positions require physical q1 state/KV reuse followed by ordered FINAL submission.',
               'Short suffix rows only propose tokens; all remaining loops and parent FINAL checks run.',
               'Fixed graph budget is not fixed actual workload: tree call/row counts are reported.']), indent=2))
    if any('q1_tree_survival_structure_calls' in row['metrics'] for row in rows):
        from summarize_tree_structure import finalize as structure_finalize
        structure_finalize(root)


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

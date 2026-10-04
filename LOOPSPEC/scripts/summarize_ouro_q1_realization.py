"""Offline cross-card audit; never infer exact speedups from unequal IDs."""
import argparse
import json
from pathlib import Path

from benchmark_chat_exploration import repetition
from raven_chat_quality import answer_quality


def review(roots, candidate='q1_suffix2_compact_b2'):
    cards, outputs = [], []
    combined = {}
    for root in roots:
        summary = json.loads((root / 'realization_summary.json').read_text())
        records = json.loads((root / 'model_outputs.json').read_text())
        manifest = json.loads((root / 'manifest.json').read_text())
        cases = json.loads((root / 'cases.json').read_text())
        by_name = {r['name']: r for r in summary['arms']}
        names = ('loopspec_rope_kv', 'joint_rope_kv', candidate)
        if not (root / 'complete.json').exists() or any(n not in by_name for n in names):
            raise RuntimeError('incomplete comparison: ' + str(root))
        card = dict(root=str(root.resolve()), gpu=manifest['gpu'],
            source_digest=manifest['strict_source_digest'], arms={n: by_name[n] for n in names})
        card['measured_speedup_vs_optimized_loopspec'] = by_name[candidate]['tok_s'] / by_name[names[0]]['tok_s']
        card['measured_speedup_vs_previous_fusion'] = by_name[candidate]['tok_s'] / by_name[names[1]]['tok_s']
        cards.append(card)
        for name in names:
            totals = combined.setdefault(name, dict(tokens=0, seconds=0., cycles=0,
                requests=0, covered_final_positions=0, nonroot_final_positions=0,
                tree_calls=0, tree_rows=0, q1_accepted_inputs=0))
            for key in tuple(totals):
                totals[key] += by_name[name][key]
        for row in records:
            if row['arm'] != candidate:
                continue
            expected = cases[row['prompt_id']]['expected']
            outputs.append(dict(gpu=manifest['gpu'], round=row['round'],
                prompt_id=row['prompt_id'], name=cases[row['prompt_id']]['name'],
                repeated_8gram_fraction=repetition(row['output_ids']),
                finish_reason=row['finish_reason'], text=row['text'],
                quality=answer_quality(row['text'], expected) if expected is not None
                else dict(answer_status='not_scored', manual_review_required=True)))
    for totals in combined.values():
        totals.update(tok_s=totals['tokens'] / totals['seconds'],
            cycles_per_token=totals['cycles'] / totals['tokens'],
            coverage_ratio=totals['covered_final_positions'] / totals['tokens'],
            nonroot_finals_per_100_tree_rows=100 * totals['nonroot_final_positions'] / totals['tree_rows']
                if totals['tree_rows'] else None,
            q1_accepted_inputs_per_call=totals['q1_accepted_inputs'] / totals['tree_calls']
                if totals['tree_calls'] else None)
    strict_pairs = [c['arms'][candidate]['comparisons']['loopspec_rope_kv'] for c in cards]
    strict = {}
    for side in ('strict_matched', 'strict_reference'):
        values = {k: sum(p[side][k] for p in strict_pairs) for k in ('tokens', 'seconds', 'cycles')}
        values['tok_s'] = values['tokens'] / values['seconds'] if values['seconds'] else None
        strict[side] = values
    strict['exact_requests'] = sum(p['exact_requests'] for p in strict_pairs)
    strict['requests'] = sum(p['requests'] for p in strict_pairs)
    strict['speedup'] = (strict['strict_matched']['tok_s'] / strict['strict_reference']['tok_s']
                        if strict['strict_reference']['tok_s'] else None)
    strict['cycle_reduction'] = (1 - strict['strict_matched']['cycles'] / strict['strict_reference']['cycles']
                                if strict['strict_reference']['cycles'] else None)
    best = combined[candidate]
    old = combined['joint_rope_kv']
    return dict(candidate=candidate, cards=cards, pooled=combined, strict_output_subset=strict,
        nonroot_final_gain_vs_previous=best['nonroot_final_positions'] / old['nonroot_final_positions'],
        outputs=outputs,
        notes=['Throughput pools decode tokens/seconds, not arithmetic averages of request TPS.',
               'Both controls receive the same generic SiLU/RoPE/KV optimization; kernel gains are not credited to the algorithm.',
               'Strict subset is selected by exact prompt and completion IDs, not answer correctness.',
               'The house-flip arithmetic answer remains wrong; this screening does not establish benchmark accuracy.',
               'Higher total FINAL coverage does not imply higher acceptance length per tree call.',
               'Cross-tier suffix ranking was implemented but not promoted: no clear benefit.',
               'The early-versus-committed timing ablation is separate (v1/v2), and shows only a small extra early-update benefit.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--roots', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = review(args.roots)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(dict(pooled=result['pooled'], strict=result['strict_output_subset']), indent=2))


if __name__ == '__main__':
    main()

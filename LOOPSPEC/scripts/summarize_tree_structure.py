"""Offline depth/rank/miss/FINAL accounting; never infers missing diagnostics."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re


PREFIX = 'q1_tree_survival_structure_'
PHASES = ('candidate', 'reachable', 'selected', 'cache_used', 'final', 'final_cache_used',
          'final_prediction_compared', 'final_prediction_matched')


def summarize(records):
    grouped = defaultdict(list)
    for row in records:
        grouped[row['arm']].append(row)
    reports = []
    for arm, rows in grouped.items():
        totals = Counter()
        cohort_rows = []
        checks = []
        instrumented = 0
        for row in rows:
            metrics = row['metrics']
            if PREFIX + 'calls' not in metrics:
                continue
            instrumented += 1
            current = {key[len(PREFIX):]: value for key, value in metrics.items() if key.startswith(PREFIX)}
            totals.update(current)
            def count(phase):
                return current.get(phase + '_nodes', 0)
            valid = (current['calls'] == metrics['q1_tree_survival_calls']
                and count('candidate') == metrics['q1_tree_nodes']
                and count('selected') == metrics['q1_tree_accepted']
                and count('final') == metrics['q1_tree_survival_final_nodes']
                and count('final_cache_used') == metrics['q1_tree_survival_final_cache_used_nodes']
                and count('final_cache_used') <= count('final') <= count('selected') <= count('candidate')
                and count('selected') <= count('reachable') <= count('candidate'))
            for phase in PHASES:
                for pattern in (rf'depth_\d+_{phase}', rf'cached_rank_(root|unknown|outside|\d+)_{phase}',
                                rf'sibling_rank_(root|\d+)_{phase}'):
                    valid &= sum(value for key, value in current.items() if re.fullmatch(pattern, key)) == count(phase)
            for stage in ('local', 'final'):
                valid &= sum(value for key, value in current.items()
                    if re.fullmatch(stage + r'_exact_len_\d+', key)) == current['calls']
            valid &= sum(value for key, value in current.items() if key.startswith('outcome_')) == current['calls']
            if any(key.startswith('q1_first_miss_cached_rank_') for key in current):
                miss_count = current.get('q1_stop_q1_miss', 0)
                valid &= sum(value for key, value in current.items()
                    if key.startswith('q1_first_miss_cached_rank_')) == miss_count
                valid &= sum(current.get('q1_miss_' + category, 0)
                    for category in ('in_cache', 'outside_cache', 'no_row')) == miss_count
            checks.append(dict(prompt_id=row['prompt_id'], round=row['round'], valid=bool(valid)))
            if not valid:
                raise ValueError(f'tree structure accounting inconsistency: {arm}, {checks[-1]}')
            for cohort in metrics.get('q1_tree_survival_records', []):
                structure = cohort.get('structure')
                if structure is None:
                    raise ValueError('structure-instrumented request has a legacy cohort record')
                cohort_rows.append(dict(prompt_id=row['prompt_id'], round=row['round'],
                    branch=cohort['branch'], root_absolute_index=len(cohort['root_context']) - 1,
                    local_accepted_inputs=len(cohort['path_tokens']),
                    local_accepted_nonroot=max(0, len(cohort['path_tokens']) - 1),
                    graph_width=cohort['graph_width'], outcome=cohort['outcome'],
                    final_realized_inputs=cohort['final_nodes'],
                    final_realized_nonroot=max(0, cohort['final_nodes'] - 1),
                    final_cache_used_inputs=cohort['final_cache_used_nodes'],
                    first_final_reject_depth=structure['first_final_reject_depth'],
                    first_final_reject_absolute_index=structure['first_final_reject_absolute_index'],
                    first_final_prediction_mismatch_depth=structure['first_final_prediction_mismatch_depth'],
                    selections=[{key: selection.get(key) for key in ('segment', 'depth_offset',
                        'stop_reason', 'first_q1_miss_depth', 'tail_child_count', 'max_accept',
                        'tail_cached_topk', 'next_token_cached_rank', 'next_token_cached_source')}
                        for selection in structure['selections']],
                    accepted_node_ranks=[dict(depth=node['depth'], segment=node['segment'],
                        node_index=node['node_index'], sibling_rank=node['sibling_rank'],
                        cached_q1_rank=node['cached_q1_rank'], rank_source=node['rank_source'], source=node['source'])
                        for node in structure['accepted_nodes']],
                    final_realized_nodes=structure['final_realized_nodes']))
        def table(pattern, labels, *, numeric=False):
            buckets = {}
            for key, value in totals.items():
                match = re.fullmatch(pattern, key)
                if match:
                    groups = match.groups()
                    bucket = buckets.setdefault(groups[:-1], {phase: 0 for phase in PHASES})
                    bucket[groups[-1]] = value
            result = []
            for index, bucket in sorted(buckets.items(), key=lambda item: (
                    int(item[0][0]) if numeric else 0, item[0])):
                result.append(dict(zip(labels, index), **bucket,
                    q1_selection_given_reachable=bucket['selected'] / bucket['reachable'] if bucket['reachable'] else None,
                    final_given_q1_selected=bucket['final'] / bucket['selected'] if bucket['selected'] else None))
            return result
        phase_re = '(' + '|'.join(PHASES) + ')'
        calls = totals.get('calls', 0)
        tokens = sum(row['metrics'].get('decode_tokens', 0) for row in rows)
        seconds = sum(row['metrics'].get('decode_seconds', 0) for row in rows)
        reports.append(dict(arm=arm, requests=len(rows), instrumented_requests=instrumented,
            instrumentation_present=bool(instrumented), calls=calls,
            throughput_tok_s=tokens / seconds if seconds else None,
            pipeline_cycles=sum(row['metrics'].get('pipeline_cycles', 0) for row in rows),
            candidate_nodes=totals.get('candidate_nodes', 0),
            selected_input_nodes=totals.get('selected_nodes', 0),
            final_realized_input_nodes=totals.get('final_nodes', 0),
            final_unique_covered_positions=sum(row['metrics'].get('q1_tree_continuous_covered_positions', 0) for row in rows),
            mean_final_inputs_per_call=totals['final_nodes'] / calls if calls else None,
            depth_rows=table(r'depth_(\d+)_' + phase_re, ('depth',), numeric=True),
            cached_q1_rank_rows=table(r'cached_rank_(root|unknown|outside|\d+)_' + phase_re, ('cached_q1_rank',)),
            sibling_rank_rows=table(r'sibling_rank_(root|\d+)_' + phase_re, ('sibling_rank',)),
            depth_cached_q1_rank_rows=table(r'depth_(\d+)_cached_rank_(root|unknown|outside|\d+)_' + phase_re,
                ('depth', 'cached_q1_rank'), numeric=True),
            q1_stop_reasons={key[len('q1_stop_'):]: value for key, value in totals.items() if key.startswith('q1_stop_')},
            first_q1_miss_depth={key[len('q1_first_miss_depth_'):]: value for key, value in totals.items()
                if key.startswith('q1_first_miss_depth_')},
            first_q1_miss_cached_rank={key[len('q1_first_miss_cached_rank_'):]: value for key, value in totals.items()
                if key.startswith('q1_first_miss_cached_rank_')},
            q1_miss_cache_coverage={category: totals['q1_miss_' + category]
                for category in ('in_cache', 'outside_cache', 'no_row')},
            first_q1_miss_depth_rank={key[len('q1_miss_at_depth_'):]: value for key, value in totals.items()
                if key.startswith('q1_miss_at_depth_')},
            first_final_reject_depth={key[len('final_first_reject_depth_'):]: value for key, value in totals.items()
                if key.startswith('final_first_reject_depth_')},
            local_exact_length={key[len('local_exact_len_'):]: value for key, value in totals.items()
                if key.startswith('local_exact_len_')},
            final_exact_length={key[len('final_exact_len_'):]: value for key, value in totals.items()
                if key.startswith('final_exact_len_')},
            accounting_checks=checks, cohorts=cohort_rows))
    return dict(schema_version=1, arms=reports, notes=[
        'Depth is zero-based; mandatory root inputs are not additional guessed tokens.',
        'Candidate rank is cached q1 evidence at construction; rank_source labels exact/backoff/local rows. It is not current verifier top-k rank.',
        'Rank 0 means outside a known cached top-k; null/unknown means no builder row. Serialized sibling rank is reported separately.',
        'q1_miss means the next greedy prediction has no candidate child; leaf and acceptance cap are censored, not misses.',
        'Missed-token cached ranks use the pre-verification row snapshot; positive ranks mean a cached token was omitted by draft selection, not new evidence from this verification.',
        'Final rejection depth 0 is a rejected root, negative depths are rejected ancestors; positive depths are rejected tree suffix inputs.',
        'A bonus prediction mismatch after all tree inputs reached FINAL does not reject a tree input.',
        'Cohort node counts may overlap; final_unique_covered_positions is the separate physical-reuse ledger, not a sum of cohorts.',
        'Instrumentation is opt-in and CPU-only; instrumented throughput includes accounting/serialization overhead.'])


def finalize(root):
    root = Path(root)
    records = json.loads((root / 'model_outputs.json').read_text())
    report = summarize(records)
    (root / 'tree_structure_summary.json').write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    report = finalize(args.root)
    print(json.dumps([dict(arm=row['arm'], calls=row['calls'],
        instrumented_requests=row['instrumented_requests']) for row in report['arms']]))


if __name__ == '__main__':
    main()

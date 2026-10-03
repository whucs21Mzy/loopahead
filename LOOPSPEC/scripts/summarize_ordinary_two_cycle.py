"""Pair ordinary two-cycle A/B outputs and count actual decision readbacks."""
import argparse
import json
from pathlib import Path


def summarize(directory, arms=('off', 'on'), request_modes=None, reference_arm='off'):
    request_modes = request_modes or ['online16'] * len(arms)
    if len(request_modes) != len(arms):
        raise ValueError('one request mode is required per arm')
    groups = {arm: json.loads((directory / arm / mode / 'requests.json').read_text())
              for arm, mode in zip(arms, request_modes, strict=True)}
    reference = {(row['round'], row['prompt_id'], row['length']): row for row in groups[reference_arm]}
    if len(reference) != len(groups[reference_arm]):
        raise ValueError('duplicate baseline request identity')
    for arm, rows in groups.items():
        if len(rows) != len(reference) or set(reference) != {
                (row['round'], row['prompt_id'], row['length']) for row in rows}:
            raise ValueError(f'A/B request identities differ: {arm}')
    result = {}
    for arm, rows in groups.items():
        result[arm] = {}
        for length in sorted({row['length'] for row in rows}):
            selected = [row for row in rows if row['length'] == length]
            def total(key):
                return sum(row['metrics'].get(key, 0) for row in selected)
            names = {key for row in selected for key in row['metrics']
                     if key.startswith(('raven_ordinary_two_', 'raven_ordinary_causal_', 'raven_causal_block_', 'raven_ordinary_patch_', 'raven_ordinary_coalesced_', 'raven_ordinary_wait_'))}
            matches, mismatches = 0, []
            for row in selected:
                key = row['round'], row['prompt_id'], row['length']
                expected, actual = reference[key]['output_ids'], row['output_ids']
                if expected is None or actual is None:
                    raise ValueError('missing output IDs; launch with --save-output-ids')
                if expected == actual:
                    matches += 1
                else:
                    position = next((i for i, (a, b) in enumerate(zip(expected, actual)) if a != b),
                                    min(len(expected), len(actual)))
                    mismatches.append({'request': key, 'first_mismatch': position})
            result[arm][length] = {
                'requests': len(selected),
                'full_length_requests': sum(row['completion_tokens'] == length for row in selected),
                'exact_id_matches': matches, 'mismatches': mismatches,
                'tok_s': total('decode_tokens') / total('decode_seconds'),
                'mean_decode_ms_per_token': 1000 * total('decode_seconds') / total('decode_tokens'),
                'per_request_tok_s': [row['metrics']['decode_tok_s'] for row in selected],
                **{key: total(key) for key in (
                    'pipeline_cycles', 'recurrent_rows', 'post_rows', 'pre_rows',
                    'decode_seconds', 'decode_tokens', 'ordinary_core_graph_launches', 'ordinary_core_fused_cycles',
                    'decision_readback_batches', 'decision_read_sync_wait_seconds',
                    'decision_read_cpu_after_sync_seconds',
                    'q1_tree_calls', 'q1_tree_nodes', 'q1_tree_accepted',
                    'first_accept', 'first_reject', 'second_accept', 'second_reject',
                    'second_skip', 'raven_block_target_core_rows', 'q1_block_calls')},
                **{key: total(key) for key in (
                    'raven_block_snapshot_rows', 'raven_block_snapshot_skipped_short',
                    'raven_block_target_core_launches', 'raven_block_target_post_rows',
                    'raven_block_net_cycle_gate_calls', 'raven_block_net_cycle_gate_skips',
                    'raven_block_net_cycle_gate_probes', 'q1_block_tokens',
                    'q1_block_accepted', 'q1_block_final_full_accept_calls',
                    'raven_block_wavefront_reuse_count', 'q1_block_skipped_low_yield',
                    'q1_block_seconds')},
                **{key: total(key) for key in (
                    'raven_block_merged_tail_calls', 'raven_block_merged_tail_rows',
                    'raven_block_merged_tail_saved_launches', 'raven_block_tail_commits',
                    'raven_block_tail_frontier_commits', 'raven_block_tail_frontier_stages')},
                **{name: (max(row['metrics'].get(name,0) for row in selected)
                          if name == 'raven_ordinary_causal_max_cached_birth_width'
                          else total(name)) for name in sorted(names)},
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--arms', nargs='+', default=['off', 'on'])
    parser.add_argument('--request-modes', nargs='+', help='one saved mode directory per arm')
    parser.add_argument('--reference-arm', default='off')
    args = parser.parse_args()
    payload = json.dumps(summarize(args.directory, args.arms, args.request_modes,args.reference_arm), indent=2) + '\n'
    if args.output:
        args.output.write_text(payload)
    print(payload)


if __name__ == '__main__':
    main()

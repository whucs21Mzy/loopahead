"""Validate the Raven causal-start controls and report paired ablations."""
import argparse
import json
from datetime import datetime
from pathlib import Path
import re

from summarize_ordinary_two_cycle import summarize


ARMS = ('off', 'block', 'always', 'alwaysblock')
MODES = ('online16', 'online16commit', 'online16', 'online16commit')
FIXED_KEYS = (
    'gpu', 'model', 'rounds', 'lengths', 'loopspec_first', 'loopspec_second',
    'tree_depth', 'raven_parallel_tree', 'raven_ordinary_causal_birth_budget',
    'tree_warmup_tokens', 'breadth', 'min_history_support', 'min_mean_accepted',
    'history_span', 'history_chain', 'history_only', 'prompt_set', 'prompt_limit',
    'deterministic_inference', 'fp32_lm_head', 'model_dtype', 'model_total_ut_steps',
    'triton_kv_splits', 'fixed_projection_width', 'stable_projection',
    'tree_rebalance16', 'tree_expansion_breadth', 'tree_spine_reserve',
    'disable_decode_cuda_graph', 'raven_private_staircase_cycles',
    'raven_ordinary_two_cycle', 'raven_ordinary_core_k',
)


def startup_seconds(path):
    log = path.read_text(errors='replace')
    first = re.search(r'\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] server_args=', log)
    ready = re.search(r'\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] The server is fired up', log)
    if not first or not ready:
        return None
    return (datetime.fromisoformat(ready[1]) - datetime.fromisoformat(first[1])).total_seconds()


def build_report(directory):
    comparison = summarize(directory, ARMS, MODES)
    configs = {arm: json.loads((directory / arm / 'run_config.json').read_text()) for arm in ARMS}
    control_errors = []
    for arm in ARMS:
        for key in FIXED_KEYS:
            if configs[arm][key] != configs['off'][key]:
                control_errors.append(f'{arm}: different {key}')
        expected_wide = arm != 'off'
        expected_start = 'always' if arm in ('always', 'alwaysblock') else 'block'
        if configs[arm]['raven_ordinary_causal_wide'] != expected_wide:
            control_errors.append(f'{arm}: wrong causal-wide flag')
        if configs[arm]['raven_ordinary_causal_start'] != expected_start:
            control_errors.append(f'{arm}: wrong activation timing')
        if configs[arm]['modes'] != [MODES[ARMS.index(arm)]]:
            control_errors.append(f'{arm}: wrong block/tree mode')
    rows = {arm: json.loads((directory / arm / mode / 'requests.json').read_text())
            for arm, mode in zip(ARMS, MODES, strict=True)}
    # Check runtime work, not just the absence of a block CLI flag.
    no_block_keys = ('q1_block_calls', 'q1_block_commit_enabled', 'q1_block_prefix_calls',
                     'raven_block_target_core_rows', 'raven_block_target_core_launches',
                     'raven_block_target_post_rows', 'raven_block_snapshot_rows',
                     'raven_block_tail_attempts', 'raven_block_merged_tail_calls')
    no_block_totals = {
        arm: {key: sum(row['metrics'].get(key, 0) for row in rows[arm]) for key in no_block_keys}
        for arm in ('off', 'always')}
    for arm in ('off', 'always'):
        for key in no_block_keys:
            if any(key not in row['metrics'] for row in rows[arm]):
                control_errors.append(f'{arm}: missing runtime counter {key}')
    for arm, totals in no_block_totals.items():
        if any(totals.values()):
            control_errors.append(f'{arm}: unexpected target-block work')
    if not any(row['metrics'].get('raven_ordinary_causal_births', 0) for row in rows['always']):
        control_errors.append('always: no actual causal cache births observed')
    lengths = {}
    for length, baseline in comparison['off'].items():
        arms = {}
        for arm in ARMS:
            measured = comparison[arm][length]
            selected = [row for row in rows[arm] if row['length'] == length]
            by_prompt = {}
            for prompt in sorted({row['prompt_id'] for row in selected}):
                group = [row for row in selected if row['prompt_id'] == prompt]
                by_prompt[prompt] = {
                    'tok_s': sum(r['metrics']['decode_tokens'] for r in group)
                             / sum(r['metrics']['decode_seconds'] for r in group),
                    'cycles': [r['metrics']['pipeline_cycles'] for r in group],
                }
            arms[arm] = {
                **measured,
                'throughput_gain_vs_tree_pct': 100 * (measured['tok_s'] / baseline['tok_s'] - 1),
                'cycle_reduction_vs_tree_pct': 100 * (1 - measured['pipeline_cycles'] / baseline['pipeline_cycles']),
                'all_core_rows': measured['recurrent_rows'] + measured['raven_block_target_core_rows'],
                'all_core_launches': measured['ordinary_core_graph_launches'] + measured['raven_block_target_core_launches'],
                'per_prompt': by_prompt,
            }
        lengths[length] = arms
    outputs_match = all(group['exact_id_matches'] == group['requests']
                        and group['full_length_requests'] == group['requests']
                        for arm in comparison.values() for group in arm.values())
    return {
        'controls_valid': not control_errors, 'control_errors': control_errors,
        'all_outputs_full_length_and_exact': outputs_match,
        'no_block_runtime_totals': no_block_totals,
        'startup_log_seconds_excluded_from_decode_tps': {
            arm: startup_seconds(directory / arm / mode / 'server.log')
            for arm, mode in zip(ARMS, MODES, strict=True)},
        'lengths': lengths,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--quiet', action='store_true', help='print controls and compact throughput table only')
    args = parser.parse_args()
    report = build_report(args.directory)
    payload = json.dumps(report, indent=2) + '\n'
    if args.output:
        args.output.write_text(payload)
    if args.quiet:
        print(json.dumps({
            'controls_valid': report['controls_valid'],
            'control_errors': report['control_errors'],
            'all_outputs_full_length_and_exact': report['all_outputs_full_length_and_exact'],
            'lengths': {length: {
                arm: {key: row[key] for key in ('tok_s', 'pipeline_cycles', 'q1_block_calls')}
                for arm, row in arms.items()} for length, arms in report['lengths'].items()},
        }, indent=2))
    else:
        print(payload)
    if not report['controls_valid'] or not report['all_outputs_full_length_and_exact']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

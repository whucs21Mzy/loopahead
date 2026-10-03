"""Offline conversion/work accounting, separate from serving hot paths."""
import argparse
import json
from pathlib import Path

from benchmark_chat_exploration import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    arms, pending = [], []
    for path in sorted(root.glob('gpu*/**/status.json')):
        status = json.loads(path.read_text())
        if status['state'] == 'running':
            pending.append(str(path.relative_to(root)))
            continue
        requests = status.get('requests', [])
        row = {key: status.get(key) for key in ('gpu', 'state', 'eligible', 'tok_s', 'mean_cycles', 'parity_exact')}
        row.update(name=status['spec']['name'], spec=status['spec'], status_path=str(path.relative_to(root)))
        total = lambda key: sum(request['metrics'].get(key, 0) for request in requests)
        keys = set(key for request in requests for key in request['metrics']
                   if key.startswith(('q1_tree_survival_', 'q1_tree_ancestor_', 'q1_tree_root_', 'q1_tree_coverage_', 'committed_'))
                   and key not in ('q1_tree_survival_records', 'committed_max_group'))
        keys.update(('recurrent_rows', 'q1_tree_calls', 'q1_tree_nodes', 'q1_tree_target_rows',
                     'q1_tree_accepted', 'q1_tree_reused_rows', 'q1_tree_parent_q1_selected',
                     'q1_tree_metadata_builds', 'q1_tree_launch_host_seconds', 'q1_tree_gpu_model_seconds',
                     'q1_tree_gpu_select_seconds'))
        row.update((key, total(key)) for key in sorted(keys))
        calls = row['q1_tree_calls']
        ledger_enabled = any('q1_tree_survival_calls' in request['metrics'] for request in requests)
        row['mean_local_accept_including_root'] = row['q1_tree_accepted']/calls if calls else None
        row['mean_graph_width'] = row['q1_tree_target_rows']/calls if calls else None
        row['root_survival_rate'] = total('q1_tree_survival_root_selected')/calls if calls and ledger_enabled else None
        row['mean_final_tree_nodes_per_call'] = total('q1_tree_survival_final_nodes')/calls if calls and ledger_enabled else None
        row['mean_final_cache_used_nodes_per_call'] = total('q1_tree_survival_final_cache_used_nodes')/calls if calls and ledger_enabled else None
        row['mean_final_nonroot_nodes_per_call'] = total('q1_tree_survival_final_nonroot_nodes')/calls if calls and ledger_enabled else None
        row['final_chain_ge3_rate'] = total('q1_tree_survival_final_chains_ge3')/calls if calls and ledger_enabled else None
        row['final_input_coverage_attributed'] = total('q1_tree_survival_final_nodes')/total('decode_tokens') if total('decode_tokens') and ledger_enabled else None
        row['final_nonroot_coverage_attributed'] = total('q1_tree_survival_final_nonroot_nodes')/total('decode_tokens') if total('decode_tokens') and ledger_enabled else None
        row['final_nonroot_per_graph_row'] = total('q1_tree_survival_final_nonroot_nodes')/row['q1_tree_target_rows'] if row['q1_tree_target_rows'] and ledger_enabled else None
        # A whole-run ratio, NOT causal attribution of every grouped token
        # to a particular tree invocation.
        row['extra_grouped_tokens_per_tree_call'] = total('committed_extra_tokens')/calls if calls else None
        row['metadata_builds_per_call'] = row['q1_tree_metadata_builds']/calls if calls else None
        for label, compared, matched in (
            ('q1_final_match_given_valid_tree_input', 'q1_tree_survival_final_predictions_compared', 'q1_tree_survival_final_predictions_matched'),
            ('q1_bonus_final_match_given_valid_tail', 'q1_tree_survival_bonus_predictions_compared', 'q1_tree_survival_bonus_predictions_matched'),
            ('ordinary_committed_q1_match', 'committed_q1_compared', 'committed_q1_matched')):
            denominator = total(compared)
            row[label] = total(matched)/denominator if denominator else None
        row['committed_max_group'] = max((request['metrics'].get('committed_max_group', 0)
                                          for request in requests), default=0)
        row['decode_tokens'] = total('decode_tokens')
        row['pipeline_cycles'] = total('pipeline_cycles')
        row['q1_block_calls'] = total('q1_block_calls')
        row['commit_accounting_checks'] = []
        for request in requests:
            metrics = request['metrics']
            if 'committed_group_cycles' not in metrics:
                continue
            valid = metrics['committed_group_cycles'] + metrics['committed_extra_tokens'] == metrics['decode_tokens']
            row['commit_accounting_checks'].append(dict(prompt_id=request['prompt_id'], round=request['round'], valid=valid))
            if not valid:
                raise RuntimeError(f'commit accounting inconsistency {path}, prompt {request["prompt_id"]}')
        row['ordinary_plus_tree_core_rows_proxy'] = row['recurrent_rows'] + row['q1_tree_target_rows'] * status['spec']['K']
        probes = row.get('q1_tree_coverage_bonus_probe_calls', 0)
        row['q1_forward_passes_including_bonus'] = calls + probes
        row['q1_model_seconds_including_bonus'] = row['q1_tree_gpu_model_seconds'] + row.get('q1_tree_coverage_bonus_probe_model_seconds', 0)
        early_bonus = status['spec'].get('env', {}).get('LOOPSPEC_Q1_TREE_BONUS_OVERLAP') == '1'
        bonus_cap = int(status['spec'].get('env', {}).get('LOOPSPEC_Q1_TREE_BONUS_NODES', '1'))
        role_count = status['spec']['K'] + 2
        # Legacy batch4 logs count reservation RECORDS, not physical slots;
        # normalize from exact launch/captured-width accounting, not that field.
        row['bonus_pre_reserved_role_slots'] = calls*role_count*bonus_cap if early_bonus else 0
        row['bonus_unused_pre_reserved_role_slots'] = (row['bonus_pre_reserved_role_slots']
            - role_count*row.get('q1_tree_coverage_bonus_probe_rows', 0)) if early_bonus else 0
        if row['bonus_unused_pre_reserved_role_slots'] < 0:
            raise RuntimeError(f'bonus reservation accounting inconsistency {path}')
        row['cohort_accounting_checks'] = []
        evidence_groups = {}
        for request in requests:
            metrics = request['metrics']
            if 'q1_tree_survival_calls' not in metrics:
                continue
            completed = sum(metrics['q1_tree_survival_' + key] for key in
                            ('ancestor_lost', 'suffix_lost', 'complete', 'censored'))
            valid = (metrics['q1_tree_survival_calls'] == metrics['q1_tree_calls'] == completed
                and metrics['q1_tree_survival_final_cache_used_nodes'] <= metrics['q1_tree_survival_final_nodes']
                <= metrics['q1_tree_survival_path_nodes'] == metrics['q1_tree_accepted'])
            row['cohort_accounting_checks'].append(dict(prompt_id=request['prompt_id'], valid=valid))
            if not valid:
                raise RuntimeError(f'cohort accounting inconsistency {path}, prompt {request["prompt_id"]}')
            if 'q1_tree_survival_local_len_1' in metrics:
                for prefix in ('local', 'final'):
                    histogram_total = sum(metrics['q1_tree_survival_' + prefix + '_len_' + band]
                                          for band in ('0', '1', '2_3', '4_7', 'ge8'))
                    if histogram_total != metrics['q1_tree_survival_calls']:
                        raise RuntimeError(f'length-histogram accounting inconsistency {path}')
            for cohort in metrics.get('q1_tree_survival_records', []):
                key = ('conflict' if cohort['evidence']['conflicting'] else 'consistent') + (
                    '_corroborated' if cohort['evidence']['agreeing'] else '_unknown')
                group = evidence_groups.setdefault(key, dict(calls=0, root_selected=0, final_nodes=0))
                group['calls'] += 1
                group['root_selected'] += cohort['root_selected']
                group['final_nodes'] += cohort['final_nodes']
        row['cohort_evidence_groups'] = evidence_groups
        arms.append(row)
    controls = {(row['gpu'], Path(row['status_path']).parent.parent.as_posix()): row
                for row in arms if row['spec']['arm'] == 'loopspec' and row['eligible']}
    for row in arms:
        baseline = controls.get((row['gpu'], Path(row['status_path']).parent.parent.as_posix()))
        row['same_gpu_control_speedup'] = row['tok_s']/baseline['tok_s'] if baseline and row['tok_s'] else None
    write_json(root/'survival_report.json', dict(arms=arms, pending=pending,
        interpretation='final_nodes validates tree input rows; root included, not newly committed-token savings. '
            'Cached-use attribution is exact-context matching, not physical-task provenance. '
            'Core-row proxy excludes attention-prefix and staging cost; not FLOPs or GPU duration. '
            'EOS-censored suffixes are not ancestor rejections.'))
    lines = ['# Tree survival and execution-width ablation', '',
        'Official chat, normal EOS. Consult each status for cap, prompts and rounds. Fresh same-GPU/schedule/phase controls; screening is not a statistically established speedup.', '',
        '| GPU | arm | tok/s | cycles/request | trees | local length | root survives | final tree inputs/call | graph rows/call | metadata builds/call | IDs match |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    number = lambda value: '-' if value is None else f'{value:.3f}'
    for row in arms:
        values = [row['gpu'], row['name'], number(row['tok_s']), number(row['mean_cycles']),
            row['q1_tree_calls'], number(row['mean_local_accept_including_root']),
            number(row['root_survival_rate']), number(row['mean_final_tree_nodes_per_call']),
            number(row['mean_graph_width']), number(row['metadata_builds_per_call']), row['parity_exact']]
        lines.append('| ' + ' | '.join(map(str, values)) + ' |')
    lines += ['', '| GPU | arm | valid-input q1→final | tail bonus→final | extra grouped tokens | total cycles | max commit group | private block calls |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in arms:
        values = [row['gpu'], row['name'], number(row['q1_final_match_given_valid_tree_input']),
                  number(row['q1_bonus_final_match_given_valid_tail']), row.get('committed_extra_tokens', 0),
                  row['pipeline_cycles'], row['committed_max_group'], row['q1_block_calls']]
        lines.append('| ' + ' | '.join(map(str, values)) + ' |')
    lines += ['', '| GPU | arm | final nonroot inputs/call | final chains ≥3/call | attributed final input coverage | local lengths 1 / 2–3 / 4–7 / ≥8 | final lengths 0 / 1 / 2–3 / 4–7 / ≥8 |',
              '|---|---|---:|---:|---:|---|---|']
    for row in arms:
        values = [row['gpu'], row['name'], number(row['mean_final_nonroot_nodes_per_call']),
            number(row['final_chain_ge3_rate']), number(row['final_input_coverage_attributed']),
            ' / '.join(str(row.get('q1_tree_survival_local_len_' + band, '-')) for band in ('1', '2_3', '4_7', 'ge8')),
            ' / '.join(str(row.get('q1_tree_survival_final_len_' + band, '-')) for band in ('0', '1', '2_3', '4_7', 'ge8'))]
        lines.append('| ' + ' | '.join(map(str, values)) + ' |')
    if any('q1_tree_coverage_future_staged' in row for row in arms):
        lines += ['', '| GPU | arm | accepted / offpath rows staged | accepted / offpath lookups | bonus own row present / missing | tree root row present / missing | future-only admissions |',
                  '|---|---|---:|---:|---:|---:|---:|']
        for row in arms:
            future = lambda key: row.get('q1_tree_coverage_future_' + key, 0)
            values = [row['gpu'], row['name'],
                f"{future('accepted_staged')} / {future('offpath_staged')}",
                f"{future('accepted_hits')} / {future('offpath_hits')}",
                f"{future('bonus_present')} / {future('bonus_missing')}",
                f"{future('root_available')} / {future('root_missing')}", future('admitted')]
            lines.append('| ' + ' | '.join(map(str, values)) + ' |')
        lines += ['', 'Future rows are exact-full-context draft logits only. A tail predicting bonus is NOT the bonus input’s own readout. Lookup hits are not accepted tokens or cycles saved.']
    if any(row.get('q1_tree_coverage_bonus_probe_calls') for row in arms):
        lines += ['', '| GPU | arm | main trees | bonus passes | total q1 passes | total target rows | bonus model ms | ordinary + tree core-row proxy |',
                  '|---|---|---:|---:|---:|---:|---:|---:|']
        for row in arms:
            values = [row['gpu'], row['name'], row['q1_tree_calls'],
                row.get('q1_tree_coverage_bonus_probe_calls', 0), row['q1_forward_passes_including_bonus'],
                row['q1_tree_target_rows'], number(1000*row.get('q1_tree_coverage_bonus_probe_model_seconds', 0)),
                row['ordinary_plus_tree_core_rows_proxy']]
            lines.append('| ' + ' | '.join(map(str, values)) + ' |')
        lines += ['', 'Bonus probes move otherwise ordinary q1 input work into separate singleton graphs. Logical cohort length is NOT per-forward efficiency. Probe completion, allocations and staging can add uncovered cost.']
        lines += ['', '| GPU | arm | bonus core launches | bonus model ms | GPU overlap ms | uncovered GPU span ms | bonus finish wait ms | early prepare host ms | unused reserved roles |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for row in arms:
            bonus = lambda key: row.get('q1_tree_coverage_bonus_' + key, 0)
            values = [row['gpu'], row['name'], bonus('probe_core_launches'),
                number(1000*bonus('probe_model_seconds')), number(1000*bonus('probe_overlap_seconds')),
                number(1000*bonus('probe_uncovered_seconds')), number(1000*bonus('probe_host_wait_seconds')),
                number(1000*bonus('prepare_host_seconds')), row['bonus_unused_pre_reserved_role_slots']]
            lines.append('| ' + ' | '.join(map(str, values)) + ' |')
        lines += ['', 'Overlap is intersection of CUDA event spans with the ordinary role window, not SM concurrency or hidden wall-time savings. Early preparation can itself wait for the main tree; that mandatory dependency is separately host-timed.']
        lines += ['', '| GPU | arm | bonus passes | real candidate nodes | multi-row passes | accepted bonus inputs | mean accepted inputs/pass | pre-reserved / unused role slots |',
                  '|---|---|---:|---:|---:|---:|---:|---:|']
        for row in arms:
            bonus = lambda key: row.get('q1_tree_coverage_bonus_' + key, 0)
            passes = bonus('probe_calls')
            values = [row['gpu'], row['name'], passes, bonus('batch_candidate_nodes'),
                bonus('batch_multi_calls'), bonus('batch_accepted_inputs'),
                number(bonus('batch_accepted_inputs')/passes if passes else None),
                f"{row['bonus_pre_reserved_role_slots']} / {row['bonus_unused_pre_reserved_role_slots']}"]
            lines.append('| ' + ' | '.join(map(str, values)) + ' |')
        lines += ['', 'Physical pre-reserved slots are normalized from main launches × cap × (K+2); unused is pre-reserved minus replay rows × (K+2). This avoids mixed record/slot units in the early batch4 raw counters. Pre-reservation is not extra model work.']
    lines += ['', 'Final tree inputs include roots and still need full target verification. They are not pipeline cycles saved.',
              'Missing ancestry is unknown; q2 agreement is a heuristic, never authorization.',
              'Tree prediction and bonus accuracy are conditional on the matching final input prefix, not root survival or unconditional acceptance.',
              'Ordinary causal wavefront grouped commits and separate private target-block calls are different mechanisms.',
              'Full raw outputs/IDs and individual metrics are in each arm’s requests.json.', '',
              'Pending: ' + str(len(pending))]
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()

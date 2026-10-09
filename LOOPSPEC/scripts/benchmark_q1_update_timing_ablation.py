"""Matched T0 q1-logit content/timing ablation on eight models and five tasks.

A: online final n-gram history only, with the same q1 GPU readouts.
B: history + original q1 top-k published only on final commitment.
C: history + the same q1 top-k sources made available at q1 completion.

No final-layer logits replace q1 rows. Full target loops, graph/kernels,
ordinary block scheduling, prompt inputs, EOS and node caps remain fixed.
Provisional q1 publication is a draft-only treatment, never final authority.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import traceback

import benchmark_block_pipeline_ablation as shared
from benchmark_ngram_ablation import wait_before_run

REPO = Path(__file__).resolve().parents[1]
FLAG = 'LOOPSPEC_Q1_TREE_LOGIT_UPDATE_TIMING'
LEDGER_FLAG = 'LOOPSPEC_Q1_TREE_UPDATE_TIMING_LEDGER'
BLOCK_FLAG = 'LOOPSPEC_Q1_TREE_BLOCK_PIPELINE'
HISTORY_FLAG = 'LOOPSPEC_Q1_TREE_NGRAM_HISTORY'
ARMS = ('history_only', 'committed_q1', 'early_q1')
TIMINGS = ('history_only', 'committed', 'early')
GPUS = (7, 8, 9)
REPORT = shared.REPORT
_block_audit = shared.audit_records
PREFIX = 'q1_tree_coverage_update_timing_'


def ablation_arms(fusion, *, ledger=True):
    if not isinstance(ledger, bool):
        raise ValueError('Timing ledger must be explicitly ON or OFF')
    if (fusion['arm'] != 'fusion' or fusion['mode'] != 'online8'
            or fusion.get('temperature', 0) != 0 or fusion['updates'] != 'q1'
            or any(fusion.get(key) for key in (
                'forced', 'q1_only', 'history_only', 'committed_only'))):
        raise ValueError('Expected the full-target greedy early-q1 fusion profile')
    if fusion['env'].get('LOOPSPEC_Q1_TREE_TAIL_SOURCE', 'off') != 'off':
        raise ValueError('Update timing ablation does not enable a separate tail index')
    if fusion['env'].get('LOOPSPEC_Q1_TREE_OVERLAY_DELAY_CYCLES', '0') != '0':
        raise ValueError('Immediate early arm must not inherit an unrelated delay')
    if fusion['env'].get('LOOPSPEC_Q1_TREE_COMPUTED_ANCHOR', 'off') != 'off':
        raise ValueError('This content/timing ablation does not change hidden/KV anchor policies')
    result = []
    for name, timing in zip(ARMS, TIMINGS, strict=True):
        spec = json.loads(json.dumps(fusion))
        spec.update(name=name, temperature=0.0)
        spec['env'].update({FLAG: timing, LEDGER_FLAG: str(int(ledger)), BLOCK_FLAG: '1', HISTORY_FLAG: '1'})
        result.append(spec)
    assert_only_timing_diff(result)
    return result


def assert_only_timing_diff(arms):
    if len(arms) != 3 or tuple(a['name'] for a in arms) != ARMS:
        raise ValueError('Need history, final-committed q1 and early-q1 arms')
    comparable = []
    for spec, timing in zip(arms, TIMINGS, strict=True):
        spec = json.loads(json.dumps(spec))
        spec.pop('name')
        if spec['env'].pop(FLAG, None) != timing:
            raise ValueError('Unexpected q1 logit publication timing')
        if any(spec['env'].get(key) != '1' for key in (BLOCK_FLAG, HISTORY_FLAG)):
            raise ValueError('History and block pipeline must remain ON')
        if spec['env'].get(LEDGER_FLAG) not in ('0', '1'):
            raise ValueError('Timing ledger must be explicitly ON or OFF')
        comparable.append(spec)
    if any(value != comparable[0] for value in comparable[1:]):
        raise ValueError('Only q1 logit update timing/content eligibility may differ')


def audit_records(records, *, enabled=None, cap, timing=None, ledger=None):
    """Check all early channels, not just the configured overlay flag."""
    audit = _block_audit(records, enabled=True, cap=cap)
    declared, ledgers = set(), set()
    for record in records:
        metrics = record['metrics']
        modes = {mode: metrics.get('q1_tree_coverage_update_mode_' + mode) for mode in TIMINGS}
        if any(value not in (0, 1) for value in modes.values()) or sum(modes.values()) != 1:
            raise ValueError('Missing or ambiguous actual q1 update mode')
        actual = next(mode for mode, value in modes.items() if value)
        declared.add(actual)
        if timing is not None and actual != timing:
            raise ValueError('Actual q1 update mode does not match the requested arm')
        actual_ledger = metrics.get('q1_tree_coverage_update_timing_enabled')
        if actual_ledger not in (0, 1):
            raise ValueError('Missing or invalid actual timing ledger mode')
        if ledger is not None and actual_ledger != int(ledger):
            raise ValueError('Actual timing ledger does not match the requested arm')
        ledgers.add(actual_ledger)
        for key, value in (('q1_tree_coverage_ngram_history_enabled', 1),
                           ('q1_tree_coverage_update_timing_enabled', actual_ledger),
                           ('q1_tree_memory_online', 1),
                           ('q1_tree_topk_online', int(actual != 'history_only')),
                           ('q1_tree_branch_logit_overlay', int(actual == 'early')),
                           ('ordinary_q2_topk_enabled', 0), ('q1_tree_target_logits', 0)):
            if metrics.get(key) != value:
                raise ValueError(f'{key} was changed or silently ignored: {metrics.get(key)}')
        if actual != 'early':
            for key in ('provisional_hits', 'provisional_no_global_row_hits',
                        'precommit_same_q1_row_final_inputs'):
                if metrics.get(PREFIX + key, 0):
                    raise ValueError(f'Pre-final q1 evidence leaked into {actual}: {key}')
            for key in ('q1_tree_branch_overlay_hits', 'q1_tree_coverage_computed_hits',
                        'q1_tree_coverage_future_hits', 'q1_tree_coverage_suffix_local_hits'):
                if metrics.get(key, 0):
                    raise ValueError(f'Uncommitted cache bypassed {actual}: {key}')
        if actual == 'history_only':
            for key in ('q1_tree_context_cache_rows', 'q1_tree_context_refill_nodes',
                        'q1_tree_context_cache_hits', 'q1_tree_branch_overlay_hits',
                        'q1_tree_candidate_nodes_context_cache',
                        'q1_tree_candidate_nodes_branch_overlay'):
                if metrics.get(key, 0):
                    raise ValueError(f'History-only arm still used q1 memory: {key}')
            if metrics.get(PREFIX + 'promoted_final_rows', 0) or metrics.get(PREFIX + 'hits', 0):
                raise ValueError('History-only arm promoted/consumed q1 logits')
    if len(declared) != 1:
        raise ValueError('One arm mixed different update policies')
    if len(ledgers) != 1:
        raise ValueError('One arm mixed different timing ledger modes')
    actual = next(iter(declared))
    audit.update(update_timing=actual, timing_ledger_enabled=bool(next(iter(ledgers))),
        all_early_channels_checked=True,
        final_q1_rows=sum(r['metrics'].get(PREFIX + 'final_inputs_with_q1_row', 0) for r in records),
        promoted_final_rows=sum(r['metrics'].get(PREFIX + 'promoted_final_rows', 0) for r in records))
    if actual != 'history_only' and audit['final_q1_rows'] and not audit['promoted_final_rows']:
        raise ValueError('q1-logit arm did not publish available final-committed q1 rows')
    return audit


def ratio(numerator, denominator):
    return numerator / denominator if numerator is not None and denominator else None


def report_group(path, job, gpu, results, *, config, cap):
    from benchmark_chat_exploration import write_json
    from benchmark_eight_model_tasks import totals
    from run_raven_parity_short import first_difference
    assert_only_timing_diff(config['arms'])
    sums, indexed = {}, {}
    for name, timing in zip(ARMS, TIMINGS, strict=True):
        records = results[name]
        spec = next(a for a in config['arms'] if a['name'] == name)
        ledger = spec['env'][LEDGER_FLAG] == '1'
        audit = audit_records(records, cap=cap, timing=timing, ledger=ledger)
        indexed[name] = {r['prompt_id']: r for r in records}
        if len(indexed[name]) != job['requests']:
            raise ValueError('Incomplete request identities in update timing arm')
        total = totals(records, config['arms'][0]['K'])
        counters = total['counters']
        calls = audit['q1_tree_calls']
        rows = counters.get(PREFIX + 'final_inputs_with_q1_row', 0)
        total.update(audit=audit,
            gamma_cycle=ratio((config['S']/config['arms'][0]['K'])*total['decode_tokens'], total['cycles']),
            tree_local_accepted_length=ratio(counters.get('q1_tree_accepted', 0), calls),
            tree_final_nonroot_per_call=ratio(counters.get('q1_tree_survival_final_nonroot_nodes', 0), calls),
            tree_calls_per_100_decode_tokens=ratio(100*calls, total['decode_tokens']),
            native_q1_final_match_rate=ratio(counters.get('committed_q1_matched', 0),
                counters.get('committed_q1_compared', 0)),
            q1_topk_rank1_final_match_rate=ratio(counters.get(PREFIX + 'q1_top1_final_matches', 0), rows),
            q1_topk_final_match_rate=ratio(counters.get(PREFIX + 'q1_topk_final_matches', 0), rows),
            actual_precommit_use_lead_cycles=ratio(counters.get(PREFIX + 'precommit_lead_cycles', 0),
                counters.get(PREFIX + 'precommit_lead_observations', 0)),
            timing_ledger_host_fraction=ratio(counters.get(PREFIX + 'host_seconds', 0),
                total['decode_seconds']),
            precommit_same_row_final_inputs=counters.get(PREFIX + 'precommit_same_q1_row_final_inputs', 0),
            precommit_no_global_lookup_events=counters.get(PREFIX + 'provisional_no_global_row_hits', 0))
        sums[name] = total
        write_json(path / f'{name}_outputs.json', records)
        (path / f'{name}_outputs.txt').write_text(''.join(
            f'=== sample {r["prompt_id"]}; finish={r["finish_reason"]} ===\n{r["text"]}\n\n'
            for r in records))
    ids = set(indexed[ARMS[0]])
    if any(set(indexed[name]) != ids for name in ARMS[1:]):
        raise ValueError('Different sample identities across the three update timings')
    comparisons = []
    for pid in sorted(ids):
        rows = [indexed[name][pid] for name in ARMS]
        if any(r['prompt_token_ids'] != rows[0]['prompt_token_ids'] for r in rows[1:]):
            raise ValueError('Tokenized inputs changed across update timings')
        differences = {f'{left}_vs_{right}': first_difference(
            indexed[left][pid]['output_ids'], indexed[right][pid]['output_ids'])
            for left, right in ((ARMS[0], ARMS[1]), (ARMS[1], ARMS[2]), (ARMS[0], ARMS[2]))}
        comparisons.append(dict(prompt_id=pid, first_differences=differences,
            output_ids_exact=all(value is None for value in differences.values())))
    pair = dict(job, gpu=gpu, complete=True, cap=cap, arms=sums, comparisons=comparisons,
        ablation='q1_logit_content_and_publication_timing',
        committed_vs_history_speedup=ratio(sums[ARMS[1]]['tok_s'], sums[ARMS[0]]['tok_s']),
        early_vs_committed_speedup=ratio(sums[ARMS[2]]['tok_s'], sums[ARMS[1]]['tok_s']),
        early_vs_history_speedup=ratio(sums[ARMS[2]]['tok_s'], sums[ARMS[0]]['tok_s']),
        all_ids_exact=all(row['output_ids_exact'] for row in comparisons),
        exact_requests=sum(row['output_ids_exact'] for row in comparisons),
        source_input_sha256=job.get('input_sha256'),
        note='Fresh same-GPU measurements of three policies, not historical timing reuse. '
            'All requests included; report cycles per token when IDs/lengths differ. '
            'q1 top-k rank1 can differ from native q1 argmax under ties. '
            'Lookup events, distinct final inputs, and final nonroot tree inputs are separate counts. '
            'Measured lead is first actual proposal-memory use to final authorization, not publication age. '
            + ('All three arms enable the timing ledger; its measured host fraction is reported, '
               'without subtracting diagnostic time from measured throughput. ' if ledger else
               'Timing ledger is OFF in all three arms; evidence receipts and lead are not collected. '
               'Missing receipt counts do not establish absence of early evidence use. ')
            + 'No exactness or accuracy proof inferred from throughput alone.',
        timing_ledger_enabled=ledger)
    write_json(path / 'comparison.json', pair)
    return pair


def install_hooks(*, ledger=True):
    shared.FLAG, shared.ARMS, shared.GPUS = FLAG, ARMS, GPUS
    shared.ablation_arms = partial(ablation_arms, ledger=ledger)
    shared.assert_only_schedule_diff = assert_only_timing_diff
    shared.audit_records = audit_records
    shared.report_pair = report_group


def prepare(root, report=REPORT, *, ledger=True):
    from benchmark_chat_exploration import write_json
    install_hooks(ledger=ledger)
    shared.prepare(root, report)
    plan = shared.read(root / 'plan.json')
    plan.update(ablation='q1_logit_content_and_publication_timing', rotate_arm_order=True,
        timing_ledger_enabled=ledger,
        allow_zero_tree_preflight=[ARMS[0], ARMS[1]],
        after_experiment=None, block_pipeline_always_on=True, ngram_history_always_on=True,
        contrasts={'q1_logit_content': 'committed_q1 vs history_only',
            'precommit_publication': 'early_q1 vs committed_q1',
            'total_q1_evidence': 'early_q1 vs history_only'},
        preserved='All q1 readout kernels/widths, tree graph caps, node/depth budgets, admission '
            'thresholds, final online n-grams, block scheduling, full S/K/q2, numerical kernels, EOS/inputs',
        changed='Proposal-memory q1 eligibility: no q1 promotion; final-committed original q1 rows; '
            'early q1 local/computed/future rows plus the same final promotion. '
            'No final-layer row substitution and no extra model forward.',
        evidence='Tree calls/acceptance/final nonroot realization; native q1-to-final agreement; '
            'actual precommit hits with and without a global row, final survival and cycle lead; '
            'core work, tok/s, gamma and output IDs/text.',
        arm_order='Rotated and alternately reversed three-arm order on the same GPU per matched group',
        interpretation='A positive content contrast need not imply a positive timing contrast. '
            'Report null/negative results too; do not select prompts or drop divergent outputs. '
            'Use the same ledger setting in all arms. With the ledger ON report its host cost. '
            'With it OFF do not interpret absent receipts as zero early use. '
            'Repeat speed-only measurements instead of correcting timings algebraically.')
    write_json(root / 'plan.json', plan)
    for path in root.glob('*/*/manifest.json'):
        manifest = shared.read(path)
        manifest.update(ablation=plan['changed'], preserved=plan['preserved'], single_factor=FLAG)
        write_json(path, manifest)
    print(json.dumps(dict(arms=ARMS, contrasts=plan['contrasts'],
        total_requests=len(ARMS)*sum(job['requests'] for job in plan['jobs']))), flush=True)


def launch(root):
    from benchmark_chat_exploration import write_json
    from run_matched_raven_ouro_3k import clean_env
    plan = shared.read(root / 'plan.json')
    if shared.read(root / 'status.json')['state'] != 'prepared' or (root / 'launcher.json').exists():
        raise ValueError('Launch a prepared, never-launched queue only')
    if plan['gpus'] != list(GPUS) or plan['single_factor'] != FLAG:
        raise ValueError('Unexpected update timing experiment or GPUs')
    runtime = Path(plan['runtime'])
    environment = clean_env()
    environment.update(CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(runtime))
    command = [str(runtime / '.venv/bin/python'), '-u',
        str(runtime / 'scripts' / Path(__file__).name), '--root', str(root), '--worker']
    with (root / 'coordinator.log').open('x') as log:
        child = subprocess.Popen(command, cwd=runtime, env=environment,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    write_json(root / 'launcher.json', dict(pid=child.pid, gpus=GPUS, command=command,
        launched_at=datetime.now(timezone.utc).isoformat(), log=str(root / 'coordinator.log')))
    print(json.dumps(dict(pid=child.pid, root=str(root), gpus=GPUS)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--report', type=Path, default=REPORT)
    parser.add_argument('--timing-ledger', choices=('on', 'off'), default='on',
        help='Preparation only: identical in all arms. OFF is for speed-only confirmation')
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--launch', action='store_true')
    action.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if not args.prepare and args.timing_ledger != 'on':
        parser.error('--timing-ledger is preparation-only. Launch/worker uses the frozen plan')
    root = args.root.resolve()
    if args.prepare:
        prepare(root, args.report.resolve(), ledger=args.timing_ledger == 'on')
    elif args.launch:
        launch(root)
    else:
        install_hooks()
        try:
            wait_before_run(root, shared.read(root / 'plan.json'))
            shared.run(root)
        except Exception as error:
            from benchmark_chat_exploration import write_json
            status = shared.read(root / 'status.json')
            write_json(root / 'status.json', dict(status, state='failed',
                error=str(error), traceback=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()

"""T0 historical n-gram ablation with q1 logits and block pipeline preserved.

Use fresh matched ON/OFF measurements, replaying the eight-model/five-task
inputs exactly. Only historical token insertion/retrieval is removed: the
q1-logit context key, suffix fallback and early branch-local publication stay
enabled. A CPU-only coordinator may queue this work after the block ablation.
No in-flight job or unrelated process is stopped.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

import benchmark_block_pipeline_ablation as paired

REPO = Path(__file__).resolve().parents[1]
FLAG = 'LOOPSPEC_Q1_TREE_NGRAM_HISTORY'
BLOCK_FLAG = 'LOOPSPEC_Q1_TREE_BLOCK_PIPELINE'
TIMING_FLAG = 'LOOPSPEC_Q1_TREE_LOGIT_UPDATE_TIMING'
ARMS = ('ngram_history_on', 'ngram_history_off')
GPUS = (7, 8, 9)
REPORT = paired.REPORT
_block_audit = paired.audit_records
_paired_report = paired.report_pair
HISTORY_COUNTERS = (
    'history_seed_patterns', 'history_commit_patterns', 'history_retrieval_calls',
    'history_verified_contexts', 'history_scanned_tokens', 'history_rebuilds',
    'history_anchor_hits', 'history_anchor_misses', 'history_anchor_prefix_tokens',
)
PREFIX = 'q1_tree_coverage_'


def ablation_arms(fusion):
    if (fusion['arm'] != 'fusion' or fusion['mode'] != 'online8'
            or fusion.get('temperature', 0) != 0 or fusion['updates'] != 'q1'
            or fusion.get('forced') or fusion.get('q1_only')
            or fusion.get('history_only') or fusion.get('committed_only')):
        raise ValueError('Expected the full-target greedy branch-local q1-update profile')
    if fusion['env'].get('LOOPSPEC_Q1_TREE_TAIL_SOURCE', 'off') != 'off':
        raise ValueError('This ablation must not enable a separate historical tail index')
    arms = []
    for name, value in zip(ARMS, ('1', '0'), strict=True):
        spec = json.loads(json.dumps(fusion))
        spec.update(name=name, temperature=0.0)
        spec['env'].update({FLAG: value, BLOCK_FLAG: '1', TIMING_FLAG: 'early'})
        arms.append(spec)
    assert_only_history_diff(arms)
    return arms


def assert_only_history_diff(arms):
    if len(arms) != 2 or tuple(a['name'] for a in arms) != ARMS:
        raise ValueError('Both named n-gram history arms are required')
    comparable = []
    for spec, value in zip(arms, ('1', '0'), strict=True):
        spec = json.loads(json.dumps(spec))
        spec.pop('name')
        if spec['env'].pop(FLAG, None) != value:
            raise ValueError('Unexpected historical n-gram switch')
        if spec['env'].get(BLOCK_FLAG) != '1':
            raise ValueError('Block pipeline must remain ON in both arms')
        if spec['env'].get(TIMING_FLAG, 'early') != 'early':
            raise ValueError('Early q1 updates must remain ON in both arms')
        comparable.append(spec)
    if comparable[0] != comparable[1]:
        raise ValueError('Only historical n-gram memory may differ between arms')


def audit_records(records, *, enabled, cap):
    # "enabled" denotes the historical-memory switch, NOT block scheduling.
    audit = _block_audit(records, enabled=True, cap=cap)
    for row in records:
        metrics = row['metrics']
        if metrics.get(PREFIX + 'ngram_history_enabled') != int(enabled):
            raise ValueError(f'{row["prompt_id"]}: n-gram history switch was ignored')
        for key in HISTORY_COUNTERS:
            value = metrics.get(PREFIX + key)
            if not isinstance(value, int) or value < 0:
                raise ValueError(f'Missing/invalid historical-memory metric {key}')
            if not enabled and value:
                raise ValueError(f'Historical n-gram OFF still performed {key}={value}')
        if enabled and not metrics[PREFIX + 'history_seed_patterns']:
            raise ValueError('ON arm did not seed prompt n-grams')
    audit.update(ngram_history_enabled=bool(enabled), block_pipeline_always_on=True,
        history_counters={key: sum(row['metrics'][PREFIX + key] for row in records)
            for key in HISTORY_COUNTERS},
        root_only_fallbacks=sum(row['metrics'].get(
            PREFIX + 'history_disabled_root_fallbacks', 0) for row in records))
    return audit


def report_pair(path, job, gpu, results, *, config, cap):
    from benchmark_chat_exploration import write_json
    pair = _paired_report(path, job, gpu, results, config=config, cap=cap)
    for totals in pair['arms'].values():
        calls = totals['audit']['q1_tree_calls']
        totals['tree_calls_per_100_decode_tokens'] = (
            100 * calls / totals['decode_tokens'] if totals['decode_tokens'] else None)
        counters = totals['counters']
        totals['tree_actual_nodes_per_call'] = counters.get('q1_tree_nodes', 0) / calls if calls else None
        totals['history_free_root_only_is_not_a_historical_proposal'] = True
    pair.update(ablation='historical_n_gram', block_pipeline_always_on=True,
        note=pair['note'] + ' q1-logit context indexing and suffix fallback remain enabled. '
            'Historical support is removed too; tree-call frequency is an outcome, not held constant. '
            'Legacy node-source counters include the mandatory known input root as history.')
    write_json(path / 'comparison.json', pair)
    return pair


def install_hooks():
    """Reuse the frozen paired orchestrator; no model/serving monkey-patching."""
    paired.FLAG, paired.ARMS, paired.GPUS = FLAG, ARMS, GPUS
    paired.ablation_arms = ablation_arms
    paired.assert_only_schedule_diff = assert_only_history_diff
    paired.audit_records = audit_records
    paired.report_pair = report_pair


def prepare(root, report=REPORT, *, after=None):
    from benchmark_chat_exploration import write_json
    if after is not None:
        after = Path(after).resolve()
        previous = paired.read(after / 'plan.json')
        if previous.get('single_factor') != BLOCK_FLAG or previous.get('temperature') != 0:
            raise ValueError('Dependency must be the T0 block-pipeline ablation')
        if after == root:
            raise ValueError('An experiment cannot depend on itself')
    install_hooks()
    paired.prepare(root, report)
    plan = paired.read(root / 'plan.json')
    plan.update(ablation='historical_n_gram', block_pipeline_always_on=True,
        after_experiment=str(after) if after is not None else None,
        allow_zero_tree_preflight=[ARMS[1]],
        preserved='q1 top-k context keys/suffix fallback/early local updates, tree graph/node/depth '
            'budgets, admission thresholds, block pipeline, numerical kernels, full S/K/q2, EOS/inputs',
        changed='Prompt/final historical token-pattern seeding, insertion, retrieval and support. '
            'Existing logit-only admission remains; fewer tree calls are a measured result.',
        root_label_note='Historical source counters include the mandatory known root; '
            'OFF asserts zero history insert/retrieve/scan work instead of treating roots as proposals.')
    write_json(root / 'plan.json', plan)
    for manifest_path in root.glob('*/*/manifest.json'):
        manifest = paired.read(manifest_path)
        manifest.update(ablation=plan['changed'], preserved=plan['preserved'],
            block_pipeline_always_on=True, single_factor=FLAG)
        write_json(manifest_path, manifest)
    print(json.dumps(dict(ablation=plan['ablation'], after=plan['after_experiment'],
        arms=ARMS, block_pipeline_always_on=True)), flush=True)


def dependency_progress(after):
    """A terminal label alone must not release a partially finished queue."""
    status = paired.read(Path(after) / 'status.json')
    state = status['state']
    if state in ('failed', 'handoff_failed'):
        raise RuntimeError(f'Dependency failed; inspect {after}/status.json before releasing GPUs')
    terminal = state in ('complete', 'completed_with_failures')
    if terminal and status.get('finished_pairs') != status.get('total_pairs'):
        raise RuntimeError('Dependency has a terminal label but incomplete pair accounting')
    return terminal, dict(state=state, finished_pairs=status.get('finished_pairs'),
        total_pairs=status.get('total_pairs'), failed_pairs=status.get('failed_pairs'))


def wait_before_run(root, plan, *, sleep=time.sleep, query=None):
    from benchmark_chat_exploration import write_json
    from benchmark_q1_continuous_coverage import assert_frozen
    from run_q1_coverage_when_idle import query_idle_gpus
    query = query_idle_gpus if query is None else query
    after = plan.get('after_experiment')
    last = None
    while after:
        assert_frozen(plan['strict_source_digest'])
        terminal, progress = dependency_progress(after)
        if terminal:
            break
        if progress != last:
            status = paired.read(root / 'status.json')
            status.update(state='queued_after_block_ablation', pid=os.getpid(),
                gpus=list(GPUS), dependency=str(after), dependency_progress=progress)
            write_json(root / 'status.json', status)
            print(json.dumps(dict(waiting_for=str(after), progress=progress)), flush=True)
            last = progress
        sleep(20)
    streak = 0
    while streak < 2:
        assert_frozen(plan['strict_source_digest'])
        idle, details = query(allowed_gpus=GPUS)
        streak = streak + 1 if set(GPUS) <= set(idle) and details.get('query_ok') else 0
        status = paired.read(root / 'status.json')
        status.update(state='waiting_for_gpu789', pid=os.getpid(), idle_gpus=sorted(idle),
            idle_streak=streak, snapshot=details)
        write_json(root / 'status.json', status)
        if streak < 2:
            sleep(20)
    # Each paired arm still repeats the ordinary idle and cooperative-lock
    # checks. Advisory snapshots never authorize killing someone else's work.


def launch(root):
    from benchmark_chat_exploration import write_json
    from run_matched_raven_ouro_3k import clean_env
    plan = paired.read(root / 'plan.json')
    if paired.read(root / 'status.json')['state'] != 'prepared' or (root / 'launcher.json').exists():
        raise ValueError('Launch a prepared, never-launched queue only')
    if plan['gpus'] != list(GPUS) or plan['single_factor'] != FLAG:
        raise ValueError('Unexpected GPUs or n-gram experiment')
    runtime = Path(plan['runtime'])
    environment = clean_env()
    environment.update(CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(runtime))
    command = [str(runtime / '.venv/bin/python'), '-u',
        str(runtime / 'scripts' / Path(__file__).name), '--root', str(root), '--worker']
    with (root / 'coordinator.log').open('x') as log:
        child = subprocess.Popen(command, cwd=runtime, env=environment,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    write_json(root / 'launcher.json', dict(pid=child.pid, gpus=GPUS, command=command,
        after_experiment=plan.get('after_experiment'), log=str(root / 'coordinator.log'),
        launched_at=datetime.now(timezone.utc).isoformat()))
    print(json.dumps(dict(pid=child.pid, root=str(root), gpus=GPUS,
        after_experiment=plan.get('after_experiment'))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--report', type=Path, default=REPORT)
    parser.add_argument('--after', type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--launch', action='store_true')
    action.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.prepare:
        prepare(root, args.report.resolve(), after=args.after)
    elif args.launch:
        launch(root)
    else:
        install_hooks()
        try:
            plan = paired.read(root / 'plan.json')
            wait_before_run(root, plan)
            paired.run(root)
        except Exception as error:
            from benchmark_chat_exploration import write_json
            status = paired.read(root / 'status.json')
            write_json(root / 'status.json', dict(status, state='failed',
                error=str(error), traceback=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()

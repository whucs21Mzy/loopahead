"""T0 block-scheduling ablation, preserving q1 trees, kernels and graph arenas.

Replay the completed eight-model/five-task inputs, never re-sample questions.
Both arms use the selected fusion profile; only runtime block scheduling is
disabled in the off arm. Native LoopSpec remains a separately measured control,
not an operator-confounded substitute for the tree-only arm. A private runtime
and automaton extension protect the queue from later source changes.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
from queue import Empty, Queue
import shutil
import subprocess
import sys
import tarfile
import threading
import traceback

REPO = Path(__file__).resolve().parents[1]
FLAG = 'LOOPSPEC_Q1_TREE_BLOCK_PIPELINE'
HISTORY_FLAG = 'LOOPSPEC_Q1_TREE_NGRAM_HISTORY'
TIMING_FLAG = 'LOOPSPEC_Q1_TREE_LOGIT_UPDATE_TIMING'
ARMS = ('block_pipeline_on', 'block_pipeline_off')
GPUS = (7, 8)
BENCHMARKS = ('humaneval-plus', 'mbpp-plus', 'math500', 'bbh', 'gsm8k-cot')
REPORT = REPO / 'results/five_benchmark_tables_20261007_v1/report.json'


def read(path):
    return json.loads(Path(path).read_text())


def ablation_arms(fusion):
    if (fusion['arm'] != 'fusion' or fusion['mode'] != 'online8'
            or fusion.get('temperature', 0) != 0 or fusion['updates'] != 'q1'
            or any(fusion.get(key) for key in ('forced', 'q1_only', 'history_only', 'committed_only'))):
        raise ValueError('Expected the greedy full-target q1-update fusion profile')
    result = []
    for name, value in zip(ARMS, ('1', '0'), strict=True):
        spec = json.loads(json.dumps(fusion))
        spec.update(name=name, temperature=0.0)
        spec['env'].update({FLAG: value, HISTORY_FLAG: '1', TIMING_FLAG: 'early'})
        result.append(spec)
    assert_only_schedule_diff(result)
    return result


def assert_only_schedule_diff(arms):
    if len(arms) != 2 or tuple(a['name'] for a in arms) != ARMS:
        raise ValueError('Both named ablation arms are required')
    comparable = []
    for arm, value in zip(arms, ('1', '0'), strict=True):
        arm = json.loads(json.dumps(arm))
        arm.pop('name')
        if arm['env'].pop(FLAG) != value:
            raise ValueError('Unexpected runtime block switch')
        if arm['env'].get(HISTORY_FLAG, '1') != '1' or arm['env'].get(TIMING_FLAG, 'early') != 'early':
            raise ValueError('Historical n-grams and early q1 updates must remain ON')
        comparable.append(arm)
    if comparable[0] != comparable[1]:
        raise ValueError('Only runtime block scheduling may differ between arms')


def audit_records(records, *, enabled, cap):
    """Fail closed on a silently ignored switch or residual bulk commit."""
    identities = set()
    for row in records:
        identity = (row['round'], row['prompt_id'])
        if identity in identities:
            raise ValueError('Duplicate request identity')
        identities.add(identity)
        metrics = row['metrics']
        for key, expected in (('ordinary_causal_block_pipeline_enabled', int(enabled)),
                              ('ordinary_causal_enabled', int(enabled)),
                              ('ordinary_causal_wide_arenas', 1),
                              ('ordinary_q1_topk_enabled', 1)):
            if metrics.get(key) != expected:
                raise ValueError(f'{identity}: {key}={metrics.get(key)}, expected {expected}')
        if not enabled:
            for key in ('ordinary_causal_births', 'ordinary_causal_extra_finals',
                        'committed_extra_tokens', 'committed_multi_token_cycles'):
                if metrics.get(key) != 0:
                    raise ValueError(f'{identity}: off arm still has {key}={metrics.get(key)}')
        if (len(row['output_ids']) > cap
                or row['finish_reason'].get('type') not in ('stop', 'length')):
            raise ValueError(f'{identity}: unexpected length/stop')
        if len(row['output_ids']) != metrics['decode_tokens'] + 1:
            raise ValueError(f'{identity}: first-token/decode accounting changed')
    return dict(requests=len(records), switch_verified=True,
        q1_tree_calls=sum(r['metrics'].get('q1_tree_calls', 0) for r in records),
        ordinary_q1_topk_rows=sum(r['metrics'].get('ordinary_q1_topk_rows', 0) for r in records),
        bulk_commit_tokens=sum(r['metrics']['committed_extra_tokens'] for r in records))


def experiment_arm_order(plan, job):
    arms = list(plan['configs'][job['model']]['arms'])
    index = plan['models'].index(job['model']) + BENCHMARKS.index(job['benchmark'])
    if plan.get('rotate_arm_order'):
        offset = index % len(arms)
        arms = arms[offset:] + arms[:offset]
        return list(reversed(arms)) if index // len(arms) % 2 else arms
    return arms if index % 2 else list(reversed(arms))


def table_columns(arms):
    if len(arms) == 2:
        return ('model','benchmark','requests','gpu','complete','speedup_on_vs_off',
            'on_tok_s','off_tok_s','on_gamma_cycle','off_gamma_cycle','on_cycles','off_cycles',
            'normalized_cycle_reduction','all_ids_exact','exact_requests')
    return ('model','benchmark','requests','gpu','complete',
        'committed_vs_history_speedup','early_vs_committed_speedup','early_vs_history_speedup',
        *[f'{name}_{key}' for name in arms for key in ('tok_s','gamma_cycle','cycles',
            'tree_local_accepted_length','tree_final_nonroot_per_call')],
        'all_ids_exact','exact_requests')


def table_row(pair, arms):
    row = {key: pair.get(key) for key in table_columns(arms)}
    labels = ('on', 'off') if len(arms) == 2 else arms
    keys = ('tok_s','gamma_cycle','cycles') if len(arms) == 2 else (
        'tok_s','gamma_cycle','cycles','tree_local_accepted_length','tree_final_nonroot_per_call')
    for label, name in zip(labels, arms, strict=True):
        total = pair.get('arms', {}).get(name, {})
        for key in keys:
            row[f'{label}_{key}'] = total.get(key)
    return row


def prepare(root, report=REPORT):
    from benchmark_chat_exploration import source_digest, write_json
    from benchmark_q1_continuous_coverage import source_files, strict_source_digest
    source = read(report)
    pairs = [row for row in source['paired_results'] if row['temperature'] == 0]
    models = list(dict.fromkeys(row['model'] for row in pairs))
    expected = {(model, benchmark) for model in models for benchmark in BENCHMARKS}
    actual = {(row['model'], row['benchmark_key']) for row in pairs}
    if len(models) != 8 or len(pairs) != 40 or actual != expected:
        raise ValueError('Need exactly eight models and five completed T0 tasks')
    root.mkdir(parents=True, exist_ok=False)
    configs, jobs = {}, []
    source_sha, strict_sha = source_digest(), strict_source_digest()
    for row in pairs:
        model, task = row['model'], row['benchmark_key']
        old = Path(row['source_pair'])
        if read(old / 'state.json')['state'] != 'complete':
            raise ValueError(f'Cannot replay incomplete source pair {old}')
        old_plan = read(old.parent.parent / 'plan.json')
        config = old_plan['configs'][model]
        fusion = next(a for a in config['arms'] if a['name'] == 'fusion_best')
        config = {**config, 'arms': ablation_arms(fusion)}
        config['S'] = row['S']
        for arm in config['arms']:
            cost = arm['env'].get('LOOPSPEC_RAVEN_TREE_COST_PROFILE')
            if cost:
                target = root / 'olmo_frozen_cost_profile.json'
                if not target.exists():
                    shutil.copy2(cost, target)
                if Path(cost).read_bytes() != target.read_bytes():
                    raise ValueError('OLMo cost profile must be identical across tasks')
                arm['env']['LOOPSPEC_RAVEN_TREE_COST_PROFILE'] = str(target)
        if model in configs and configs[model] != config:
            raise ValueError(f'Task-dependent fusion preset for {model}')
        configs[model] = config
        new = root / model / task
        new.mkdir(parents=True)
        filename = 'ouro_prompts.json' if config['family'] == 'ouro' else 'raven_prompts.json'
        cases = read(old / filename)
        if len(cases) != row['requests'] or [c['prompt_id'] for c in cases] != list(range(len(cases))):
            raise ValueError('Frozen sample identities are incomplete or noncontiguous')
        shutil.copy2(old / filename, new / filename)
        input_sha = hashlib.sha256((new / filename).read_bytes()).hexdigest()
        manifest = read(old / 'manifest.json')
        manifest.update(config=config, source_digest=source_sha, strict_source_digest=strict_sha,
            inputs_from=str(old), input_sha256=input_sha, temperature=0.0,
            ablation='Runtime block scheduling only; q1 tree/kernels/arenas unchanged')
        write_json(new / 'manifest.json', manifest)
        jobs.append(dict(model=model, benchmark=task, requests=len(cases), input_sha256=input_sha))
    # Two unchanged real MATH500 prompts per model, normal EOS, cap128. Only a
    # switch/cache-consumption preflight: not part of the 1024 benchmark table.
    for model in models:
        path = root / 'preflight' / model
        path.mkdir(parents=True)
        base = root / model / 'math500'
        filename = 'ouro_prompts.json' if configs[model]['family'] == 'ouro' else 'raven_prompts.json'
        write_json(path / filename, read(base / filename)[:2])
        write_json(path / 'manifest.json', {**read(base / 'manifest.json'),
            'preflight_only': True, 'generation_cap': 128})
    runtime = root / 'runtime'
    runtime.mkdir()
    for folder in ('sglang_recurrent', 'scripts', 'configs', 'evaluations', 'tests'):
        shutil.copytree(REPO / folder, runtime / folder,
            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for folder in ('models', '.venv', 'results'):
        (runtime / folder).symlink_to(REPO / folder, target_is_directory=True)
    automaton = root / 'ECHO/echo/automaton'
    shutil.copytree(REPO.parent / 'ECHO/echo/automaton', automaton,
        ignore=shutil.ignore_patterns('__pycache__', '*.pyc', 'build', '*.egg-info'))
    from run_matched_raven_ouro_3k import clean_env
    environment = clean_env()
    environment['CUDA_VISIBLE_DEVICES'] = ''
    environment['PYTHONPATH'] = str(runtime)
    subprocess.run([str(runtime / '.venv/bin/python'), '-c',
        'from sglang_recurrent.loopspec.echo_tree import load_echo_automaton; '
        'print(load_echo_automaton().__name__)'], cwd=runtime, env=environment, check=True)
    with tarfile.open(root / 'source.tar.gz', 'w:gz') as archive:
        files = {*source_files(), *REPO.joinpath('tests').rglob('*.py')}
        files.update(p for p in REPO.joinpath('evaluations/tasks').rglob('*') if p.is_file())
        for path in sorted(files):
            archive.add(path, arcname=str(path.relative_to(REPO)), recursive=False)
    echo_sha = hashlib.sha256()
    with tarfile.open(root / 'echo_automaton.tar.gz', 'w:gz') as archive:
        for path in sorted(p for p in automaton.rglob('*') if p.is_file()):
            echo_sha.update(str(path.relative_to(root)).encode() + b'\0' + path.read_bytes())
            archive.add(path, arcname=str(path.relative_to(root)), recursive=False)
    # Start Ouro-1.4B/Huginn first to check both adapters before larger models.
    smoke_order = ['Ouro-1.4B', 'huginn-0125', *[m for m in models if m not in ('Ouro-1.4B', 'huginn-0125')]]
    plan = dict(prepared_at=datetime.now(timezone.utc).isoformat(), models=models,
        benchmarks=list(BENCHMARKS), arms=list(ARMS), gpus=list(GPUS), configs=configs,
        jobs=jobs, preflight_order=smoke_order, preflight_cap=128,
        generation_cap=1024, context_capacity=2048, temperature=0.0,
        normal_eos=True, rounds=1, runtime=str(runtime), source_report=str(report),
        strict_source_digest=strict_sha, source_digest=source_sha,
        source_archive_sha256=hashlib.sha256((root / 'source.tar.gz').read_bytes()).hexdigest(),
        frozen_automaton_digest=echo_sha.hexdigest(), automaton_import_preflight_passed=True,
        single_factor=FLAG, preserved='q1 tree, early q1 top-k, graph arenas, numerical kernels, '
            'joint ordinary/tree core, repair policy setup, full S/K/q2, prompts/EOS/stops',
        arm_order='Alternate same-GPU paired order by model/task parity',
        gamma='gamma_cycle=(S/K)*sum(decode_tokens)/sum(pipeline_cycles), '
            'not paper Eq9 or the tree-local accepted length',
        historical_baselines='Do not replace fresh on/off pairs by previous LoopSpec/fusion timings',
        accuracy_scope='All selected requests, no model-code execution or accuracy/losslessness claim; '
            'save output IDs/text and parity separately; numerical drift is not silently discarded')
    write_json(root / 'plan.json', plan)
    write_json(root / 'status.json', dict(state='prepared', total_pairs=len(jobs),
        total_preflights=len(models), total_requests=len(ARMS)*sum(j['requests'] for j in jobs),
        finished_pairs=0, failed_pairs=0, finished_preflights=0, failed_preflights=0))
    print(json.dumps(dict(root=str(root), models=models, gpus=GPUS, total_pairs=len(jobs),
        total_requests=len(ARMS)*sum(j['requests'] for j in jobs),
        preflight_requests=len(models)*2*len(ARMS))), flush=True)


def launch(root):
    from benchmark_chat_exploration import write_json
    from run_matched_raven_ouro_3k import clean_env
    from run_q1_coverage_when_idle import assert_gpu_idle
    plan = read(root / 'plan.json')
    if read(root / 'status.json')['state'] != 'prepared' or (root / 'launcher.json').exists():
        raise ValueError('Launch a prepared, never-launched queue only')
    if plan['gpus'] != list(GPUS):
        raise ValueError('Only GPU7/8 are assigned; GPU9 retest is untouched')
    for gpu in GPUS:
        assert_gpu_idle(gpu, allowed_gpus=GPUS)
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


def report_pair(path, job, gpu, results, *, config, cap):
    from benchmark_chat_exploration import write_json
    from benchmark_eight_model_tasks import totals
    from run_raven_parity_short import first_difference
    on, off = ({r['prompt_id']:r for r in results[name]} for name in ARMS)
    if set(on) != set(off) or len(on) != job['requests']:
        raise ValueError('Incomplete paired request identities')
    comparisons = []
    for pid, a in on.items():
        b = off[pid]
        if a['prompt_token_ids'] != b['prompt_token_ids']:
            raise ValueError('The two arms used different tokenized inputs')
        diff = first_difference(a['output_ids'], b['output_ids'])
        comparisons.append(dict(prompt_id=pid, output_ids_exact=diff is None, first_difference=diff))
    sums = {}
    for name, records in results.items():
        audit = audit_records(records, enabled=name == ARMS[0], cap=cap)
        total = totals(records, config['arms'][0]['K'])
        counters = total['counters']
        total.update(audit=audit, gamma_cycle=(config['S']/config['arms'][0]['K'])
            * total['decode_tokens']/total['cycles'] if total['cycles'] else None,
            tree_local_accepted_length=counters.get('q1_tree_accepted', 0)/audit['q1_tree_calls']
                if audit['q1_tree_calls'] else None,
            tree_final_nonroot_per_call=counters.get('q1_tree_survival_final_nonroot_nodes', 0)
                /audit['q1_tree_calls'] if audit['q1_tree_calls'] else None)
        sums[name] = total
        write_json(path / f'{name}_outputs.json', records)
        (path / f'{name}_outputs.txt').write_text(''.join(
            f'=== sample {r["prompt_id"]}; finish={r["finish_reason"]} ===\n{r["text"]}\n\n'
            for r in records))
    pair = dict(job, gpu=gpu, complete=True, cap=cap, arms=sums, comparisons=comparisons,
        all_ids_exact=all(r['output_ids_exact'] for r in comparisons),
        exact_requests=sum(r['output_ids_exact'] for r in comparisons),
        speedup_on_vs_off=sums[ARMS[0]]['tok_s']/sums[ARMS[1]]['tok_s']
            if sums[ARMS[0]]['tok_s'] and sums[ARMS[1]]['tok_s'] else None,
        normalized_cycle_reduction=1-sums[ARMS[0]]['cycles_per_token']/sums[ARMS[1]]['cycles_per_token']
            if sums[ARMS[0]]['cycles_per_token'] and sums[ARMS[1]]['cycles_per_token'] else None,
        source_input_sha256=job.get('input_sha256'),
        note='All requests included; compare normalized cycles when output IDs/lengths differ. '
            'Preflight speed is not a benchmark result.')
    write_json(path / 'comparison.json', pair)
    return pair


def run(root):
    import benchmark_chat_exploration as shared
    from benchmark_q1_continuous_coverage import assert_frozen
    from run_q1_coverage_when_idle import assert_gpu_idle
    plan = read(root / 'plan.json')
    if plan['gpus'] != list(GPUS) or plan['arms'] != list(ARMS) or plan['temperature'] != 0:
        raise ValueError('Unexpected ablation GPUs/arms/temperature')
    for config in plan['configs'].values():
        assert_only_schedule_diff(config['arms'])
    assert_frozen(plan['strict_source_digest'])
    builder = shared.build_command
    def long_command(*args, **kwargs):
        command, env, mode, cases = builder(*args, **kwargs)
        command[command.index('--server-timeout') + 1] = '36000'
        command[command.index('--request-timeout') + 1] = '300'
        return command, env, mode, cases
    shared.build_command = long_command
    lock = threading.Lock()
    preflights, finished = [], []

    def update(stage):
        with lock:
            shared.write_json(root / 'preflight_summary.json', preflights)
            shared.write_json(root / 'summary.json', finished)
            shared.write_json(root / 'status.json', dict(state=stage, pid=os.getpid(),
                total_pairs=len(plan['jobs']), total_preflights=len(plan['models']),
                finished_preflights=len(preflights), failed_preflights=sum(not p['complete'] for p in preflights),
                finished_pairs=len(finished), failed_pairs=sum(not p['complete'] for p in finished)))
            columns = table_columns(ARMS)
            # Own generated table, rewritten atomically after every complete pair.
            temporary = root / 'throughput_gamma.csv.tmp'
            with temporary.open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=columns)
                writer.writeheader()
                for pair in finished:
                    writer.writerow(table_row(pair, ARMS))
            temporary.replace(root / 'throughput_gamma.csv')

    def run_job(job, gpu, *, smoke):
        config = plan['configs'][job['model']]
        path = root / ('preflight' if smoke else job['model']) / (job['model'] if smoke else job['benchmark'])
        cap = plan['preflight_cap'] if smoke else plan['generation_cap']
        results = {}
        try:
            assert_frozen(plan['strict_source_digest'])
            shared.write_json(path / 'state.json', dict(job, gpu=gpu, state='running'))
            order = experiment_arm_order(plan, job)
            for spec in order:
                assert_gpu_idle(gpu, allowed_gpus=GPUS)
                assert_frozen(plan['strict_source_digest'])
                status, records = shared.run_one(path, gpu, config['family'], spec,
                    'preflight' if smoke else 'benchmark', 1, None, cap)
                if status['state'] != 'complete' or not status['records_complete']:
                    raise RuntimeError(f'Incomplete arm {spec["name"]}; inspect runner/server logs')
                audit = audit_records(records, enabled=spec['name'] == ARMS[0], cap=cap)
                if (smoke and not audit['q1_tree_calls']
                        and spec['name'] not in plan.get('allow_zero_tree_preflight', ())):
                    raise RuntimeError(f'Preflight did not exercise q1 trees for {spec["name"]}')
                if smoke and not audit['ordinary_q1_topk_rows']:
                    raise RuntimeError(f'Preflight did not exercise early q1 updates for {spec["name"]}')
                results[spec['name']] = records
            assert_frozen(plan['strict_source_digest'])
            pair = report_pair(path, job, gpu, results, config=config, cap=cap)
            shared.write_json(path / 'state.json', dict(job, gpu=gpu, state='complete'))
        except Exception as error:
            pair = dict(job, gpu=gpu, complete=False, error=str(error), traceback=traceback.format_exc())
            shared.write_json(path / 'state.json', dict(pair, state='failed'))
            print(json.dumps(pair, ensure_ascii=False), flush=True)
        with lock:
            (preflights if smoke else finished).append(pair)
        update('preflight_running' if smoke else 'running')

    def phase(jobs, *, smoke):
        queue = Queue()
        for job in jobs:
            queue.put(job)
        def worker(gpu):
            with (REPO / 'results' / f'.benchmark_gpu{gpu}.lock').open('a') as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                while True:
                    try:
                        job = queue.get_nowait()
                    except Empty:
                        return
                    run_job(job, gpu, smoke=smoke)
                    queue.task_done()
        with ThreadPoolExecutor(max_workers=len(GPUS)) as pool:
            futures = [pool.submit(worker, gpu) for gpu in GPUS]
            for future in futures:
                future.result()

    update('preflight_running')
    phase([dict(model=m, benchmark='math500', requests=2) for m in plan['preflight_order']], smoke=True)
    passed = {p['model'] for p in preflights if p['complete']}
    for job in plan['jobs']:
        if job['model'] not in passed:
            finished.append(dict(job, complete=False, skipped=True, error='Model preflight failed'))
    update('running')
    phase([j for j in plan['jobs'] if j['model'] in passed], smoke=False)
    state = 'complete' if all(p['complete'] for p in preflights + finished) else 'completed_with_failures'
    update(state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--report', type=Path, default=REPORT)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--launch', action='store_true')
    action.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.prepare:
        prepare(root, args.report.resolve())
    elif args.launch:
        launch(root)
    else:
        try:
            run(root)
        except Exception as error:
            from benchmark_chat_exploration import write_json
            status = read(root / 'status.json')
            write_json(root / 'status.json', dict(status, state='failed',
                error=str(error), traceback=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()

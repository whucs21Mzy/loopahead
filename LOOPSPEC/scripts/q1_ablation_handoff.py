"""Export q1 ablation evidence and replay whole pending groups on another host.

Export/check are CPU-only. Running is explicit, forbidden on the source host,
and never reuses source-device arm timings or its measured cost profile.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import socket
from statistics import mean
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
ARMS = ('history_only', 'committed_q1', 'early_q1')
TIMING = 'LOOPSPEC_Q1_TREE_LOGIT_UPDATE_TIMING'
LEDGER = 'LOOPSPEC_Q1_TREE_UPDATE_TIMING_LEDGER'
COST = 'LOOPSPEC_RAVEN_TREE_COST_ADMISSION'
PROFILE = 'LOOPSPEC_RAVEN_TREE_COST_PROFILE'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def identity(row):
    return row['model'], row['benchmark']


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def evidence_rows(summary, configs):
    rows = []
    for group in summary:
        row = {key: group[key] for key in ('model', 'benchmark', 'requests', 'gpu', 'all_ids_exact')}
        for name in ARMS:
            arm = group['arms'][name]
            d, t, c = (arm[key] for key in ('decode_tokens', 'decode_seconds', 'cycles'))
            if min(d, t, c) <= 0 or abs(arm['tok_s'] - d / t) > 1e-7:
                raise ValueError('Invalid throughput accounting')
            k = configs[group['model']]['arms'][0]['K']
            gamma = (configs[group['model']]['S'] / k) * d / c
            if abs(arm['gamma_cycle'] - gamma) > 1e-7:
                raise ValueError('Invalid cycle gamma accounting')
            counters = arm['counters']
            prefix = 'q1_tree_coverage_update_timing_'
            values = dict(tok_s=d/t, decode_tokens=d, decode_seconds=t, cycles=c,
                cycles_per_token=c/d, gamma_cycle=gamma,
                tree_calls_per_100_tokens=100*counters['q1_tree_calls']/d,
                tree_local_accepted_length=arm['tree_local_accepted_length'],
                tree_final_nonroot_per_call=arm['tree_final_nonroot_per_call'],
                tree_final_nonroot_token_fraction=counters.get('q1_tree_survival_final_nonroot_nodes', 0)/d,
                coverage_fraction=counters.get('q1_tree_continuous_covered_positions', 0)/d,
                grouped_extra_token_fraction=counters.get('ordinary_causal_batched_commits', 0)/d,
                ledger_host_fraction=counters.get(prefix+'host_seconds', 0)/t,
                provisional_same_global_fraction=fraction(
                    counters.get(prefix+'provisional_same_global_row_hits', 0),
                    counters.get(prefix+'provisional_hits', 0)),
                precommit_same_row_final_fraction=fraction(
                    counters.get(prefix+'precommit_same_q1_row_final_inputs', 0),
                    counters.get(prefix+'final_inputs', 0)))
            row.update({name+'_'+key: value for key, value in values.items()})
        row.update(content_speedup=row['committed_q1_tok_s']/row['history_only_tok_s'],
            timing_speedup=row['early_q1_tok_s']/row['committed_q1_tok_s'],
            content_cycles_per_token_ratio=row['committed_q1_cycles_per_token']/row['history_only_cycles_per_token'],
            timing_cycles_per_token_ratio=row['early_q1_cycles_per_token']/row['committed_q1_cycles_per_token'])
        rows.append(row)
    return rows


def model_means(rows, benchmarks):
    result = []
    for model in dict.fromkeys(row['model'] for row in rows):
        subset = [row for row in rows if row['model'] == model]
        if len(subset) != len(benchmarks) or {r['benchmark'] for r in subset} != set(benchmarks):
            continue
        result.append(dict(model=model, benchmarks=len(subset), **{
            key: mean(row[key] for row in subset) for key in (
                'content_speedup', 'timing_speedup', 'content_cycles_per_token_ratio',
                'timing_cycles_per_token_ratio')}))
    return result


def export(root, output, *, source_host, process_observation):
    """Publish aggregates, exact pending inputs and profiles, never raw outputs."""
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Refuse to overwrite an existing handoff')
    plan, summary, state = (read(root/name) for name in ('plan.json', 'summary.json', 'status.json'))
    if (plan['ablation'] != 'q1_logit_content_and_publication_timing'
            or plan['temperature'] != 0 or plan['generation_cap'] != 1024
            or plan['context_capacity'] != 2048 or plan['rounds'] != 1 or not plan['normal_eos']):
        raise ValueError('Expected the original T0 normal-EOS 1024/2048 queue')
    jobs = {identity(job): job for job in plan['jobs']}
    completed = {identity(group): group for group in summary}
    if (len(jobs) != len(plan['jobs']) or len(completed) != len(summary)
            or not set(completed) <= set(jobs) or not all(g['complete'] for g in summary)):
        raise ValueError('Incomplete, duplicate or unknown completed groups')
    completed_hashes = {}
    for key, group in completed.items():
        path = root/key[0]/key[1]
        if read(path/'state.json')['state'] != 'complete' or read(path/'comparison.json') != group:
            raise ValueError('Completed state/comparison/summary disagree')
        completed_hashes['/'.join(key)+'/comparison.json'] = sha(path/'comparison.json')
    # Hash serving math and its actual benchmark invocation, not an unrelated
    # dispatcher changed after freezing. Also require local serving bytes match.
    frozen = Path(plan['runtime'])
    runtime_files = sorted(p for p in (frozen/'sglang_recurrent').rglob('*')
        if p.suffix in ('.py', '.cu', '.cuh'))
    runtime_files += [frozen/'scripts'/name for name in (
        'benchmark_q1_tree_memory.py', 'benchmark_chat_exploration.py',
        'run_matched_raven_ouro_3k.py')]
    runtime_hashes = {}
    for path in runtime_files:
        relative = str(path.relative_to(frozen))
        if sha(REPO/relative) != sha(path):
            raise ValueError('Local serving/benchmark source differs from frozen queue: '+relative)
        runtime_hashes[relative] = sha(path)
    pending, input_payloads, configs, model_metadata = [], {}, {}, {}
    for key, job in jobs.items():
        if key in completed:
            continue
        path = root/key[0]/key[1]
        config = json.loads(json.dumps(plan['configs'][job['model']]))
        manifest = read(path/'manifest.json')
        if manifest['config'] != config or manifest['input_sha256'] != job['input_sha256']:
            raise ValueError('Original pending profile/input identity changed')
        filename = 'ouro_prompts.json' if config['family'] == 'ouro' else 'raven_prompts.json'
        if sha(path/filename) != job['input_sha256']:
            raise ValueError('Original pending input bytes changed')
        cases = read(path/filename)
        if len(cases) != job['requests'] or [c['prompt_id'] for c in cases] != list(range(job['requests'])):
            raise ValueError('Incomplete pending prompt identities')
        for case in cases:
            if (not case.get('input_ids') or not case.get('eos_token_ids')
                    or len(case['input_ids'])+1024 >= 2048):
                raise ValueError('Unexpected pending input/EOS/context budget')
        relative = f'inputs/{job["model"]}/{job["benchmark"]}.json'
        input_payloads[relative] = (path/filename).read_bytes()
        partial = []
        for receipt in sorted(path.glob('gpu*/**/status.json')):
            receipt_state = read(receipt)
            partial.append(dict(path=str(receipt.relative_to(root)), sha256=sha(receipt),
                arm=receipt_state.get('spec', {}).get('name'), state=receipt_state.get('state'),
                records_complete=receipt_state.get('records_complete', False),
                reuse_for_target_server=False))
        pending.append(dict(job, input_file=relative,
            source_group_state=read(path/'state.json')['state'] if (path/'state.json').exists() else 'unstarted',
            source_partial_arms=partial, replay_arms=list(ARMS)))
        if job['model'] not in configs:
            model_path = Path(config['arms'][0]['model_path'])
            model_metadata[job['model']] = {p.name: sha(p) for p in model_path.iterdir()
                if p.is_file() and (p.name in ('config.json', 'generation_config.json',
                    'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
                    'model.safetensors.index.json') or p.suffix == '.py')}
            for arm in config['arms']:
                arm['model_path'] = 'models/'+job['model']
                if PROFILE in arm['env']:
                    arm['env'][PROFILE] = '__REQUIRES_TARGET_DEVICE_CALIBRATION__'
            configs[job['model']] = config
    rows = evidence_rows(summary, plan['configs'])
    means = model_means(rows, plan['benchmarks'])
    output.mkdir(parents=True, exist_ok=False)
    for relative, payload in input_payloads.items():
        target = output/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    numeric = [{key: value for key, value in group.items()
                if key not in ('comparisons',)} for group in summary]
    write(output/'completed_summary.json', numeric)
    write_csv(output/'completed_by_benchmark.csv', rows)
    write_csv(output/'completed_model_means.csv', means)
    handoff = dict(schema='q1_ablation_handoff_v1', captured_at=datetime.now(timezone.utc).isoformat(),
        source_host=source_host, blocked_execution_hosts=[source_host.split('.')[0]],
        source_root=str(root), source_queue_state=state,
        process_observation=process_observation, source_server_submit_new_jobs=False,
        source_plan_sha256=sha(root/'plan.json'), source_summary_sha256=sha(root/'summary.json'),
        source_strict_digest=plan['strict_source_digest'], source_serving_digest=plan['source_digest'],
        completed_comparison_sha256=completed_hashes, runtime_sha256=runtime_hashes,
        model_metadata_sha256=model_metadata,
        source_environment_sha256={name:sha(REPO/name) for name in ('uv.lock', 'pyproject.toml')},
        completed_groups=len(summary), total_groups=len(jobs), pending_groups=len(pending),
        completed_requests_all_arms=3*sum(g['requests'] for g in summary),
        pending_requests_all_arms=3*sum(g['requests'] for g in pending),
        protocol=dict(temperature=0, generation_cap=1024, context_capacity=2048,
            rounds=1, normal_eos=True, timing_ledger_enabled=True,
            arm_order='rotate and reverse within same-GPU matched groups'),
        configs=configs, jobs=pending,
        files_sha256={str(p.relative_to(output)):sha(p) for p in output.rglob('*') if p.is_file()},
        results_policy='Source aggregates are preserved evidence, not target-device timings. '
            'Replay all three arms of each pending group on one target GPU. Never reuse partial arms. '
            'Do not combine historical AR throughput or source/target absolute timings.')
    write(output/'handoff.json', handoff)
    return handoff


def checked_path(root, relative):
    path = (root/relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Handoff path escaped package')
    return path


def check(package, *, repo=REPO):
    package, repo = Path(package).resolve(), Path(repo).resolve()
    document = read(package/'handoff.json')
    if document['schema'] != 'q1_ablation_handoff_v1':
        raise ValueError('Unknown handoff schema')
    if (document['pending_groups'] != len(document['jobs'])
            or document['completed_groups']+len(document['jobs']) != document['total_groups']
            or len({identity(job) for job in document['jobs']}) != len(document['jobs'])):
        raise ValueError('Invalid completed/pending partition')
    for relative, expected in document['files_sha256'].items():
        if sha(checked_path(package, relative)) != expected:
            raise ValueError('Handoff file changed: '+relative)
    for relative, expected in document['runtime_sha256'].items():
        if sha(checked_path(repo, relative)) != expected:
            raise ValueError('Serving/benchmark source changed: '+relative)
    for name, expected in document['source_environment_sha256'].items():
        if sha(repo/name) != expected:
            raise ValueError('Locked environment changed: '+name)
    from benchmark_q1_update_timing_ablation import assert_only_timing_diff
    for model, config in document['configs'].items():
        assert_only_timing_diff(config['arms'])
    for job in document['jobs']:
        path = checked_path(package, job['input_file'])
        cases = read(path)
        if (sha(path) != job['input_sha256'] or len(cases) != job['requests']
                or [c['prompt_id'] for c in cases] != list(range(job['requests']))
                or job['replay_arms'] != list(ARMS)):
            raise ValueError('Pending sample identities or arms changed')
    return document


def relocated_config(document, model, models_root, *, ledger, cost_policy, cost_profile=None):
    config = json.loads(json.dumps(document['configs'][model]))
    needs_cost = any(a['env'].get(COST, 'off') != 'off' for a in config['arms'])
    if needs_cost and cost_policy not in ('off', 'target-profile'):
        raise ValueError('OLMo requires an explicit --cost-policy off or target-profile')
    if needs_cost and cost_policy == 'target-profile' and (cost_profile is None or not Path(cost_profile).is_file()):
        raise ValueError('A separately calibrated target-device --cost-profile is required')
    for arm in config['arms']:
        arm['model_path'] = str((Path(models_root)/model).resolve())
        arm['env'][LEDGER] = str(int(ledger))
        if needs_cost and cost_policy == 'off':
            arm['env'][COST] = 'off'
            arm['env'].pop(PROFILE, None)
        elif needs_cost:
            arm['env'][PROFILE] = str(Path(cost_profile).resolve())
    from benchmark_q1_update_timing_ablation import assert_only_timing_diff
    assert_only_timing_diff(config['arms'])
    return config


def assert_idle(gpu):
    """Target-host-only, bounded availability check. Never stop other jobs."""
    base = ['nvidia-smi', '-i', str(gpu)]
    deadline = time.monotonic()+10
    while True:
        device = subprocess.run(base+['--query-gpu=memory.used,utilization.gpu',
            '--format=csv,noheader,nounits'], check=True, text=True, capture_output=True, timeout=10)
        fields = device.stdout.strip().split(',')
        processes = subprocess.run(base+['--query-compute-apps=pid', '--format=csv,noheader,nounits'],
            check=True, text=True, capture_output=True, timeout=10)
        if (len(fields) != 2 or not 0 <= int(fields[0]) <= 512
                or not 0 <= int(fields[1]) <= 100 or processes.stdout.strip()):
            raise RuntimeError('Selected GPU is not verifiably idle. No task launched and no other job stopped.')
        if int(fields[1]) <= 5:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError('GPU utilization did not settle. No other job stopped.')
        time.sleep(.5)


def run(package, output, *, gpu, models_root, ledger=True, cost_policy=None,
        cost_profile=None, rounds=1, models=(), execute=False):
    if type(gpu) is not int or gpu < 0 or type(rounds) is not int or rounds < 1:
        raise ValueError('Explicit nonnegative physical GPU and positive rounds required')
    document = check(package)
    if execute and socket.gethostname().split('.')[0] in document['blocked_execution_hosts']:
        raise RuntimeError('GPU execution is forbidden on the source server. Export/check only here.')
    jobs = [job for job in document['jobs'] if not models or job['model'] in models]
    if not jobs or set(models)-set(document['configs']):
        raise ValueError('Select models present in the pending handoff')
    configs = {job['model']: relocated_config(document, job['model'], models_root,
        ledger=ledger, cost_policy=cost_policy, cost_profile=cost_profile) for job in jobs}
    if not execute:
        return dict(launched=False, groups=len(jobs), arm_runs=3*len(jobs)*rounds,
            requests=3*sum(j['requests'] for j in jobs)*rounds, gpu=gpu, ledger=ledger,
            cost_policy=cost_policy, models=list(configs), source_host_execution_blocked=True)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new target result directory, never merge partial runs')
    for model in configs:
        for name, expected in document['model_metadata_sha256'][model].items():
            if sha(Path(models_root)/model/name) != expected:
                raise ValueError('Checkpoint/tokenizer metadata changed: '+model+'/'+name)
    import benchmark_chat_exploration as shared
    import benchmark_q1_update_timing_ablation as timing
    from benchmark_q1_continuous_coverage import strict_source_digest, assert_frozen
    import fcntl
    source_digest, strict = shared.source_digest(), strict_source_digest()
    lock = REPO/'results'/f'.q1_handoff_gpu{gpu}.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a') as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert_idle(gpu)
        output.mkdir(parents=True, exist_ok=False)
        write(output/'plan.json', dict(handoff_sha256=sha(Path(package)/'handoff.json'),
            host=socket.gethostname(), gpu=gpu, configs=configs, jobs=jobs, rounds=rounds,
            ledger=ledger, cost_policy=cost_policy, source_digest=source_digest,
            strict_source_digest=strict, compared_with_source_timings=False))
        summary = []
        try:
            for repeat in range(rounds):
                for number, job in enumerate(jobs):
                    config = configs[job['model']]
                    path = output/job['model']/job['benchmark']/f'round{repeat:03d}'
                    path.mkdir(parents=True, exist_ok=False)
                    filename = 'ouro_prompts.json' if config['family'] == 'ouro' else 'raven_prompts.json'
                    shutil.copy2(Path(package)/job['input_file'], path/filename)
                    write(path/'manifest.json', dict(source_digest=source_digest,
                        input_sha256=job['input_sha256'], config=config))
                    arms = config['arms'][:]
                    offset = (number+repeat) % len(arms)
                    arms = arms[offset:]+arms[:offset]
                    if (number+repeat)//len(arms) % 2:
                        arms.reverse()
                    results = {}
                    for spec in arms:
                        assert_frozen(strict)
                        assert_idle(gpu)
                        write(output/'status.json', dict(state='running', model=job['model'],
                            benchmark=job['benchmark'], repeat=repeat, arm=spec['name'],
                            completed_groups=len(summary), total_groups=len(jobs)*rounds))
                        status, records = shared.run_one(path, gpu, config['family'], spec,
                            'benchmark', 1, None, 1024)
                        if status['state'] != 'complete' or not status['records_complete']:
                            raise RuntimeError('Incomplete arm. Keep files and replay the entire group in a new directory.')
                        timing.audit_records(records, cap=1024, timing=spec['env'][TIMING], ledger=ledger)
                        results[spec['name']] = records
                    assert_frozen(strict)
                    pair = timing.report_group(path, job, gpu, results, config=config, cap=1024)
                    pair.update(repeat=repeat, host=socket.gethostname(), source_timings_reused=False)
                    write(path/'comparison.json', pair)
                    summary.append(pair)
                    write(output/'summary.json', summary)
            write(output/'status.json', dict(state='complete', completed_groups=len(summary)))
        except BaseException as error:
            write(output/'status.json', dict(state='interrupted_or_failed', error=str(error),
                completed_groups=len(summary), auto_resume=False))
            raise
    return dict(launched=True, completed_groups=len(summary), output=str(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    exp = sub.add_parser('export')
    exp.add_argument('--root', type=Path, required=True)
    exp.add_argument('--output', type=Path, required=True)
    exp.add_argument('--source-host', default=socket.gethostname())
    exp.add_argument('--process-observation', required=True,
        help='Human/host-verified process status, not a sandbox PID inference')
    chk = sub.add_parser('check')
    chk.add_argument('--package', type=Path, required=True)
    replay = sub.add_parser('replay')
    replay.add_argument('--package', type=Path, required=True)
    replay.add_argument('--output', type=Path, required=True)
    replay.add_argument('--gpu', type=int, required=True)
    replay.add_argument('--models-root', type=Path, default=REPO/'models')
    replay.add_argument('--model', action='append', default=[])
    replay.add_argument('--ledger', choices=('on', 'off'), default='on')
    replay.add_argument('--cost-policy', choices=('off', 'target-profile'))
    replay.add_argument('--cost-profile', type=Path)
    replay.add_argument('--rounds', type=int, default=1)
    replay.add_argument('--run', action='store_true', help='Explicit target-host GPU execution, otherwise CPU dry-run')
    args = parser.parse_args()
    if args.action == 'export':
        document = export(args.root, args.output, source_host=args.source_host,
            process_observation=args.process_observation)
        result = {key: document[key] for key in ('completed_groups', 'pending_groups', 'pending_requests_all_arms')}
    elif args.action == 'check':
        document = check(args.package)
        result = dict(valid=True, launched=False, completed_groups=document['completed_groups'],
            pending_groups=document['pending_groups'])
    else:
        result = run(args.package, args.output, gpu=args.gpu, models_root=args.models_root,
            models=args.model, ledger=args.ledger == 'on', cost_policy=args.cost_policy,
            cost_profile=args.cost_profile, rounds=args.rounds, execute=args.run)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()

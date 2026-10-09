"""Resume a stopped three-arm ablation on one GPU, using its original runtime.

Completed groups are immutable. Every interrupted group is replayed in full,
with new output directories, so a matched comparison never mixes GPUs.
This dispatcher lives outside the frozen serving runtime by design.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

GPU = 5
ARMS = ('history_only', 'committed_q1', 'early_q1')
PHASE = 'benchmark_resume_gpu5_v1'


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(job):
    return job['model'], job['benchmark']


def require_dead(pid, *, expected_command=None):
    if not isinstance(pid, int) or pid <= 1:
        raise ValueError('Missing previous coordinator identity')
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
    except FileNotFoundError:
        return
    if fields[0] != 'Z':
        if expected_command is not None:
            # A reboot or a long interruption can recycle a PID. Never kill
            # the new owner or mistake it for the historical coordinator.
            try:
                actual = [arg.decode() for arg in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
                          if arg]
            except FileNotFoundError:
                return
            if actual != expected_command:
                return
        raise RuntimeError(f'Previous coordinator PID {pid} still exists; do not duplicate a queue')


def coordinator_command(root, state):
    receipt = Path(state.get('resume', root)).resolve()
    if not receipt.is_relative_to(root):
        raise ValueError('Previous coordinator receipt escaped the experiment')
    launcher = read(receipt / 'launcher.json')
    command = launcher.get('command')
    if (launcher.get('pid') != state.get('pid') or not isinstance(command, list)
            or not command or any(not isinstance(arg, str) or not arg for arg in command)
            or '--worker' not in command or '--root' not in command
            or command.index('--root') + 1 >= len(command)
            or command[command.index('--root') + 1] != str(root)):
        raise ValueError('Missing or inconsistent previous coordinator identity')
    return command


def validate_assignment(gpu, phase):
    if not isinstance(gpu, int) or isinstance(gpu, bool) or gpu not in (5, 9):
        raise ValueError('This resume supports only explicitly assigned GPU5 or GPU9')
    if not phase or Path(phase).name != phase or phase in ('.', '..'):
        raise ValueError('The resume phase must be a fresh single directory name')


def collect_jobs(root, plan, *, gpu=GPU, phase=PHASE):
    """Validate inputs and partition whole groups without modifying old results."""
    validate_assignment(gpu, phase)
    summary = read(root / 'summary.json')
    by_id = {identity(pair): pair for pair in summary}
    jobs_by_id = {identity(job): job for job in plan['jobs']}
    if (len(by_id) != len(summary) or len(jobs_by_id) != len(plan['jobs'])
            or not set(by_id) <= set(jobs_by_id) or not all(p['complete'] for p in summary)):
        raise ValueError('Duplicate, unknown or failed completed groups')
    interrupted, unstarted, preserved = [], [], {}
    for job in plan['jobs']:
        path = root / job['model'] / job['benchmark']
        config = plan['configs'][job['model']]
        filename = 'ouro_prompts.json' if config['family'] == 'ouro' else 'raven_prompts.json'
        manifest = read(path / 'manifest.json')
        if (digest(path / filename) != job['input_sha256']
                or manifest['input_sha256'] != job['input_sha256']
                or manifest['source_digest'] != plan['source_digest']
                or manifest['strict_source_digest'] != plan['strict_source_digest']
                or manifest['config'] != config):
            raise ValueError(f'Frozen inputs/config/source changed: {path}')
        cases = read(path / filename)
        if len(cases) != job['requests'] or [c['prompt_id'] for c in cases] != list(range(len(cases))):
            raise ValueError('Frozen sample identities changed')
        state_path = path / 'state.json'
        state = read(state_path)['state'] if state_path.exists() else 'unstarted'
        if state == 'complete':
            comparison = path / 'comparison.json'
            if identity(job) not in by_id or read(comparison) != by_id[identity(job)]:
                raise ValueError('Completed group and summary disagree')
            preserved[str(comparison.relative_to(root))] = digest(comparison)
        else:
            if identity(job) in by_id:
                raise ValueError('Incomplete group was counted as complete')
            if state == 'interrupted_by_user':
                interrupted.append(job)
            elif state == 'running':
                if not (root / 'status.json').exists():
                    raise ValueError('Cannot recover a running group without its coordinator receipt')
                queue = read(root / 'status.json')
                active = queue.get('active_job') or {}
                if (queue['state'] != 'running' or (active.get('model'), active.get('benchmark')) != identity(job)):
                    raise ValueError('Running group does not match the previous coordinator')
                require_dead(queue['pid'], expected_command=coordinator_command(root, queue))
                interrupted.append(job)
            elif state == 'unstarted':
                unstarted.append(job)
            else:
                raise ValueError(f'Refuse to resume an unexpected group state: {state}')
            if (path / f'gpu{gpu}_{config["family"]}' / phase).exists():
                raise ValueError('Fresh resume output phase already exists')
    if len(preserved) != len(summary):
        raise ValueError('Missing completed group state')
    return summary, interrupted + unstarted, interrupted, preserved


def frozen_modules(plan):
    runtime = Path(plan['runtime']).resolve()
    sys.path.insert(0, str(runtime / 'scripts'))
    import benchmark_chat_exploration as shared
    import benchmark_q1_update_timing_ablation as timing
    import benchmark_q1_continuous_coverage as coverage
    for module in (shared, timing, coverage, timing.shared):
        if not Path(module.__file__).resolve().is_relative_to(runtime):
            raise ValueError('An orchestration import escaped the original frozen runtime')
    coverage.assert_frozen(plan['strict_source_digest'])
    if shared.source_digest() != plan['source_digest']:
        raise ValueError('Frozen serving revision does not match the original plan')
    for config in plan['configs'].values():
        timing.assert_only_timing_diff(config['arms'])
    return shared, timing, coverage


def inspect(root, *, gpu=GPU, phase=PHASE):
    validate_assignment(gpu, phase)
    plan, state = read(root / 'plan.json'), read(root / 'status.json')
    if (plan.get('ablation') != 'q1_logit_content_and_publication_timing'
            or plan['arms'] != list(ARMS) or plan['temperature'] != 0
            or plan['generation_cap'] != 1024 or plan['context_capacity'] != 2048
            or plan['rounds'] != 1 or not plan['normal_eos']
            or state['state'] not in ('interrupted_by_user', 'running')):
        raise ValueError('Expected the stopped, normal-EOS T0 timing experiment')
    previous_command = coordinator_command(root, state)
    require_dead(state['pid'], expected_command=previous_command)
    frozen_modules(plan)
    preflights = read(root / 'preflight_summary.json')
    if (len(preflights) != len(plan['models'])
            or {p['model'] for p in preflights} != set(plan['models'])
            or not all(p['complete'] for p in preflights)):
        raise ValueError('All original model preflights must have passed')
    finished, pending, interrupted, preserved = collect_jobs(root, plan, gpu=gpu, phase=phase)
    if len(finished) != state['finished_pairs'] or not pending:
        raise ValueError('Stopped queue accounting changed or no work remains')
    return plan, dict(created_at=datetime.now(timezone.utc).isoformat(), root=str(root),
        runtime=plan['runtime'], gpus=[gpu], phase=phase, previous_dispatcher_pid=state['pid'],
        previous_dispatcher_command=previous_command,
        completed=finished, pending=pending, interrupted=interrupted,
        preserved_comparison_sha256=preserved, strict_source_digest=plan['strict_source_digest'],
        original_plan_sha256=digest(root / 'plan.json'),
        original_summary_sha256=digest(root / 'summary.json'),
        preflight_summary_sha256=digest(root / 'preflight_summary.json'),
        policy=f'Explicit user resume on GPU{gpu} only. Preserve completed groups and preflights; '
            'replay all three arms of interrupted groups, never reuse partial/different-GPU arms. '
            'Use the original frozen serving runtime, prompts, EOS, profiles and arm order.')


def launch(root, resume, *, gpu=GPU, phase=PHASE):
    plan, recovery = inspect(root, gpu=gpu, phase=phase)
    from run_matched_raven_ouro_3k import clean_env
    from run_q1_coverage_when_idle import assert_gpu_idle
    assert_gpu_idle(gpu, allowed_gpus=(gpu,))
    resume.mkdir(exist_ok=False)
    recovery['resume_script_sha256'] = digest(Path(__file__))
    shutil.copy2(Path(__file__), resume / 'resume.py')
    for filename in ('status.json', 'summary.json', 'throughput_gamma.csv'):
        shutil.copy2(root / filename, resume / f'before_{filename}')
    for job in recovery['interrupted']:
        state_path = root / job['model'] / job['benchmark'] / 'state.json'
        write(resume / f'before_{job["model"]}_{job["benchmark"]}_state.json', read(state_path))
    write(resume / 'plan.json', recovery)
    runtime = Path(plan['runtime'])
    environment = clean_env()
    environment.update(CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(runtime))
    command = [str(runtime / '.venv/bin/python'), '-u', str(resume / 'resume.py'),
        '--root', str(root), '--resume', str(resume), '--gpu', str(gpu), '--phase', phase, '--worker']
    with (resume / 'coordinator.log').open('x') as log:
        child = subprocess.Popen(command, cwd=runtime, env=environment, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    write(resume / 'launcher.json', dict(pid=child.pid, gpus=[gpu], command=command,
        launched_at=datetime.now(timezone.utc).isoformat(), log=str(resume / 'coordinator.log')))
    print(json.dumps(dict(pid=child.pid, gpu=gpu, preserved_groups=len(recovery['completed']),
        remaining_groups=len(recovery['pending']), replay_interrupted=len(recovery['interrupted']),
        resume=str(resume))), flush=True)


def run(root, resume, *, gpu=GPU, phase=PHASE):
    validate_assignment(gpu, phase)
    plan, recovery = read(root / 'plan.json'), read(resume / 'plan.json')
    if (recovery['gpus'] != [gpu] or recovery['phase'] != phase
            or recovery['root'] != str(root)
            or recovery['strict_source_digest'] != plan['strict_source_digest']
            or digest(root / 'plan.json') != recovery['original_plan_sha256']
            or digest(root / 'summary.json') != recovery['original_summary_sha256']
            or digest(root / 'preflight_summary.json') != recovery['preflight_summary_sha256']
            or digest(Path(__file__)) != recovery['resume_script_sha256']):
        raise ValueError('Resume provenance or allowed GPU changed')
    require_dead(recovery['previous_dispatcher_pid'],
                 expected_command=recovery.get('previous_dispatcher_command'))
    shared, timing, coverage = frozen_modules(plan)
    from run_q1_coverage_when_idle import assert_gpu_idle
    old_builder = shared.build_command
    def build_command(*args, **kwargs):
        command, env, mode, cases = old_builder(*args, **kwargs)
        command[command.index('--server-timeout') + 1] = '36000'
        command[command.index('--request-timeout') + 1] = '300'
        return command, env, mode, cases
    shared.build_command = build_command
    finished = list(recovery['completed'])
    active = None

    def update(state):
        for filename, expected in recovery['preserved_comparison_sha256'].items():
            if digest(root / filename) != expected:
                raise RuntimeError('A previously completed comparison was modified')
        write(root / 'summary.json', finished)
        status = dict(state=state, pid=os.getpid(), active_gpus=[gpu] if active else [],
            assigned_gpus=[gpu], resume=str(resume), active_job=active,
            total_pairs=len(plan['jobs']), total_preflights=len(plan['models']),
            finished_preflights=len(plan['models']), failed_preflights=0,
            finished_pairs=len(finished), failed_pairs=sum(not p['complete'] for p in finished),
            pending_pairs=len(plan['jobs'])-len(finished),
            preserved_pairs=len(recovery['completed']),
            resumed_at=recovery['created_at'], auto_resume=False)
        write(root / 'status.json', status)
        write(resume / 'status.json', status)
        temporary = root / 'throughput_gamma.csv.tmp'
        with temporary.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=timing.shared.table_columns(ARMS))
            writer.writeheader()
            for pair in finished:
                writer.writerow(timing.shared.table_row(pair, ARMS))
        temporary.replace(root / 'throughput_gamma.csv')

    with (Path(plan['runtime']) / 'results' / f'.benchmark_gpu{gpu}.lock').open('a') as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Recheck the whole stopped queue after obtaining the scheduling lock.
        actual_finished, actual_pending, _, _ = collect_jobs(root, plan, gpu=gpu, phase=phase)
        if actual_finished != finished or actual_pending != recovery['pending']:
            raise RuntimeError('Queue changed between inspection and launch')
        update('running')
        for job in recovery['pending']:
            path = root / job['model'] / job['benchmark']
            config = plan['configs'][job['model']]
            results = {}
            active = dict(job, gpu=gpu, phase=phase, arm=None)
            print(json.dumps(dict(event='GROUP_START', **active)), flush=True)
            try:
                coverage.assert_frozen(plan['strict_source_digest'])
                write(path / 'state.json', dict(job, gpu=gpu, state='running', resumed_by=str(resume),
                    phase=phase, recovered_arms=[]))
                for spec in timing.shared.experiment_arm_order(plan, job):
                    assert_gpu_idle(gpu, allowed_gpus=(gpu,))
                    coverage.assert_frozen(plan['strict_source_digest'])
                    active['arm'] = spec['name']
                    update('running')
                    status, records = shared.run_one(path, gpu, config['family'], spec, phase,
                        plan['rounds'], None, plan['generation_cap'])
                    if status['state'] != 'complete' or not status['records_complete']:
                        raise RuntimeError(f'Incomplete {spec["name"]}; inspect its runner/server logs')
                    timing.audit_records(records, cap=plan['generation_cap'],
                        timing=spec['env'][timing.FLAG])
                    results[spec['name']] = records
                coverage.assert_frozen(plan['strict_source_digest'])
                pair = timing.report_group(path, job, gpu, results, config=config,
                    cap=plan['generation_cap'])
                pair.update(resumed_by=str(resume), phase=phase, recovered_arms=[])
                write(path / 'comparison.json', pair)
                write(path / 'state.json', dict(job, gpu=gpu, state='complete', resumed_by=str(resume)))
            except Exception as error:
                pair = dict(job, gpu=gpu, complete=False, error=str(error), traceback=traceback.format_exc())
                write(path / 'state.json', dict(pair, state='failed', resumed_by=str(resume)))
                print(json.dumps(pair), flush=True)
            if any(identity(p) == identity(job) for p in finished):
                raise RuntimeError('Duplicate group completion')
            finished.append(pair)
            active = None
            update('running')
        update('complete' if all(p['complete'] for p in finished) else 'completed_with_failures')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--gpu', type=int, choices=(5, 9), default=GPU)
    parser.add_argument('--phase', help='Fresh output phase, never an existing partial arm directory')
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--check', action='store_true')
    action.add_argument('--launch', action='store_true')
    action.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    phase = args.phase or f'benchmark_resume_gpu{args.gpu}_v1'
    resume = (args.resume or root / f'resume_gpu{args.gpu}_20261009_v1').resolve()
    if not resume.is_relative_to(root) or resume == root:
        parser.error('The resume receipt must have its own directory inside the experiment')
    if args.check:
        _, recovery = inspect(root, gpu=args.gpu, phase=phase)
        print(json.dumps(dict(gpu=args.gpu, preserved_groups=len(recovery['completed']),
            remaining_groups=len(recovery['pending']), interrupted_groups=len(recovery['interrupted']),
            frozen_runtime_verified=True)), flush=True)
    elif args.launch:
        launch(root, resume, gpu=args.gpu, phase=phase)
    else:
        try:
            run(root, resume, gpu=args.gpu, phase=phase)
        except BaseException as error:
            # Preserve the historical interruption receipt and all raw outputs.
            status = dict(read(root / 'status.json'), state='resume_failed', active_gpus=[],
                error=str(error), traceback=traceback.format_exc())
            write(root / 'status.json', status)
            write(resume / 'status.json', status)
            raise


if __name__ == '__main__':
    main()

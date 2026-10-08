"""Drain the two-card dispatcher and continue its frozen T0 queue on 7/8/9.

Only the exact owned CPU dispatcher receives STOP, never its process group or
CUDA children. In-flight measurement processes finish independently. Their
zombie exit statuses remain readable until the stopped parent is retired.
Completed full arms are recovered; partial/failed pairs are replayed fresh,
never resumed halfway through an automaton. Serving source stays immutable.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
from queue import Empty, Queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback

REPO = Path(__file__).resolve().parents[1]
GPUS = (7, 8, 9)


def read(path):
    return json.loads(Path(path).read_text())


def parse_proc_stat(text):
    # comm may contain spaces or ')'; subsequent fields start after the last ')'.
    fields = text[text.rindex(')') + 2:].split()
    if len(fields) < 50:
        raise ValueError('Need Linux proc stat including exit_code field52')
    return dict(state=fields[0], ppid=int(fields[1]), start_ticks=int(fields[19]),
                wait_status=int(fields[49]))


def process(pid):
    folder = Path('/proc') / str(pid)
    result = parse_proc_stat((folder / 'stat').read_text())
    result.update(pid=pid, argv=[b.decode() for b in (folder / 'cmdline').read_bytes().split(b'\0') if b])
    return result


def children(pid):
    result = subprocess.run(['ps','--ppid',str(pid),'-o','pid='], capture_output=True, text=True)
    if result.returncode not in (0, 1):
        raise RuntimeError('Cannot identify owned dispatcher children')
    return {p['pid']:p for p in (process(int(n)) for n in result.stdout.split())}


def verify_dispatcher(info, root):
    argv = info['argv']
    if (info['state'] == 'Z' or '--worker' not in argv or '--root' not in argv
            or Path(argv[argv.index('--root') + 1]).resolve() != root
            or not any(a.endswith('/runtime/scripts/benchmark_block_pipeline_ablation.py') for a in argv)):
        raise ValueError('Refuse to signal any process except this queue CPU dispatcher')


def launch(root):
    plan = read(root / 'plan.json')
    runtime = Path(plan['runtime'])
    sys.path.insert(0, str(runtime / 'scripts'))
    from benchmark_chat_exploration import write_json
    from benchmark_q1_continuous_coverage import assert_frozen
    from run_matched_raven_ouro_3k import clean_env
    from run_q1_coverage_when_idle import assert_gpu_idle
    if plan['temperature'] != 0 or plan['gpus'] != [7,8]:
        raise ValueError('Only the original two-card T0 ablation may be handed off')
    state = read(root / 'status.json')
    if state['state'] != 'running' or state['failed_preflights'] or state['finished_preflights'] != 8:
        raise ValueError('Need a healthy running queue with all model preflights passed')
    assert_frozen(plan['strict_source_digest'])
    assert_gpu_idle(9, allowed_gpus=GPUS)
    parent = process(state['pid'])
    verify_dispatcher(parent, root)
    before = children(parent['pid'])
    handoff = root / 'handoff_gpu789_20261008_v1'
    handoff.mkdir(exist_ok=False)
    paused = False
    try:
        # STOP targets exactly one PID. GPU children and timeout supervisors
        # retain their own execution; neither requests nor model state is killed.
        if process(parent['pid'])['start_ticks'] != parent['start_ticks']:
            raise RuntimeError('Dispatcher PID identity changed')
        os.kill(parent['pid'], signal.SIGSTOP)
        paused = True
        for _ in range(100):
            if process(parent['pid'])['state'] == 'T':
                break
            time.sleep(.05)
        else:
            raise RuntimeError('Dispatcher did not pause safely')
        current = children(parent['pid'])
        runners = []
        for pid, info in current.items():
            if info['state'] == 'Z':
                saved = before.get(pid)
                if not saved or saved['start_ticks'] != info['start_ticks']:
                    raise RuntimeError('Cannot identify completed child before parent reaping')
                info['argv'] = saved['argv']
            argv = info['argv']
            if ('scripts/benchmark_q1_tree_memory.py' not in argv or '--output' not in argv):
                raise RuntimeError('Unexpected child; resume the old dispatcher without touching it')
            output = Path(argv[argv.index('--output') + 1]).resolve()
            if not output.is_relative_to(root) or output.name not in plan['arms']:
                raise ValueError('Child output is outside this ablation')
            info.update(output=str(output), gpu=int(argv[argv.index('--gpu') + 1]))
            if info['gpu'] not in (7,8):
                raise ValueError('Unexpected in-flight GPU')
            runners.append(info)
        completed, pinned, pending = [], [], []
        for job in plan['jobs']:
            path = root / job['model'] / job['benchmark']
            job_state = read(path / 'state.json') if (path / 'state.json').exists() else None
            if job_state and job_state['state'] == 'complete':
                pair = read(path / 'comparison.json')
                if not pair['complete']:
                    raise ValueError('Complete state without complete comparison')
                completed.append(pair)
            elif job_state and job_state['state'] == 'running':
                if job_state['gpu'] not in (7,8):
                    raise ValueError('Unexpected pinned job GPU')
                pinned.append(dict(job, gpu=job_state['gpu']))
            else:
                pending.append(job)
        if len({j['gpu'] for j in pinned}) != len(pinned):
            raise ValueError('More than one in-flight pair on the same GPU')
        for runner in runners:
            if sum(Path(runner['output']).is_relative_to(root / j['model'] / j['benchmark'])
                   and j['gpu'] == runner['gpu'] for j in pinned) != 1:
                raise ValueError('Child is not associated with exactly one pinned pair')
        shutil.copy2(Path(__file__), handoff / 'requeue.py')
        data = dict(created_at=datetime.now(timezone.utc).isoformat(), root=str(root),
            runtime=str(runtime), gpus=list(GPUS), previous_dispatcher=parent,
            runners=runners, completed=completed, pinned=pinned, pending=pending,
            strict_source_digest=plan['strict_source_digest'],
            policy='Preserve completed pairs/full arms; GPU7/8 finish active arms before handoff. '
                'GPU9 handles only unstarted pairs. All fresh pairs remain same-GPU, unchanged frozen serving source.')
        write_json(handoff / 'plan.json', data)
        environment = clean_env()
        environment.update(CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(runtime))
        command = [str(runtime / '.venv/bin/python'), '-u', str(handoff / 'requeue.py'),
            '--root', str(root), '--handoff', str(handoff), '--worker']
        with (handoff / 'coordinator.log').open('x') as log:
            child = subprocess.Popen(command, cwd=runtime, env=environment,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write_json(handoff / 'launcher.json', dict(pid=child.pid, command=command,
            gpus=list(GPUS), previous_dispatcher_pid=parent['pid']))
        print(json.dumps(dict(pid=child.pid, gpus=GPUS, handoff=str(handoff),
            preserved_pairs=len(completed), draining_pairs=len(pinned),
            unstarted_pairs=len(pending)), ensure_ascii=False), flush=True)
    except BaseException:
        if paused and process(parent['pid'])['start_ticks'] == parent['start_ticks']:
            os.kill(parent['pid'], signal.SIGCONT)
        raise


def run(root, handoff):
    recovery, plan = read(handoff / 'plan.json'), read(root / 'plan.json')
    runtime = Path(recovery['runtime'])
    sys.path.insert(0, str(runtime / 'scripts'))
    import benchmark_chat_exploration as shared
    import benchmark_block_pipeline_ablation as ablation
    from benchmark_q1_continuous_coverage import assert_frozen
    from run_q1_coverage_when_idle import assert_gpu_idle
    if recovery['gpus'] != list(GPUS) or recovery['strict_source_digest'] != plan['strict_source_digest']:
        raise ValueError('Unexpected handoff GPUs or serving revision')
    assert_frozen(plan['strict_source_digest'])
    builder = shared.build_command
    def long_command(*args, **kwargs):
        command, env, mode, cases = builder(*args, **kwargs)
        command[command.index('--server-timeout') + 1] = '36000'
        command[command.index('--request-timeout') + 1] = '300'
        return command, env, mode, cases
    shared.build_command = long_command
    finished = list(recovery['completed'])
    queue = Queue()
    for job in recovery['pending']:
        queue.put(job)
    lock = threading.Lock()
    drained = threading.Event()
    stop = threading.Event()
    parent_retired = False

    def update(final=None):
        with lock:
            state = final or ('running' if drained.is_set() else 'handoff_draining')
            shared.write_json(root / 'summary.json', finished)
            status = dict(state=state, pid=os.getpid(), active_gpus=list(GPUS),
                handoff=str(handoff), total_pairs=len(plan['jobs']), total_preflights=8,
                finished_preflights=8, failed_preflights=0, finished_pairs=len(finished),
                failed_pairs=sum(not p['complete'] for p in finished),
                previous_dispatcher_pid=recovery['previous_dispatcher']['pid'],
                previous_dispatcher_retired=parent_retired)
            shared.write_json(root / 'status.json', status)
            shared.write_json(handoff / 'status.json', status)
            columns = ('model','benchmark','requests','gpu','complete','speedup_on_vs_off',
                'on_tok_s','off_tok_s','on_gamma_cycle','off_gamma_cycle','on_cycles','off_cycles',
                'normalized_cycle_reduction','all_ids_exact','exact_requests')
            temporary = root / 'throughput_gamma.csv.tmp'
            with temporary.open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=columns)
                writer.writeheader()
                for pair in finished:
                    row = {k:pair.get(k) for k in columns}
                    for label, name in zip(('on','off'), ablation.ARMS, strict=True):
                        total = pair.get('arms', {}).get(name, {})
                        for key in ('tok_s','gamma_cycle','cycles'):
                            row[f'{label}_{key}'] = total.get(key)
                    writer.writerow(row)
            temporary.replace(root / 'throughput_gamma.csv')

    def run_job(job, gpu, *, recover=False):
        path = root / job['model'] / job['benchmark']
        config = plan['configs'][job['model']]
        results, old_arms = {}, {}
        phase = 'benchmark'
        try:
            assert_frozen(plan['strict_source_digest'])
            if recover:
                for spec in config['arms']:
                    candidates = list((path / f'gpu{gpu}_{config["family"]}' / 'benchmark' / spec['name']).glob('status.json'))
                    if not candidates:
                        continue
                    status_path = candidates[0]
                    status = read(status_path)
                    raw = status_path.parent / spec['mode'] / 'requests.json'
                    if (status.get('state') != 'complete' or not status.get('records_complete')
                            or status.get('returncode') != 0 or not raw.exists()):
                        phase = 'benchmark_resume_gpu789_v1'
                        break
                    records = read(raw)
                    if status['spec'] != spec or len(records) != job['requests']:
                        raise ValueError('Recovered full arm settings or sample count changed')
                    ablation.audit_records(records, enabled=spec['name'] == ablation.ARMS[0], cap=1024)
                    old_arms[spec['name']] = records
                if phase == 'benchmark':
                    results.update(old_arms)
            shared.write_json(path / 'state.json', dict(job, gpu=gpu, state='running',
                resumed_by=str(handoff), recovered_arms=list(results)))
            order = config['arms'] if (plan['models'].index(job['model'])
                    + ablation.BENCHMARKS.index(job['benchmark'])) % 2 else list(reversed(config['arms']))
            for spec in order:
                if spec['name'] in results:
                    continue
                if stop.is_set():
                    raise RuntimeError('Handoff stopped before dispatch')
                assert_gpu_idle(gpu, allowed_gpus=GPUS)
                assert_frozen(plan['strict_source_digest'])
                status, records = shared.run_one(path, gpu, config['family'], spec, phase, 1, None, 1024)
                if status['state'] != 'complete' or not status['records_complete']:
                    raise RuntimeError(f'Incomplete arm {spec["name"]}; inspect runner/server logs')
                ablation.audit_records(records, enabled=spec['name'] == ablation.ARMS[0], cap=1024)
                results[spec['name']] = records
            pair = ablation.report_pair(path, job, gpu, results, config=config, cap=1024)
            pair.update(resumed_by=str(handoff), recovered_full_arms=list(old_arms) if phase == 'benchmark' else [])
            shared.write_json(path / 'comparison.json', pair)
            shared.write_json(path / 'state.json', dict(job, gpu=gpu, state='complete', resumed_by=str(handoff)))
        except Exception as error:
            pair = dict(job, gpu=gpu, complete=False, error=str(error), traceback=traceback.format_exc())
            shared.write_json(path / 'state.json', dict(pair, state='failed'))
            print(json.dumps(pair, ensure_ascii=False), flush=True)
        with lock:
            if any((p['model'],p['benchmark']) == (job['model'],job['benchmark']) for p in finished):
                raise RuntimeError('Duplicate job completion; refuse mixed results')
            finished.append(pair)
        update()

    def worker(gpu):
        if gpu != 9:
            drained.wait()
        if stop.is_set():
            return
        with (runtime / 'results' / f'.benchmark_gpu{gpu}.lock').open('a') as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            for job in recovery['pinned']:
                if job['gpu'] == gpu:
                    run_job(job, gpu, recover=True)
            while not stop.is_set():
                try:
                    job = queue.get_nowait()
                except Empty:
                    break
                run_job(job, gpu)
                queue.task_done()
        shared.write_json(handoff / f'gpu{gpu}_done.json', dict(gpu=gpu,
            finished_at=datetime.now(timezone.utc).isoformat()))

    def drain():
        nonlocal parent_retired
        pending = list(recovery['runners'])
        ended = []
        while pending:
            for runner in tuple(pending):
                actual = process(runner['pid'])
                if actual['start_ticks'] != runner['start_ticks'] or actual['ppid'] != recovery['previous_dispatcher']['pid']:
                    raise RuntimeError('Owned runner PID identity changed before its exit was collected')
                if actual['state'] != 'Z':
                    continue
                returncode = os.waitstatus_to_exitcode(actual['wait_status'])
                output = Path(runner['output'])
                status = read(output / 'status.json')
                mode = status['spec']['mode']
                raw = output / mode / 'requests.json'
                records = read(raw) if raw.exists() else []
                prompt_path = Path(status['command'][status['command'].index('--prompt-manifest') + 1])
                cases = read(prompt_path)
                status.update(returncode=returncode, state='complete' if returncode == 0 else 'failed',
                    ended=time.time(), records_complete=len(records) == len(cases),
                    recovered_kernel_wait_status=actual['wait_status'], recovered_by=str(handoff))
                if records:
                    status.update(shared.summarize_records(records, cases))
                status['eligible'] = returncode == 0 and status['records_complete']
                shared.write_json(output / 'status.json', status)
                ended.append(dict(runner, returncode=returncode, records=len(records),
                    kernel_wait_status=actual['wait_status']))
                shared.write_json(handoff / 'drained_runners.json', ended)
                pending.remove(runner)
            if pending:
                time.sleep(5)
        # Only the CPU dispatcher exits, after every captured measurement has
        # finished and its real exit code/full output has been journalled.
        old = recovery['previous_dispatcher']
        actual = process(old['pid'])
        if actual['start_ticks'] != old['start_ticks'] or actual['state'] != 'T':
            raise RuntimeError('Paused dispatcher identity changed')
        os.kill(old['pid'], signal.SIGTERM)
        os.kill(old['pid'], signal.SIGCONT)
        for _ in range(100):
            try:
                if process(old['pid'])['state'] == 'Z':
                    break
            except FileNotFoundError:
                break
            time.sleep(.05)
        else:
            raise RuntimeError('Old dispatcher did not release its locks')
        parent_retired = True
        shared.write_json(handoff / 'dispatcher_retired.json', dict(pid=old['pid'],
            retired_at=datetime.now(timezone.utc).isoformat(), active_measurements_interrupted=0))
        drained.set()
        update()

    update()
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(worker, gpu) for gpu in GPUS]
        try:
            drain()
            for future in futures:
                future.result()
        except BaseException:
            stop.set()
            drained.set()
            raise
    if len(finished) != len(plan['jobs']):
        raise RuntimeError('The resumed queue did not account for every original pair')
    update('complete' if all(p['complete'] for p in finished) else 'completed_with_failures')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--handoff', type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--launch', action='store_true')
    action.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.launch:
        launch(root)
    else:
        if args.handoff is None:
            parser.error('worker requires --handoff')
        try:
            run(root, args.handoff.resolve())
        except BaseException as error:
            data = read(args.handoff / 'plan.json')
            sys.path.insert(0, str(Path(data['runtime']) / 'scripts'))
            from benchmark_chat_exploration import write_json
            state = read(root / 'status.json')
            write_json(root / 'status.json', dict(state, state='handoff_failed',
                error=str(error), traceback=traceback.format_exc()))
            write_json(args.handoff / 'status.json', read(root / 'status.json'))
            raise


if __name__ == '__main__':
    main()

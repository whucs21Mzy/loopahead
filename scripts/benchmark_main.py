"""Run the paper's fixed five-task workload with native AR and LoopAhead."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
import csv
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
from queue import Empty, Queue
import signal
import socket
from statistics import mean
import subprocess
import sys
from threading import Event
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loopahead.benchmark import load_inputs, main as replay, summarize
from loopahead.config import load_profile


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def paper_profile(name):
    profile = load_profile(name)
    path = ROOT / 'benchmarks/paper_overrides.json'
    overrides = json.loads(path.read_text()).get(name, {})
    environment = profile.environment | overrides.pop('environment', {})
    return profile.override(**overrides, environment=environment)


def load_workload(models, tasks, limit=None):
    manifest = json.loads((ROOT / 'benchmarks/manifest.json').read_text())
    workload = {}
    for model in models:
        profile = load_profile(model)
        entry = manifest['models'][model]
        if entry['model_id'] != profile.model_id:
            raise ValueError(f'input checkpoint mismatch: {model}')
        for task in tasks:
            item = entry['tasks'][task]
            path = ROOT / 'benchmarks' / item['file']
            rows = load_inputs(path)
            if sha256(path) != item['sha256'] or len(rows) != item['requests']:
                raise ValueError(f'input checksum or count mismatch: {model}/{task}')
            if any(len(row['input_ids']) > 1023 for row in rows):
                raise ValueError(f'input exceeds context budget: {model}/{task}')
            workload[model, task] = dict(path=str(path), sha256=item['sha256'],
                                         requests=min(limit or len(rows), len(rows)))
    return workload


def completed(directory, protocol_hash):
    marker = directory / 'complete.json'
    if not marker.is_file():
        return None
    result = json.loads(marker.read_text())
    if result['protocol_sha256'] != protocol_hash:
        raise ValueError(f'completed session uses a different protocol: {directory}')
    if any(not (directory / name).is_file() or sha256(directory / name) != digest
           for name, digest in result['files'].items()):
        raise ValueError(f'completed session files changed: {directory}')
    return result['summaries']


@contextmanager
def server(command, gpu, log, timeout, overrides):
    port = int(command[command.index('--port') + 1])
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('127.0.0.1', port))
    environment = {k: v for k, v in os.environ.items() if not k.startswith('LOOPAHEAD_')}
    environment.update(overrides)
    environment.update(CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1')
    with log.open('w') as stream:
        process = subprocess.Popen(command, env=environment, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            url = 'http://127.0.0.1:' + command[command.index('--port') + 1]
            deadline = time.monotonic() + timeout
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f'server exited with {process.returncode}; see {log}')
                try:
                    with urlopen(url + '/health', timeout=2) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError):
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'server startup timed out; see {log}')
                time.sleep(1)
            yield url
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def warmup(url, rows):
    for row in rows[:2]:
        params = dict(max_new_tokens=1024, temperature=0, sampling_seed=1234,
                      ignore_eos=False, stop=row.get('until', []),
                      stop_token_ids=row.get('eos_token_ids', []))
        payload = dict(input_ids=row['input_ids'], sampling_params=params, stream=False)
        request = Request(url + '/generate', json.dumps(payload).encode(),
                          headers={'Content-Type': 'application/json'})
        with urlopen(request, timeout=600) as response:
            json.load(response)


def run_session(args, job, gpu, port, workload, protocol_hash):
    model, repeat, method = job
    directory = args.output / model / f'repeat-{repeat}' / method
    directory.mkdir(parents=True, exist_ok=True)
    if completed(directory, protocol_hash) is not None:
        return
    attempt = directory / f'attempt-{len(list(directory.glob("attempt-*"))) + 1}'
    attempt.mkdir()
    profile = paper_profile(model)
    checkpoint = args.model_root / profile.model_id.split('/')[-1]
    command = [sys.executable, '-m', 'loopahead', '--model-path', str(checkpoint),
               '--profile', model, '--method', method, '--port', str(port)]
    for field in ['tree_nodes', 'tree_depth', 'reserve', 'breadth']:
        command += ['--' + field.replace('_', '-'), str(getattr(profile, field))]
    if args.mem_fraction_static is not None:
        command += ['--mem-fraction-static', str(args.mem_fraction_static)]
    write_json(attempt / 'launch.json', dict(command=command, gpu=gpu, profile=asdict(profile)))
    print(f'GPU {gpu}: {model}, {method}, repeat {repeat + 1}', flush=True)
    log = attempt / 'server.log'
    summaries, files = {}, {}
    with server(command, gpu, log, args.startup_timeout, profile.environment | args.env) as url:
        warmup(url, load_inputs(workload[model, args.tasks[0]]['path']))
        for task in args.tasks:
            item = workload[model, task]
            output = attempt / task
            replay(['--url', url, '--inputs', item['path'], '--server-log', str(log),
                    '--output', str(output), '--limit', str(item['requests'])])
            records = [json.loads(line) for line in (output / 'requests.jsonl').read_text().splitlines()]
            summary = json.loads((output / 'summary.json').read_text())
            if len(records) != item['requests'] or summarize(records) != summary:
                raise ValueError(f'incomplete or inconsistent results: {output}')
            summaries[task] = summary
            for name in ['run.json', 'requests.jsonl', 'summary.json']:
                path = output / name
                files[str(path.relative_to(directory))] = sha256(path)
    files[str((attempt / 'launch.json').relative_to(directory))] = sha256(attempt / 'launch.json')
    write_json(directory / 'complete.json', dict(protocol_sha256=protocol_hash,
                                                files=files, summaries=summaries))


def collect(args, jobs, protocol_hash):
    rows = []
    for model, repeat, method in jobs:
        directory = args.output / model / f'repeat-{repeat}' / method
        summaries = completed(directory, protocol_hash)
        for task, summary in (summaries or {}).items():
            rows.append(dict(model=model, benchmark=task, method=method, repeat=repeat,
                             requests=summary['requests'], decode_tok_s=summary['decode_tok_s'],
                             gamma_cycle=summary['gamma_cycle']))
    ar = {(r['model'], r['benchmark'], r['repeat']): r['decode_tok_s']
          for r in rows if r['method'] == 'ar'}
    for row in rows:
        rate = ar.get((row['model'], row['benchmark'], row['repeat']))
        row['speedup'] = row['decode_tok_s'] / rate if rate and row['decode_tok_s'] else None
    if rows:
        with (args.output / 'summary.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        model_rows = []
        for model in args.models:
            for method in args.methods:
                group = [r for r in rows if r['model'] == model and r['method'] == method]
                if len(group) != len(args.tasks) * args.repeats:
                    continue
                model_rows.append(dict(model=model, method=method, tasks=len(args.tasks),
                                       repeats=args.repeats, **{
                    key: mean(r[key] for r in group) if all(r[key] is not None for r in group) else None
                    for key in ['decode_tok_s', 'speedup', 'gamma_cycle']}))
        if model_rows:
            with (args.output / 'model_means.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(model_rows[0]))
                writer.writeheader()
                writer.writerows(model_rows)


def main(argv=None):
    manifest = json.loads((ROOT / 'benchmarks/manifest.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-root', type=Path, default=Path('models'))
    parser.add_argument('--models', nargs='+', choices=list(manifest['models']), default=list(manifest['models']))
    parser.add_argument('--tasks', nargs='+', choices=manifest['tasks'], default=manifest['tasks'])
    parser.add_argument('--methods', nargs='+', choices=['ar', 'loopahead'], default=['ar', 'loopahead'])
    parser.add_argument('--gpus', nargs='+', type=int, required=True)
    parser.add_argument('--port', type=int, default=30000, help='first worker port')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--mem-fraction-static', type=float)
    parser.add_argument('--env', action='append', default=[], metavar='LOOPAHEAD_KEY=VALUE',
                        help='explicit runtime override; may be repeated')
    parser.add_argument('--startup-timeout', type=float, default=900)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    environment = {}
    for item in args.env:
        key, separator, value = item.partition('=')
        if not separator or not key.startswith('LOOPAHEAD_') or key in environment:
            parser.error('--env requires distinct LOOPAHEAD_KEY=VALUE assignments')
        environment[key] = value
    args.env = environment
    if args.repeats < 1 or (args.limit is not None and args.limit < 1):
        parser.error('repeat and request counts must be positive')
    if args.startup_timeout <= 0 or not 1 <= args.port <= 65536 - len(args.gpus):
        parser.error('invalid startup timeout or port range')
    if args.mem_fraction_static is not None and not 0 < args.mem_fraction_static < 1:
        parser.error('--mem-fraction-static must be between zero and one')
    if min(args.gpus) < 0 or any(len(v) != len(set(v)) for v in
                                [args.models, args.tasks, args.methods, args.gpus]):
        parser.error('model, task, method, and GPU selections must be unique; GPUs must be nonnegative')
    workload = load_workload(args.models, args.tasks, args.limit)
    args.model_root, args.output = args.model_root.resolve(), args.output.resolve()
    jobs = [(model, repeat, method) for repeat in range(args.repeats)
            for i, model in enumerate(args.models)
            for method in (args.methods if (repeat + i) % 2 == 0 else args.methods[::-1])]
    plan = dict(models=args.models, tasks=args.tasks, methods=args.methods,
                sessions=len(jobs), requests=sum(v['requests'] for v in workload.values())
                * len(args.methods) * args.repeats, repeats=args.repeats,
                gpus=args.gpus, model_root=str(args.model_root), output=str(args.output))
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    checkpoints = {}
    for model in args.models:
        checkpoint = args.model_root / load_profile(model).model_id.split('/')[-1]
        if not (checkpoint / 'config.json').is_file():
            parser.error(f'checkpoint is missing: {checkpoint}')
        checkpoints[model] = dict(path=str(checkpoint), metadata={
            p.name: sha256(p) for p in checkpoint.glob('*.json')})
    protocol = dict(plan, inputs={f'{m}/{t}': v for (m, t), v in workload.items()},
                    checkpoints=checkpoints, profiles={m: asdict(paper_profile(m)) for m in args.models},
                    mem_fraction_static=args.mem_fraction_static, environment=args.env,
                    runtime={name: version(name) for name in ['sglang', 'torch', 'transformers']},
                    source={str(p.relative_to(ROOT)): sha256(p) for p in
                            [*sorted((ROOT / 'loopahead').rglob('*.py')),
                             *sorted((ROOT / 'loopahead/csrc').glob('*')),
                             *sorted((ROOT / 'loopahead/calibration').glob('*.json')),
                             ROOT / 'scripts/benchmark_main.py', ROOT / 'benchmarks/paper_overrides.json',
                             ROOT / 'pyproject.toml']
                            if p.is_file() and p.name != '_automaton.cpp'})
    protocol_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    if args.output.exists():
        path = args.output / 'protocol.json'
        if not args.resume or not path.is_file() or json.loads(path.read_text()) != protocol:
            parser.error('output exists; use --resume with the same protocol or a new output directory')
    else:
        args.output.mkdir(parents=True)
        write_json(args.output / 'protocol.json', protocol)
    pending, stop = Queue(), Event()
    for repeat in range(args.repeats):
        for model in args.models:
            pending.put([job for job in jobs if job[:2] == (model, repeat)])

    def worker(index, gpu):
        while not stop.is_set():
            try:
                pair = pending.get_nowait()
            except Empty:
                return
            try:
                for job in pair:
                    if stop.is_set():
                        return
                    run_session(args, job, gpu, args.port + index, workload, protocol_hash)
            except BaseException:
                stop.set()
                raise

    try:
        with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
            futures = [pool.submit(worker, i, gpu) for i, gpu in enumerate(args.gpus)]
            try:
                for future in futures:
                    future.result()
            except BaseException:
                stop.set()
                raise
    finally:
        collect(args, jobs, protocol_hash)


if __name__ == '__main__':
    main()

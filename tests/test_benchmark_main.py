from contextlib import contextmanager
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
from threading import Thread
import time

import pytest

from loopahead.benchmark import load_inputs, read_metrics


@pytest.fixture
def suite():
    path = Path(__file__).resolve().parents[1] / 'scripts/benchmark_main.py'
    spec = importlib.util.spec_from_file_location('benchmark_main', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_frozen_workload_checks_all_inputs_and_keeps_task_stops(suite):
    manifest = json.loads((suite.ROOT / 'benchmarks/manifest.json').read_text())
    workload = suite.load_workload(list(manifest['models']), manifest['tasks'])
    assert len(workload) == 30
    assert sum(item['requests'] for item in workload.values()) == 4056
    for (model, task), item in workload.items():
        rows = load_inputs(item['path'])
        assert len(rows) == (164 if task == 'humaneval-plus' else 128)
        assert len({row['prompt_id'] for row in rows}) == len(rows)
        assert all(row['eos_token_ids'] and row['until'] for row in rows)
        if task in {'humaneval-plus', 'mbpp-plus'}:
            assert all('\n```' in row['until'] for row in rows)
        if task == 'bbh':
            assert len({row['subtask'] for row in rows}) == 27


def test_corrupt_fixed_inputs_fail_before_launch(suite, tmp_path, monkeypatch):
    directory = tmp_path / 'benchmarks'
    directory.mkdir()
    source = json.loads((suite.ROOT / 'benchmarks/manifest.json').read_text())
    item = source['models']['ouro-1.4b']['tasks']['humaneval-plus']
    target = directory / item['file']
    target.parent.mkdir(parents=True)
    target.write_bytes(Path(suite.ROOT / 'benchmarks' / item['file']).read_bytes())
    item['sha256'] = 'wrong'
    (directory / 'manifest.json').write_text(json.dumps(source))
    monkeypatch.setattr(suite, 'ROOT', tmp_path)
    with pytest.raises(ValueError, match='checksum'):
        suite.load_workload(['ouro-1.4b'], ['humaneval-plus'])


def test_metric_stream_keeps_cursor_and_waits_for_complete_lines(tmp_path):
    path = tmp_path / 'server.log'
    first = dict(request_id='first', decode_tokens=2, decode_seconds=0.1)
    second = dict(request_id='second', decode_tokens=3, decode_seconds=0.2)
    line = 'generation_metrics ' + json.dumps(second) + '\n'
    path.write_text('generation_metrics ' + json.dumps(first) + '\n' + line[:30])

    def finish_line():
        time.sleep(0.05)
        with path.open('a') as stream:
            stream.write(line[30:])

    with path.open() as stream:
        assert read_metrics(stream, 'first', timeout=0) == first
        writer = Thread(target=finish_line)
        writer.start()
        assert read_metrics(stream, 'second', timeout=2) == second
        writer.join()


def test_server_restarts_on_its_port_and_closes_its_process(suite, tmp_path):
    program = tmp_path / 'server.py'
    program.write_text('''import os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
    def log_message(self, *args):
        pass
Path(sys.argv[3]).write_text(str(os.getpid()))
HTTPServer(('127.0.0.1', int(sys.argv[2])), Handler).serve_forever()
''')
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    pid_file = tmp_path / 'pid'
    command = [sys.executable, str(program), '--port', str(port), str(pid_file)]
    for _ in range(2):
        with suite.server(command, 0, tmp_path / 'server.log', 5, {}) as url:
            assert url.endswith(':' + str(port))
            pid = int(pid_file.read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


@pytest.mark.parametrize('model,checkpoint_name,nodes,depth,reserve,breadth,stages', [
    ('ouro-1.4b', 'Ouro-1.4B', 8, 6, 2, 4, 4),
    ('ouro-2.6b', 'Ouro-2.6B', 8, 8, 0, 1, 4),
    ('huginn', 'huginn-0125', 12, 8, 4, 4, 8),
])
def test_suite_replays_eos_pairs_on_one_gpu_and_resumes_checked_outputs(
        suite, tmp_path, monkeypatch, model, checkpoint_name, nodes, depth, reserve, breadth, stages):
    checkpoint = tmp_path / 'models' / checkpoint_name
    checkpoint.mkdir(parents=True)
    (checkpoint / 'config.json').write_text('{}')
    calls, requests = [], []

    @contextmanager
    def fake_server(command, gpu, log, timeout, overrides):
        method = command[command.index('--method') + 1]
        for flag, value in [('--tree-nodes', nodes), ('--tree-depth', depth),
                            ('--reserve', reserve), ('--breadth', breadth)]:
            assert command[command.index(flag) + 1] == str(value)
        if model == 'huginn':
            assert overrides['LOOPAHEAD_RAVEN_JOINT_Q1_TREE_WIDTHS'] == '12'
            assert overrides['LOOPAHEAD_Q1_TREE_CAPTURE_WIDTHS'] == '1,4,8,12'
        if model == 'ouro-2.6b':
            assert overrides['LOOPAHEAD_Q1_TREE_EXPANSION_BREADTH'] == '1'
            assert overrides['LOOPAHEAD_Q1_TREE_Q1_PRIORITY'] == '0'
        calls.append((gpu, method))
        log.touch()

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                params = payload['sampling_params']
                assert params['ignore_eos'] is False
                assert params['temperature'] == 0 and params['sampling_seed'] == 1234
                assert params['max_new_tokens'] == 1024
                assert params['stop'] and params['stop_token_ids']
                requests.append((method, payload))
                rid = payload.get('rid', 'warmup')
                metrics = dict(request_id=rid, decode_tokens=1,
                               decode_seconds=0.05 if method == 'loopahead' else 0.1)
                if method == 'loopahead':
                    metrics.update(pipeline_cycles=1, pipeline_stages=stages)
                with log.open('a') as stream:
                    stream.write('generation_metrics ' + json.dumps(metrics) + '\n')
                eos = params['stop_token_ids'][0]
                result = dict(text='answer', output_ids=[7, eos],
                              prompt_token_ids=payload['input_ids'],
                              meta_info=dict(id=rid, completion_tokens=2,
                                             finish_reason=dict(type='stop', matched=eos)))
                data = json.dumps(result).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = Thread(target=http.serve_forever)
        thread.start()
        try:
            yield f'http://127.0.0.1:{http.server_port}'
        finally:
            http.shutdown()
            http.server_close()
            thread.join()

    monkeypatch.setattr(suite, 'server', fake_server)
    output = tmp_path / 'results'
    args = ['--model-root', str(tmp_path / 'models'), '--models', model,
            '--tasks', 'humaneval-plus', 'mbpp-plus', '--gpus', '3',
            '--repeats', '1', '--limit', '2', '--output', str(output)]
    suite.main(args)
    assert calls == [(3, 'ar'), (3, 'loopahead')]
    assert len(requests) == 12  # Two warmups and four scored requests per method.
    summaries = list(csv.DictReader((output / 'summary.csv').open()))
    assert len(summaries) == 4
    assert all(float(row['speedup']) == 2 for row in summaries if row['method'] == 'loopahead')
    assert all(float(row['gamma_cycle']) == stages for row in summaries if row['method'] == 'loopahead')
    protocol = json.loads((output / 'protocol.json').read_text())
    assert protocol['profiles'][model]['tree_nodes'] == nodes
    assert protocol['profiles'][model]['reserve'] == reserve
    suite.main(args + ['--resume'])
    assert len(calls) == 2
    saved = next(output.glob('*/repeat-0/loopahead/attempt-1/*/requests.jsonl'))
    saved.write_text(saved.read_text() + '\n')
    with pytest.raises(ValueError, match='files changed'):
        suite.main(args + ['--resume'])
    assert len(calls) == 2


def test_model_means_average_paired_task_ratios(suite, tmp_path, monkeypatch):
    from types import SimpleNamespace

    rates = {
        (0, 'ar'): [10, 100], (0, 'loopahead'): [20, 100],
        (1, 'ar'): [5, 100], (1, 'loopahead'): [20, 200],
    }

    def completed(directory, protocol):
        repeat = int(directory.parent.name.removeprefix('repeat-'))
        return {task: dict(requests=2, decode_tok_s=rate, gamma_cycle=4)
                for task, rate in zip(['a', 'b'], rates[repeat, directory.name])}

    monkeypatch.setattr(suite, 'completed', completed)
    args = SimpleNamespace(output=tmp_path, models=['m'], methods=['ar', 'loopahead'],
                           tasks=['a', 'b'], repeats=2)
    jobs = [('m', r, m) for r in range(2) for m in args.methods]
    suite.collect(args, jobs, 'protocol')
    rows = list(csv.DictReader((tmp_path / 'model_means.csv').open()))
    ours = next(row for row in rows if row['method'] == 'loopahead')
    assert float(ours['speedup']) == pytest.approx(2.25)

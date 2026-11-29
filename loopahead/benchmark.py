"""Replay fixed tokenized inputs against the SGLang /generate endpoint."""

import argparse
from contextlib import nullcontext
import gzip
import hashlib
import json
import math
import time
import uuid
from pathlib import Path
from urllib.request import Request, urlopen


def load_inputs(path):
    path = Path(path)
    text = gzip.decompress(path.read_bytes()).decode() if path.suffix == '.gz' else path.read_text()
    rows = json.loads(text) if text.lstrip().startswith('[') else [json.loads(x) for x in text.splitlines() if x.strip()]
    if not rows or any(not isinstance(r, dict) or not r.get('input_ids') for r in rows):
        raise ValueError('inputs must contain nonempty input_ids arrays')
    if any(type(token) is not int or token < 0 for r in rows for token in r['input_ids']):
        raise ValueError('input_ids must be nonnegative integers')
    ids = [r.get('prompt_id', i) for i, r in enumerate(rows)]
    if len(set(ids)) != len(ids):
        raise ValueError('prompt_id values must be unique')
    return rows


def read_metrics(source, request_id, timeout=10):
    deadline = time.monotonic() + timeout
    context = nullcontext(source) if hasattr(source, 'readline') else Path(source).open()
    with context as stream:
        while True:
            position = stream.tell()
            line = stream.readline()
            if line.endswith('\n'):
                if 'generation_metrics ' not in line:
                    continue
                try:
                    value = json.loads(line.split('generation_metrics ', 1)[1])
                except json.JSONDecodeError:
                    continue
                if value.get('request_id') == request_id:
                    return value
            else:
                stream.seek(position)
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'no generation_metrics for request {request_id}')
                time.sleep(0.05)


def summarize(records):
    if not records:
        raise ValueError('no completed outputs to summarize')
    for record in records:
        metrics = record['metrics']
        if (not math.isfinite(metrics['decode_seconds']) or metrics['decode_seconds'] < 0
                or metrics['decode_tokens'] < 0
                or (metrics['decode_tokens'] > 0 and metrics['decode_seconds'] <= 0)):
            raise ValueError('invalid decode timing counters')
        if metrics.get('pipeline_cycles') and (type(metrics.get('pipeline_stages')) is not int
                                               or metrics['pipeline_stages'] < 1):
            raise ValueError('pipeline metrics must include a positive stage count')
    tokens = sum(r['metrics']['decode_tokens'] for r in records)
    seconds = sum(r['metrics']['decode_seconds'] for r in records)
    cycles = sum(r['metrics'].get('pipeline_cycles', 0) for r in records)
    stages = {r['metrics']['pipeline_stages'] for r in records if r['metrics'].get('pipeline_cycles')}
    if len(stages) > 1:
        raise ValueError('a benchmark run must use one recurrent schedule')
    return dict(requests=len(records), decode_tokens=tokens, decode_seconds=seconds,
                decode_tok_s=tokens / seconds if seconds > 0 else None,
                mean_output_tokens=sum(r['completion_tokens'] for r in records) / len(records),
                pipeline_cycles=cycles or None,
                gamma_cycle=next(iter(stages)) * tokens / cycles if stages and cycles else None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:30000')
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--server-log', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--max-new-tokens', type=int, default=1024)
    parser.add_argument('--temperature', type=float, default=0)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--timeout', type=float, default=600)
    args = parser.parse_args(argv)
    if args.max_new_tokens < 1 or (args.limit is not None and args.limit < 1):
        parser.error('token and request limits must be positive')
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error('temperature must be finite and nonnegative')
    if not args.server_log.is_file():
        parser.error('--server-log must name the running server log')
    if args.output.exists():
        parser.error('--output already exists, choose a new directory')
    inputs = load_inputs(args.inputs)
    if args.limit is not None:
        inputs = inputs[:args.limit]
    args.output.mkdir(parents=True)
    manifest = dict(inputs_sha256=hashlib.sha256(args.inputs.read_bytes()).hexdigest(),
                    requests=len(inputs), max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature, sampling_seed=args.seed, ignore_eos=False,
                    url=args.url)
    (args.output / 'run.json').write_text(json.dumps(manifest, indent=2)+'\n')
    records = []
    with (args.output / 'requests.jsonl').open('w') as stream, args.server_log.open() as metrics_stream:
        for index, row in enumerate(inputs):
            request_id = 'loopahead-' + uuid.uuid4().hex
            params = dict(max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                          sampling_seed=args.seed, ignore_eos=False)
            if row.get('until'):
                params['stop'] = row['until']
            if row.get('eos_token_ids'):
                params['stop_token_ids'] = row['eos_token_ids']
            payload = dict(rid=request_id, input_ids=row['input_ids'], sampling_params=params,
                           return_prompt_token_ids=True, stream=False)
            request = Request(args.url.rstrip('/')+'/generate', json.dumps(payload).encode(),
                              headers={'Content-Type': 'application/json'})
            started = time.perf_counter()
            with urlopen(request, timeout=args.timeout) as response:
                result = json.load(response)
            wall_seconds = time.perf_counter()-started
            meta = result['meta_info']
            if meta.get('id') != request_id:
                raise RuntimeError('server response changed request identity')
            if result.get('prompt_token_ids') != row['input_ids']:
                raise RuntimeError('server response changed the fixed input tokens')
            metrics = read_metrics(metrics_stream, request_id)
            if metrics['decode_tokens'] != max(0, meta['completion_tokens']-1):
                raise RuntimeError('server timing and response token counts disagree')
            record = dict(prompt_id=row.get('prompt_id', index), request_id=request_id,
                          input_ids=row['input_ids'], output_ids=result.get('output_ids'),
                          text=result.get('text', ''), completion_tokens=meta['completion_tokens'],
                          finish_reason=meta.get('finish_reason'), wall_seconds=wall_seconds,
                          metrics=metrics)
            stream.write(json.dumps(record, ensure_ascii=False)+'\n')
            stream.flush()
            records.append(record)
    summary = summarize(records)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

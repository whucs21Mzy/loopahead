"""End-to-end Thinking HTTP contract on an owned full-path fusion server.

Check default/explicit reasoning, explicit disabling and raw official IDs.
Normal EOS, all four loops, CUDA Graph and joined wavefront stay enabled.
This small smoke is not an accuracy benchmark or a lossless HF parity proof.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from benchmark_ouro_family import make_manifest
from benchmark_q1_tree_memory import http_json, ready
from launch_ouro_thinking import prepare_launch
from run_q1_coverage_when_idle import assert_gpu_idle
from run_matched_raven_ouro_3k import REPO
from sglang_recurrent.modeling.ouro_chat import decode_ouro_output, render_ouro_chat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cap', type=int, default=512)
    parser.add_argument('--port', type=int, default=49300)
    args = parser.parse_args()
    if not 64 <= args.cap <= 2048:
        parser.error('use a normal-EOS smoke cap between 64 and 2048')
    command, env, spec = prepare_launch(args.model, gpu=args.gpu, port=args.port)
    assert_gpu_idle(args.gpu, allowed_gpus=(args.gpu,))
    url = f'http://127.0.0.1:{args.port}'
    if ready(url + '/health'):
        raise RuntimeError('selected port already serves another process; do not stop it')
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    from transformers import AutoTokenizer
    model = args.model.resolve()
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=True)
    case = make_manifest(model)[2]  # The retained short duck-egg arithmetic prompt.
    messages = case['messages']
    write = lambda name, value: (root / name).write_text(json.dumps(value, ensure_ascii=False, indent=2))
    write('manifest.json', dict(model=str(model), gpu=args.gpu, cap=args.cap,
        command=command, spec=spec, case=case, full_target_steps=4, ignore_eos=False))
    records = []
    with (root / 'server.log').open('w') as log:
        process = subprocess.Popen(command, cwd=REPO, env=env, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 300
            while not ready(url + '/health'):
                if process.poll() is not None:
                    raise RuntimeError('owned server failed; inspect saved server.log')
                if time.monotonic() >= deadline:
                    raise TimeoutError('owned server was not ready within 300 seconds')
                time.sleep(1)
            for name, extra, enabled in (
                    ('default', {}, True),
                    ('explicit_thinking', dict(chat_template_kwargs=dict(enable_thinking=True)), True),
                    ('explicit_plain', dict(chat_template_kwargs=dict(enable_thinking=False)), False),
                    ('reasoning_effort_none', dict(reasoning_effort='none'), False)):
                expected = render_ouro_chat(model, tokenizer, messages, enable_thinking=enabled)
                response = http_json(url + '/v1/chat/completions', dict(model=str(model),
                    messages=messages, temperature=0, max_completion_tokens=args.cap, **extra), timeout=180)
                if response['usage']['prompt_tokens'] != len(expected['input_ids']):
                    raise AssertionError('HTTP chat did not use the checkpoint-owned prompt IDs')
                records.append(dict(name=name, enabled=enabled, response=response,
                    expected_input_ids=expected['input_ids']))
                write('chat_responses.json', records)
            expected = render_ouro_chat(model, tokenizer, messages)
            raw = http_json(url + '/generate', dict(input_ids=expected['input_ids'],
                return_prompt_token_ids=True, sampling_params=dict(temperature=0,
                    max_new_tokens=args.cap, ignore_eos=False,
                    stop_token_ids=expected['eos_token_ids'])), timeout=180)
            write('raw_generate.json', raw)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    content = lambda i: records[i]['response']['choices'][0]['message']['content']
    checks = dict(default_equals_explicit_thinking=content(0) == content(1),
        plain_equals_reasoning_none=content(2) == content(3),
        default_equals_raw_generate=content(0) == raw['text'],
        thinking_boundary_visible='</think>' in content(0),
        normal_eos=bool(raw.get('output_ids')) and raw['output_ids'][-1] in expected['eos_token_ids'],
        raw_prompt_ids_exact=raw.get('prompt_token_ids', raw['meta_info'].get('prompt_token_ids')) == expected['input_ids'])
    decoded = decode_ouro_output(tokenizer, raw['output_ids'], entered_thinking=True)
    write('checks.json', checks)
    (root / 'outputs.txt').write_text('\n\n'.join(
        f'===== {r["name"]} | {r["response"]["choices"][0]["finish_reason"]} =====\n'
        f'{r["response"]["choices"][0]["message"]["content"]}' for r in records)
        + '\n\n===== raw official token IDs =====\n' + decoded['raw_text'])
    print(json.dumps(checks, ensure_ascii=False), flush=True)
    if not all(checks.values()):
        raise AssertionError('Thinking HTTP contract failed; retain all outputs for diagnosis')


if __name__ == '__main__':
    main()

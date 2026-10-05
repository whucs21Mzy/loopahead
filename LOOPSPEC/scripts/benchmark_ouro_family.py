"""Matched Ouro/Thinking tree-budget screen, with model-owned chat and EOS.

Keeps S4/K1/q2=2, precision, serving capacity and generic kernels fixed.
Tests 8/16-node depth-six trees and a Raven-style candidate-coverage policy;
no independent TARGET_VERIFY block or bonus probe is enabled. Every output
and drift is retained. Non-periodic and exact-output subsets are separate.
This is a bounded scheduling screen, not a full accuracy benchmark.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark_chat_exploration import REPO, candidate, build_command, run_one, source_digest, write_json
from benchmark_q1_continuous_coverage import source_files, strict_source_digest, assert_frozen
from benchmark_raven_long_repair import quality
from run_q1_coverage_when_idle import assert_gpu_idle
from run_raven_parity_short import first_difference
from summarize_chat_exploration import final_quality
from sglang_recurrent.modeling.ouro_chat import ouro_metadata, render_ouro_chat, thinking_output, decode_ouro_output


MODELS = ('Ouro-1.4B', 'Ouro-2.6B', 'Ouro-1.4B-Thinking', 'Ouro-2.6B-Thinking')
CASES = [
    dict(name='multiply', suite='arithmetic', expected=[391], question=
         "Calculate 17 * 23. Show brief reasoning, then end with 'Final answer: <number>'."),
    dict(name='shop', suite='arithmetic', expected=[49, 0], question=
         "A shop has 17 boxes with 23 pencils each. It gives away 48 pencils, then packs the rest equally into 7 bags. How many pencils are in each full bag, and how many remain? Show brief reasoning, then end with 'Final answer: <pencils per bag>, <remainder>'."),
    dict(name='gsm8k_0', suite='arithmetic', expected=[18], question=
         "Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market? Show brief reasoning, then end with 'Final answer: <number>'."),
    dict(name='gsm8k_2', suite='arithmetic', expected=[70000], question=
         "Josh decides to try flipping a house.  He buys a house for $80,000 and then puts in $50,000 in repairs.  This increased the value of the house by 150%.  How much profit did he make? Show brief reasoning, then end with 'Final answer: <number>'."),
    dict(name='gsm8k_3', suite='arithmetic', expected=[540], question=
         "James decides to run 3 sprints 3 times a week.  He runs 60 meters each sprint.  How many total meters does he run a week? Show brief reasoning, then end with 'Final answer: <number>'."),
    dict(name='gsm8k_5', suite='arithmetic', expected=[64], question=
         "Kylar went to the store to buy glasses for his new apartment. One glass costs $5, but every second glass costs only 60% of the price. Kylar wants to buy 16 glasses. How much does he need to pay for them? Show brief reasoning, then end with 'Final answer: <number>'."),
    dict(name='code_dedup', suite='mixed', expected=None, question=
         'Write a short Python function that removes duplicates from a list while preserving order. Explain its time complexity and give one small example. Do not write a long tutorial.'),
    dict(name='pipeline_explanation', suite='mixed', expected=None, question=
         'In about 100 words, explain why a pipeline can have fewer cycles yet run slower. Include a concrete example involving expensive extra work and resource contention.'),
]


def model_config(model):
    model = Path(model).resolve()
    config, _ = ouro_metadata(model)
    if config.get('total_ut_steps') != 4:
        raise ValueError('this screen retains the released S4 target; do not override target loops')
    return config


def make_manifest(model, *, cases=CASES):
    from transformers import AutoTokenizer
    config = model_config(model)
    model = Path(model).resolve()
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=True)
    if not tokenizer.chat_template:
        raise ValueError('Ouro screen requires the checkpoint-owned chat template')
    rows = []
    for index, case in enumerate(cases):
        messages = [dict(role='system', content='You are a helpful assistant.'),
                    dict(role='user', content=case['question'])]
        protocol = render_ouro_chat(model, tokenizer, messages)
        rows.append(dict(case, prompt_id=index, messages=messages, **protocol))
    return rows


def specs(model, *, context_length=4096, mem_fraction=.55):
    model_config(model)
    identity = dict(K=1, second=2, depth=6, gate=2, warmup=0,
        history_support=1, block_min=6, model_path=str(Path(model).resolve()),
        context_length=context_length, mem_fraction_static=mem_fraction,
        triton_kv_splits=1)
    common = {
        'LOOPSPEC_Q1_TREE_CONTINUOUS_LEDGER': '1',
        'LOOPSPEC_Q1_BLOCK_CAUSAL_GRAPH': '0',
        'LOOPSPEC_OURO_FUSED_SILU': '1',
        'LOOPSPEC_OURO_PROJECTION_KERNEL': 'off',
        'LOOPSPEC_Q1_TREE_BONUS_PROBE': '0',
        'LOOPSPEC_Q1_TREE_NATIVE_TAIL_STEPS': '0',
        'LOOPSPEC_Q1_TREE_STRUCTURE_LEDGER': '0',
        'LOOPSPEC_Q1_TREE_SURVIVAL_RECORDS': '0',
    }
    kernels = {**common, 'LOOPSPEC_OURO_FUSED_ROPE': '1', 'LOOPSPEC_OURO_FUSED_ROPE_KV': '1'}
    original = {**common, 'LOOPSPEC_OURO_FUSED_ROPE': '0', 'LOOPSPEC_OURO_FUSED_ROPE_KV': '0'}
    fusion = {
        **kernels, 'LOOPSPEC_Q1_TREE_ROOT_POLICY': 'reliable',
        'LOOPSPEC_Q1_TREE_SURVIVAL_LEDGER': '1',
        'LOOPSPEC_Q1_TREE_ANCESTOR_GATE': 'off',
        'LOOPSPEC_Q1_TREE_FINAL_YIELD_BUDGET': 'off',
        'LOOPSPEC_Q1_TREE_COMPUTED_LOGITS': 'off',
        'LOOPSPEC_Q1_TREE_COMPUTED_ANCHOR': 'off',
        'LOOPSPEC_OURO_JOINT_Q1_TILE_BUDGET': 'off',
        'LOOPSPEC_OURO_JOINT_Q1_BASE_BUDGET': '0',
        'LOOPSPEC_Q1_TREE_SUFFIX_BACKOFF': '2', 'LOOPSPEC_Q1_TREE_SUFFIX_LOCAL': '1',
        'LOOPSPEC_Q1_TREE_SUFFIX_SUPPORT': '1', 'LOOPSPEC_Q1_TREE_SUFFIX_LONGEST': '1',
        'LOOPSPEC_Q1_TREE_SUFFIX_CROSS_TIER': '0', 'LOOPSPEC_Q1_TREE_Q1_PRIORITY': '0',
        'LOOPSPEC_Q1_TREE_LOGIT_ONLY_MIN_PATH': '3', 'LOOPSPEC_Q1_TREE_RESERVE_POLICY': 'breadth',
        'LOOPSPEC_Q1_TREE_EXPANSION_BREADTH': '2',
        'LOOPSPEC_OURO_JOINT_Q1_CAPTURE': '1', 'LOOPSPEC_OURO_JOINT_Q1_CORE': 'joined',
        'LOOPSPEC_OURO_JOINT_Q1_MAX_NORMAL': '16',
        'LOOPSPEC_OURO_JOINT_Q1_INLINE_PRE': '1', 'LOOPSPEC_OURO_JOINT_Q1_INLINE_POST': '1',
        'LOOPSPEC_OURO_ORDINARY_CAUSAL_WIDE': '1',
        'LOOPSPEC_OURO_ORDINARY_CAUSAL_START': 'always',
        'LOOPSPEC_OURO_ORDINARY_CAUSAL_ROWS': '64',
        'LOOPSPEC_OURO_ORDINARY_CAUSAL_BIRTHS': 'full',
    }
    result = [
        candidate('sglang_original', **identity, arm='sglang', updates='', env=original),
        candidate('loopspec_original', **identity, arm='loopspec', updates='', env=original),
        candidate('loopspec_kernels', **identity, arm='loopspec', updates='', env=kernels),
    ]
    for coverage in (False, True):
        for nodes in (8, 16):
            env = {**fusion, 'LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS': '1,4,8' if nodes == 8 else '1,4,8,16'}
            if coverage:
                env.update(LOOPSPEC_Q1_TREE_SUFFIX_BACKOFF='1',
                    LOOPSPEC_Q1_TREE_Q1_PRIORITY='1', LOOPSPEC_Q1_TREE_EXPANSION_BREADTH='4')
            result.append(candidate(f'fusion{nodes}_d6_' + ('cover' if coverage else 'b2'),
                **identity, nodes=nodes, mode=f'online{nodes}', updates='q1',
                reserve=2, tree_decode_attention=True, env=env))
    return result


def indexed(rows):
    result = {(r['round'], r['prompt_id']): r for r in rows}
    if len(result) != len(rows):
        raise ValueError('duplicate (round, prompt_id) results')
    return result


def totals(rows, *, autoregressive=False):
    request_count = len(rows)
    metrics = Counter()
    for row in rows:
        metrics.update({k: v for k, v in row['metrics'].items() if isinstance(v, (int, float))})
    tokens, seconds = metrics['decode_tokens'], metrics['decode_seconds']
    calls = metrics['q1_tree_calls']
    batches = (4 * tokens if autoregressive else metrics['ordinary_core_model_batches']
        + metrics['q1_total_forward_passes'] - metrics['joint_core_model_batches_saved'])
    row_iterations = 4 * tokens if autoregressive else metrics['recurrent_rows'] + metrics['q1_tree_target_rows']
    return dict(requests=request_count,
        decode_tokens=tokens, decode_seconds=seconds, tok_s=tokens / seconds if seconds else None,
        cycles=tokens if autoregressive else metrics['pipeline_cycles'],
        cycle_scope='AR decode steps' if autoregressive else 'K1 pipeline cycles',
        actual_core_batches=batches, valid_core_row_iterations=row_iterations,
        tree_calls=calls, tree_target_rows=metrics['q1_tree_target_rows'],
        cycles_per_token=(tokens if autoregressive else metrics['pipeline_cycles']) / tokens if tokens else None,
        ms_per_cycle=1000 * seconds / (tokens if autoregressive else metrics['pipeline_cycles'])
            if (tokens if autoregressive else metrics['pipeline_cycles']) else None,
        core_rows_per_token=row_iterations / tokens if tokens else None,
        mean_q1_accepted=metrics['q1_tree_accepted'] / calls if calls else None,
        tree_final_nonroot_inputs=metrics['q1_tree_survival_final_nonroot_nodes'],
        tree_final_nonroot_per_call=metrics['q1_tree_survival_final_nonroot_nodes'] / calls if calls else None,
        tree_ancestor_loss_fraction=metrics['q1_tree_survival_ancestor_lost'] / calls if calls else None,
        q1_final_agreement=metrics['committed_q1_matched'] / metrics['committed_q1_compared']
            if metrics['committed_q1_compared'] else None,
        admission_and_reuse={k: v for k, v in metrics.items() if k.startswith(
            ('q1_tree_ancestor_', 'q1_tree_final_yield_', 'q1_tree_anchor_', 'q1_tree_coverage_computed_',
             'q1_tree_coverage_tile_budget_', 'q1_tree_survival_'))},
        grouped_extra_tokens=metrics['q1_tree_continuous_grouped_extra_tokens'],
        empty_cycles=metrics['q1_tree_continuous_no_commit_cycles'],
        joint_core_calls=metrics['joint_core_calls'])


def summarize(spec, records, reference, prompts):
    actual, gold = indexed(records), indexed(reference or records)
    screened_ids = sorted({r['prompt_id'] for r in gold.values() if all(
        quality(other['output_ids'], eos_ids=prompts[other['prompt_id']]['eos_token_ids'],
            min_periodic_tokens=64)['repetition_eligible']
        for other in gold.values() if other['prompt_id'] == r['prompt_id'])})
    selected = [r for r in records if r['prompt_id'] in screened_ids]
    selected_gold = [gold[key] for key in actual if key in gold and key[1] in screened_ids]
    checks = []
    for key, row in actual.items():
        target = gold.get(key)
        parts = row.get('thinking') or thinking_output(row['text'],
            entered_thinking=prompts[key[1]].get('enable_thinking', False))
        checks.append(dict(round=key[0], prompt_id=key[1], name=prompts[key[1]]['name'],
            output_tokens=len(row['output_ids']), finish_reason=row['finish_reason'],
            prompt_exact=target is not None and row['prompt_token_ids'] == target['prompt_token_ids'],
            first_difference=first_difference(target['output_ids'], row['output_ids']) if target else None,
            missing_reference=target is None,
            quality=quality(row['output_ids'], eos_ids=prompts[key[1]]['eos_token_ids'], min_periodic_tokens=64),
            thinking=parts,
            answer=final_quality(parts['answer'] or '', prompts[key[1]]['expected'])))
    matched = [r for r in selected if (r['round'], r['prompt_id']) in gold and
        r['prompt_token_ids'] == gold[r['round'], r['prompt_id']]['prompt_token_ids'] and
        r['output_ids'] == gold[r['round'], r['prompt_id']]['output_ids']]
    reference_matched = [gold[r['round'], r['prompt_id']] for r in matched]
    is_ar = spec['arm'] == 'sglang'
    primary, baseline = totals(selected, autoregressive=is_ar), totals(selected_gold)
    strict, strict_gold = totals(matched, autoregressive=is_ar), totals(reference_matched)
    exact = actual.keys() == gold.keys() and all(c['prompt_exact'] and
        not c['missing_reference'] and c['first_difference'] is None for c in checks)
    actual_quality_ok = bool(selected) and all(c['quality']['repetition_eligible'] and
        c['quality']['post_first_eos_tokens'] == 0 for c in checks if c['prompt_id'] in screened_ids)
    result = dict(name=spec['name'], arm=spec['arm'], spec=spec,
        raw=totals(records, autoregressive=is_ar), primary=primary,
        screened_prompt_ids=screened_ids, excluded_prompt_ids=sorted({r['prompt_id'] for r in records} - set(screened_ids)),
        parity_exact=exact if reference is not None else None,
        quality_screen_eligible=actual_quality_ok,
        same_prompt_speedup=(primary['tok_s'] / baseline['tok_s']
            if reference is not None and actual_quality_ok and primary['tok_s'] and baseline['tok_s'] else None),
        strict_matched=strict, strict_reference=strict_gold,
        strict_speedup=(strict['tok_s'] / strict_gold['tok_s'] if strict['tok_s'] and strict_gold['tok_s'] else None),
        strict_exact_requests=len(matched), selected_requests=len(selected),
        request_checks=checks, suites={})
    for suite in ('mixed', 'arithmetic'):
        rows = [r for r in selected if prompts[r['prompt_id']]['suite'] == suite]
        result['suites'][suite] = totals(rows, autoregressive=is_ar)
    return result


def export_reports(root, specs_by_name, outputs, prompts):
    gold = outputs.get('loopspec_kernels')
    reports = [summarize(specs_by_name[name], rows, gold, prompts) for name, rows in outputs.items()]
    write_json(root / 'summary.json', reports)
    candidates = [r for r in reports if r['arm'] == 'fusion' and r['quality_screen_eligible']]
    best = max(candidates, key=lambda r: r['primary']['tok_s']) if candidates else None
    write_json(root / 'selection.json', dict(
        fastest_screened_candidate=None if best is None else best['name'],
        selected_spec=None if best is None else best['spec'],
        all_output_ids_exact=None if best is None else best['parity_exact'],
        scope='Provisional fastest baseline-defined non-periodic arm; output drift is NOT lossless speedup.'))
    return reports


def main(*, spec_builder=specs, scope=__doc__):
    parser = argparse.ArgumentParser(description=scope)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--gpu', type=int, required=True, choices=[i for i in range(10) if i != 6])
    parser.add_argument('--cap', type=int, default=1024)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--ids', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--context-length', type=int, default=4096)
    parser.add_argument('--mem-fraction', type=float, default=.55)
    parser.add_argument('--arms', help='Comma-separated arms; loopspec_kernels control is always retained')
    parser.add_argument('--reverse', action='store_true', help='Reverse fusion order only')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.cap < 64 or args.rounds < 1 or not 0 < args.mem_fraction < 1:
        parser.error('cap>=64, rounds>=1 and 0<mem-fraction<1 required')
    try:
        ids = [int(x) for x in args.ids.split(',')]
        if not ids or len(ids) != len(set(ids)) or any(i < 0 or i >= len(CASES) for i in ids):
            raise ValueError('prompt IDs must be unique and present in the manifest')
        config = model_config(args.model)
        prompts = make_manifest(args.model)
        if not max(len(prompts[i]['input_ids']) for i in ids) + args.cap + 64 <= args.context_length <= config['max_position_embeddings']:
            raise ValueError('serving capacity must cover input+cap+frontier and not exceed the model limit')
        choices = spec_builder(args.model, context_length=args.context_length, mem_fraction=args.mem_fraction)
        if args.arms:
            names = set(args.arms.split(',')) | {'loopspec_kernels'}
            if names - {s['name'] for s in choices}:
                raise ValueError('unknown arm')
            choices = [s for s in choices if s['name'] in names]
        if args.reverse:
            choices = [s for s in choices if s['arm'] != 'fusion'] + [s for s in choices[::-1] if s['arm'] == 'fusion']
    except ValueError as error:
        parser.error(str(error))
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / 'cases.json', CASES)
    write_json(root / 'ouro_prompts.json', prompts)
    digest = strict_source_digest()
    with tarfile.open(root / 'source.tar.gz', 'w:gz') as archive:
        for path in source_files():
            archive.add(path, arcname=str(path.relative_to(REPO)), recursive=False)
    model = args.model.resolve()
    write_json(root / 'manifest.json', dict(model=str(model), model_config=config, gpu=args.gpu,
        cap=args.cap, rounds=args.rounds, prompt_ids=ids, specs=choices,
        S=4, K=1, q2=2, normal_eos=True, enable_thinking=prompts[0]['enable_thinking'],
        serving_context_length=args.context_length, source_digest=source_digest(), strict_source_digest=digest,
        archive_sha256=hashlib.sha256((root / 'source.tar.gz').read_bytes()).hexdigest(),
        model_metadata_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in model.iterdir() if p.name in ('config.json', 'generation_config.json', 'tokenizer_config.json', 'modeling_ouro.py')},
        scope=scope))
    commands = []
    for spec in choices:
        command, env, mode, _ = build_command(root, root / 'preview' / spec['name'], args.gpu, 'ouro',
            spec, rounds=args.rounds, ids=ids, cap=args.cap)
        commands.append(dict(name=spec['name'], mode=mode, command=command,
            environment={k: v for k, v in env.items() if k.startswith('LOOPSPEC_')}))
    write_json(root / 'commands.json', commands)
    if args.dry_run:
        print(json.dumps(dict(root=str(root), model=model.name, arms=[s['name'] for s in choices],
            thinking=prompts[0]['enable_thinking'], eos=prompts[0]['eos_token_ids'])), flush=True)
        return
    specs_by_name, outputs = {s['name']: s for s in choices}, {}
    from transformers import AutoTokenizer
    output_tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=True)
    try:
        for spec in choices:
            assert_frozen(digest)
            assert_gpu_idle(args.gpu, allowed_gpus=(args.gpu,))
            status, rows = run_one(root, args.gpu, 'ouro', spec, 'matched', args.rounds, ids, args.cap)
            assert_frozen(digest)
            for row in rows:
                decoded = decode_ouro_output(output_tokenizer, row['output_ids'],
                    entered_thinking=prompts[row['prompt_id']]['enable_thinking'])
                row.update(raw_text=decoded['raw_text'], thinking=decoded['thinking'])
            outputs[spec['name']] = rows
            write_json(root / (spec['name'] + '_outputs.json'), rows)
            (root / (spec['name'] + '_outputs.txt')).write_text('\n\n'.join(
                f'===== {model.name} | {spec["name"]} | round={r["round"]} | '
                f'{prompts[r["prompt_id"]]["name"]} | tokens={len(r["output_ids"])} | {r["finish_reason"]} =====\n{r["raw_text"]}'
                for r in rows))
            report = next(r for r in export_reports(root, specs_by_name, outputs, prompts) if r['name'] == spec['name'])
            print(json.dumps(dict(model=model.name, name=spec['name'], primary=report['primary'],
                parity_exact=report['parity_exact'], strict_exact_requests=report['strict_exact_requests'],
                selected_requests=report['selected_requests']), ensure_ascii=False), flush=True)
            if status['returncode'] or not status['records_complete']:
                raise RuntimeError('incomplete arm: ' + spec['name'])
            if spec['arm'] == 'fusion' and not report['raw']['joint_core_calls']:
                raise RuntimeError('fusion executed no joined core: ' + spec['name'])
    except BaseException as error:
        write_json(root / 'failure.json', dict(type=type(error).__name__, message=str(error),
            completed_arms=list(outputs)))
        raise
    write_json(root / 'complete.json', dict(completed=True, source_integrity=True, arms=len(outputs)))


if __name__ == '__main__':
    main()

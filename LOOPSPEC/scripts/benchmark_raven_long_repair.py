"""Forced-length Raven repair screen, with explicit EOS/repetition accounting.

This is a stress test, not a normal-EOS accuracy benchmark. The original
short-code prompt is a baseline-only quality probe. Identical long-form
mixed/arithmetic prompts compare the existing repair controls and anchors.
No sampling constraints, repetition penalty, extra target pass or precision
change is introduced. Repetition-contaminated requests never enter ratios.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile


CASES = [
    dict(name='previous_short_code_probe', suite='probe', expected=None,
         question='Write a short Python function that removes duplicates from a list while preserving order. Explain its time complexity and give one small example. Do not write a long tutorial.'),
    dict(name='long_code_tutorial', suite='mixed', expected=None,
         question='Write a detailed Python tutorial of at least 2000 words on stable deduplication and ordered streaming. Cover these ten distinct sections in order: a simple set-based function; a generator version; equality and hashing; unhashable records using a key function; normalization; correctness tests; streaming with bounded memory; ordering and concurrency; time and space complexity; and a practical benchmarking plan. Include different concrete examples and runnable code. Continue through the sections, do not repeat paragraphs, and do not end after a short summary.'),
    dict(name='long_arithmetic_workbook', suite='arithmetic', expected=None,
         question='Write a substantial worked arithmetic workbook, at least 2000 words, with twelve distinct problems covering: shopping discounts, eggs sold at a market, house renovation profit, running distances, sharing objects with remainders, work rates, travel time, recipe scaling, percentage changes, simple interest, mixed units, and a two-step budget. Invent different realistic numbers for each problem. For each, give the full question, a detailed step-by-step calculation, an independent check, and the final answer with units. Work in order without repeating a problem or paragraph. Do not conclude until all twelve are solved.'),
]


def quality(ids, *, eos_ids=(), window=256, min_periodic_tokens=256):
    """Token-level guard catches invisible EOS loops as well as text loops.

    Repeated n-grams alone are not disqualifying: code and arithmetic naturally
    repeat syntax. A >=256-token exact periodic run or a special-token-heavy
    tail is disqualifying; high n-gram repetition is otherwise only a warning.
    """
    if min_periodic_tokens < 16:
        raise ValueError('periodic guard needs a minimum run of at least 16 tokens')
    ids = list(ids)
    grams = [tuple(ids[i:i + 8]) for i in range(max(0, len(ids) - 7))]
    repeated = 1 - len(set(grams)) / len(grams) if grams else 0.0
    best = dict(start=None, length=0, period=None)
    for period in range(1, min(128, len(ids) // 4) + 1):
        run = 0
        for index in range(period, len(ids)):
            run = run + 1 if ids[index] == ids[index - period] else 0
            length = run + period
            if length >= max(min_periodic_tokens, 4 * period) and length > best['length']:
                best = dict(start=index - length + 1, length=length, period=period)
    stop_set = set(eos_ids)
    positions = [i for i, token in enumerate(ids) if token in stop_set]
    tail = ids[-window:]
    eos_fraction = sum(token in stop_set for token in tail) / len(tail) if tail else 0.0
    reasons = []
    if best['length']:
        reasons.append(f'exact_periodic_run_at_least_{min_periodic_tokens}_tokens')
    if len(tail) >= 128 and eos_fraction >= 0.5:
        reasons.append('EOS_dominated_tail')
    return dict(repetition_eligible=not reasons, reasons=reasons,
        repeated_8gram_fraction=repeated, repetition_warning=repeated >= 0.5,
        longest_periodic_run=best, first_eos_index=positions[0] if positions else None,
        eos_count=len(positions), tail_eos_fraction=eos_fraction,
        post_first_eos_tokens=len(ids) - positions[0] - 1 if positions else 0,
        manual_content_review_required=True)


def main():
    from transformers import AutoTokenizer
    from benchmark_chat_exploration import REPO, run_one, source_digest, write_json
    from benchmark_q1_continuous_coverage import assert_frozen, source_files, strict_source_digest
    from benchmark_repair_q1_anchor import arms
    from run_q1_coverage_when_idle import assert_gpu_idle

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=3, choices=[i for i in range(10) if i != 6])
    parser.add_argument('--length', type=int, default=1024)
    parser.add_argument('--rounds', type=int, default=1)
    parser.add_argument('--probe-only', action='store_true')
    parser.add_argument('--skip-short-probe', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.length < 256 or args.rounds < 1 or args.probe_only and args.skip_short_probe:
        parser.error('length >=256, positive rounds, and compatible probe flags required')
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(str(REPO / 'models/huginn-0125'),
        trust_remote_code=True, local_files_only=True)
    generation = json.loads((REPO / 'models/huginn-0125/generation_config.json').read_text())
    stop = generation['eos_token_id']
    stop = [stop] if isinstance(stop, int) else stop
    prompts = []
    for index, case in enumerate(CASES):
        messages = [{'role': 'system', 'content': 'You are a helpful assistant.'},
                    {'role': 'user', 'content': case['question']}]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(dict(case, prompt_id=index, messages=messages, text=rendered,
            input_ids=tokenizer.encode(rendered, add_special_tokens=False),
            eos_token_ids=stop, model_eos_ids=stop, template_variant='official_exact'))
    write_json(root / 'cases.json', CASES)
    write_json(root / 'raven_prompts.json', prompts)
    # build_command requests no EOS options when forced=True. The shared
    # run_one intentionally marks forced tests ineligible for normal-EOS use;
    # preserve that field and establish separate forced-screen eligibility.
    names = {'loopspec_kernels', 'repair_first_control', 'repair_cached_control',
             'repair_anchor_early', 'repair_anchor_early_cached'}
    selected = [dict(spec, forced=True) for spec in arms(diagnostic=False)
                if spec['name'] in names and (not args.probe_only or spec['arm'] == 'loopspec')]
    digest = strict_source_digest()
    archive = root / 'source.tar.gz'
    with tarfile.open(archive, 'w:gz') as stream:
        for file in source_files():
            stream.add(file, arcname=str(file.relative_to(REPO)), recursive=False)
    assert_frozen(digest)
    write_json(root / 'manifest.json', dict(source_digest=source_digest(),
        strict_source_digest=digest, archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        gpu=args.gpu, length=args.length, rounds=args.rounds, ignore_eos=True,
        normal_eos=False, normal_eos_benchmark_eligible=False, specs=selected,
        prompt_sha256=hashlib.sha256((root / 'raven_prompts.json').read_bytes()).hexdigest(),
        scope=__doc__, dry_run=args.dry_run))
    if args.dry_run:
        print(json.dumps(dict(root=str(root), arms=[s['name'] for s in selected],
            prompt_token_lengths=[len(p['input_ids']) for p in prompts])))
        return
    reports, outputs, reference = [], [], {}
    benchmark_ids = [1, 2]
    try:
        for spec in selected:
            ids = ([0] if args.probe_only else benchmark_ids + ([] if args.skip_short_probe else [0])) \
                  if spec['arm'] == 'loopspec' else benchmark_ids
            if not ids:
                break
            assert_frozen(digest)
            assert_gpu_idle(args.gpu, allowed_gpus=(args.gpu,))
            status, records = run_one(root, args.gpu, 'raven_pipeline_depth', spec,
                'long', args.rounds, ids, args.length, reference=None)
            assert_frozen(digest)
            checks = []
            for row in records:
                key = row['round'], row['prompt_id']
                if spec['arm'] == 'loopspec':
                    reference[key] = row
                target = reference.get(key)
                full = (len(row.get('output_ids') or []) == args.length
                    and row.get('ignore_eos') is True and row['finish_reason'].get('type') == 'length'
                    and row['request_id'] == row['metrics'].get('request_id')
                    and row['metrics']['decode_tokens'] == args.length - 1)
                exact = bool(target and target['output_ids'] == row['output_ids']
                    and target['prompt_token_ids'] == row['prompt_token_ids'])
                check = dict(quality(row['output_ids'], eos_ids=stop),
                    full_length_execution_valid=full, full_output_ids_exact=exact,
                    round=row['round'], prompt_id=row['prompt_id'])
                check['forced_screen_eligible'] = full and exact and check['repetition_eligible']
                checks.append(check)
                outputs.append(dict(row, arm=spec['name'], prompt_name=prompts[row['prompt_id']]['name'],
                    suite=prompts[row['prompt_id']]['suite'], quality_check=check))
            execution_valid = (status['returncode'] == 0 and status['records_complete']
                               and all(c['full_length_execution_valid'] for c in checks))
            eligible = [row for row in outputs if row['arm'] == spec['name']
                and row['suite'] != 'probe' and row['quality_check']['forced_screen_eligible']]
            total = lambda metric: sum(row['metrics'].get(metric, 0) for row in eligible)
            report = dict(name=spec['name'], spec=spec, execution_valid=execution_valid,
                normal_eos_benchmark_eligible=False, checks=checks,
                eligible_prompt_ids=sorted({row['prompt_id'] for row in eligible}),
                raw_normal_benchmark_eligible=status['eligible'],
                tok_s=total('decode_tokens') / total('decode_seconds') if eligible else None,
                cycles=total('pipeline_cycles'),
                actual_core_batches=total('ordinary_core_model_batches')
                    + 8 * total('q1_total_forward_passes') - total('joint_core_model_batches_saved'),
                early_launches=total('q1_tree_anchor_repair_early_launches'),
                suffix_handoffs=total('q1_tree_anchor_repair_suffix_handoffs'))
            reports.append(report)
            write_json(root / 'summary.json', reports)
            print(json.dumps(report, ensure_ascii=False), flush=True)
            if not execution_valid or any(not c['full_output_ids_exact'] for c in checks):
                raise RuntimeError(f'Failed full-length execution or output parity: {spec["name"]}')
            if spec['arm'] == 'loopspec' and not args.probe_only:
                benchmark_ids = [index for index in benchmark_ids if all(
                    c['repetition_eligible'] for c in checks if c['prompt_id'] == index)]
    finally:
        write_json(root / 'model_outputs.json', outputs)
        (root / 'model_outputs.txt').write_text('\n'.join(
            f"{r['arm']} | {r['prompt_name']} | round={r['round']} | "
            f"tokens={len(r['output_ids'])} | quality={r['quality_check']}\n{r['text']}\n"
            for r in outputs))
    assert_frozen(digest)
    write_json(root / 'complete.json', dict(completed=True, source_integrity=True,
        arms=len(reports), normal_eos_benchmark_eligible=False))


if __name__ == '__main__':
    main()

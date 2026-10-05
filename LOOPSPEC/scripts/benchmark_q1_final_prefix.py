"""Raven controlled coda readout: q1 prefix vs FINAL prompt vs committed FINAL.

S32/K8/q2=16, tree8/depth6/gate2, normal EOS, official chat. All three fusion
arms capture the same overlay kernel, copy the same append-only slot map and
keep the same kernels, tree and cache budgets. Diagnostics replay identical
states; their throughput is NEVER included. Target/q2/core authority is not
changed. Output drift, quality and conversion counters are retained explicitly.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile

from benchmark_chat_exploration import REPO, run_one, source_digest, write_json
from benchmark_q1_continuous_coverage import assert_frozen, source_files, strict_source_digest
from benchmark_repair_q1_anchor import arms as previous_arms
from benchmark_raven_long_repair import quality
from raven_chat_quality import CASES as ARITHMETIC
from run_q1_coverage_when_idle import assert_gpu_idle
from run_raven_parity_short import first_difference

FLAG = 'LOOPSPEC_RAVEN_Q1_FINAL_PREFIX'
CAPTURE = FLAG + '_CAPTURE'
CHECK = FLAG + '_CHECK'
CASES = [
    dict(ARITHMETIC[1], suite='arithmetic'),
    dict(name='house', suite='arithmetic', expected=[70000],
        question="Josh buys a house for $80,000 and spends $50,000 on repairs. This raises its value by 150% of the original purchase price. How much profit does he make when he sells the house? Show brief reasoning, then end with 'Final answer: <number>'."),
    dict(name='code_dedup', suite='mixed', expected=None,
        question='Write a short Python function that removes duplicates from a list while preserving order. Explain its time complexity and give one small example. Do not write a long tutorial.'),
    dict(name='pipeline', suite='mixed', expected=None,
        question='In about 150 words, explain why a pipeline can have fewer cycles yet run slower. Include two concrete examples involving expensive extra work and resource contention.'),
]


def specs():
    previous = previous_arms(diagnostic=False)
    native = dict(previous[0], env={**previous[0]['env'], FLAG: 'off', CAPTURE: '0', CHECK: '0'})
    base = next(s for s in previous if s['name'] == 'repair_first_control')
    common = {**base['env'], CAPTURE: '1', CHECK: '0',
              'LOOPSPEC_RAVEN_JOINT_Q1_POST_CHECK': '0'}
    return [native, *[dict(base, name='final_prefix_' + mode,
        env={**common, FLAG: mode}) for mode in ('off', 'prompt', 'committed')]]


def summarize(spec, records, reference, *, diagnostic=False):
    totals = Counter()
    for row in records:
        totals.update({k: v for k, v in row['metrics'].items() if isinstance(v, (int, float))})
    reference = {(r['round'], r['prompt_id']): r for r in reference or []}
    checks = []
    for row in records:
        target = reference.get((row['round'], row['prompt_id']))
        metrics = row['metrics']
        checks.append(dict(round=row['round'], prompt_id=row['prompt_id'],
            name=CASES[row['prompt_id']]['name'], output_tokens=len(row['output_ids']),
            finish_reason=row['finish_reason'],
            first_difference=None if target is None else first_difference(target['output_ids'], row['output_ids']),
            prompt_exact=None if target is None else target['prompt_token_ids'] == row['prompt_token_ids'],
            quality=quality(row['output_ids'], eos_ids=row.get('eos_token_ids', [])),
            publication_closed=(metrics.get('q1_final_prefix_published_generated_inputs', -1)
                == metrics.get('decode_tokens', -2)) if spec['env'][CAPTURE] == '1' else None,
            fixed_state_checks=json.loads(metrics.get('q1_final_prefix_check_records', '[]'))))
    seconds = totals['decode_seconds']
    tree_calls = totals['q1_tree_calls']
    compared = totals['q1_final_prefix_committed_q1_compared']
    parity = all(c['prompt_exact'] and c['first_difference'] is None for c in checks) if reference else None
    closed = all(c['publication_closed'] is not False for c in checks)
    return dict(name=spec['name'], diagnostic=diagnostic,
        throughput_eligible=bool(records) and not diagnostic and parity is not False
            and closed and all(c['quality']['repetition_eligible'] for c in checks),
        quality_scope='Kernel-matched path/throughput control, NOT independent HF answer accuracy.',
        tok_s=totals['decode_tokens'] / seconds if seconds else None,
        cycles=totals['pipeline_cycles'], decode_tokens=totals['decode_tokens'],
        ordinary_core_batches=totals['ordinary_core_model_batches'],
        joint_core_batches=totals['joint_core_batches'],
        tree_calls=tree_calls, mean_tree_accepted=totals['q1_tree_accepted'] / tree_calls if tree_calls else None,
        tree_reused_rows=totals['q1_tree_reused_rows'],
        final_q1_match_ratio=totals['q1_final_prefix_committed_q1_matched'] / compared if compared else None,
        final_q1_compared=compared,
        tree_final_nodes=totals['q1_tree_survival_final_nodes'],
        tree_final_nonroot_nodes=totals['q1_tree_survival_final_nonroot_nodes'],
        tree_root_selected=totals['q1_tree_survival_root_selected'],
        tree_ancestor_lost=totals['q1_tree_survival_ancestor_lost'],
        parity_exact=parity, publication_closed=closed,
        prefix_counters={k: v for k, v in totals.items() if k.startswith('q1_final_prefix_')
            and k not in ('q1_final_prefix_mode', 'q1_final_prefix_published_length')},
        requests=checks)


def main(argv=None, *, arm_builder=None, report_builder=None, diagnostic_builder=None,
         scope=None, family='raven_q1_final_prefix'):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=3, choices=[i for i in range(10) if i != 6])
    parser.add_argument('--cap', type=int, default=384)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--diagnostic-only', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if args.cap < 64 or args.rounds < 1:
        parser.error('cap >=64 and rounds >=1 required')
    from transformers import AutoTokenizer
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    model = REPO / 'models/huginn-0125'
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=True)
    stop = json.loads((model / 'generation_config.json').read_text())['eos_token_id']
    stop = [stop] if isinstance(stop, int) else stop
    prompts = []
    for i, case in enumerate(CASES):
        messages = [{'role': 'system', 'content': 'You are a helpful assistant.'},
                    {'role': 'user', 'content': case['question']}]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(dict(case, prompt_id=i, messages=messages, text=rendered,
            input_ids=tokenizer.encode(rendered, add_special_tokens=False), eos_token_ids=stop,
            model_eos_ids=stop, template_variant='official_exact'))
    write_json(root / 'raven_prompts.json', prompts)
    candidates = specs() if arm_builder is None else arm_builder()
    diagnostic = (dict(candidates[-1], name='final_prefix_diagnostic',
                      env={**candidates[-1]['env'], CHECK: '1'}) if diagnostic_builder is None
                  else diagnostic_builder(candidates[-1]))
    selected = [diagnostic] if args.diagnostic_only else candidates
    digest = strict_source_digest()
    with tarfile.open(root / 'source.tar.gz', 'w:gz') as archive:
        for file in source_files():
            archive.add(file, arcname=str(file.relative_to(REPO)), recursive=False)
    write_json(root / 'manifest.json', dict(source_digest=source_digest(), strict_source_digest=digest,
        gpu=args.gpu, cap=args.cap, rounds=args.rounds, specs=selected, normal_eos=True,
        source_archive_sha256=hashlib.sha256((root / 'source.tar.gz').read_bytes()).hexdigest(), scope=scope or __doc__))
    if args.dry_run:
        print(json.dumps(dict(root=str(root), names=[s['name'] for s in selected])))
        return
    reference, reports = None, []
    for spec in selected:
        assert_frozen(digest)
        assert_gpu_idle(args.gpu, allowed_gpus=(args.gpu,))
        status, records = run_one(root, args.gpu, family, spec,
            'diagnostic' if args.diagnostic_only else 'matched',
            1 if args.diagnostic_only else args.rounds, [0, 1, 2, 3], args.cap)
        assert_frozen(digest)
        if not status['records_complete'] or status['returncode']:
            raise RuntimeError(f'incomplete arm: {spec["name"]}')
        report = (summarize if report_builder is None else report_builder)(
            spec, records, reference, diagnostic=args.diagnostic_only)
        reports.append(report)
        if not report['publication_closed']:
            raise RuntimeError('FINAL slot publication did not close')
        write_json(root / 'summary.json', reports)
        write_json(root / (spec['name'] + '_outputs.json'), records)
        # Keep output review human-readable, with full untruncated responses.
        (root / (spec['name'] + '_outputs.txt')).write_text('\n\n'.join(
            f'===== round {r["round"]}, {CASES[r["prompt_id"]]["name"]} =====\n{r["text"]}' for r in records))
        print(json.dumps({k: report[k] for k in ('name', 'tok_s', 'cycles', 'parity_exact',
            'mean_tree_accepted', 'tree_reused_rows', 'final_q1_match_ratio')}, ensure_ascii=False), flush=True)
        if spec['arm'] == 'loopspec':
            reference = records
    write_json(root / 'complete.json', dict(completed=True, source_integrity=True))


if __name__ == '__main__':
    main()

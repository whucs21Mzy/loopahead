"""Matched ordinary/tree work per FINAL input, including Raven-Llama.

Base Raven-Llama uses raw completion prompts (no invented chat template).
All arms retain the selected target S32, BF16, normal EOS, identical numeric
kernels and caps. Default K8 and explicit OLMo K4 profiles never change S.
The cap only changes proposal rows; periodic full probes use FINAL settlement.
Independent HF checks are separate, never a speed baseline.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile

from audit_raven_long_repair import check_ownership
from benchmark_chat_exploration import REPO, run_one, write_json, source_digest
from benchmark_q1_continuous_coverage import assert_frozen, source_files, strict_source_digest
from benchmark_q1_final_prefix import CASES
from benchmark_raven_long_repair import quality
from raven_best_preset import best_specs, core_work, PRESET, load_preset
from run_q1_coverage_when_idle import assert_gpu_idle
from run_raven_parity_short import first_difference
from raven_validated_output import validated_output
from sglang_recurrent.integrations.huggingface import load_recurrent_tokenizer

FLAG = 'LOOPSPEC_Q1_TREE_FINAL_YIELD_BUDGET'
BASE_CASES = [
    dict(name='multiplication', suite='arithmetic', expected=[391], text=
         'Q: What is 12 times 14?\nA: 12 times 14 is 168.\n\n'
         'Q: What is 15 times 16?\nA: 15 times 16 is 240.\n\n'
         'Q: What is 17 times 23?\nA: 17 times 23 is'),
    dict(name='pencils', suite='arithmetic', expected=[49, 0], text=
         'Q: A shop has 10 boxes with 12 pencils each. It gives away 8 pencils '
         'and puts the rest into 7 equal bags. How many pencils per bag?\n'
         'A: There are 10*12-8=112 pencils left. 112/7=16 pencils per bag.\n\n'
         'Q: A shop has 17 boxes with 23 pencils each. It gives away 48 pencils '
         'and puts the rest into 7 equal bags. How many pencils per bag?\nA:'),
    dict(name='pipeline', suite='mixed', expected=None, text=
         'A pipeline divides a computation into stages. Each stage processes '
         'a different item, so multiple items can be in flight at the same time. '
         'Throughput and latency measure different things.\n\n'
         'For example, a four-stage pipeline'),
    dict(name='deduplicate', suite='mixed', expected=None, text=
         'The following Python function removes duplicates while preserving '
         'the original order:\n\n'
         'def deduplicate(items):\n    """Return the first occurrence of each item."""\n'),
]


def make_manifest(model):
    tokenizer = load_recurrent_tokenizer(model, local_files_only=True, trust_remote_code=True)
    generation_file = model / 'generation_config.json'
    stops = json.loads(generation_file.read_text()).get('eos_token_id') if generation_file.is_file() else None
    stops = stops if isinstance(stops, list) else [stops]
    # Retain Huginn's model-owned end-turn boundary. Drop a transplanted
    # generation config (e.g. Llama's stale "creek" EOS), not its tokenizer.
    stops = stops if tokenizer.eos_token_id in stops else [tokenizer.eos_token_id]
    cases = CASES if tokenizer.chat_template else BASE_CASES
    rows = []
    for index, case in enumerate(cases):
        if tokenizer.chat_template:
            messages = [{'role': 'system', 'content': 'You are a helpful assistant.'},
                        {'role': 'user', 'content': case['question']}]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            ids = tokenizer.encode(text, add_special_tokens=False)
            variant = 'official_exact'
        else:
            text = case['text']
            ids = tokenizer.encode(text, add_special_tokens=True)
            variant = 'base_raw_completion_with_tokenizer_BOS'
        rows.append(dict(case, prompt_id=index, text=text, input_ids=ids,
                         eos_token_ids=stops, template_variant=variant))
    return rows


def specs(model, *, minimum=4, context_length=None, preset=PRESET):
    native, base = best_specs(model, preset=preset)
    sglang = dict(native, name='sglang', arm='sglang', mode='native_sglang')
    common = {**base['env'], 'LOOPSPEC_RAVEN_STABLE_WAVEFRONT': 'off',
              'LOOPSPEC_RAVEN_STABLE_WAVEFRONT_CAPTURE': '0',
              'LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS': '1,4,8' if minimum == 4 else '1,4,6,8',
              'LOOPSPEC_Q1_TREE_FINAL_YIELD_MIN': str(minimum)}
    result = [sglang, native, *[dict(base, name='fusion_' + mode, model_path=str(model),
             env={**common, FLAG: mode}) for mode in ('off', 'cap')]]
    if context_length is not None:
        for arm in result:
            arm['context_length'] = context_length
    return result


def summarize(spec, rows, reference, config, cases):
    totals = Counter()
    checks = []
    reference_rows = reference
    reference = {(r['round'], r['prompt_id']): r for r in reference or []}
    for row in rows:
        metrics = row['metrics']
        totals.update({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        ref = reference.get((row['round'], row['prompt_id']))
        if spec['arm'] != 'sglang':
            check_ownership(metrics, fusion=spec['arm'] == 'fusion', anchored=False,
                step_size=spec['K'],
                repair_enabled=spec['env'].get('LOOPSPEC_RAVEN_ORDINARY_REPAIR') != 'off')
        q = quality(row['output_ids'], eos_ids=cases[row['prompt_id']]['eos_token_ids'],
                    min_periodic_tokens=64)
        checks.append(dict(round=row['round'], prompt_id=row['prompt_id'],
                           name=cases[row['prompt_id']]['name'], output_tokens=len(row['output_ids']),
                           finish_reason=row['finish_reason'], quality=q,
                           prompt_exact=None if ref is None else row['prompt_token_ids'] == ref['prompt_token_ids'],
                           first_difference=None if ref is None else first_difference(ref['output_ids'], row['output_ids'])))
    tokens, seconds = totals['decode_tokens'], totals['decode_seconds']
    ledger = core_work(totals, K=spec['K'], autoregressive=spec['arm'] == 'sglang',
                       total_loops=config['mean_recurrence'])
    work, batches = ledger['actual_core_row_iterations'], ledger['actual_core_batches']
    cycles = tokens if spec['arm'] == 'sglang' else totals['pipeline_cycles']
    parity = all(c['prompt_exact'] and c['first_difference'] is None for c in checks) if reference else None
    result = dict(name=spec['name'], tok_s=tokens / seconds if seconds else None,
                  decode_tokens=tokens, decode_seconds=seconds, cycles=cycles,
                  cycle_scope='AR decode steps' if spec['arm'] == 'sglang' else 'K-step pipeline cycles',
                  actual_core_batches=batches, actual_core_row_iterations=work,
                  core_path_audit=ledger, preset_name=spec['preset_name'],
                  preset_sha256=spec['preset_sha256'],
                  core_row_iterations_per_final_token=work/tokens if tokens else None,
                  core_layer_row_applications_per_final_token=work*config['n_layers_in_recurrent_block']/tokens if tokens else None,
                  grouped_extra_tokens=totals['q1_tree_continuous_grouped_extra_tokens'],
                  empty_cycles=totals['q1_tree_continuous_no_commit_cycles'],
                  tree_calls=totals['q1_tree_calls'], tree_target_rows=totals['q1_tree_target_rows'],
                  tree_final_nonroot_inputs=totals['q1_tree_survival_final_nonroot_nodes'],
                  final_yield_counters={k: v for k, v in totals.items() if k.startswith('q1_tree_final_yield_')},
                  parity_exact=parity,
                  timing_eligible=bool(rows) and parity is not False and all(c['quality']['repetition_eligible'] for c in checks),
                  requests=checks)
    for suite in ('mixed', 'arithmetic'):
        selected = [r for r in rows if cases[r['prompt_id']]['suite'] == suite]
        duration = sum(r['metrics']['decode_seconds'] for r in selected)
        result[suite] = dict(tok_s=sum(r['metrics']['decode_tokens'] for r in selected)/duration if duration else None,
                            cycles=sum(r['metrics'].get('pipeline_cycles', r['metrics']['decode_tokens']) for r in selected))
    result['validated_output'], strict_checks = validated_output(
        spec, rows, reference_rows, config, cases, parity_exact=parity)
    result['strict_output_checks'] = {str(key): value for key, value in strict_checks.items()}
    return result


def main(*, spec_builder=specs, scope=__doc__):
    parser = argparse.ArgumentParser(description=scope)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=REPO/'models/Raven-Llama-3.2')
    parser.add_argument('--gpu', type=int, default=5, choices=[i for i in range(10) if i != 6])
    parser.add_argument('--cap', type=int, default=256)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--arms', default='sglang,loopspec_kernels,fusion_off,fusion_cap')
    parser.add_argument('--minimum', type=int, choices=(4, 6), default=4)
    parser.add_argument('--context-length', type=int,
                        help='Same serving capacity in every arm; does not change checkpoint RoPE or S')
    parser.add_argument('--preset', type=Path, default=PRESET,
                        help='Explicit archived scheduling profile; default remains shared Huginn S32/K8')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--reverse', action='store_true', help='Reverse fusion order; baseline stays first')
    args = parser.parse_args()
    if args.cap < 32 or args.rounds < 1:
        parser.error('cap >=32 and rounds >=1 required')
    model = args.model.resolve()
    config = json.loads((model/'config.json').read_text())
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    cases = make_manifest(model)
    if args.context_length is not None:
        # Include the uncommitted causal-wavefront and tree frontier. Never
        # truncate inputs or generated IDs silently to fit a smaller capacity.
        needed = max(len(r['input_ids']) for r in cases) + args.cap + 64
        declared = config.get('max_position_embeddings', config.get('block_size'))
        if args.context_length < needed or args.context_length > declared:
            parser.error(f'context capacity must be in [{needed}, {declared}] for these requests')
    write_json(root/'raven_prompts.json', cases)
    selected = [s for s in spec_builder(model, minimum=args.minimum, context_length=args.context_length,
                                      preset=args.preset)
                if s['name'] in args.arms.split(',')]
    if {s['name'] for s in selected} != set(args.arms.split(',')):
        raise ValueError('unknown benchmark arm')
    if args.reverse:
        selected = [s for s in selected if s['arm'] != 'fusion'] + list(reversed(
            [s for s in selected if s['arm'] == 'fusion']))
    digest = strict_source_digest()
    _, preset_digest, preset_paths = load_preset(args.preset)
    if not set(preset_paths) <= set(source_files()):
        raise ValueError('all selected preset sources must be archived repository configuration files')
    with tarfile.open(root/'source.tar.gz', 'w:gz') as archive:
        for path in source_files():
            archive.add(path, arcname=str(path.relative_to(REPO)), recursive=False)
    write_json(root/'manifest.json', dict(model=str(model), config=config, gpu=args.gpu,
        cap=args.cap, rounds=args.rounds, specs=selected, normal_eos=True,
        serving_context_length=args.context_length,
        eos_from_tokenizer=True, model_config_unmodified=True,
        source_digest=source_digest(), strict_source_digest=digest,
        archive_sha256=hashlib.sha256((root/'source.tar.gz').read_bytes()).hexdigest(),
        checkpoint_source_sha256=hashlib.sha256((model/'raven_modeling_minimal.py').read_bytes()).hexdigest(),
        shared_huginn_best_preset=str(PRESET.relative_to(REPO)),
        shared_huginn_best_preset_sha256=hashlib.sha256(PRESET.read_bytes()).hexdigest(),
        selected_preset=str(args.preset.resolve().relative_to(REPO)),
        selected_preset_sha256=preset_digest,
        selected_preset_sources=[str(p.relative_to(REPO)) for p in preset_paths],
        S=config['mean_recurrence'], K=selected[0]['K'], q2=selected[0]['second'],
        initial_state_policy='diagnostic position seed 0, NOT released global RNG',
        scope=scope))
    if args.dry_run:
        print(json.dumps(dict(root=str(root), names=[s['name'] for s in selected])))
        return
    reference, reports, sglang_rows = None, [], None
    for spec in selected:
        assert_frozen(digest)
        assert_gpu_idle(args.gpu, allowed_gpus=(args.gpu,))
        status, records = run_one(root, args.gpu, 'raven_final_work', spec, 'matched',
                                  args.rounds, list(range(len(cases))), args.cap)
        assert_frozen(digest)
        if status['returncode'] or not status['records_complete']:
            raise RuntimeError(f'incomplete arm: {spec["name"]}')
        report = summarize(spec, records, reference, config, cases)
        reports.append(report)
        write_json(root/'summary.json', reports)
        write_json(root/(spec['name']+'_outputs.json'), records)
        (root/(spec['name']+'_outputs.txt')).write_text('\n\n'.join(
            f'===== round {r["round"]}, {cases[r["prompt_id"]]["name"]} =====\n{r["text"]}' for r in records))
        print(json.dumps({k: report[k] for k in ('name', 'tok_s', 'cycles', 'actual_core_batches',
            'actual_core_row_iterations', 'parity_exact', 'timing_eligible')}, ensure_ascii=False), flush=True)
        if spec['arm'] == 'loopspec':
            reference = records
            if sglang_rows is not None:
                refs = {(r['round'], r['prompt_id']): r for r in reference}
                comparisons = [dict(round=r['round'], prompt_id=r['prompt_id'],
                    prompt_exact=r['prompt_token_ids'] == refs[r['round'], r['prompt_id']]['prompt_token_ids'],
                    first_difference=first_difference(r['output_ids'], refs[r['round'], r['prompt_id']]['output_ids']))
                    for r in sglang_rows]
                write_json(root/'sglang_vs_loopspec.json', comparisons)
                # AR often runs before its control. Recompute its primary
                # subset against that SAME baseline once IDs are available.
                sg_spec = next(s for s in selected if s['arm'] == 'sglang')
                sg_index = next(i for i, r in enumerate(reports) if r['name'] == sg_spec['name'])
                reports[sg_index] = summarize(sg_spec, sglang_rows, reference, config, cases)
                write_json(root/'summary.json', reports)
        if spec['arm'] == 'sglang':
            sglang_rows = records
    write_json(root/'complete.json', dict(completed=True, source_integrity=True))


if __name__ == '__main__':
    main()

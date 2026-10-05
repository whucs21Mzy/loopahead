"""Matched tree/repair work screen; keep target math and ordinary graphs fixed.

This is a bounded tuning experiment, not an accuracy benchmark. Every arm
uses the checkpoint recurrence count, normal EOS and the same numeric kernels.
K4 has its own native control; changing K never changes target S32. Only
proposal/admission work changes within each K. Full IDs and text are retained,
and source/configuration digests are checked before and after every arm.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile

from benchmark_chat_exploration import REPO, run_one, source_digest, write_json
from benchmark_q1_continuous_coverage import assert_frozen, source_files, strict_source_digest
from benchmark_raven_final_work import make_manifest, summarize
from raven_best_preset import best_specs
from run_q1_coverage_when_idle import assert_gpu_idle
from run_raven_parity_short import first_difference


GAIN = 'LOOPSPEC_RAVEN_ORDINARY_REPAIR_MIN_GAIN'


def with_numeric_kernels(choices, *, qk_rope='1', gemm_tile='adaptive32'):
    if qk_rope not in ('0', '1') or gemm_tile not in ('16', 'adaptive32'):
        raise ValueError('unknown matched numerical-kernel choice')
    return [dict(spec, env={**spec['env'], 'LOOPSPEC_OLMO_QK_ROPE': qk_rope,
                           'LOOPSPEC_RAVEN_SMALL_GEMM_TILE': gemm_tile}) for spec in choices]


def specs(model, *, context_length=2048):
    native, base = best_specs(model)
    native['context_length'] = context_length

    def variant(name, *, changes=None, **kwargs):
        return dict(base, name=name, context_length=context_length,
                    env={**base['env'],
                         'LOOPSPEC_RAVEN_JOINT_Q1_K_MAX_NORMAL': '8',
                         **(changes or {})}, **kwargs)

    gain = {GAIN: '0.10'}
    sglang = dict(native, name='sglang', arm='sglang', mode='native_sglang')
    no_repair = {
        'LOOPSPEC_RAVEN_ORDINARY_REPAIR': 'off',
        'LOOPSPEC_RAVEN_ORDINARY_REPAIR_CONTINUATION': 'off',
        'LOOPSPEC_RAVEN_ORDINARY_REPAIR_EARLY_SUCCESSORS': 'off',
        'LOOPSPEC_RAVEN_Q1_SIBLING_REUSE': '0'}
    joint16 = {'LOOPSPEC_RAVEN_JOINT_Q1_K_MAX_NORMAL': '16'}
    native_prefix = {**no_repair, **joint16,
        'LOOPSPEC_RAVEN_Q1_FINAL_PREFIX': 'off',
        'LOOPSPEC_RAVEN_Q1_FINAL_PREFIX_CAPTURE': '0'}
    row_buckets = {**native_prefix, 'LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS': '1,4,6,8'}
    return [native, variant('fusion_current'),
        variant('joint_k16', changes={'LOOPSPEC_RAVEN_JOINT_Q1_K_MAX_NORMAL': '16'}),
        variant('repair_gain10', changes=gain),
        variant('repair_off', changes=no_repair),
        variant('repair_off_joint16', changes={**no_repair, **joint16}),
        variant('compact4_gain10', mode='online4', nodes=4, depth=4, reserve=0,
            block_min=4, changes={**gain,
                'LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS': '1,4',
                'LOOPSPEC_Q1_TREE_EXPANSION_BREADTH': '2'}),
        variant('narrow8_gain10', reserve=0, changes={**gain,
                'LOOPSPEC_Q1_TREE_EXPANSION_BREADTH': '1'}), sglang,
        dict(native, name='loopspec_K4', K=4),
        variant('fusion_K4', K=4, changes={**no_repair, **joint16}),
        variant('fusion_K4_gate3', K=4, gate=3, changes={**no_repair, **joint16}),
        variant('fusion_K4_warm64', K=4, gate=3, warmup=64, changes={**no_repair, **joint16}),
        variant('fusion_K4_warm96', K=4, gate=3, warmup=96, changes={**no_repair, **joint16}),
        variant('fusion_K4_tilecap', K=4, gate=3, changes={**no_repair, **joint16,
            'LOOPSPEC_RAVEN_JOINT_Q1_TILE_BUDGET': 'cap'}),
        variant('fusion_K4_native_prefix', K=4, gate=3, changes={**no_repair, **joint16,
            'LOOPSPEC_RAVEN_Q1_FINAL_PREFIX': 'off',
            'LOOPSPEC_RAVEN_Q1_FINAL_PREFIX_CAPTURE': '0'}),
        variant('fusion_K4_prompt_prefix', K=4, gate=3, changes={**no_repair, **joint16,
            'LOOPSPEC_RAVEN_Q1_FINAL_PREFIX': 'prompt'}),
        variant('fusion_K4_cap', K=4, changes={**no_repair, **joint16,
            'LOOPSPEC_Q1_TREE_FINAL_YIELD_BUDGET': 'cap'}),
        variant('compact4_K4', K=4, mode='online4', nodes=4, depth=4, reserve=0,
            block_min=4, changes={**no_repair, **joint16,
                'LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS': '1,4',
                'LOOPSPEC_Q1_TREE_EXPANSION_BREADTH': '2'}),
        variant('fusion_K4_row_buckets', K=4, gate=3, changes={**row_buckets,
            'LOOPSPEC_Q1_TREE_ROW_PRUNING': 'off'}),
        variant('fusion_K4_row_prune', K=4, gate=3, changes={**row_buckets,
            'LOOPSPEC_Q1_TREE_ROW_PRUNING': 'prune'}),
        variant('fusion_K4_row_prune2', K=4, gate=3, changes={**row_buckets,
            'LOOPSPEC_Q1_TREE_ROW_PRUNING': 'prune',
            'LOOPSPEC_Q1_TREE_ROW_PRUNING_OBSERVATIONS': '2'}),
        variant('fusion_K4_rows6', K=4, gate=3, nodes=6, reserve=1,
            changes={**native_prefix, 'LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS': '1,4,6'}),
        variant('fusion_K4_rows7', K=4, gate=3, nodes=7, reserve=1,
            changes={**native_prefix, 'LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS': '1,4,6,7'}),
        variant('fusion_K4_role_buckets', K=4, gate=3, changes={**native_prefix,
            'LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS': '1,4,6,7,8',
            'LOOPSPEC_Q1_TREE_ROW_PRUNING': 'off'}),
        variant('fusion_K4_role_prune', K=4, gate=3, changes={**native_prefix,
            'LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS': '1,4,6,7,8',
            'LOOPSPEC_Q1_TREE_ROW_PRUNING': 'prune',
            'LOOPSPEC_Q1_TREE_ROW_PRUNING_POLICY': 'role',
            'LOOPSPEC_Q1_TREE_ROW_PRUNING_OBSERVATIONS': '6',
            'LOOPSPEC_Q1_TREE_ROW_PRUNING_WINDOW': '32'}),
        variant('fusion_K4_joint24', K=4, gate=3, changes={**native_prefix,
            'LOOPSPEC_RAVEN_JOINT_Q1_MAX_NORMAL': '24',
            'LOOPSPEC_RAVEN_JOINT_Q1_K_MAX_NORMAL': '24'}),
        variant('fusion_K4_rows6_joint24', K=4, gate=3, nodes=6, reserve=1,
            changes={**native_prefix, 'LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS': '1,4,6',
                'LOOPSPEC_RAVEN_JOINT_Q1_MAX_NORMAL': '24',
                'LOOPSPEC_RAVEN_JOINT_Q1_K_MAX_NORMAL': '24'})]


def work_report(spec, records, reference, config, cases):
    result = summarize(spec, records, reference, config, cases)
    counters = Counter()
    for row in records:
        counters.update({k: v for k, v in row['metrics'].items()
                         if isinstance(v, (int, float))})
    result['repair_work'] = {key: counters[key] for key in (
        'ordinary_repair_births', 'ordinary_repair_final_used',
        'ordinary_repair_dormant_core_rows', 'ordinary_repair_early_core_rows',
        'ordinary_repair_computed_q1_avoided_rows',
        'ordinary_repair_canonical_q1_compared', 'ordinary_repair_canonical_q1_matched')}
    result['tree_row_pruning_all_requests'] = {k: v for k, v in counters.items()
                                             if k.startswith('q1_tree_row_pruning_')}
    primary = Counter()
    for row in records:
        if row['prompt_id'] in result['validated_output']['prompt_ids']:
            primary.update({k: v for k, v in row['metrics'].items()
                            if k.startswith('q1_tree_row_pruning_')})
    result['tree_row_pruning'] = dict(primary)
    if spec['env'].get('LOOPSPEC_Q1_TREE_ROW_PRUNING') in ('prune', 'shadow') and not result['tree_row_pruning_all_requests']:
        raise RuntimeError('active row-pruning counters missing from serving metrics')
    result['per_prompt_work'] = []
    for case in cases:
        rows = [r for r in records if r['prompt_id'] == case['prompt_id']]
        refs = [r for r in reference or [] if r['prompt_id'] == case['prompt_id']]
        sub = summarize(spec, rows, refs, config, cases)
        result['per_prompt_work'].append(dict(prompt_id=case['prompt_id'],
            name=case['name'], **{k: sub[k] for k in (
                'tok_s', 'cycles', 'actual_core_batches', 'actual_core_row_iterations',
                'grouped_extra_tokens', 'empty_cycles', 'tree_calls',
                'tree_final_nonroot_inputs', 'parity_exact', 'timing_eligible')}))
        result['per_prompt_work'][-1]['proposal_agreement'] = proposal_agreement(rows)
    if reference:
        tokens = result['decode_tokens']
        seconds = sum(r['metrics']['decode_seconds'] for r in reference)
        ref_tokens = sum(r['metrics']['decode_tokens'] for r in reference)
        result['speedup_vs_matched_loopspec'] = result['tok_s'] / (ref_tokens / seconds)
    result['spec'] = spec
    return result


def proposal_agreement(rows):
    """Already-final input decisions; excludes the prefill first output.

    Not a tree-candidate coverage metric or the acceptance of unverified
    futures. No new forward, target peek, or hot-path logging is introduced.
    """
    compared = sum(r['metrics'].get('committed_q1_compared', 0) for r in rows)
    matched = sum(r['metrics'].get('committed_q1_matched', 0) for r in rows)
    return dict(compared=compared, matched=matched,
        ratio=matched/compared if compared else None,
        first_reject=sum(r['metrics'].get('first_reject', 0) for r in rows),
        second_accept=sum(r['metrics'].get('second_accept', 0) for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=5, choices=[i for i in range(10) if i != 6])
    parser.add_argument('--cap', type=int, default=256)
    parser.add_argument('--rounds', type=int, default=1)
    parser.add_argument('--context-length', type=int, default=2048)
    parser.add_argument('--qk-rope', choices=('0', '1'), default='0',
                        help='Same OLMo QK/RoPE fusion in EVERY arm, including native controls')
    parser.add_argument('--gemm-tile', choices=('16', 'adaptive32'), default='adaptive32',
                        help='Same GEMM tile policy in EVERY arm; numerical parity remains mandatory')
    parser.add_argument('--arms', default='loopspec_kernels,fusion_current,joint_k16,repair_gain10,repair_off,compact4_gain10,narrow8_gain10')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.rounds < 1 or args.cap < 32:
        parser.error('rounds >=1 and cap >=32 required')
    model, root = args.model.resolve(), args.root.resolve()
    config = json.loads((model/'config.json').read_text())
    cases = make_manifest(model)
    needed = max(len(r['input_ids']) for r in cases) + args.cap + 64
    maximum = config.get('max_position_embeddings', config.get('block_size'))
    if not needed <= args.context_length <= maximum:
        parser.error(f'context length must be in [{needed}, {maximum}]')
    available = {s['name']: s for s in specs(model, context_length=args.context_length)}
    names = args.arms.split(',')
    if len(names) != len(set(names)) or any(name not in available for name in names):
        parser.error('duplicate or unknown benchmark arm')
    if names[0] != 'loopspec_kernels':
        parser.error('fresh matched LoopSpec control must run first')
    selected = with_numeric_kernels([available[name] for name in names],
        qk_rope=args.qk_rope, gemm_tile=args.gemm_tile)
    root.mkdir(parents=True, exist_ok=False)
    write_json(root/'raven_prompts.json', cases)
    digest = strict_source_digest()
    with tarfile.open(root/'source.tar.gz', 'w:gz') as archive:
        for path in source_files():
            archive.add(path, arcname=str(path.relative_to(REPO)), recursive=False)
    write_json(root/'manifest.json', dict(model=str(model), config=config,
        gpu=args.gpu, cap=args.cap, rounds=args.rounds, specs=selected,
        source_digest=source_digest(), strict_source_digest=digest,
        archive_sha256=hashlib.sha256((root/'source.tar.gz').read_bytes()).hexdigest(),
        normal_eos=True, S=config['mean_recurrence'],
        K_values=sorted({s['K'] for s in selected}), q2=16,
        initial_state_policy='diagnostic position seed 0, NOT released global RNG',
        serving_context_length=args.context_length, scope=__doc__))
    if args.dry_run:
        print(json.dumps(dict(root=str(root), names=names)))
        return
    references, reports, first_reference = {}, [], None
    for spec in selected:
        reference = references.get(spec['K'])
        if spec['arm'] != 'loopspec' and reference is None:
            raise ValueError('every K requires its own preceding native control')
        assert_frozen(digest)
        assert_gpu_idle(args.gpu, allowed_gpus=(args.gpu,))
        status, records = run_one(root, args.gpu, 'raven_core_efficiency', spec,
            'matched', args.rounds, list(range(len(cases))), args.cap)
        assert_frozen(digest)
        if status['returncode'] or not status['records_complete']:
            raise RuntimeError(f'incomplete arm: {spec["name"]}')
        report = work_report(spec, records, reference, config, cases)
        if first_reference is not None:
            gold = {(r['round'], r['prompt_id']): r for r in first_reference}
            checks = [dict(round=r['round'], prompt_id=r['prompt_id'],
                prompt_exact=r['prompt_token_ids'] == gold[r['round'], r['prompt_id']]['prompt_token_ids'],
                first_difference=first_difference(gold[r['round'], r['prompt_id']]['output_ids'], r['output_ids']))
                for r in records]
            report['target_output_parity_vs_K8'] = all(c['prompt_exact'] and c['first_difference'] is None for c in checks)
            report['target_output_checks_vs_K8'] = checks
            if not report['target_output_parity_vs_K8']:
                report['timing_eligible'] = report['validated_output']['eligible'] = False
                report['validated_output']['speedup_vs_matched_loopspec'] = None
        reports.append(report)
        write_json(root/'summary.json', reports)
        write_json(root/(spec['name']+'_outputs.json'), records)
        (root/(spec['name']+'_outputs.txt')).write_text('\n\n'.join(
            f'===== round {r["round"]}, {cases[r["prompt_id"]]["name"]} =====\n{r["text"]}'
            for r in records))
        print(json.dumps({k: report.get(k) for k in ('name', 'tok_s', 'cycles',
            'actual_core_row_iterations', 'parity_exact', 'timing_eligible',
            'validated_output')}, ensure_ascii=False), flush=True)
        if spec['arm'] == 'loopspec':
            references[spec['K']] = records
            if first_reference is None:
                first_reference = records
    write_json(root/'complete.json', dict(completed=True, source_integrity=True))


if __name__ == '__main__':
    main()

"""Same frozen fusion, long official chat prefix, only attention grouping changes.

Normal EOS; preserve full outputs/IDs, real grouping coverage, cycles and core
work. Kernel speed alone never qualifies as a lossless model speedup. Native
LoopSpec and a repeated native fusion arm control numerical drift and timing.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

from benchmark_chat_exploration import REPO, run_one, source_digest, write_json
from benchmark_ouro_joint_core import arms as core_arms, summarize
from benchmark_q1_continuous_coverage import source_files, strict_source_digest, assert_frozen
from run_q1_coverage_when_idle import assert_gpu_idle


def arms(*, splits=1, maximum=4, minimum_context=512):
    choices = {spec['name']: spec for spec in core_arms()}
    base = choices['joint_joined8']
    env = {'LOOPSPEC_CAUSAL_GROUP_MAX_ROWS': str(maximum),
           'LOOPSPEC_CAUSAL_GROUP_MIN_CONTEXT': str(minimum_context)}
    def fusion(name, mode):
        return {**base, 'name': name, 'triton_kv_splits': splits,
                'env': {**base['env'], **env, 'LOOPSPEC_CAUSAL_GROUP_ATTENTION': mode}}
    tensorcore = fusion('fusion_tensorcore_single', 'tensorcore_single')
    grouped_tensorcore = fusion('fusion_grouped_tensorcore', 'grouped')
    grouped_tensorcore['env']['LOOPSPEC_CAUSAL_GROUP_NATIVE_SINGLETONS'] = '0'
    repeat = {**tensorcore, 'name': 'fusion_tensorcore_repeat'}
    for spec in (tensorcore, grouped_tensorcore, repeat):
        spec['comparison_reference'] = 'fusion_tensorcore_single'
    joint_single = {**tensorcore, 'name': 'fusion_joint_tensorcore_single',
        'comparison_reference': 'fusion_joint_tensorcore_single',
        'env': {**tensorcore['env'], 'LOOPSPEC_CAUSAL_GROUP_JOINT': '1'}}
    joint_grouped = {**grouped_tensorcore, 'name': 'fusion_joint_grouped_tensorcore',
        'comparison_reference': 'fusion_joint_tensorcore_single',
        'env': {**grouped_tensorcore['env'], 'LOOPSPEC_CAUSAL_GROUP_JOINT': '1'}}
    joint_repeat = {**joint_single, 'name': 'fusion_joint_tensorcore_repeat'}
    return [{**choices['loopspec'], 'triton_kv_splits': splits},
            fusion('fusion_native', 'off'), fusion('fusion_grouped', 'grouped'),
            fusion('fusion_native_repeat', 'off'), tensorcore, grouped_tensorcore, repeat,
            joint_single, joint_grouped, joint_repeat]


def make_prompts(root, target):
    from transformers import AutoTokenizer
    model = REPO/'models/Ouro-1.4B'
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=True)
    previous = json.loads((REPO/'results/chat_deep_exploration_gpu589_20261002/ouro_prompts.json').read_text())
    cases = [previous[i] for i in (1, 6)]
    rows = []
    for index, case in enumerate(cases):
        notes = []
        def render():
            messages = [{'role': 'system', 'content': 'You are a helpful assistant.'},
                {'role': 'user', 'content': 'The following archived records are background only. '
                 'Do not copy or summarize them; answer only the question after the records.\n'
                 + '\n'.join(notes) + '\n\nQuestion: ' + case['question']}]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            return messages, text, tokenizer.encode(text, add_special_tokens=False)
        messages, text, ids = render()
        # A deterministic *input* prefix, not artificially repeated output or
        # a changed EOS policy. Distinct record values make leakage visible.
        while len(ids) < target:
            j = len(notes)
            notes.append(f'Record {j}: station {101+j} measured {7*j+13} samples; '
                         f'archived checksum {(j*7919+173)%100003}; status reviewed.')
            messages, text, ids = render()
        rows.append({**case, 'name': 'long_prefix_'+case['name'], 'prompt_id': index,
            'messages': messages, 'text': text, 'input_ids': ids,
            'input_tokens': len(ids), 'prefix_policy': 'controlled_archived_records',
            'template_variant': 'official_exact'})
    write_json(root/'ouro_prompts.json', rows)
    write_json(root/'cases.json', rows)
    return rows


def export_outputs(root):
    outputs, texts = [], []
    for path in sorted(root.glob('gpu*_ouro/screen/*/*/requests.json')):
        for row in json.loads(path.read_text()):
            name = path.parents[1].name
            outputs.append({'arm': name, **row})
            texts.append(f'ARM: {name} | PROMPT: {row["prompt_id"]} | ROUND: {row["round"]} | '
                         f'TOKENS: {len(row["output_ids"])} | FINISH: {row["finish_reason"]}\n'
                         + row['text'] + '\n')
    write_json(root/'model_outputs.json', outputs)
    (root/'model_outputs.txt').write_text('\n'.join(texts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=5, choices=[i for i in range(10) if i != 6])
    parser.add_argument('--context-tokens', type=int, default=2048)
    parser.add_argument('--cap', type=int, default=192)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--splits', type=int, default=1, choices=[1, 8])
    parser.add_argument('--maximum', type=int, default=4, choices=[2, 4, 8])
    parser.add_argument('--minimum-context', type=int, default=512)
    parser.add_argument('--arms', default='loopspec,fusion_native,fusion_grouped,fusion_native_repeat')
    args = parser.parse_args()
    if not 128 <= args.context_tokens <= 8192 or not 32 <= args.cap <= 512 or not 1 <= args.rounds <= 3:
        parser.error('use bounded contexts 128..8192, output 32..512, rounds 1..3')
    if args.minimum_context < 0:
        parser.error('minimum context cannot be negative')
    selected = args.arms.split(',')
    choices = {spec['name']: spec for spec in arms(splits=args.splits, maximum=args.maximum,
                                                 minimum_context=args.minimum_context)}
    if len(set(selected)) != len(selected) or any(name not in choices for name in selected):
        parser.error('unknown or duplicate arm')
    digest = strict_source_digest()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    cases = make_prompts(root, args.context_tokens)
    context_capacity = max(4096, max(len(case['input_ids']) for case in cases)+args.cap+256)
    context_capacity = ((context_capacity+511)//512)*512
    specs = [{**choices[name], 'context_length': context_capacity,
              'prefill_buffer_tokens': context_capacity} for name in selected]
    archive = root/'source.tar.gz'
    with tarfile.open(archive, 'w:gz') as output:
        for path in source_files():
            output.add(path, arcname=str(path.relative_to(REPO)), recursive=False)
    assert_frozen(digest)
    write_json(root/'manifest.json', dict(source_digest=source_digest(), strict_source_digest=digest,
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(), specs=specs,
        gpu=args.gpu, prefix_tokens=[len(row['input_ids']) for row in cases],
        max_new_tokens=args.cap, rounds=args.rounds, normal_eos=True,
        scope='fixed-budget Ouro wavefront attention grouping; joined grouping opt-in per arm; '
              'standalone tree and block backends unchanged'))
    reports, reference, fusion_references = [], None, {}
    try:
        for spec in specs:
            assert_frozen(digest)
            assert_gpu_idle(args.gpu, allowed_gpus=(args.gpu,))
            status, records = run_one(root, args.gpu, 'ouro', spec, 'screen', args.rounds,
                                       list(range(len(cases))), args.cap, reference)
            assert_frozen(digest)
            report = summarize(status, records, reference, args.cap)
            fusion_references[spec['name']] = records
            report['comparison_reference'] = spec.get('comparison_reference', 'fusion_native')
            fusion_reference = fusion_references.get(report['comparison_reference'])
            report['fusion_output_ids_exact'] = (None if fusion_reference is None else
                summarize(status, records, fusion_reference, args.cap)['parity_exact'])
            report['mean_cycles'] = status.get('mean_cycles')
            report['total_cycles'] = sum(row['metrics'].get('pipeline_cycles', 0) for row in records)
            keys = {key for row in records for key in row['metrics']
                    if key.startswith('causal_group_attention_')}
            report['attention_groups'] = {key: sum(row['metrics'].get(key, 0) for row in records)
                                          for key in sorted(keys)}
            report['strict_grouping_speedup_eligible'] = (
                report['fusion_output_ids_exact'] is True and not status['returncode']
                and status['records_complete'] and not spec.get('forced'))
            reports.append(report)
            write_json(root/'summary.json', reports)
            print(json.dumps({key: report.get(key) for key in ('name', 'tok_s', 'mean_cycles',
                'fusion_output_ids_exact', 'attention_groups', 'actual_core_model_batches')}), flush=True)
            if status['returncode'] or not status['records_complete']:
                raise RuntimeError('incomplete attention grouping arm: '+spec['name'])
            if spec['name'] == 'loopspec': reference = records
            if spec['env'].get('LOOPSPEC_CAUSAL_GROUP_ATTENTION') == 'grouped' and not report['attention_groups'].get(
                    'causal_group_attention_grouped_queries', 0):
                raise RuntimeError('grouped arm grouped no actual model rows')
    finally:
        export_outputs(root)
    write_json(root/'complete.json', dict(completed=True, source_integrity=True,
        grouped_ids_exact=next((r['fusion_output_ids_exact'] for r in reports
                               if 'grouped' in r['name']), None),
        primitive_speedups_are_not_model_speedups=True))


if __name__ == '__main__': main()

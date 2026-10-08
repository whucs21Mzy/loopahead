"""Detached, paired LoopSpec/fusion throughput on real LoopSpec task samples.

No AIME, AR baseline, model-generated code execution or accuracy claims.
The original LoopSpec scheduling control uses the current correct model
adapter. Ouro's control disables fusion-specific operators; Raven retains
the documented common numeric kernels and ordinary K capture from its preset.
Both arms use one request at a time, normal EOS/task stops, the same inputs,
full target recurrence and a 1024 generation / 2048 serving context cap.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
from queue import Empty, Queue
import random
import shutil
import subprocess
import sys
import tarfile
import threading
import traceback

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
MODELS = (
    'huginn-0125', 'Ouro-2.6B-Thinking', 'Ouro-1.4B-Thinking',
    'Ouro-2.6B', 'Raven-Llama-3.2',
    'Recurrent-OLMo-2-0425-train-recurrence-32',
    'Recurrent-TinyLlama-3T-train-recurrence-32', 'Ouro-1.4B',
)
BENCHMARKS = ('humaneval-plus', 'mbpp-plus', 'math500')
SUPPORTED_BENCHMARKS = (*BENCHMARKS, 'bbh', 'gsm8k-cot')
DATA_CACHE = REPO / 'results/bbh_gsm8k_data_cache'
GSM8K_CACHE = REPO / ('results/gsm8k_full_native_vs_q1tree32d6_gate4_20260926_gpu9/'
    'hf_datasets_cache/gsm8k/main/0.0.0/740312add88f781978c0658806c59bc2815b9866')
PRESETS = {
    'huginn-0125': 'raven_huginn_best.json',
    'Raven-Llama-3.2': 'raven_llama_repair_lean.json',
    'Recurrent-OLMo-2-0425-train-recurrence-32': 'raven_olmo_s32_k4.json',
    'Recurrent-TinyLlama-3T-train-recurrence-32': 'raven_tinyllama_repair_lean.json',
}
ALLOWED_GPUS = (7, 8, 9)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    temporary.replace(path)


def sample_ids(count, limit, seed):
    if count < 1 or limit < 1:
        raise ValueError('positive dataset/sample sizes required')
    return list(range(count)) if count <= limit else sorted(random.Random(seed).sample(range(count), limit))


def clipped_ids(ids, cap=1024, context=2048):
    # Exactly the TemplateAPI max_length-1 convention used by LoopSpec lm-eval.
    available = context - 1 - cap
    if available < 1 or not ids:
        raise ValueError('nonempty prompt and positive reserved context required')
    return list(ids[-available:]), max(0, len(ids) - available)


def stratified_sample_ids(counts, limit, seed):
    """Balanced, reproducible BBH coverage, with distinct IDs within each task."""
    names = sorted(counts)
    if not names or any(counts[name] < 1 for name in names) or limit < len(names):
        raise ValueError('sample limit must cover every nonempty subtask')
    target = min(limit, sum(counts.values()))
    order = list(names)
    random.Random(seed).shuffle(order)
    quotas = dict.fromkeys(names, 0)
    remaining = target
    while remaining:
        for name in order:
            if quotas[name] < counts[name]:
                quotas[name] += 1
                remaining -= 1
                if not remaining:
                    break
    return {name: sample_ids(counts[name], quotas[name],
        int.from_bytes(hashlib.sha256(f'{seed}:{name}'.encode()).digest()[:8], 'big'))
        for name in names}


def validate_benchmarks(benchmarks):
    names = tuple(benchmarks)
    if not names or len(set(names)) != len(names) or not set(names) <= set(SUPPORTED_BENCHMARKS):
        raise ValueError('benchmarks must be nonempty, supported and unique')
    return names


def task_objects(benchmarks=BENCHMARKS, data_cache=DATA_CACHE):
    from lm_eval.api.task import ConfigurableTask
    from lm_eval.tasks._yaml_loader import load_yaml
    import lm_eval
    installed = Path(lm_eval.__file__).parent / 'tasks'
    paths = {
        'humaneval-plus': REPO / 'evaluations/tasks/humaneval_plus_custom.yaml',
        'mbpp-plus': REPO / 'evaluations/tasks/mbpp_plus_custom.yaml',
        'math500': installed / 'minerva_math/minerva_math500.yaml',
        'gsm8k-cot': installed / 'gsm8k/gsm8k-cot.yaml',
    }
    data_cache = Path(data_cache).resolve()

    def load_task(name, path):
        # Custom coding YAML references an import-time code_eval smoke test.
        # We only need its prompts/dataset/stops; do NOT import that metric.
        cfg = load_yaml(path, resolve_func=(name == 'math500'))
        cfg['metric_list'] = [dict(metric='exact_match', aggregation='mean', higher_is_better=True)]
        cfg.pop('process_results', None)
        cfg['unsafe_code'] = False
        cfg['generation_kwargs']['max_gen_toks'] = 1024
        if name == 'gsm8k-cot':
            # LoopSpec overrides the installed task's 8-shot default to 3.
            cfg['num_fewshot'] = 3
            files = {split: str(GSM8K_CACHE / f'gsm8k-{split}.arrow') for split in ('train', 'test')}
            if not all(Path(p).is_file() for p in files.values()):
                raise FileNotFoundError('cached official GSM8K train/test Arrow files required')
            cfg['dataset_path'] = 'arrow'
            cfg['dataset_name'] = None
            cfg['dataset_kwargs'] = dict(data_files=files, cache_dir=str(data_cache / 'datasets'))
        elif name == 'bbh':
            # Keep each installed task's 3-shot CoT prompt, but read the pinned
            # SaylorTwift/bbh snapshot locally; no network or home-cache writes.
            parquet = data_cache / 'bbh' / cfg['dataset_name'] / 'test-00000-of-00001.parquet'
            if not parquet.is_file():
                raise FileNotFoundError(f'cached BBH subtask required: {parquet}')
            cfg['dataset_path'] = 'parquet'
            cfg['dataset_name'] = None
            cfg['dataset_kwargs'] = dict(data_files={'test': str(parquet)},
                cache_dir=str(data_cache / 'datasets'))
        task = ConfigurableTask(config=cfg)
        task.set_fewshot_seed(1234)
        return task

    tasks = {}
    for name in validate_benchmarks(benchmarks):
        if name == 'bbh':
            directory = installed / 'bbh/cot_fewshot'
            group = load_yaml(directory / '_bbh_cot_fewshot.yaml', resolve_func=False)['task']
            tasks[name] = {}
            for member in group:
                subtask = member.removeprefix('bbh_cot_fewshot_')
                task = load_task(name, directory / f'{subtask}.yaml')
                if task.config.task != member:
                    raise ValueError(f'BBH group/task mismatch: {member}')
                tasks[name][subtask] = task
        else:
            tasks[name] = load_task(name, paths[name])
    return tasks


def model_arms(name, cost_profile):
    model = REPO / 'models' / name
    if name.startswith('Ouro-'):
        from benchmark_ouro_family import specs as family_specs
        from benchmark_ouro_base_operators import specs as base_specs
        from benchmark_ouro_thinking_core import specs as thinking_specs
        original = next(s for s in family_specs(model, context_length=2048)
                        if s['name'] == 'loopspec_original')
        original['env'] = {**original['env'], 'LOOPSPEC_OURO_FUSED_SILU': '0',
                           'LOOPSPEC_OURO_NORM_FUSION': 'off'}
        choices = thinking_specs(model, context_length=2048) if name.endswith('-Thinking') \
            else base_specs(model, context_length=2048)
        selected = 'fusion_norm_both' if name == 'Ouro-1.4B-Thinking' else 'fusion_norm_qkv64_narrow'
        fusion = next(s for s in choices if s['name'] == selected)
        family = 'ouro'
    else:
        from benchmark_raven_final_work import specs
        choices = specs(model, context_length=2048,
            preset=REPO / 'configs' / PRESETS[name])
        original = next(s for s in choices if s['name'] == 'loopspec_kernels')
        fusion = next(s for s in choices if s['name'] == 'fusion_off')
        if name == 'huginn-0125':
            # 2047 tokens need ~74k logical role-KV slots, not the ~46k
            # available in the short-test .60 pool. Both arms get the same pool.
            original['mem_fraction_static'] = fusion['mem_fraction_static'] = .82
        if name.startswith('Recurrent-OLMo'):
            fusion['env'] = {**fusion['env'],
                'LOOPSPEC_RAVEN_TREE_COST_ADMISSION': 'net',
                'LOOPSPEC_RAVEN_TREE_COST_PROFILE': str(Path(cost_profile).resolve())}
        family = 'raven_tasks'
        selected = fusion['preset_name'] + ('+cost-net' if name.startswith('Recurrent-OLMo') else '')
    arms = [dict(original, name='loopspec_original', mode='native'), dict(fusion, name='fusion_best')]
    return dict(family=family, selected_profile=selected, arms=arms)


def stochastic_arm(spec, *, seed=1234):
    """Explicit T1 profile: keep native graphs/tree/wide, not greedy shortcuts.

    q1 tree proposals carry their normalized probabilities into the existing
    two-proposal p/q rejection policy. Off-path argmax repairs/state caches do
    not yet own sampled proposals and therefore remain disabled, visibly.
    """
    spec = json.loads(json.dumps(spec))
    spec.update(temperature=1.0, sampling_seed=seed)
    if spec['arm'] == 'fusion':
        # Preserve only an explicit sampled-q1 ancestry preset. Greedy q2
        # corroboration does not apply to stochastic residual alternatives.
        sampled_q1_ancestry = (
            spec['env'].get('LOOPSPEC_Q1_TREE_ANCESTOR_GATE') == 'q1_consistent'
            and spec['env'].get('LOOPSPEC_Q1_TREE_STOCHASTIC_ROOT_EVIDENCE') == 'q1'
        )
        overrides = {
            'LOOPSPEC_Q1_TREE_SAMPLING': '1',
            'LOOPSPEC_Q1_TREE_ANCESTOR_GATE': 'q1_consistent' if sampled_q1_ancestry else 'off',
            'LOOPSPEC_Q1_TREE_COMPUTED_LOGITS': 'off',
            'LOOPSPEC_Q1_TREE_COMPUTED_ANCHOR': 'off',
            'LOOPSPEC_Q1_TREE_CONTEXT_WITNESS': 'off',
            'LOOPSPEC_Q1_TREE_FINAL_YIELD_BUDGET': 'off',
            'LOOPSPEC_Q1_TREE_ROW_PRUNING': 'off',
            'LOOPSPEC_RAVEN_REPAIR_Q2_READBACK': '0',
            'LOOPSPEC_RAVEN_REPAIR_BOUNDARY_Q2_SUPPORT': '0',
            'LOOPSPEC_RAVEN_ORDINARY_REPAIR': 'off',
            'LOOPSPEC_RAVEN_ORDINARY_REPAIR_CONTINUATION': 'off',
            'LOOPSPEC_RAVEN_ORDINARY_REPAIR_EARLY_SUCCESSORS': 'off',
            'LOOPSPEC_RAVEN_Q1_SIBLING_REUSE': '0',
            'LOOPSPEC_RAVEN_Q1_STATE_REUSE': 'off',
            'LOOPSPEC_OURO_Q1_STATE_REUSE': 'off',
            'LOOPSPEC_OURO_FINAL_CRITICAL': 'off',
            'LOOPSPEC_OURO_BOUNDARY_REPAIR': 'off',
        }
        spec['env'].update(overrides)
        if spec['env'].get('LOOPSPEC_RAVEN_TREE_COST_ADMISSION', 'off') != 'off':
            # Do not relabel an old greedy cost table as a stochastic one.
            # It validates the complete execution identity, including proposal
            # policies, and does not include the new tree sampling overhead.
            overrides['LOOPSPEC_RAVEN_TREE_COST_ADMISSION'] = 'off'
            spec['env']['LOOPSPEC_RAVEN_TREE_COST_ADMISSION'] = 'off'
            spec['sampling_cost_note'] = 'Greedy-only cost profile not reused; stochastic recalibration pending'
        spec['sampling_overrides'] = overrides
    return spec


def prepare_stochastic(root, sources):
    """Reuse all original input IDs/stops byte-for-byte, never resample tasks."""
    from benchmark_chat_exploration import source_digest
    from benchmark_q1_continuous_coverage import source_files, strict_source_digest
    if root.exists() and any(root.iterdir()):
        raise ValueError('sampling output directory must be new')
    sources = [Path(source).resolve() for source in sources]
    plans = [json.loads((source / 'plan.json').read_text()) for source in sources]
    jobs = [job for plan in plans for job in plan['jobs']]
    keys = [(job['model'], job['benchmark']) for job in jobs]
    expected = {(model, task) for model in MODELS for task in SUPPORTED_BENCHMARKS}
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError('T1 full comparison needs all eight models and five original tasks, once each')
    root.mkdir(parents=True, exist_ok=True)
    frozen_cost = root / 'olmo_frozen_cost_profile.json'
    shutil.copy2(sources[0] / 'olmo_frozen_cost_profile.json', frozen_cost)
    configs = {name: model_arms(name, frozen_cost) for name in MODELS}
    for config in configs.values():
        config['arms'] = [stochastic_arm(arm) for arm in config['arms']]
        config['selected_profile'] += '+stochastic-q1-pq-v1'
    for source, old_plan in zip(sources, plans, strict=True):
        for job in old_plan['jobs']:
            old = source / job['model'] / job['benchmark']
            new = root / job['model'] / job['benchmark']
            new.mkdir(parents=True)
            manifest = json.loads((old / 'manifest.json').read_text())
            stem = 'ouro' if configs[job['model']]['family'] == 'ouro' else 'raven'
            shutil.copy2(old / f'{stem}_prompts.json', new / f'{stem}_prompts.json')
            manifest.update(config=configs[job['model']], source_digest=source_digest(),
                sampling=dict(temperature=1.0, top_p=1.0, top_k=-1, seed=1234),
                inputs_from=str(old), input_sha256=hashlib.sha256(
                    (new / f'{stem}_prompts.json').read_bytes()).hexdigest())
            write_json(new / 'manifest.json', manifest)
    with tarfile.open(root / 'source.tar.gz', 'w:gz') as archive:
        for path in source_files():
            archive.add(path, arcname=path.relative_to(REPO))
    plan = dict(plans[0], prepared_at=datetime.now(timezone.utc).isoformat(),
        benchmarks=list(SUPPORTED_BENCHMARKS), jobs=jobs, configs=configs,
        strict_source_digest=strict_source_digest(), inputs_from=list(map(str, sources)),
        sampling=dict(temperature=1.0, top_p=1.0, top_k=-1, seed=1234),
        wait_for_owned_gpu_jobs=True,
        stochastic_correctness='q1 samples + owned Q; final p/q acceptance and residual fallback; not ID parity')
    write_json(root / 'plan.json', plan)
    print(json.dumps(dict(root=str(root), pairs=len(jobs),
        requests=sum(job['requests'] for job in jobs)*2, temperature=1.0)), flush=True)


def render_task(task, doc, model, tokenizer):
    from sglang_recurrent.modeling.ouro_chat import render_ouro_chat
    # Preserve the task's few-shot context and coding prefix. Chat-capable
    # checkpoints own their template; never invent a template for a base model.
    # The task prefix is user context, not an assistant prefill that disables
    # Ouro Thinking's official <think> generation prefix.
    raw = task.fewshot_context(doc, num_fewshot=task.config.num_fewshot or 0,
        apply_chat_template=False, gen_prefix=task.doc_to_prefix(doc))
    if model.name.startswith('Ouro-'):
        protocol = render_ouro_chat(model, tokenizer,
            [dict(role='system', content='You are a helpful assistant.'), dict(role='user', content=raw)])
    else:
        generation = model / 'generation_config.json'
        stops = json.loads(generation.read_text()).get('eos_token_id') if generation.is_file() else None
        stops = stops if isinstance(stops, list) else [stops]
        if tokenizer.eos_token_id not in stops:
            stops = [tokenizer.eos_token_id]
        if tokenizer.chat_template:
            text = tokenizer.apply_chat_template(
                [dict(role='system', content='You are a helpful assistant.'), dict(role='user', content=raw)],
                tokenize=False, add_generation_prompt=True)
            ids, variant = tokenizer.encode(text, add_special_tokens=False), 'official_exact'
        else:
            text, variant = raw, 'base_raw_completion_with_tokenizer_BOS'
            ids = tokenizer.encode(text, add_special_tokens=True)
        protocol = dict(text=text, input_ids=ids, eos_token_ids=stops, template_variant=variant)
    original = protocol['input_ids']
    protocol['input_ids'], protocol['left_truncated_tokens'] = clipped_ids(original)
    protocol['original_prompt_tokens'] = len(original)
    protocol['untruncated_text'] = protocol['text']
    protocol['text'] = tokenizer.decode(protocol['input_ids'], skip_special_tokens=False)
    protocol['until'] = list(task.config.generation_kwargs.get('until') or [])
    protocol['task_generation_prefix_placement'] = 'user_context' if tokenizer.chat_template else 'raw_context'
    return protocol


def prepare(root, sample_limit, benchmarks=BENCHMARKS, data_cache=DATA_CACHE):
    from benchmark_chat_exploration import source_digest
    from benchmark_q1_continuous_coverage import source_files, strict_source_digest
    from sglang_recurrent.integrations.huggingface import load_recurrent_tokenizer
    benchmarks = validate_benchmarks(benchmarks)
    root.mkdir(parents=True, exist_ok=False)
    tasks = task_objects(benchmarks, data_cache)
    sampling, docs = {}, {}
    for name, task_or_group in tasks.items():
        if name == 'bbh':
            group_docs = {key: list(task.eval_docs) for key, task in task_or_group.items()}
            selected = stratified_sample_ids({key: len(rows) for key, rows in group_docs.items()}, sample_limit, 1234)
            docs[name] = [(key, index, group_docs[key][index])
                for key, indices in selected.items() for index in indices]
            sampling[name] = dict(dataset='SaylorTwift/bbh',
                dataset_revision='b5306be6f827cfafbb545ff5a51f96916029b0fd',
                full_count=sum(map(len, group_docs.values())), selected_count=len(docs[name]),
                seed=1234, fewshot=3, strategy='balanced_across_all_27_subtasks',
                strata={key: dict(full_count=len(group_docs[key]), selected_count=len(selected[key]),
                    doc_indices=selected[key],
                    dataset_fingerprint=getattr(task.eval_docs, '_fingerprint', None))
                    for key, task in task_or_group.items()}, prompt_and_stops_from_task=True)
        else:
            task = task_or_group
            rows = list(task.eval_docs)
            limit = len(rows) if name == 'humaneval-plus' else sample_limit
            indices = sample_ids(len(rows), limit, 1234)
            docs[name] = [(name, index, rows[index]) for index in indices]
            sampling[name] = dict(dataset='openai/gsm8k' if name == 'gsm8k-cot' else task.config.dataset_path,
                full_count=len(rows), selected_count=len(indices), doc_indices=indices, seed=1234,
                fewshot=task.config.num_fewshot or 0,
                dataset_fingerprint=getattr(task.eval_docs, '_fingerprint', None),
                prompt_and_stops_from_task=True)
    cost = REPO / 'results/cost_operator_transfer_20261006_v1/olmo_probe_retry/cost_probe/tree_cost.json'
    frozen_cost = root / 'olmo_frozen_cost_profile.json'
    write_json(frozen_cost, json.loads(cost.read_text()))
    configs, jobs = {}, []
    for model_name in MODELS:
        model = REPO / 'models' / model_name
        tokenizer = load_recurrent_tokenizer(model, local_files_only=True, trust_remote_code=True)
        configs[model_name] = model_arms(model_name, frozen_cost)
        for bench, task_or_group in tasks.items():
            directory = root / model_name / bench
            prompts = []
            for index, (subtask, doc_id, doc) in enumerate(docs[bench]):
                task = task_or_group[subtask] if isinstance(task_or_group, dict) else task_or_group
                protocol = render_task(task, doc, model, tokenizer)
                prompts.append(dict(protocol, prompt_id=index, doc_id=doc_id, subtask=subtask,
                    name=f'{bench}/{subtask}/{doc.get("task_id", doc_id)}', suite=bench,
                    expected=None, question=task.doc_to_text(doc)))
            stem = 'ouro' if configs[model_name]['family'] == 'ouro' else 'raven'
            write_json(directory / (stem + '_prompts.json'), prompts)
            write_json(directory / 'manifest.json', dict(source_digest=source_digest(),
                model=model_name, benchmark=bench, config=configs[model_name],
                sampling=sampling[bench], generation_cap=1024, context_capacity=2048,
                max_prompt_tokens=max(len(r['input_ids']) for r in prompts),
                truncated_requests=sum(r['left_truncated_tokens'] > 0 for r in prompts),
                normal_eos=True, task_stops=True, chat_template_owned_by_checkpoint=True,
                independent_accuracy_test=False, runs_generated_code=False))
            jobs.append(dict(model=model_name, benchmark=bench, requests=len(prompts)))
        print('PREPARED', model_name, flush=True)
    # Interleave models within each task to balance one very slow Huginn pair.
    jobs.sort(key=lambda j: (benchmarks.index(j['benchmark']), MODELS.index(j['model'])))
    with tarfile.open(root / 'source.tar.gz', 'w:gz') as archive:
        for path in source_files():
            archive.add(path, arcname=path.relative_to(REPO))
        for path in REPO.joinpath('evaluations/tasks').glob('*'):
            if path.is_file():
                archive.add(path, arcname=path.relative_to(REPO))
    plan = dict(prepared_at=datetime.now(timezone.utc).isoformat(), models=list(MODELS),
        gpus=list(ALLOWED_GPUS), benchmarks=sampling, sample_limit=sample_limit,
        arms=['loopspec_original', 'fusion_best'], jobs=jobs, configs=configs,
        generation_cap=1024, context_capacity=2048, seed=1234,
        rounds=1, normal_eos=True, strict_source_digest=strict_source_digest(),
        arm_order='Alternate paired arm order by model/benchmark parity; same GPU for each pair',
        baseline_scope=__doc__, task_variant_deduplication='HumanEval/HumanEval+ and MBPP/MBPP+ share problem families',
        benchmark_selection=('Three smallest distinct non-AIME task families in experiments/tasks.yaml'
            if benchmarks == BENCHMARKS else 'Explicit task selection; BBH stratified, GSM8K uniform seed-1234 sample'),
        metrics='sum(decode_tokens)/sum(decode_seconds); first prefill token excluded',
        profile_file_sha256=hashlib.sha256(frozen_cost.read_bytes()).hexdigest())
    write_json(root / 'plan.json', plan)
    print(json.dumps({k:v for k,v in sampling.items()}, ensure_ascii=False), flush=True)


def totals(rows, K):
    from raven_best_preset import core_work
    metrics = Counter()
    for row in rows:
        metrics.update({k:v for k,v in row['metrics'].items() if isinstance(v, (int, float))})
    tokens, seconds = metrics['decode_tokens'], metrics['decode_seconds']
    return dict(requests=len(rows), decode_tokens=tokens, decode_seconds=seconds,
        tok_s=tokens / seconds if seconds else None, cycles=metrics['pipeline_cycles'],
        cycles_per_token=metrics['pipeline_cycles'] / tokens if tokens else None,
        core=core_work(metrics, K=K), counters=dict(metrics))


def prepare_retry(root, source):
    """Replay complete pairs for failed jobs, never resume a partial automaton.

    Inputs, settings and arm order come from the old plan. Re-measuring both
    arms avoids pairing a fresh baseline with an earlier server/cache state.
    Old results are read-only; the new run gets its own source/config snapshot.
    """
    from benchmark_chat_exploration import source_digest
    from benchmark_q1_continuous_coverage import source_files, strict_source_digest
    source = Path(source).resolve()
    root = Path(root).resolve()
    plan = json.loads((source / 'plan.json').read_text())
    state = json.loads((source / 'status.json').read_text())
    if state['state'] != 'completed_with_failures' or state.get('finished_pairs') != len(plan['jobs']):
        raise ValueError('retry requires a finished queue with failed pairs')
    validate_benchmarks(plan['benchmarks'])
    jobs = []
    for job in plan['jobs']:
        old = json.loads((source / job['model'] / job['benchmark'] / 'state.json').read_text())
        if old['state'] == 'failed':
            jobs.append(dict(job))
        elif old['state'] != 'complete':
            raise ValueError('refuse retry while a source job is not terminal')
    if not jobs:
        raise ValueError('no failed pairs to retry')
    # A retry may change only its orchestration code, not the target model or
    # CUDA computation. Compare the archived serving files, without extracting.
    with tarfile.open(source / 'source.tar.gz', 'r:gz') as archive:
        recorded = {member.name for member in archive.getmembers()
            if member.isfile() and member.name.startswith('sglang_recurrent/')}
        current = {str(p.relative_to(REPO)) for p in source_files()
            if str(p.relative_to(REPO)).startswith('sglang_recurrent/')}
        if recorded != current:
            raise ValueError('serving source file set changed; cannot label this a matched retry')
        for name in sorted(recorded):
            if archive.extractfile(name).read() != (REPO / name).read_bytes():
                raise ValueError(f'serving source changed since the original run: {name}')
    root.mkdir(parents=True, exist_ok=False)
    frozen_cost = root / 'olmo_frozen_cost_profile.json'
    shutil.copy2(source / 'olmo_frozen_cost_profile.json', frozen_cost)
    if hashlib.sha256(frozen_cost.read_bytes()).hexdigest() != plan['profile_file_sha256']:
        raise ValueError('original cost profile digest mismatch')
    selected_models = [name for name in plan['models'] if any(j['model'] == name for j in jobs)]
    plan['configs'] = {name: config for name, config in plan['configs'].items() if name in selected_models}
    for config in plan['configs'].values():
        for arm in config['arms']:
            if 'LOOPSPEC_RAVEN_TREE_COST_PROFILE' in arm['env']:
                arm['env']['LOOPSPEC_RAVEN_TREE_COST_PROFILE'] = str(frozen_cost)
    for job in jobs:
        old = source / job['model'] / job['benchmark']
        new = root / job['model'] / job['benchmark']
        new.mkdir(parents=True)
        manifest = json.loads((old / 'manifest.json').read_text())
        if manifest['source_digest'] != source_digest():
            raise ValueError('model/runner source changed; cannot label this a matched retry')
        manifest.update(config=plan['configs'][job['model']], retry_of=str(old),
            retry_policy='full same-input pair; no partial request/cache resumption')
        write_json(new / 'manifest.json', manifest)
        stem = 'ouro' if manifest['config']['family'] == 'ouro' else 'raven'
        shutil.copy2(old / f'{stem}_prompts.json', new / f'{stem}_prompts.json')
    with tarfile.open(root / 'source.tar.gz', 'w:gz') as archive:
        for path in source_files():
            archive.add(path, arcname=path.relative_to(REPO))
    plan.update(prepared_at=datetime.now(timezone.utc).isoformat(), models=selected_models,
        jobs=jobs, strict_source_digest=strict_source_digest(), retry_of=str(source),
        retry_policy='full pairs with original inputs/settings; source results untouched')
    # Freeze an executable copy too: unrelated upcoming sampling work must not
    # change the retry's imports or fail its between-arm source guards.
    runtime = root / 'runtime'
    runtime.mkdir()
    for folder in ('sglang_recurrent', 'scripts', 'configs', 'evaluations'):
        shutil.copytree(REPO / folder, runtime / folder,
            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for folder in ('models', '.venv', 'results'):
        (runtime / folder).symlink_to(REPO / folder, target_is_directory=True)
    # load_echo_automaton resolves ECHO beside the runtime's repository root.
    # Keep its already-built Python extension available without copying models.
    (root / 'ECHO').symlink_to(REPO.parent / 'ECHO', target_is_directory=True)
    plan['runtime_path'] = str(runtime)
    write_json(root / 'plan.json', plan)
    print(json.dumps(dict(retry_of=str(source), root=str(root), jobs=jobs,
        total_requests=sum(j['requests'] for j in jobs) * 2)), flush=True)


def report_pair(root, job, gpu, results, statuses):
    from benchmark_raven_long_repair import quality
    from run_raven_parity_short import first_difference
    baseline = {r['prompt_id']:r for r in results.get('loopspec_original', [])}
    fusion = {r['prompt_id']:r for r in results.get('fusion_best', [])}
    config = json.loads((root / 'plan.json').read_text())['configs'][job['model']]
    K = config['arms'][0]['K']
    indexed, clean, comparisons = {}, [], []
    for pid, native in baseline.items():
        candidate = fusion.get(pid)
        item = dict(prompt_id=pid, same_input=candidate is not None and
            native['prompt_token_ids'] == candidate['prompt_token_ids'],
            first_difference=first_difference(native['output_ids'], candidate['output_ids']) if candidate else None,
            fusion_present=candidate is not None)
        item['ids_exact'] = item['same_input'] and item['first_difference'] is None
        comparisons.append(item)
        if item['ids_exact']:
            indexed[pid] = candidate
        if candidate and quality(native['output_ids'], eos_ids=[], min_periodic_tokens=64)['repetition_eligible']:
            clean.append(pid)
    sums = {name: totals(rows, K) for name, rows in results.items()}
    complete = len(baseline) == len(fusion) == job['requests'] and all(
        status.get('state') == 'complete' and status.get('records_complete') for status in statuses)
    pair = dict(job, gpu=gpu, complete=complete, arms=sums, comparisons=comparisons,
        all_ids_exact=complete and all(r['ids_exact'] for r in comparisons),
        matched_ids=list(indexed), baseline_nonperiodic_ids=clean,
        same_prompt_speedup=sums['fusion_best']['tok_s'] / sums['loopspec_original']['tok_s']
            if complete and sums['loopspec_original']['tok_s'] and sums['fusion_best']['tok_s'] else None,
        strict_matched={name:totals([r for r in rows if r['prompt_id'] in indexed], K)
            for name, rows in results.items()},
        note='All samples are the main throughput result. Repetition/ID subsets are diagnostics, not accuracy.')
    sampling = json.loads((root / 'plan.json').read_text()).get('sampling')
    if sampling:
        pair.update(sampling=sampling, id_parity_is_correctness_criterion=False,
            note='Stochastic outputs need not share IDs. All selected samples are the throughput result; '
                 'distribution tests are separate, not inferred from same-seed output parity.')
    directory = root / job['model'] / job['benchmark']
    write_json(directory / 'comparison.json', pair)
    for name, rows in results.items():
        write_json(directory / (name + '_outputs.json'), rows)
        text = ''.join(f'=== sample {r["prompt_id"]}; finish={r["finish_reason"]} ===\n{r["text"]}\n\n' for r in rows)
        (directory / (name + '_outputs.txt')).write_text(text)
    return pair


def run(root):
    from benchmark_chat_exploration import build_command, run_one
    from benchmark_q1_continuous_coverage import assert_frozen
    from run_q1_coverage_when_idle import assert_gpu_idle
    plan = json.loads((root / 'plan.json').read_text())
    benchmarks = validate_benchmarks(plan['benchmarks'])
    assert_frozen(plan['strict_source_digest'])
    if plan['gpus'] != list(ALLOWED_GPUS) or plan['arms'] != ['loopspec_original','fusion_best']:
        raise ValueError('unexpected authorized GPUs/arms in plan')
    queue = Queue()
    for job in plan['jobs']:
        queue.put(job)
    lock, finished = threading.Lock(), []
    write_json(root / 'status.json', dict(state='running', pid=os.getpid(), total_pairs=queue.qsize()))

    def worker(gpu):
        # Coordinate only our own jobs; never stop an unrelated GPU process.
        with (REPO / 'results' / f'.benchmark_gpu{gpu}.lock').open('a') as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | (
                0 if plan.get('wait_for_owned_gpu_jobs', False) else fcntl.LOCK_NB))
            while True:
                try:
                    job = queue.get_nowait()
                except Empty:
                    break
                path = root / job['model'] / job['benchmark']
                results, statuses = {}, []
                try:
                    assert_frozen(plan['strict_source_digest'])
                    write_json(path / 'state.json', dict(job, gpu=gpu, state='running'))
                    config = plan['configs'][job['model']]
                    arm_order = config['arms'] if (MODELS.index(job['model']) + benchmarks.index(job['benchmark'])) % 2 \
                        else list(reversed(config['arms']))
                    for spec in arm_order:
                        assert_gpu_idle(gpu, allowed_gpus=ALLOWED_GPUS)
                        assert_frozen(plan['strict_source_digest'])
                        # Reuse the validated runner, with a deadline covering
                        # the full task rather than its old short-test 25 minutes.
                        status, records = run_one(path, gpu, config['family'], spec,
                            'benchmark', 1, None, 1024)
                        statuses.append(status)
                        results[spec['name']] = records
                        if status['state'] != 'complete' or not status['records_complete']:
                            raise RuntimeError(f'incomplete arm: {spec["name"]}; inspect runner/server log')
                    assert_frozen(plan['strict_source_digest'])
                    pair = report_pair(root, job, gpu, results, statuses)
                    write_json(path / 'state.json', dict(job, gpu=gpu, state='complete'))
                except Exception as error:
                    pair = dict(job, gpu=gpu, complete=False, error=str(error), traceback=traceback.format_exc())
                    write_json(path / 'state.json', dict(pair, state='failed'))
                    print(json.dumps(pair, ensure_ascii=False), flush=True)
                with lock:
                    finished.append(pair)
                    write_json(root / 'summary.json', finished)
                    write_json(root / 'status.json', dict(state='running', pid=os.getpid(),
                        total_pairs=len(plan['jobs']), finished_pairs=len(finished),
                        failed_pairs=sum(not p['complete'] for p in finished)))
                queue.task_done()
        write_json(root / f'gpu{gpu}_done.json', dict(gpu=gpu, finished_at=datetime.now(timezone.utc).isoformat()))

    import benchmark_chat_exploration as shared
    original_builder = build_command
    def long_command(*args, **kwargs):
        command, env, mode, cases = original_builder(*args, **kwargs)
        command[command.index('--server-timeout') + 1] = '36000'
        command[command.index('--request-timeout') + 1] = '300'
        return command, env, mode, cases
    shared.build_command = long_command
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(worker, gpu) for gpu in ALLOWED_GPUS]
        for future in futures:
            future.result()
    write_json(root / 'status.json', dict(state='complete' if all(p['complete'] for p in finished) else 'completed_with_failures',
        pid=os.getpid(), total_pairs=len(plan['jobs']), finished_pairs=len(finished),
        failed_pairs=sum(not p['complete'] for p in finished)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--sample-limit', type=int, default=128)
    parser.add_argument('--benchmarks', nargs='+', choices=SUPPORTED_BENCHMARKS, default=BENCHMARKS)
    parser.add_argument('--data-cache', type=Path, default=DATA_CACHE)
    parser.add_argument('--retry-from', type=Path,
        help='prepare full-pair retries for failures in a completed earlier queue')
    parser.add_argument('--sampling-from', type=Path, nargs='+',
        help='prepare T1 eight-model five-task queue from original frozen manifests')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.sampling_from:
        if args.prepare or args.launch or args.retry_from:
            parser.error('sampling preparation and launch must be separate')
        prepare_stochastic(root, args.sampling_from)
    elif args.retry_from:
        if args.prepare or args.launch:
            parser.error('retry preparation and launch must be separate invocations')
        prepare_retry(root, args.retry_from)
    elif args.prepare:
        if args.launch:
            parser.error('prepare and launch must be separate invocations')
        prepare(root, args.sample_limit, args.benchmarks, args.data_cache)
    elif args.launch:
        if not (root / 'plan.json').is_file() or (root / 'launcher.json').exists():
            raise ValueError('launch requires a prepared, never-launched output directory')
        from benchmark_q1_continuous_coverage import assert_frozen
        plan = json.loads((root / 'plan.json').read_text())
        assert_frozen(plan['strict_source_digest'])
        environment = {k:v for k,v in os.environ.items()
            if k.lower() not in ('http_proxy','https_proxy','all_proxy') and not k.startswith('LOOPSPEC_')}
        environment.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
            TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
            NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost', PYTHONPATH=str(REPO))
        environment.pop('CUDA_VISIBLE_DEVICES', None)
        with (root / 'coordinator.log').open('x') as log, open(os.devnull) as input_stream:
            process = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), '--root', str(root)],
                cwd=REPO, env=environment, stdout=log, stderr=subprocess.STDOUT,
                stdin=input_stream, start_new_session=True)
        data = dict(pid=process.pid, root=str(root), gpus=list(ALLOWED_GPUS),
            launched_at=datetime.now(timezone.utc).isoformat())
        write_json(root / 'launcher.json', data)
        print(json.dumps(data), flush=True)
    else:
        run(root)


if __name__ == '__main__':
    main()

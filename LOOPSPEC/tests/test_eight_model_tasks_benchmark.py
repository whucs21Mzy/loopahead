"""CPU contract checks for the real-task eight-model throughput queue."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
import benchmark_eight_model_tasks as bench


def test_task_families_exclude_aime_and_do_not_double_count_variants():
    assert bench.BENCHMARKS == ('humaneval-plus', 'mbpp-plus', 'math500')
    assert len(bench.MODELS) == len(set(bench.MODELS)) == 8
    assert bench.ALLOWED_GPUS == (7, 8, 9)


def test_selection_is_reproducible_and_never_duplicates_or_discards_small_sets():
    assert bench.sample_ids(30, 128, 1234) == list(range(30))
    first = bench.sample_ids(500, 128, 1234)
    assert first == bench.sample_ids(500, 128, 1234)
    assert len(first) == len(set(first)) == 128
    assert first != bench.sample_ids(500, 128, 1235)


def test_explicit_task_selection_preserves_original_defaults_and_excludes_aime():
    assert bench.validate_benchmarks(bench.BENCHMARKS) == bench.BENCHMARKS
    assert bench.validate_benchmarks(['bbh', 'gsm8k-cot']) == ('bbh', 'gsm8k-cot')
    for invalid in ([], ['aime24'], ['bbh', 'bbh']):
        with pytest.raises(ValueError):
            bench.validate_benchmarks(invalid)


def test_bbh_sample_covers_all_27_tasks_with_balanced_unique_reproducible_ids():
    counts = {f'task_{i:02d}': 250 for i in range(27)}
    selected = bench.stratified_sample_ids(counts, 128, 1234)
    assert selected == bench.stratified_sample_ids(dict(reversed(list(counts.items()))), 128, 1234)
    assert sum(map(len, selected.values())) == 128
    assert set(selected) == set(counts)
    assert set(map(len, selected.values())) == {4, 5}
    assert selected != bench.stratified_sample_ids(counts, 128, 1235)
    for name, indices in selected.items():
        assert len(indices) == len(set(indices))
        assert all(0 <= index < counts[name] for index in indices)


def test_bbh_sampling_redistributes_small_strata_and_caps_at_available_documents():
    selected = bench.stratified_sample_ids({'a': 1, 'b': 10, 'c': 10}, 10, 1234)
    assert selected['a'] == [0]
    assert sum(map(len, selected.values())) == 10
    assert bench.stratified_sample_ids({'a': 1, 'b': 2}, 99, 1234) == {'a': [0], 'b': [0, 1]}
    for counts, limit in (({}, 128), ({'a': 0}, 128), ({'a': 10, 'b': 10}, 1)):
        with pytest.raises(ValueError):
            bench.stratified_sample_ids(counts, limit, 1234)


def test_reasoning_tasks_keep_loopspec_three_shot_prompts_and_stops_with_local_data(monkeypatch, tmp_path):
    import lm_eval.api.task
    configs = []

    def fake_task(config):
        configs.append(config)
        return SimpleNamespace(config=SimpleNamespace(**config), set_fewshot_seed=lambda seed: None)

    monkeypatch.setattr(lm_eval.api.task, 'ConfigurableTask', fake_task)
    # Only file-existence validation is bypassed; the installed task YAML and
    # BBH group are loaded normally, without any dataset/model/GPU execution.
    monkeypatch.setattr(Path, 'is_file', lambda path: True)
    tasks = bench.task_objects(('bbh', 'gsm8k-cot'), tmp_path)
    assert len(tasks['bbh']) == 27
    assert len(configs) == 28
    gsm = tasks['gsm8k-cot'].config
    assert gsm.num_fewshot == 3
    assert gsm.dataset_path == 'arrow'
    assert gsm.dataset_name is None
    assert gsm.generation_kwargs['until'] == ['Q:', '</s>', '<|im_end|>']
    for name, task in tasks['bbh'].items():
        cfg = task.config
        assert cfg.num_fewshot == 3
        assert cfg.dataset_path == 'parquet'
        assert cfg.dataset_name is None
        assert cfg.generation_kwargs['until'] == ['</s>', 'Q', '\n\n']
        assert len(cfg.fewshot_config['samples']) == 3
        assert cfg.dataset_kwargs['data_files']['test'] == str(tmp_path / 'bbh' / name / 'test-00000-of-00001.parquet')
        assert cfg.dataset_kwargs['cache_dir'] == str(tmp_path / 'datasets')


def test_left_truncation_matches_loopspec_lm_eval_total_capacity_convention():
    ids, removed = bench.clipped_ids(list(range(1400)))
    assert removed == 377
    assert ids == list(range(377, 1400))
    assert len(ids) + 1024 == 2047
    assert bench.clipped_ids([1, 2, 3]) == ([1, 2, 3], 0)
    with pytest.raises(ValueError):
        bench.clipped_ids([1], cap=2048)


@pytest.mark.parametrize('name', bench.MODELS)
def test_only_real_native_loopspec_and_model_best_fusion_keep_full_target(name, tmp_path):
    selection = bench.model_arms(name, tmp_path / 'cost.json')
    native, fusion = selection['arms']
    assert native['arm'] == 'loopspec'
    assert native['mode'] == 'native'
    assert native['name'] == 'loopspec_original'
    assert fusion['arm'] == 'fusion' and fusion['mode'] == 'online8'
    assert fusion['name'] == 'fusion_best'
    assert native['K'] == fusion['K'] == (4 if name.startswith('Recurrent-OLMo') else 1 if name.startswith('Ouro') else 8)
    assert native['second'] == fusion['second'] == (2 if name.startswith('Ouro') else 16)
    assert native['context_length'] == fusion['context_length'] == 2048
    assert native['mem_fraction_static'] == fusion['mem_fraction_static']
    assert fusion['nodes'] == 8 and fusion['depth'] == 6
    assert fusion['gate'] == (3 if name.startswith('Recurrent-OLMo') else 2)
    if name == 'Ouro-1.4B-Thinking':
        assert fusion['env']['LOOPSPEC_OURO_NORM_FUSION'] == 'both'
        assert fusion['env']['LOOPSPEC_OURO_PROJECTION_KERNEL'] == 'off'
    elif name.startswith('Ouro'):
        assert fusion['env']['LOOPSPEC_OURO_NORM_FUSION'] == 'both'
        assert fusion['env']['LOOPSPEC_OURO_PROJECTION_KERNEL'] == 'qkv'
    if name.startswith('Ouro'):
        assert native['env']['LOOPSPEC_OURO_FUSED_SILU'] == '0'
        assert native['env']['LOOPSPEC_OURO_FUSED_ROPE_KV'] == '0'
        assert native['env']['LOOPSPEC_OURO_NORM_FUSION'] == 'off'
    if name in ('Raven-Llama-3.2', 'Recurrent-TinyLlama-3T-train-recurrence-32'):
        assert fusion['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR'] == 'off'
    if name.startswith('Recurrent-OLMo'):
        assert fusion['env']['LOOPSPEC_RAVEN_TREE_COST_ADMISSION'] == 'net'


def test_task_stop_strings_are_forwarded_to_the_existing_request_runner():
    source = (REPO / 'scripts/benchmark_q1_tree_memory.py').read_text()
    assert 'manifest_rows[prompt_id].get("until")' in source
    assert 'payload["sampling_params"]["stop"] = until' in source


def test_probe_and_generated_code_evaluation_never_enable_in_throughput_source():
    source = Path(bench.__file__).read_text()
    assert "cfg['unsafe_code'] = False" in source
    assert "cfg['metric_list'] = [dict(metric='exact_match'" in source
    assert 'HF_ALLOW_CODE_EVAL' not in source
    assert 'only our own jobs' in source
    assert 'assert_frozen' in source and 'assert_gpu_idle' in source

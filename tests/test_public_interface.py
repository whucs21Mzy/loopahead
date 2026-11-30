import json

import pytest

from loopahead.benchmark import load_inputs, read_metrics, summarize
from loopahead.config import load_profile, profiles
from loopahead.engine.draft_tree import DraftTree, load_automaton


@pytest.mark.parametrize('name', list(profiles()))
def test_released_profiles_preserve_full_recurrence_and_names(name):
    profile = load_profile(name)
    assert profile.recurrence == (4 if name.startswith('ouro') else 32)
    assert profile.step_size < profile.recurrence
    assert all(k.startswith('LOOPAHEAD_') for k in profile.environment)
    assert all('/data/' not in v for v in profile.environment.values())


@pytest.mark.parametrize('override', [dict(step_size=3), dict(second_depth=3),
                                     dict(tree_nodes=2), dict(reserve=16)])
def test_invalid_schedule_or_tree_override_is_rejected(override):
    with pytest.raises(ValueError):
        load_profile('raven-llama').override(**override)


def test_profile_resolves_bundled_calibration_and_keeps_explicit_kernel_choice(monkeypatch):
    from pathlib import Path
    import os
    monkeypatch.setattr(os, 'environ', dict(os.environ))
    monkeypatch.setenv('LOOPAHEAD_RAVEN_TREE_COST_ADMISSION', 'off')
    monkeypatch.delenv('LOOPAHEAD_RAVEN_TREE_COST_PROFILE', raising=False)
    load_profile('olmo').apply_environment()
    assert os.environ['LOOPAHEAD_RAVEN_TREE_COST_ADMISSION'] == 'off'
    assert Path(os.environ['LOOPAHEAD_RAVEN_TREE_COST_PROFILE']).is_file()


@pytest.mark.parametrize('profile,config,deterministic', [
    ('raven-llama', dict(model_type='huginn_raven', mean_recurrence=32), True),
    ('ouro-2.6b', dict(model_type='ouro', total_ut_steps=4), False),
])
def test_server_launch_preserves_the_released_numeric_policy(profile, config, deterministic, monkeypatch):
    import os
    from types import SimpleNamespace
    from transformers import PreTrainedConfig
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.entrypoints import http_server
    from loopahead.cli import main

    launched = []
    monkeypatch.setattr(os, 'environ', dict(os.environ))
    monkeypatch.setattr(PreTrainedConfig, 'get_config_dict', lambda *a, **k: (config, {}))
    monkeypatch.setattr(ServerArgs, 'from_cli_args', lambda args: SimpleNamespace(**vars(args)))
    monkeypatch.setattr('loopahead.integrations.sglang.install_sglang_config_compatibility', lambda name: name)
    monkeypatch.setattr(http_server, 'launch_server', lambda args, **hooks: launched.append(args))
    main(['--model-path', '/checkpoint', '--profile', profile, '--method', 'ar'])
    assert len(launched) == 1
    assert launched[0].enable_deterministic_inference is deterministic


def test_bundled_automaton_is_importable_and_rolls_back_cursor():
    automaton = load_automaton()(100)
    automaton.init_logits(64, 8)
    automaton.insert([1, 2, 3, 4])
    automaton.build()
    results = []
    for _ in range(2):
        automaton.reset_to_root()
        automaton.trans_tokens([1])
        tree = DraftTree.from_buffer(automaton.retrieve(2, 8, False), 2)
        assert any(tuple(tree.tokens[i] for i in path)[:3] == (2, 3, 4) for path in tree.paths)
        results.append(tree)
    assert results[0] == results[1]


def test_calibration_is_relocatable_but_keeps_model_and_gpu_identity_checks():
    from pathlib import Path
    from loopahead.engine.tree_cost_admission import TreeCostAdmission
    import loopahead
    path = Path(loopahead.__file__).parent / 'calibration/olmo-3090.json'
    profile = json.loads(path.read_text())
    identity = dict(profile['identity'], model_path='/relocated/checkpoint')
    gate = TreeCostAdmission(profile, identity=identity, stages=32, step_size=4)
    assert gate.table
    with pytest.raises(ValueError, match='gpu'):
        TreeCostAdmission(profile, identity=dict(identity, gpu='different'), stages=32, step_size=4)


def test_input_manifest_keeps_exact_tokens_and_task_stops(tmp_path):
    rows = [dict(prompt_id=7, input_ids=[1, 3, 5], eos_token_ids=[2], until=['\n```'])]
    path = tmp_path / 'inputs.jsonl'
    path.write_text('\n'.join(json.dumps(x) for x in rows)+'\n')
    assert load_inputs(path) == rows
    path.write_text(json.dumps(rows+rows))
    with pytest.raises(ValueError, match='unique'):
        load_inputs(path)


def test_decode_rate_and_gamma_pool_actual_tokens_not_per_request_rates():
    records = [
        dict(completion_tokens=10, metrics=dict(decode_tokens=9, decode_seconds=1,
                                               pipeline_cycles=4, pipeline_stages=4)),
        dict(completion_tokens=100, metrics=dict(decode_tokens=99, decode_seconds=9,
                                                pipeline_cycles=36, pipeline_stages=4)),
        dict(completion_tokens=1, metrics=dict(decode_tokens=0, decode_seconds=0)),
    ]
    result = summarize(records)
    assert result['decode_tok_s'] == pytest.approx(10.8)
    assert result['gamma_cycle'] == pytest.approx(10.8)
    assert result['mean_output_tokens'] == 37
    records[1]['metrics']['pipeline_stages'] = 8
    with pytest.raises(ValueError, match='one recurrent schedule'):
        summarize(records)


def test_metric_reader_correlates_server_log_by_request_identity(tmp_path):
    path = tmp_path / 'server.log'
    target = dict(request_id='wanted', decode_tokens=3, decode_seconds=0.5)
    path.write_text('startup\ngeneration_metrics '+json.dumps(dict(target, request_id='other'))
                    +'\ngeneration_metrics '+json.dumps(target)+'\n')
    assert read_metrics(path, 'wanted', timeout=0) == target


def test_benchmark_replays_fixed_inputs_with_normal_eos_and_records_server_timing(tmp_path, monkeypatch):
    import io
    from loopahead.benchmark import main

    inputs, log, output = tmp_path/'inputs.json', tmp_path/'server.log', tmp_path/'result'
    inputs.write_text(json.dumps([dict(input_ids=[1, 8], until=['END'], eos_token_ids=[2])]))
    log.touch()

    def generate(request, timeout):
        payload = json.loads(request.data)
        assert payload['input_ids'] == [1, 8]
        assert payload['sampling_params'] == dict(max_new_tokens=1024, temperature=0,
                                                  sampling_seed=1234, ignore_eos=False,
                                                  stop=['END'], stop_token_ids=[2])
        metrics = dict(request_id=payload['rid'], decode_tokens=2, decode_seconds=.25,
                       pipeline_cycles=2, pipeline_stages=4)
        log.write_text('generation_metrics '+json.dumps(metrics)+'\n')
        response = dict(text='answer', output_ids=[9, 10, 2], prompt_token_ids=[1, 8],
                        meta_info=dict(id=payload['rid'], completion_tokens=3,
                                       finish_reason=dict(type='stop', matched=2)))
        return io.BytesIO(json.dumps(response).encode())

    monkeypatch.setattr('loopahead.benchmark.urlopen', generate)
    main(['--inputs', str(inputs), '--server-log', str(log), '--output', str(output)])
    result = json.loads((output/'summary.json').read_text())
    saved = json.loads((output/'requests.jsonl').read_text())
    assert result['decode_tok_s'] == 8 and result['gamma_cycle'] == 4
    assert saved['output_ids'] == [9, 10, 2]
    assert saved['finish_reason'] == dict(type='stop', matched=2)

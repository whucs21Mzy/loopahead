from sglang_recurrent.loopspec.raven_cost_profile import raven_cost_schedule
from sglang_recurrent.loopspec.pipeline import PipelineSchedule
import pytest
import importlib.util
import json
from pathlib import Path


def test_measured_profiles_and_arbitrary_target_depths():
    assert raven_cost_schedule(32, 'wide') == (1, 16)
    assert raven_cost_schedule(32, 'short') == (2, 8)
    for stages in (2, 3, 4, 6, 8, 10, 16, 17, 32, 48, 64):
        for profile in ('wide', 'short'):
            stride, depth = raven_cost_schedule(stages, profile)
            schedule = PipelineSchedule(stages, stride,
                depth // stride if depth is not None else None)
            assert schedule.stages == stages
            assert depth is None or stride < depth < stages


def test_reject_invalid_profile():
    with pytest.raises(ValueError):
        raven_cost_schedule(1, 'wide')
    with pytest.raises(ValueError):
        raven_cost_schedule(32, 'automatic')


def test_launcher_preserves_target_and_protects_full_pipeline(tmp_path):
    path = Path(__file__).resolve().parents[1] / 'scripts/serve_raven_cost_pipeline.py'
    spec = importlib.util.spec_from_file_location('raven_serve_cost_test', path)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    for stages in (2, 4, 17, 32, 64):
        (tmp_path / 'config.json').write_text(json.dumps(
            dict(model_type='huginn_raven', mean_recurrence=stages)))
        command, settings, target = launcher.launch_configuration(tmp_path, 6, 'wide', 30000)
        assert target == stages
        assert command[command.index('--first') + 1] == '1'
        if stages > 2:
            assert command[command.index('--second') + 1] == str(max(2, stages // 2))
        else:
            assert '--second' not in command
        assert '--echo-q1-block-commit' in command
        assert '--disable-cuda-graph' not in command
        assert settings['LOOPSPEC_RAVEN_BLOCK_NET_CYCLE_PROBE_INTERVAL'] == '0'
        assert settings['CUDA_VISIBLE_DEVICES'] == '6'
    (tmp_path / 'config.json').write_text(json.dumps(dict(model_type='ouro')))
    with pytest.raises(ValueError):
        launcher.launch_configuration(tmp_path, 6, 'wide', 30000)

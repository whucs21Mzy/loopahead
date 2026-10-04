from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from benchmark_chat_exploration import build_command
from benchmark_raven_pipeline_depth import arms, schedule_info, speedup


@pytest.mark.parametrize('first,levels,bound', [(1,32,168),(2,16,52),(4,8,18),(8,4,7),(16,2,2)])
def test_schedule_absolute_q2_and_native_birth_capacity(first, levels, bound, tmp_path):
    info = schedule_info(first)
    assert info['total_loops'] == 32 and info['pipeline_levels'] == levels
    assert info['q1_loop'] == first and info['native_lane_bound'] == bound
    assert info['q2_loop'] == (16 if first < 16 else None)
    specs = arms(first)
    control, kernels, fusion = specs
    assert {s['K'] for s in specs} == {first}
    assert control['arm'] == kernels['arm'] == 'loopspec'
    assert fusion['nodes'] == 8 and fusion['depth'] == 6 and fusion['gate'] == 2
    assert int(fusion['env']['LOOPSPEC_RAVEN_ORDINARY_CAUSAL_ROWS']) >= bound
    assert fusion['env']['LOOPSPEC_Q1_TREE_ROOT_GRAFT'] == 'off'
    assert kernels['env']['LOOPSPEC_RAVEN_FUSED_RMS'] == fusion['env']['LOOPSPEC_RAVEN_FUSED_RMS'] == '1'
    if first == 1:
        for spec in specs:
            for flag in ('LOOPSPEC_RAVEN_ORDINARY_CORE_K', 'LOOPSPEC_RAVEN_ORDINARY_K_CARRY',
                         'LOOPSPEC_RAVEN_JOINT_Q1_K_CAPTURE', 'LOOPSPEC_RAVEN_JOINT_Q1_K'):
                assert spec['env'][flag] == '0'
        assert fusion['env']['LOOPSPEC_RAVEN_JOINT_Q1_CORE'] == 'joined'
        assert fusion['env']['LOOPSPEC_RAVEN_JOINT_Q1_POST'] == '1'
    else:
        assert kernels['env']['LOOPSPEC_RAVEN_ORDINARY_CORE_K'] == '1'
        assert fusion['env']['LOOPSPEC_RAVEN_JOINT_Q1_K'] == '1'
    # Test actual command construction: q2 uses absolute depth, and q1-only
    # applies to native AND fusion in the valid two-level boundary case.
    (tmp_path / 'raven_prompts.json').write_text('[{"eos_token_ids":[65505]}]')
    for spec in specs:
        command, env, _, _ = build_command(tmp_path, tmp_path / spec['name'], 0,
            'raven_pipeline_depth', spec, rounds=1, ids=[0], cap=384)
        assert command[command.index('--first') + 1] == str(first)
        assert command[command.index('--second') + 1] == '16'
        assert ('--q1-only' in command) == (first == 16)
        assert command[command.index('--mem-fraction-static') + 1] == '0.6'
        if spec['arm'] == 'fusion':
            assert env['LOOPSPEC_RAVEN_ORDINARY_CAUSAL_ROWS'] == str(max(64, bound))


@pytest.mark.parametrize('first', [0,3,5,32])
def test_invalid_steps_rejected_before_gpu_use(first):
    with pytest.raises(ValueError):
        schedule_info(first)


@pytest.mark.parametrize('rate,eligible,timing', [(None,False,False),(0,True,True),
                                               (12,False,True),(12,True,False)])
def test_failed_arm_never_reports_speedup(rate, eligible, timing):
    failed = dict(tok_s=rate, eligible=eligible, timing_eligible=timing)
    valid = dict(tok_s=10, eligible=True, timing_eligible=True)
    assert speedup(failed, valid) is None
    assert speedup(valid, failed) is None
    assert speedup(valid, None) is None


def test_valid_arm_speedup():
    assert speedup(dict(tok_s=12,eligible=True,timing_eligible=True),
                   dict(tok_s=10,eligible=True,timing_eligible=True)) == 1.2

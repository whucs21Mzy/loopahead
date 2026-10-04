from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from benchmark_ordinary_repair import arms, FLAG, summarize
from benchmark_chat_exploration import build_command


def test_fourlevel_repairs_preserve_tree_schedule_kernels_and_normal_eos(tmp_path):
    specs = arms()
    kernel, control, shadow, one, four, gated = specs
    assert kernel['arm'] == 'loopspec'
    assert control['env'][FLAG] == 'off' and shadow['env'][FLAG] == 'shadow'
    assert one['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_LEAVES'] == '1'
    assert four['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_LEAVES'] == '4'
    assert gated['env'][FLAG] == 'top2_q2_gate'
    (tmp_path / 'raven_prompts.json').write_text('[{"eos_token_ids":[65505]}]')
    for spec in specs:
        assert spec['K'] == 8 and spec['schedule']['pipeline_levels'] == 4
        assert spec['schedule']['total_loops'] == 32 and spec['schedule']['q2_loop'] == 16
        assert spec['env']['LOOPSPEC_RAVEN_FUSED_RMS'] == '1'
        assert spec['env']['LOOPSPEC_RAVEN_ORDINARY_CORE_K'] == '1'
        if spec['arm'] == 'fusion':
            assert (spec['nodes'], spec['depth'], spec['gate'], spec['warmup']) == (8,6,2,32)
            assert spec['updates'] == 'q1'
            assert spec['env']['LOOPSPEC_RAVEN_JOINT_Q1_CORE'] == 'joined'
            assert spec['env']['LOOPSPEC_Q1_TREE_BONUS_PROBE'] == '0'
        command, env, _, _ = build_command(tmp_path, tmp_path / spec['name'], 0,
            'raven_pipeline_depth', spec, rounds=1, ids=[0], cap=384)
        assert '--ignore-eos' not in command
        assert command[command.index('--first')+1] == '8'
        assert command[command.index('--second')+1] == '16'
        if spec['arm'] == 'fusion':
            assert env[FLAG] == spec['env'][FLAG]


def test_required_counter_export_and_nonzero_activation(monkeypatch):
    import benchmark_ordinary_repair as benchmark
    monkeypatch.setattr(benchmark, 'depth_summary', lambda *a, **kw:
        dict(eligible=True, timing_eligible=True, notes=[]))
    spec = arms()[-1]
    for metrics, valid in (
        ({}, False),
        ({'ordinary_repair_unsettled':0}, False),
        ({'ordinary_repair_unsettled':1, 'ordinary_repair_births':1,
          'ordinary_repair_final_used':1}, False),
        ({'ordinary_repair_unsettled':0, 'ordinary_repair_births':2,
          'ordinary_repair_final_used':1}, False),
        ({'ordinary_repair_unsettled':0, 'ordinary_repair_births':2,
          'ordinary_repair_final_used':1, 'ordinary_repair_pruned_or_unconsumed':1}, True)):
        report = summarize({'spec':spec}, [{'metrics':metrics}], None, cap=384)
        assert report['eligible'] is valid


def test_repair_metrics_exported_by_server_without_losing_standard_fields():
    from types import SimpleNamespace as NS
    import json
    from sglang_recurrent.server.metrics import log_decode_metrics
    logged = []
    logger = NS(info=lambda fmt, payload: logged.append(fmt % payload))
    stats = dict(pipeline_cycles=4, pre_rows=1, recurrent_rows=32, post_rows=3,
        verified_proposals=1, first_rejections=0, second_verifications=0,
        second_acceptances=0, second_rejections=0, ordinary_repair_births=2,
        ordinary_repair_q2_reused=1, ordinary_repair_unsettled=0)
    log_decode_metrics(logger, 1, 0.5, stats)
    metrics = json.loads(logged[0].split('generation_metrics ',1)[1])
    assert metrics['ordinary_repair_births'] == 2
    assert metrics['ordinary_repair_q2_reused'] == 1
    assert metrics['ordinary_repair_unsettled'] == 0
    assert metrics['recurrent_rows'] == 32


def test_finalizer_uses_real_prompt_ids_and_marks_missing_counter_archives(tmp_path, monkeypatch):
    import json
    import benchmark_ordinary_repair as benchmark
    monkeypatch.setattr(benchmark, 'depth_finalize', lambda root: None)
    control, repair = arms()[1], arms()[-1]
    reports = [dict(name=s['name'], spec=s, eligible=True, timing_eligible=True,
        tok_s=20, work={}, repair={}) for s in (control, repair)]
    records = [dict(arm=s['name'], round=0, prompt_id=2, prompt_token_ids=[1,2],
        output_ids=[3,4], metrics={}) for s in (control, repair)]
    (tmp_path / 'summary.json').write_text(json.dumps(reports))
    (tmp_path / 'model_outputs.json').write_text(json.dumps(records))
    benchmark.finalize(tmp_path)
    result = json.loads((tmp_path / 'ordinary_repair_summary.json').read_text())['arms'][-1]
    assert result['control_id_pairs'][0]['same'] is True
    assert result['counters_complete'] is False
    assert result['eligible'] is False and result['speedup_vs_fusion'] is None

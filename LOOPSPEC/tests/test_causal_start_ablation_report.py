import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    report = importlib.import_module('summarize_raven_causal_start')
    for arm, mode in zip(report.ARMS, report.MODES, strict=True):
        path = tmp_path / arm / mode
        path.mkdir(parents=True)
        config = {key: 1 for key in report.FIXED_KEYS}
        config.update(modes=[mode], raven_ordinary_causal_wide=arm != 'off',
                      raven_ordinary_causal_start='always' if arm.startswith('always') else 'block')
        (tmp_path / arm / 'run_config.json').write_text(json.dumps(config))
        has_block = mode.endswith('commit')
        duration = 2 if arm == 'off' else 1
        row = dict(round=0, prompt_id=0, length=8, completion_tokens=8, output_ids=list(range(8)),
                   metrics=dict(decode_tokens=7, decode_seconds=duration, decode_tok_s=7 / duration,
                                pipeline_cycles=10, q1_block_calls=int(has_block)))
        row['metrics'].update(q1_block_commit_enabled=int(has_block), q1_block_prefix_calls=0,
            raven_block_target_core_rows=0, raven_block_target_core_launches=0,
            raven_block_target_post_rows=0, raven_block_snapshot_rows=0,
            raven_block_tail_attempts=0, raven_block_merged_tail_calls=0,
            raven_ordinary_causal_births=int(arm != 'off'))
        (path / 'requests.json').write_text(json.dumps([row]))
        (path / 'server.log').write_text(
            '[2026-10-01 16:00:00] server_args={}\n'
            '[2026-10-01 16:00:45] The server is fired up and ready to roll!\n')
    return report, tmp_path


def test_causal_start_report_validates_no_block_work_and_reports_decode_not_startup(experiment):
    module, directory = experiment
    result = module.build_report(directory)
    assert result['controls_valid']
    assert result['all_outputs_full_length_and_exact']
    assert not any(result['no_block_runtime_totals']['always'].values())
    assert result['startup_log_seconds_excluded_from_decode_tps']['always'] == 45
    assert result['lengths'][8]['always']['throughput_gain_vs_tree_pct'] == 100


@pytest.mark.parametrize('mutation', ['block_work', 'tree_budget', 'output_id'])
def test_causal_start_report_rejects_contaminated_controls_or_outputs(experiment, mutation):
    module, directory = experiment
    if mutation == 'tree_budget':
        path = directory / 'always' / 'run_config.json'
        config = json.loads(path.read_text())
        config['tree_depth'] = 7
        path.write_text(json.dumps(config))
    else:
        path = directory / 'always' / 'online16' / 'requests.json'
        rows = json.loads(path.read_text())
        if mutation == 'block_work':
            rows[0]['metrics']['raven_block_target_core_rows'] = 10
        else:
            rows[0]['output_ids'][-1] = 99
        path.write_text(json.dumps(rows))
    result = module.build_report(directory)
    if mutation == 'output_id':
        assert not result['all_outputs_full_length_and_exact']
        assert result['lengths'][8]['always']['mismatches'][0]['first_mismatch'] == 7
    else:
        assert not result['controls_valid']

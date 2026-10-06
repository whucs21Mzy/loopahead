import importlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
bench = importlib.import_module('benchmark_ouro_thinking_core')


@pytest.mark.parametrize('model', ['Ouro-1.4B-Thinking', 'Ouro-2.6B-Thinking'])
def test_core_arms_keep_full_model_and_draft_budget(model):
    rows = bench.specs(bench.run_family.__globals__['REPO'] / 'models' / model)
    assert rows[0]['name'] == 'loopspec_kernels'
    by_name = {r['name']: r for r in rows}
    for row in (row for row in rows if row['arm'] == 'fusion'):
        assert (row['K'], row['second'], row['nodes'], row['depth'], row['gate'], row['reserve']) == (1, 2, 8, 6, 2, 2)
        assert row['updates'] == 'q1'
        assert row['env']['LOOPSPEC_OURO_JOINT_Q1_CORE'] == 'joined'
        assert row['env']['LOOPSPEC_OURO_JOINT_Q1_INLINE_PRE'] == '1'
        assert row['env']['LOOPSPEC_OURO_JOINT_Q1_INLINE_POST'] == '1'
        assert row['env']['LOOPSPEC_Q1_TREE_BONUS_PROBE'] == '0'
        assert row['env']['LOOPSPEC_Q1_BLOCK_CAUSAL_GRAPH'] == '0'
    assert by_name['fusion_reference']['env']['LOOPSPEC_OURO_NORM_FUSION'] == 'off'
    assert by_name['fusion_norm_both']['env']['LOOPSPEC_OURO_NORM_FUSION'] == 'both'
    assert by_name['fusion_tight']['env']['LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS'] == '1,2,3,4,5,6,7,8'
    assert by_name['fusion_prune']['env']['LOOPSPEC_Q1_TREE_ROW_PRUNING_POLICY'] == 'role'
    assert by_name['fusion_qkv_narrow']['env']['LOOPSPEC_OURO_PROJECTION_MIN_ROWS'] == '1'
    assert by_name['fusion_qkv_narrow']['env']['LOOPSPEC_OURO_PROJECTION_MAX_ROWS'] == '16'
    assert by_name['fusion_balanced64_narrow']['env']['LOOPSPEC_OURO_PROJECTION_BLOCK_COLS'] == '64'
    assert by_name['fusion_q1_store']['env']['LOOPSPEC_OURO_Q1_STATE_REUSE'] == 'store'
    assert by_name['fusion_q1_reuse']['env']['LOOPSPEC_OURO_Q1_STATE_REUSE'] == 'reuse'


def test_kernel_probe_retains_inline_io_and_all_eight_candidates(tmp_path):
    choices = bench.specs(bench.run_family.__globals__['REPO'] / 'models' / 'Ouro-1.4B-Thinking',
                         kernel_diagnostic=tmp_path)
    assert [r['name'] for r in choices] == ['loopspec_kernels', 'fusion_kernel_diagnostic']
    spec = choices[1]
    assert spec['nodes'] == 8 and spec['depth'] == 6
    assert spec['env']['LOOPSPEC_OURO_JOINT_Q1_INLINE_POST'] == '1'
    assert spec['env']['LOOPSPEC_OURO_THINKING_KERNEL_PROBE_DIR'] == str(tmp_path.resolve())


def test_generated_kernel_source_is_in_strict_snapshot_and_hash():
    from benchmark_q1_continuous_coverage import source_files
    assert any(str(p).endswith('modeling/ouro_norm_cute.py') for p in source_files())


def test_diagnostic_cannot_be_selected_as_throughput_winner(tmp_path):
    report = dict(name='fusion_norm_diagnostic', arm='fusion', raw=dict(tok_s=100),
        primary=dict(tok_s=100), strict_matched=dict(tok_s=100),
        strict_reference=dict(tok_s=90), same_prompt_speedup=1.1, strict_speedup=1.1)
    (tmp_path / 'summary.json').write_text(json.dumps([report]))
    (tmp_path / 'fusion_norm_diagnostic_outputs.json').write_text('[]')
    bench.finalize(tmp_path, diagnostic=True)
    actual = json.loads((tmp_path / 'summary.json').read_text())[0]
    assert actual['diagnostic_only'] and not actual['timing_eligible']
    assert actual['primary']['tok_s'] is None and actual['strict_speedup'] is None
    assert json.loads((tmp_path / 'selection.json').read_text())['selected_spec'] is None

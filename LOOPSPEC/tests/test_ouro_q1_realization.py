import importlib
import json
from pathlib import Path
import sys


def test_realization_arms_isolate_proposal_evidence(tmp_path):
    sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
    module = importlib.import_module('benchmark_ouro_q1_realization')
    arms = {s['name']: s for s in module.arms(tmp_path)}
    baseline = arms['loopspec_rope_kv']
    assert baseline['arm'] == 'loopspec'
    for name, spec in arms.items():
        assert spec['env']['LOOPSPEC_OURO_FUSED_ROPE_KV'] == '1'
        if spec['arm'] == 'fusion':
            assert (spec['nodes'], spec['depth'], spec['gate'], spec['K']) == (16, 6, 2, 1)
            assert spec['mode'] == 'online16' and spec['updates'] == 'q1'
            assert spec['env']['LOOPSPEC_OURO_JOINT_Q1_CORE'] == 'joined'
            assert spec['env'].get('LOOPSPEC_Q1_TREE_BONUS_PROBE', '0') == '0'
    committed = arms['q1_suffix2_committed']['env']
    early = arms['q1_suffix2_early']['env']
    assert {k for k in early if early[k] != committed[k]} == {'LOOPSPEC_Q1_TREE_SUFFIX_LOCAL'}
    assert arms['q1_future_all']['env']['LOOPSPEC_Q1_TREE_FUTURE_LOGITS'] == 'all'
    recorded = arms['q1_suffix2_structure']
    control = arms['q1_suffix2_compact_b2']
    assert {k for k in recorded['env'] if recorded['env'][k] != control['env'].get(k)} == {
        'LOOPSPEC_Q1_TREE_STRUCTURE_LEDGER', 'LOOPSPEC_Q1_TREE_SURVIVAL_RECORDS'}
    assert {k: v for k, v in recorded.items() if k not in ('name', 'env')} == {
        k: v for k, v in control.items() if k not in ('name', 'env')}


def test_realization_summary_separates_identical_output_subset(tmp_path):
    sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
    module = importlib.import_module('benchmark_ouro_q1_realization')
    reports = []
    for name in ('loopspec_rope_kv', 'joint_rope_kv', 'q1_suffix2_ranked'):
        rows = []
        for index in (0, 1):
            ids = [8, 2] if name != 'q1_suffix2_ranked' or index == 0 else [9, 10, 2]
            rows.append(dict(round=0, prompt_id=index, text='complete output',
                output_ids=ids, prompt_token_ids=[1, 4], finish_reason=dict(type='stop'),
                metrics=dict(decode_tokens=len(ids) - 1, decode_seconds=.1,
                    pipeline_cycles=2, q1_tree_calls=1,
                    q1_tree_continuous_covered_positions=1,
                    q1_tree_continuous_covered_nonroot_positions=1)))
        directory = tmp_path / 'gpu8_ouro/screen' / name / 'online16'
        directory.mkdir(parents=True)
        (directory / 'requests.json').write_text(json.dumps(rows))
        reports.append(dict(name=name, actual_core_model_batches=4))
    (tmp_path / 'summary.json').write_text(json.dumps(reports))
    module.finalize(tmp_path)
    report = json.loads((tmp_path / 'realization_summary.json').read_text())['arms'][-1]
    assert report['tokens'] == 3 and report['covered_final_positions'] == 2
    assert report['coverage_ratio'] == 2 / 3
    compare = report['comparisons']['loopspec_rope_kv']
    assert compare['exact_requests'] == 1 and not compare['all_ids_exact']
    assert compare['strict_matched']['tokens'] == compare['strict_reference']['tokens'] == 1
    assert compare['strict_speedup'] == 1
    assert (tmp_path / 'model_outputs.txt').read_text().count('complete output') == 6


def test_selected_reference_profile_keeps_final_verification_and_budget():
    repo = Path(__file__).parents[1]
    profile = json.loads((repo / 'configs/ouro_q1_realization.json').read_text())
    assert profile['status'] == 'experimental_reference_profile_not_auto_loaded'
    assert profile['tree']['maximum_nodes'] == 16
    assert profile['tree']['stored_q1_topk'] == 4
    assert profile['tree']['expansion_breadth'] == 2
    assert profile['verification']['loops'] == 4
    assert profile['verification']['commit_authority'] == 'ordered_parent_final'
    assert not profile['verification']['short_suffix_hidden_kv_reuse']
    assert not profile['verification']['independent_bonus_probe']
    env = profile['additional_environment']
    assert env['LOOPSPEC_Q1_TREE_SUFFIX_CROSS_TIER'] == '0'
    assert env['LOOPSPEC_Q1_TREE_SUFFIX_BACKOFF'] == '2'

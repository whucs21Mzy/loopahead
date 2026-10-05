import importlib.util
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('core_efficiency',
    SCRIPTS/'benchmark_raven_core_efficiency.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_screen_keeps_target_depth_and_same_numerical_kernels():
    arms = module.specs(module.REPO/'models/Recurrent-OLMo-2-0425-train-recurrence-32')
    keys = ('LOOPSPEC_RAVEN_FUSED_ROPE', 'LOOPSPEC_RAVEN_FUSED_RMS',
            'LOOPSPEC_RAVEN_SMALL_INVARIANT_GEMM', 'LOOPSPEC_RAVEN_SMALL_GEMM_TILE',
            'LOOPSPEC_RAVEN_POSITION_SEED', 'LOOPSPEC_RAVEN_TWO_SOURCE_ADAPTER',
            'LOOPSPEC_RAVEN_ORDINARY_CORE_K', 'LOOPSPEC_RAVEN_ORDINARY_K_CARRY')
    for arm in arms:
        assert arm['K'] in (4, 8) and arm['second'] == 16
        assert arm['context_length'] == 2048
        assert all(arm['env'][k] == arms[0]['env'][k] for k in keys)
        if arm['arm'] == 'fusion':
            assert arm['env']['LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_CYCLES'] == '0'


def test_admission_and_budget_changes_are_independently_labelled():
    arms = {s['name']: s for s in module.specs(
        module.REPO/'models/Recurrent-OLMo-2-0425-train-recurrence-32')}
    base, gain = arms['fusion_current'], arms['repair_gain10']
    assert {k: v for k, v in base.items() if k not in ('name', 'env')} == {
        k: v for k, v in gain.items() if k not in ('name', 'env')}
    assert {k: v for k, v in base['env'].items() if k != module.GAIN} == {
        k: v for k, v in gain['env'].items() if k != module.GAIN}
    off = arms['repair_off']['env']
    assert off['LOOPSPEC_RAVEN_ORDINARY_REPAIR_CONTINUATION'] == 'off'
    assert off['LOOPSPEC_RAVEN_ORDINARY_REPAIR_EARLY_SUCCESSORS'] == 'off'
    assert off['LOOPSPEC_RAVEN_Q1_SIBLING_REUSE'] == '0'
    compact = arms['compact4_gain10']
    assert compact['mode'] == 'online4' and compact['nodes'] == 4
    assert compact['reserve'] == 0 and compact['depth'] == 4
    assert compact['env']['LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS'] == '1,4'


def test_smaller_K_has_fresh_matched_control_and_keeps_checkpoint_S32():
    model = module.REPO/'models/Recurrent-OLMo-2-0425-train-recurrence-32'
    arms = {s['name']: s for s in module.specs(model)}
    control, fusion = arms['loopspec_K4'], arms['fusion_K4']
    assert control['arm'] == 'loopspec' and fusion['arm'] == 'fusion'
    assert control['K'] == fusion['K'] == 4
    assert control['second'] == fusion['second'] == 16
    assert fusion['env']['LOOPSPEC_RAVEN_ORDINARY_CORE_K'] == '1'
    assert fusion['env']['LOOPSPEC_RAVEN_JOINT_Q1_K_MAX_NORMAL'] == '16'
    assert fusion['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR'] == 'off'
    import json
    assert json.loads((model/'config.json').read_text())['mean_recurrence'] == 32


def test_K4_gate_and_delayed_final_yield_do_not_change_target_or_kernel_flags():
    arms = {s['name']: s for s in module.specs(
        module.REPO/'models/Recurrent-OLMo-2-0425-train-recurrence-32')}
    base, gate, cap = (arms[n] for n in ('fusion_K4', 'fusion_K4_gate3', 'fusion_K4_cap'))
    assert gate['gate'] == 3 and base['gate'] == cap['gate'] == 2
    assert {k: v for k, v in gate.items() if k not in ('name', 'gate')} == {
        k: v for k, v in base.items() if k not in ('name', 'gate')}
    assert cap['env']['LOOPSPEC_Q1_TREE_FINAL_YIELD_BUDGET'] == 'cap'
    assert {k: v for k, v in cap['env'].items() if k != 'LOOPSPEC_Q1_TREE_FINAL_YIELD_BUDGET'} == {
        k: v for k, v in base['env'].items() if k != 'LOOPSPEC_Q1_TREE_FINAL_YIELD_BUDGET'}


def test_warmup_and_joint_tile_cap_are_separate_proposal_only_variants():
    arms = {s['name']: s for s in module.specs(
        module.REPO/'models/Recurrent-OLMo-2-0425-train-recurrence-32')}
    base = arms['fusion_K4_gate3']
    for name, expected in [('fusion_K4_warm64', 64), ('fusion_K4_warm96', 96)]:
        candidate = arms[name]
        assert candidate['warmup'] == expected
        assert {k: v for k, v in candidate.items() if k not in ('name', 'warmup')} == {
            k: v for k, v in base.items() if k not in ('name', 'warmup')}
    capped = arms['fusion_K4_tilecap']
    assert capped['env']['LOOPSPEC_RAVEN_JOINT_Q1_TILE_BUDGET'] == 'cap'
    assert capped['K'] == base['K'] and capped['nodes'] == base['nodes']


def test_final_prefix_ablation_preserves_tree_and_readout_stages():
    arms = {s['name']: s for s in module.specs(
        module.REPO/'models/Recurrent-OLMo-2-0425-train-recurrence-32')}
    base = arms['fusion_K4_gate3']
    flags = {'LOOPSPEC_RAVEN_Q1_FINAL_PREFIX', 'LOOPSPEC_RAVEN_Q1_FINAL_PREFIX_CAPTURE'}
    for name, mode in [('fusion_K4_native_prefix', 'off'), ('fusion_K4_prompt_prefix', 'prompt')]:
        arm = arms[name]
        assert {k: v for k, v in arm.items() if k not in ('name', 'env')} == {
            k: v for k, v in base.items() if k not in ('name', 'env')}
        assert arm['env']['LOOPSPEC_RAVEN_Q1_FINAL_PREFIX'] == mode
        assert {k: v for k, v in arm['env'].items() if k not in flags} == {
            k: v for k, v in base['env'].items() if k not in flags}


def test_final_proposal_agreement_does_not_count_missing_ar_q1_as_failures():
    assert module.proposal_agreement([{'metrics': {'decode_tokens': 3}}]) == dict(
        compared=0, matched=0, ratio=None, first_reject=0, second_accept=0)
    report = module.proposal_agreement([{'metrics': dict(committed_q1_compared=42,
        committed_q1_matched=40, first_reject=2, second_accept=2)}])
    assert report['ratio'] == 40/42 and report['first_reject'] == 2


def test_row_pruning_retains_maximum_budget_and_has_its_own_capture_control():
    arms = {s['name']: s for s in module.specs(
        module.REPO/'models/Recurrent-OLMo-2-0425-train-recurrence-32')}
    control, candidate = arms['fusion_K4_row_buckets'], arms['fusion_K4_row_prune']
    assert control['nodes'] == candidate['nodes'] == 8
    assert control['depth'] == candidate['depth'] == 6
    assert control['env']['LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS'] == '1,4,6,8'
    flag = 'LOOPSPEC_Q1_TREE_ROW_PRUNING'
    assert control['env'][flag] == 'off' and candidate['env'][flag] == 'prune'
    assert {k: v for k, v in control['env'].items() if k != flag} == {
        k: v for k, v in candidate['env'].items() if k != flag}
    assert candidate['K'] == 4 and candidate['second'] == 16


def test_actual_node_budget_is_forwarded_instead_of_silently_using_mode8(tmp_path):
    import json
    from benchmark_chat_exploration import build_command
    arms = {s['name']: s for s in module.specs(
        module.REPO/'models/Recurrent-OLMo-2-0425-train-recurrence-32')}
    (tmp_path/'raven_prompts.json').write_text(json.dumps([dict(input_ids=[1], eos_token_ids=[2])]))
    for name, count in [('fusion_K4_rows6', 6), ('fusion_K4_rows7', 7),
                        ('fusion_K4_role_prune', 8)]:
        command, _, _mode, _rows = build_command(tmp_path, tmp_path/'out', 9, 'raven',
            arms[name], rounds=1, ids=[0], cap=256)
        assert command[command.index('--tree-nodes')+1] == str(count)


def test_kernel_ab_applies_to_all_controls_and_keeps_scheduling_identical():
    base = module.specs(module.REPO/'models/Recurrent-OLMo-2-0425-train-recurrence-32')
    changed = module.with_numeric_kernels(base, qk_rope='1', gemm_tile='16')
    for old, new in zip(base, changed, strict=True):
        assert {k: v for k, v in old.items() if k != 'env'} == {
            k: v for k, v in new.items() if k != 'env'}
        assert new['env']['LOOPSPEC_OLMO_QK_ROPE'] == '1'
        assert new['env']['LOOPSPEC_RAVEN_SMALL_GEMM_TILE'] == '16'
        assert old['env']['LOOPSPEC_RAVEN_SMALL_GEMM_TILE'] == 'adaptive32'


def test_larger_joint_capture_does_not_inflate_speculative_ordinary_width():
    arms = {s['name']: s for s in module.specs(
        module.REPO/'models/Recurrent-OLMo-2-0425-train-recurrence-32')}
    for old_name, new_name in [('fusion_K4_native_prefix', 'fusion_K4_joint24'),
                              ('fusion_K4_rows6', 'fusion_K4_rows6_joint24')]:
        old, new = arms[old_name], arms[new_name]
        assert {k: v for k, v in old.items() if k not in ('name', 'env')} == {
            k: v for k, v in new.items() if k not in ('name', 'env')}
        flags = {'LOOPSPEC_RAVEN_JOINT_Q1_MAX_NORMAL', 'LOOPSPEC_RAVEN_JOINT_Q1_K_MAX_NORMAL'}
        assert all(new['env'][key] == '24' for key in flags)
        assert {k: v for k, v in old['env'].items() if k not in flags} == {
            k: v for k, v in new['env'].items() if k not in flags}

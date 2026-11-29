from types import SimpleNamespace as NS

import pytest

from loopahead.engine.q1_final_prefix import (
    Q1FinalPrefixPolicy, overlay_reference, validate_prefix_runtime,
    configure_raven_final_prefix_defaults,
)


def test_supported_raven_final_prefix_defaults_on_explicit_off_wins(monkeypatch):
    flag = 'LOOPAHEAD_RAVEN_Q1_FINAL_PREFIX'
    monkeypatch.delenv(flag, raising=False)
    args = NS(draft_q1_tree_nodes=8, draft_raven_parallel_tree=True, recurrent_step_size=8)
    configure_raven_final_prefix_defaults(NS(model_type='huginn_raven'), args, 32)
    assert __import__('os').environ[flag] == 'committed'
    for mode in ('off', 'prompt'):
        monkeypatch.setenv(flag, mode)
        configure_raven_final_prefix_defaults(NS(model_type='huginn_raven'), args, 32)
        assert __import__('os').environ[flag] == mode


@pytest.mark.parametrize('family,change,stages', [
    ('ouro', {}, 4), ('huginn_raven', {'draft_q1_tree_nodes': 0}, 32),
    ('huginn_raven', {'draft_raven_parallel_tree': False}, 32),
    ('huginn_raven', {'shallow_verify_commit': True}, 32),
    ('huginn_raven', {'shallow_verify_consume': True}, 32),
    ('huginn_raven', {'shallow_verify_size': 8}, 32),
    ('huginn_raven', {'draft_q2_tree_prefetch': True}, 32),
    ('huginn_raven', {}, 8),
])
def test_default_does_not_change_native_other_family_or_private_experiments(monkeypatch, family, change, stages):
    flag = 'LOOPAHEAD_RAVEN_Q1_FINAL_PREFIX'
    monkeypatch.delenv(flag, raising=False)
    args = NS(**(dict(draft_q1_tree_nodes=8, draft_raven_parallel_tree=True, recurrent_step_size=8) | change))
    configure_raven_final_prefix_defaults(NS(model_type=family), args, stages)
    assert flag not in __import__('os').environ


@pytest.mark.parametrize('flag', [
    'LOOPAHEAD_RAVEN_ORDINARY_TWO_CYCLE', 'LOOPAHEAD_RAVEN_ORDINARY_PATCH_BATCHES',
    'LOOPAHEAD_RAVEN_ORDINARY_COALESCED_PASSES', 'LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_CYCLES',
    'LOOPAHEAD_Q1_TREE_BONUS_PROBE', 'LOOPAHEAD_Q1_TREE_NATIVE_TAIL_STEPS',
    'LOOPAHEAD_RAVEN_JOINT_Q1_POST_CHECK',
])
def test_unbound_post_consumers_do_not_inherit_prefix_default(monkeypatch, flag):
    monkeypatch.delenv('LOOPAHEAD_RAVEN_Q1_FINAL_PREFIX', raising=False)
    monkeypatch.setenv(flag, '1')
    args = NS(draft_q1_tree_nodes=8, draft_raven_parallel_tree=True, recurrent_step_size=8)
    configure_raven_final_prefix_defaults(NS(model_type='huginn_raven'), args, 32)
    assert 'LOOPAHEAD_RAVEN_Q1_FINAL_PREFIX' not in __import__('os').environ


def policy(mode='committed', q1=7, final=31):
    result = Q1FinalPrefixPolicy((10, 11, 12, 13), mode=mode, q1_stage=q1, final_stage=final)
    result.bind(20, (12, 13))
    return result


def lane(*tokens, index=None, origin=(12, 13)):
    return NS(index=len(tokens) if index is None else index,
              token=tokens[-1], context=(*origin, *tokens))


def commit(p, row, token, **kwargs):
    return p.commit(row, token, cursor_length=4 + row.index,
                    pending_parent=None, stage=p.final_stage, **kwargs)


@pytest.mark.parametrize('mode,initial,after', [('off', 0, 0), ('prompt', 4, 4), ('committed', 4, 5)])
def test_prompt_vs_committed_vs_off_are_same_proof_and_different_read_bound(mode, initial, after):
    p = policy(mode)
    assert p.plan(lane(20), stage=7, input_position=4) == initial
    assert commit(p, lane(20), 21) == (4, 5)
    assert p.plan(lane(20, 21), stage=7, input_position=5) == after
    # The predicted 21 has not itself been processed by FINAL.
    assert p.published_length == 5 and p.completion == [20, 21]
    assert p.plan(lane(20, 21, 22), stage=7, input_position=6) == after


@pytest.mark.parametrize('row,position', [
    (lane(99, 21), 5), (lane(20, 99, 21), 6),
    (lane(20, 21, origin=(11, 13)), 5),
    (lane(20, 21, index=3), 6), (lane(20, 21), 6),
])
def test_entire_known_prefix_and_absolute_position_checked_not_matching_suffix(row, position):
    p = policy()
    commit(p, lane(20), 21)
    assert p.plan(row, stage=7, input_position=position) == 0


def test_unknown_suffix_is_local_until_parent_final_commits():
    p = policy()
    assert p.plan(lane(20, 999), stage=7, input_position=5) == 4
    commit(p, lane(20), 21)
    assert p.plan(lane(20, 999), stage=7, input_position=5) == 0
    assert p.plan(lane(20, 21), stage=7, input_position=5) == 5
    assert p.plan(lane(20), stage=7, input_position=4) == 4  # never replace self


@pytest.mark.parametrize('stage', [15, 23, 31])
def test_other_post_roles_never_read_overlay(stage):
    p = policy()
    assert p.plan(lane(20), stage=stage, input_position=4) == 0


@pytest.mark.parametrize('q1,final', [(0, 3), (1, 7), (7, 31), (11, 47)])
def test_different_pipeline_depths(q1, final):
    p = policy(q1=q1, final=final)
    assert commit(p, lane(20), 21) == (4, 5)
    assert p.plan(lane(20, 21), stage=q1, input_position=5) == 5


@pytest.mark.parametrize('change,error', [
    ({'stage': 7}, 'materialized'), ({'pending_parent': 0}, 'materialized'),
    ({'cursor_length': 4}, 'position mismatch'),
])
def test_wrong_final_role_or_not_yet_processed_cursor_rejected(change, error):
    p = policy()
    arguments = dict(stage=31, cursor_length=5, pending_parent=None)
    arguments.update(change)
    with pytest.raises(RuntimeError, match=error):
        p.commit(lane(20), 21, **arguments)
    assert p.published_length == 4 and p.completion == [20]


def test_out_of_order_duplicate_and_wrong_context_final_rejected():
    p = policy()
    with pytest.raises(RuntimeError, match='order mismatch'):
        commit(p, lane(20, 21), 22)
    commit(p, lane(20), 21)
    with pytest.raises(RuntimeError, match='order mismatch'):
        commit(p, lane(20), 21)
    with pytest.raises(RuntimeError, match='order mismatch'):
        commit(p, lane(99, 21), 22)


def test_empty_origin_does_not_drop_completion_prefix_check():
    p = Q1FinalPrefixPolicy((1, 2), mode='committed', q1_stage=0, final_stage=3)
    p.bind(3, ())
    assert p.plan(lane(3, 4, origin=()), stage=0, input_position=3) == 2
    assert p.plan(lane(9, 4, origin=()), stage=0, input_position=3) == 0


def test_bound_is_frozen_while_final_map_only_appends():
    p = policy()
    bound = p.plan(lane(20, 21, 22), stage=7, input_position=6, kind='tree', rows=3)
    commit(p, lane(20), 21)
    assert bound == 4 and p.published_length == 5
    assert p.plan(lane(20, 21, 22), stage=7, input_position=6) == 5


def test_overlay_only_substitutes_bounded_prefix_never_self_ancestors_or_other_rows():
    indices = [1, 2, 3, 90, 91, 92, 10, 11, 12, 70, 71]
    final = [101, 102, 103, 104, 105]
    result = overlay_reference(indices, [0, 6, 11], final, [3, 0])
    assert result == [101, 102, 103, 90, 91, 92, 10, 11, 12, 70, 71]
    assert indices[0] == 1 and final == [101, 102, 103, 104, 105]
    with pytest.raises(ValueError):
        overlay_reference(indices, [0, 6, 11], final, [6, 0])


def test_prompt_origin_identity_and_bind_once():
    p = Q1FinalPrefixPolicy((1, 2, 3), mode='committed', q1_stage=0, final_stage=3)
    with pytest.raises(ValueError):
        p.bind(4, (7, 3))
    p.bind(4, (2, 3))
    with pytest.raises(RuntimeError):
        p.bind(4, (2, 3))


def test_normal_wavefront_and_parallel_tree_are_supported():
    validate_prefix_runtime()
    validate_prefix_runtime(tree=True, parallel_tree=True)


@pytest.mark.parametrize('flag', ['sampling', 'block', 'two_cycle', 'patch',
                                  'coalesced', 'bonus', 'native_tail', 'private'])
def test_unstaged_alternate_consumers_fail_closed(flag):
    with pytest.raises(ValueError, match='unpatched ordinary supported wavefront'):
        validate_prefix_runtime(**{flag: True})


def test_sequential_reference_tree_does_not_inherit_stale_ordinary_bounds():
    with pytest.raises(ValueError, match='parallel Raven trees'):
        validate_prefix_runtime(tree=True)

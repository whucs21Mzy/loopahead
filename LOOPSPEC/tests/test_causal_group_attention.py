from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.causal_group_attention import contiguous_groups
from sglang_recurrent.loopspec.ordinary_causal import causal_cursor_views
from sglang_recurrent.loopspec.branching.manager import TimelineCursor


def test_adjacent_causal_chains_share_prefix_without_crossing_fixed_tile():
    assert contiguous_groups([30, -1, -2, -3, -4, -5], [0, 601, 602, 603, 604, 605],
        list(range(600, 606))) == ((0, 1, 2, 3), (4, 5))


@pytest.mark.parametrize('fault', ['different_role', 'gap', 'fork', 'no_copy', 'short'])
def test_positions_alone_never_authorize_shared_causal_kv(fault):
    parent, copies, pos = [30, -1, -2], [0, 601, 602], [600, 601, 602]
    if fault == 'different_role': parent[1] = 31
    if fault == 'gap': pos[1:] = [603, 604]
    if fault == 'fork': parent[2] = -1
    if fault == 'no_copy': copies[1] = 0
    if fault == 'short': pos = [100, 101, 102]
    groups = contiguous_groups(parent, copies, pos)
    if fault == 'fork':
        assert groups == ((0, 1), (2,))
    elif fault == 'short':
        assert groups == ((0,), (1,), (2,))
    else:
        assert groups == ((0,), (1, 2))


def test_different_recurrence_depths_remain_distinct_even_with_adjacent_tokens():
    class Manager:
        def get_or_create_cursors(self, role, stages, branches, parents):
            return [TimelineCursor(100+b, 600 if b == 10 else 601,
                pending_parent_req_pool_idx=None if b == 10 else 110)
                for b in branches]
    _, views = causal_cursor_views(Manager(), 'core', [7, 8], [10, 11], [9, 10], [600, 601])
    parent = [v.req_pool_idx if v.pending_parent_req_pool_idx is None
              else v.pending_parent_req_pool_idx for v in views]
    assert contiguous_groups(parent, [0, 601], [600, 601]) == ((0,), (1,))


@pytest.mark.parametrize('maximum', [2, 4, 8])
def test_partition_covers_each_query_once_with_only_causal_neighbors(maximum):
    parents = [22, -1, -2, -1, -4, 33, -6, -7, -8]
    positions = [600, 601, 602, 601, 602, 710, 711, 712, 713]
    groups = contiguous_groups(parents, [0]+[700]*8, positions, maximum=maximum)
    assert [i for group in groups for i in group] == list(range(9))
    assert all(1 <= len(group) <= maximum for group in groups)
    for group in groups:
        assert all(parents[i] == -i and positions[i] == positions[i-1]+1 for i in group[1:])


@pytest.mark.parametrize('kwargs', [dict(maximum=3), dict(minimum_context=-1)])
def test_invalid_group_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        contiguous_groups([1], [0], [600], **kwargs)


def test_grouping_is_default_off_and_invalid_mode_fails_closed(monkeypatch):
    from sglang_recurrent.loopspec.causal_group_attention import configure_causal_group_attention
    monkeypatch.delenv('LOOPSPEC_CAUSAL_GROUP_ATTENTION', raising=False)
    assert configure_causal_group_attention(None) is None
    monkeypatch.setenv('LOOPSPEC_CAUSAL_GROUP_ATTENTION', 'sort_by_position')
    with pytest.raises(ValueError): configure_causal_group_attention(None)


def test_group_metrics_are_not_filtered_from_server_output():
    import json
    from sglang_recurrent.server.metrics import log_decode_metrics
    logs = []
    stats = dict(pipeline_cycles=3, pre_rows=3, recurrent_rows=8, post_rows=3,
        verified_proposals=2, first_rejections=0, second_verifications=0,
        second_acceptances=0, second_rejections=0, causal_group_attention_queries=8,
        causal_group_attention_prefix_groups=2, causal_group_attention_packed_indices=4096)
    log_decode_metrics(NS(info=lambda fmt, *args: logs.append(fmt % args)), 2, .1, stats)
    row = json.loads(logs[0].split('generation_metrics ', 1)[1])
    assert row['causal_group_attention_queries'] == 8
    assert row['causal_group_attention_packed_indices'] == 4096
    assert row['pipeline_cycles'] == 3


def test_joint_tree_hints_use_true_ancestry_and_keep_padding_independent():
    from sglang_recurrent.loopspec.causal_group_attention import joint_tree_views
    from sglang_recurrent.loopspec.echo_tree import EchoQ1Tree
    tree = EchoQ1Tree.from_chain(range(6))
    views = joint_tree_views(tree, 2, 8, 42, 600)
    assert [v.req_pool_idx for v in views] == [42]*8
    assert [v.seq_len for v in views] == [600, 601, 602, 603, 604, 605, 600, 600]
    assert [v.pending_parent_req_pool_idx for v in views] == [None, -3, -4, -5, -6, -7, None, None]
    parents = [30, -1] + [42 if v.pending_parent_req_pool_idx is None
                          else v.pending_parent_req_pool_idx for v in views]
    copies = [0, 551] + [0 if v.pending_parent_req_pool_idx is None else v.seq_len for v in views]
    assert contiguous_groups(parents, copies, [550, 551]+[v.seq_len for v in views]) == (
        (0, 1), (2, 3), (4, 5, 6, 7), (8,), (9,))


def test_joint_grouping_rejects_cross_sibling_or_unreachable_ancestry():
    from dataclasses import replace
    from sglang_recurrent.loopspec.causal_group_attention import joint_tree_views
    from sglang_recurrent.loopspec.echo_tree import EchoQ1Tree
    tree = EchoQ1Tree((10, 11, 12, 13), (0, 1, 1, 2),
        ((True,False,False,False),(True,True,False,False),
         (True,False,True,False),(True,True,False,True)), ((0,1,3),(0,2)))
    views = joint_tree_views(tree, 1, 4, 42, 600)
    assert [v.pending_parent_req_pool_idx for v in views] == [None, -2, -2, -3]
    bad = replace(tree, ancestor_mask=(*tree.ancestor_mask[:3], (True, True, True, True)))
    with pytest.raises(ValueError, match='ancestry'): joint_tree_views(bad, 1, 4, 42, 600)
    with pytest.raises(ValueError, match='unreachable'):
        joint_tree_views(replace(tree, paths=((0,1,3),)), 1, 4, 42, 600)

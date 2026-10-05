from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.echo_tree import AcceptedTreePath, EchoQ1Tree
from sglang_recurrent.loopspec.q1_row_pruning import Q1TreeRowPruner, compact_tree, tree_parents


def tree():
    # Root top-2; a long primary path and a two-input repair continuation.
    paths = ((0, 1, 3, 5, 6, 7), (0, 2, 4))
    tokens, depths = (10, 11, 12, 13, 14, 15, 16, 17), (0, 1, 1, 2, 2, 3, 4, 5)
    masks = [[False] * 8 for _ in range(8)]
    for path in paths:
        for offset, node in enumerate(path):
            for parent in path[:offset + 1]:
                masks[node][parent] = True
    return EchoQ1Tree.from_buffer(NS(tree_candidates=tokens, position_ids=depths,
        attn_mask=masks, retrieve_indices=paths,
        candidates=[[tokens[node] for node in path] for path in paths],
        node_sources=('history',) + ('context_cache',) * 7,
        node_cached_q1_ranks=(None, 1, 2, 1, 1, 1, 1, 1),
        node_rank_sources=(None,) + ('backoff',) * 7,
        node_draft_topk=((),) + ((91, 92),) * 7,
        node_draft_topk_sources=(None,) + ('committed',) * 7), 10)


def width(count):
    return next(w for w in (1, 4, 6, 8) if w >= count)


def root_miss(t):
    return AcceptedTreePath((10,), (0,), 99, 0)


def test_compaction_keeps_ancestry_all_metadata_and_remaps_retrieval():
    original = tree()
    result = compact_tree(original, (0, 2, 4))
    assert result.tokens == (10, 12, 14)
    assert result.depths == (0, 1, 2)
    assert result.paths == ((0, 1, 2),)
    assert result.ancestor_mask == ((True, False, False), (True, True, False), (True, True, True))
    assert result.cached_q1_ranks == (None, 2, 1)
    assert result.rank_sources == (None, 'backoff', 'backoff')
    assert result.draft_topk == ((), (91, 92), (91, 92))
    selected = result.select_greedy_path_from_predictions((12, 14, 19))
    assert selected.tokens == (10, 12, 14) and selected.next_token == 19
    assert original.node_count == 8
    assert compact_tree(original, range(8)) is original


@pytest.mark.parametrize('kept', [(), (1,), (0, 4), (0, 2, 1), (0, 1, 1), (0, 9)])
def test_compaction_rejects_root_loss_disorder_or_orphans(kept):
    with pytest.raises(ValueError, match='ancestor-closed'):
        compact_tree(tree(), kept)


def test_unvisited_descendants_are_censored_not_bad_edges():
    original = tree()
    pruner = Q1TreeRowPruner()
    for _ in range(3):
        pruner.observe(original, root_miss(original))
    assert len(pruner.edges) == 2
    assert pruner.counts['observed_edges'] == 6
    result = pruner.propose(original, width)
    assert result.tokens == (10,) and result.paths == ((0,),)
    assert pruner.counts['removed_graph_rows'] == 7
    assert pruner.counts['descendant_nodes_prunable'] == 5


def test_fewer_logical_nodes_without_smaller_graph_keeps_all_original_repairs():
    original = tree()
    pruner = Q1TreeRowPruner()
    path = original.select_greedy_path_from_predictions((11, 13, 99, 15, 99, 16, 17, 19))
    for _ in range(3):
        pruner.observe(original, path)
    # Removing the repair leaves six nodes: with 1/4/8 buckets it saves zero.
    assert pruner.propose(original, lambda n: next(w for w in (1, 4, 8) if w >= n)) is original
    result = pruner.propose(original, width)
    assert result.node_count == 6 and result.tokens == (10, 11, 13, 15, 16, 17)
    assert pruner.counts['removed_graph_rows'] == 2


def test_recovery_probe_restores_full_budget_and_success_prevents_blacklist():
    original = tree()
    pruner = Q1TreeRowPruner(probe_interval=4)
    for _ in range(3):
        pruner.observe(original, root_miss(original))
    for _ in range(3):
        assert pruner.propose(original, width).node_count == 1
    probe = pruner.propose(original, width)
    assert probe is original and pruner.counts['full_probes'] == 1
    pruner.observe(probe, probe.select_greedy_path_from_predictions((12, 99, 14, 99, 19, 99, 99, 99)))
    assert pruner.propose(original, width).tokens == (10, 12, 14)


def test_shadow_never_mutates_execution_but_records_counterfactual_rows():
    original = tree()
    pruner = Q1TreeRowPruner(mode='shadow')
    for _ in range(3):
        pruner.observe(original, root_miss(original))
    assert pruner.propose(original, width) is original
    assert pruner.counts['prunable_graph_rows'] == 7
    assert pruner.counts['removed_graph_rows'] == 0


def test_source_and_q1_rank_provenance_do_not_cross_blacklist():
    original = tree()
    pruner = Q1TreeRowPruner()
    for _ in range(3):
        pruner.observe(original, root_miss(original))
    changed = replace(original, rank_sources=(None,) + ('computed',) * 7)
    assert pruner.propose(changed, width) is changed


def test_bounded_window_and_edge_storage_and_request_locality():
    first, second = Q1TreeRowPruner(capacity=1), Q1TreeRowPruner()
    first.observe(tree(), root_miss(tree()))
    assert len(first.edges) == 1
    assert not second.edges
    with pytest.raises(ValueError):
        Q1TreeRowPruner(observations=7, window=6)


def test_paths_with_conflicting_or_unreachable_parents_fail_closed():
    original = tree()
    with pytest.raises(ValueError, match='conflicting'):
        tree_parents(replace(original, paths=original.paths + ((0, 2, 3),)))
    with pytest.raises(ValueError, match='reachable'):
        tree_parents(replace(original, paths=((0, 1, 3, 5, 6, 7),)))


def root_three_tree():
    original = tree()
    # Move node 4 from the second candidate's tail to a third root candidate.
    masks = [list(row) for row in original.ancestor_mask]
    masks[4] = [i in (0, 4) for i in range(8)]
    return replace(original, depths=(0, 1, 1, 2, 1, 3, 4, 5),
        ancestor_mask=tuple(tuple(row) for row in masks),
        paths=((0, 1, 3, 5, 6, 7), (0, 2), (0, 4)))


def test_role_policy_generalizes_heads_but_protects_main_chain_and_root_top2():
    original = root_three_tree()
    pruner = Q1TreeRowPruner(policy='role', observations=6, window=32)
    # All root proposals missed. Only the third root candidate may be cut;
    # main and the top-2 repair remain even when empirically weak.
    for _ in range(6):
        pruner.observe(original, root_miss(original))
    changed = replace(original, tokens=(20, 21, 22, 23, 24, 25, 26, 27))
    result = pruner.propose(changed, lambda n: n)
    assert result.tokens == (20, 21, 22, 23, 25, 26, 27)
    assert result.node_count == 7 and result.depths[-1] == 5
    assert pruner.metrics()['q1_tree_row_pruning_role_policy'] == 1
    assert len(pruner.edges) == 3  # No invented observations below the root.


def test_role_policy_full_probes_are_shared_across_unseen_heads():
    original = root_three_tree()
    pruner = Q1TreeRowPruner(policy='role', observations=6, window=32)
    for _ in range(6):
        pruner.observe(original, root_miss(original))
    for shift in range(1, 5):
        changed = replace(original, tokens=tuple(t + 100*shift for t in original.tokens))
        result = pruner.propose(changed, lambda n: n)
        assert result.node_count == (8 if shift == 4 else 7)


def test_role_sibling_order_is_node_order_not_leaf_path_serialization():
    original = root_three_tree()
    reversed_paths = replace(original, paths=tuple(reversed(original.paths)))
    pruner = Q1TreeRowPruner(policy='role', observations=6, window=32)
    assert pruner.edge_key(original, 0, 1) == pruner.edge_key(reversed_paths, 0, 1)
    assert pruner.edge_key(original, 0, 4) == pruner.edge_key(reversed_paths, 0, 4)
    for _ in range(6):
        pruner.observe(reversed_paths, root_miss(reversed_paths))
    assert pruner.propose(reversed_paths, lambda n: n).tokens == (10, 11, 12, 13, 15, 16, 17)


def test_role_feedback_keeps_original_sibling_order_after_compaction():
    original = replace(EchoQ1Tree.from_chain((10, 11, 12, 13, 14)),
        depths=(0, 1, 1, 1, 1), paths=((0, 1), (0, 2), (0, 3), (0, 4)),
        ancestor_mask=tuple(tuple(column in (0, row) for column in range(5))
                            for row in range(5)))
    pruner = Q1TreeRowPruner(policy='role', observations=6, window=32)
    selected = original.select_greedy_path_from_predictions((14, 20, 20, 20, 20))
    for _ in range(6):
        pruner.observe(original, selected)
    third = pruner.edge_key(original, 0, 3)
    fourth = pruner.edge_key(original, 0, 4)
    compact = pruner.propose(original, lambda n: n)
    assert compact.tokens == (10, 11, 12, 14)
    assert compact.builder_sibling_orders == (0, 1, 2, 4)
    assert pruner.edge_key(compact, 0, 3) == fourth
    pruner.observe(compact, compact.select_greedy_path_from_predictions((14, 20, 20, 20)))
    assert len(pruner.edges[third]) == 6 and not any(pruner.edges[third])
    assert len(pruner.edges[fourth]) == 7 and all(pruner.edges[fourth])
    again = compact_tree(compact, (0, 2, 3))
    assert again.builder_sibling_orders == (0, 2, 4)
    assert pruner.edge_key(again, 0, 2) == fourth


@pytest.mark.parametrize('orders', [(0, 1), (0, 1, 1, 1, 1, 1, 1, 1),
                                   (1, 1, 2, 1, 1, 1, 1, 1)])
def test_compaction_rejects_misaligned_or_aliased_builder_orders(orders):
    with pytest.raises(ValueError, match='sibling ordinals'):
        compact_tree(replace(tree(), builder_sibling_orders=orders), (0, 1, 3))


def test_serving_log_preserves_new_pruning_accounting():
    import json
    from collections import defaultdict
    from sglang_recurrent.server.metrics import log_decode_metrics
    logs = []
    stats = defaultdict(int, pipeline_cycles=3,
        q1_tree_row_pruning_removed_graph_rows=7,
        q1_tree_row_pruning_role_policy=1)
    log_decode_metrics(NS(info=lambda fmt, *args: logs.append(fmt % args)), 2, .1, stats)
    result = json.loads(logs[0].split('generation_metrics ', 1)[1])
    assert result['q1_tree_row_pruning_removed_graph_rows'] == 7
    assert result['q1_tree_row_pruning_role_policy'] == 1

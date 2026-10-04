"""CPU-only structural diagnostics must not change drafts or commit authority."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.echo_tree import (
    AcceptedTreePath, EchoQ1Tree, refill_tree_with_context_logits)
from sglang_recurrent.loopspec.tree_structure import describe_tree_selection
from sglang_recurrent.loopspec.tree_survival import TreeSurvivalLedger


def branch_tree():
    return EchoQ1Tree.from_buffer(NS(tree_candidates=[10, 11, 12, 13, 14],
        position_ids=[0, 1, 1, 1, 2],
        attn_mask=[[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [1, 0, 1, 0, 0],
                   [1, 0, 0, 1, 0], [1, 0, 1, 0, 1]],
        retrieve_indices=[[0, 1], [0, 2, 4], [0, 3]],
        candidates=[[10, 11], [10, 12, 14], [10, 13]],
        node_sources=['history', 'branch_overlay', 'history', 'history', 'context_cache'],
        node_cached_q1_ranks=(None, 1, 2, 0, 1),
        node_rank_sources=(None, 'overlay_backoff', 'overlay_backoff', 'overlay_backoff', 'committed')), 10)


def lane(branch, context):
    return NS(branch=branch, context=tuple(context), token=context[-1])


def cohort(tree=None, predictions=(12, 99, 14, 99, 15), cap=4):
    tree = tree or branch_tree()
    path = tree.select_greedy_path_from_predictions(predictions)
    selection = describe_tree_selection(tree, path, cap)
    ledger = TreeSurvivalLedger(True, collect_structure=True)
    root = lane(2, (90, 10))
    ledger.add(root, path.tokens, tree.node_count, {}, next_token=path.next_token,
               selections=[selection])
    return ledger, root, selection


def test_cached_rank_and_serialized_sibling_rank_are_not_interchanged():
    _, _, selection = cohort()
    node = selection['candidate_nodes'][2]
    assert node['selected'] and node['cached_q1_rank'] == node['sibling_rank'] == 2
    assert node['source'] == 'history' and node['rank_source'] == 'overlay_backoff'
    assert selection['candidate_nodes'][3]['cached_q1_rank'] == 0
    assert selection['candidate_nodes'][4]['cached_q1_rank'] == 1


@pytest.mark.parametrize('predictions,cap,reason,depth', [
    ((99, 99, 14, 99, 15), 4, 'q1_miss', 1),
    ((12, 99, 99, 99, 15), 4, 'q1_miss', 2),
    ((12, 99, 14, 99, 15), 4, 'candidate_leaf', None),
    ((12, 99, 14, 99, 15), 3, 'accept_limit', None),
])
def test_q1_first_miss_is_separate_from_leaf_and_acceptance_cap(predictions, cap, reason, depth):
    ledger, _, selection = cohort(predictions=predictions, cap=cap)
    assert selection['stop_reason'] == reason
    assert selection['first_q1_miss_depth'] == depth
    ledger.close()
    assert ledger.records[0]['outcome'] == 'censored'
    assert ledger.records[0]['structure']['first_final_reject_depth'] is None


def test_cap_censors_children_of_tail_even_if_they_exist():
    tree = branch_tree()
    path = AcceptedTreePath((10,), (0,), 12, 1)
    selection = describe_tree_selection(tree, path, 1)
    assert selection['stop_reason'] == 'accept_limit'
    assert not any(node['reachable'] for node in selection['candidate_nodes'][1:])
    with pytest.raises(ValueError, match='available greedy child'):
        describe_tree_selection(tree, path, 4)


def test_complete_records_each_final_depth_rank_and_realized_node_id():
    ledger, root, _ = cohort()
    ledger.committed(lane(1, (90,)), 10)
    for branch, context, prediction in ((2, (90, 10), 12),
            (3, (90, 10, 12), 14), (4, (90, 10, 12, 14), 15)):
        row = lane(branch, context)
        ledger.cache_used(row)
        ledger.cache_used(row)
        ledger.committed(row, prediction)
    metrics = ledger.metrics()
    prefix = 'q1_tree_survival_structure_'
    assert metrics[prefix + 'candidate_nodes'] == 5
    assert metrics[prefix + 'selected_nodes'] == metrics[prefix + 'final_nodes'] == 3
    assert metrics[prefix + 'cached_rank_2_final'] == 1
    assert metrics[prefix + 'depth_2_final_cache_used'] == 1
    assert metrics[prefix + 'final_exact_len_3'] == 1
    record = ledger.records[0]['structure']
    assert record['final_realized_nodes'] == [
        dict(segment='main', node_index=0, depth=0),
        dict(segment='main', node_index=2, depth=1),
        dict(segment='main', node_index=4, depth=2)]
    assert record['final_realized_nonroot_count'] == 2


def test_final_suffix_rejection_is_not_q1_candidate_miss():
    ledger, root, selection = cohort()
    assert selection['stop_reason'] == 'candidate_leaf'
    ledger.committed(lane(1, (90,)), 10)
    ledger.committed(root, 99)
    record = ledger.records[0]['structure']
    assert record['first_final_reject_depth'] == 1
    assert record['first_final_reject_absolute_index'] == 2
    assert record['first_final_prediction_mismatch_depth'] == 1
    assert record['final_realized_input_count'] == 1
    assert record['final_realized_nonroot_count'] == 0


@pytest.mark.parametrize('root_context,parent_context,prediction,depth', [
    ((90, 10), (90,), 99, 0),
    ((88, 90, 10), (88,), 99, -1),
])
def test_root_and_ancestor_rejection_have_distinct_positions(root_context, parent_context, prediction, depth):
    tree = branch_tree()
    path = tree.select_greedy_path_from_predictions((12, 99, 14, 99, 15))
    ledger = TreeSurvivalLedger(True, collect_structure=True)
    ledger.add(lane(3, root_context), path.tokens, 8, {}, next_token=path.next_token,
        selections=[describe_tree_selection(tree, path, 4)])
    ledger.committed(lane(1, parent_context), prediction)
    assert ledger.records[0]['structure']['first_final_reject_depth'] == depth
    assert ledger.records[0]['final_nodes'] == 0


def test_tail_bonus_mismatch_does_not_reject_already_finalized_inputs():
    ledger, root, _ = cohort()
    ledger.committed(root, 12)
    ledger.committed(lane(3, (90, 10, 12)), 14)
    ledger.committed(lane(4, (90, 10, 12, 14)), 999)
    record = ledger.records[0]
    assert record['outcome'] == 'complete'
    assert record['structure']['first_final_reject_depth'] is None
    assert record['structure']['first_final_prediction_mismatch_depth'] == 3


def test_bonus_probe_segment_keeps_global_depth_and_its_own_node_indices():
    tree = branch_tree()
    path = tree.select_greedy_path_from_predictions((12, 99, 14, 99, 15))
    bonus_tree = EchoQ1Tree.from_chain((15, 16))
    bonus_path = bonus_tree.select_greedy_path_from_predictions((16, 17))
    ledger = TreeSurvivalLedger(True, collect_structure=True)
    ledger.add(lane(2, (90, 10)), path.tokens + bonus_path.tokens, 8, {}, next_token=17,
        selections=[describe_tree_selection(tree, path, 4),
            describe_tree_selection(bonus_tree, bonus_path, 3, segment='bonus', depth_offset=3)])
    for i, token in enumerate((12, 14, 15, 16, 17)):
        context = (90, 10, 12, 14, 15, 16)[:i + 2]
        ledger.committed(lane(i + 2, context), token)
    assert ledger.records[0]['structure']['final_realized_nodes'][-1] == dict(
        segment='bonus', node_index=1, depth=4)
    assert ledger.metrics()['q1_tree_survival_structure_selection_calls'] == 2


@pytest.mark.parametrize('priority', [False, True])
def test_rank_collection_uses_same_lookups_candidates_and_masks(priority):
    tree = EchoQ1Tree.from_chain((10, 11, 13))
    buffer = NS(tree_candidates=list(tree.tokens), position_ids=list(tree.depths),
        attn_mask=tree.ancestor_mask, candidates=[[10, 11, 13]], retrieve_indices=[[0, 1, 2]])
    class Memory:
        def __init__(self):
            self.lookups = []
        def lookup_topk(self, context, overlay):
            self.lookups.append(context)
            return {(90, 10): ((12, 11, 99), 'overlay_backoff'),
                    (90, 10, 11): ((14, 15), 'committed')}.get(context, (None, None))
    memory1, memory2 = Memory(), Memory()
    kwargs = dict(root_token=10, context=(90, 10), branch_overlay=(), max_nodes=5,
                  breadth=2, spine_first=True, max_depth=4, q1_priority=priority)
    plain, stats1 = refill_tree_with_context_logits(buffer, memory=memory1, **kwargs)
    recorded, stats2 = refill_tree_with_context_logits(buffer, memory=memory2,
        collect_rank_stats=True, **kwargs)
    a, b = EchoQ1Tree.from_buffer(plain, 10), EchoQ1Tree.from_buffer(recorded, 10)
    assert memory1.lookups == memory2.lookups and stats1 == stats2
    assert (a.tokens, a.paths, a.ancestor_mask, a.sources) == (b.tokens, b.paths, b.ancestor_mask, b.sources)
    assert not a.cached_q1_ranks
    by_token = dict(zip(b.tokens, b.cached_q1_ranks))
    if 11 in by_token:
        assert by_token[11] == 2
    if 13 in by_token:
        assert by_token[13] == 0  # Known parent row, outside top-k.


def test_no_refill_needed_still_preserves_diagnostic_ranks():
    tree = EchoQ1Tree.from_chain((10, 11))
    buffer = NS(tree_candidates=list(tree.tokens), position_ids=list(tree.depths),
        attn_mask=tree.ancestor_mask, candidates=[[10, 11]], retrieve_indices=[[0, 1]])
    memory = NS(lookup_topk=lambda context, overlay: ((11, 12), 'overlay'))
    recorded, _ = refill_tree_with_context_logits(buffer, root_token=10, context=(90, 10),
        memory=memory, branch_overlay=(), max_nodes=2, breadth=2, collect_rank_stats=True)
    assert EchoQ1Tree.from_buffer(recorded, 10).cached_q1_ranks == (None, 1)


def test_noop_refill_never_reorders_equal_length_paths_or_serialized_nodes():
    # Valid non-BFS serialization: a diagnostic-only reflatten would change
    # indices, paths and greedy tie-breaking despite identical token set.
    buffer = NS(tree_candidates=[10, 11, 14, 12], position_ids=[0, 1, 2, 1],
        attn_mask=[[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 0, 0, 1]],
        candidates=[[10, 12], [10, 11, 14]], retrieve_indices=[[0, 3], [0, 1, 2]])
    memory = NS(lookup_topk=lambda context, overlay: (
        ((12, 11), 'overlay') if context == (90, 10) else (None, None)))
    recorded, _ = refill_tree_with_context_logits(buffer, root_token=10, context=(90, 10),
        memory=memory, branch_overlay=(), max_nodes=4, breadth=2, collect_rank_stats=True)
    a, b = EchoQ1Tree.from_buffer(buffer, 10), EchoQ1Tree.from_buffer(recorded, 10)
    assert (a.tokens, a.paths, a.ancestor_mask) == (b.tokens, b.paths, b.ancestor_mask)
    assert b.cached_q1_ranks == (None, 2, None, 1)


@pytest.mark.parametrize('row,prediction,rank,category', [
    ((11, 12, 99, 100), 99, 3, 'in_cache'),
    ((11, 12, 98, 100), 99, 0, 'outside_cache'),
    ((), 99, None, 'no_row'),
])
def test_q1_miss_uses_preverification_tail_row(row, prediction, rank, category):
    from dataclasses import replace
    tree = replace(branch_tree(), draft_topk=(row, (), (), (), ()),
        draft_topk_sources=('overlay_backoff' if row else None, None, None, None, None))
    ledger, _, selection = cohort(tree=tree, predictions=(prediction, 0, 0, 0, 0))
    assert selection['stop_reason'] == 'q1_miss'
    assert selection['next_token_cached_rank'] == rank
    assert selection['tail_cached_topk'] == list(row)
    metrics = ledger.metrics()
    label = 'unknown' if rank is None else 'outside' if rank == 0 else str(rank)
    assert metrics['q1_tree_survival_structure_q1_first_miss_cached_rank_' + label] == 1
    assert metrics['q1_tree_survival_structure_q1_miss_' + category] == 1


def test_builder_row_snapshot_does_not_become_verifier_rank1_after_update():
    class Memory:
        def __init__(self):
            self.row = [11, 12, 99, 100]
            self.lookups = 0
        def lookup_topk(self, context, overlay):
            self.lookups += 1
            return (self.row, 'overlay') if context == (90, 10) else (None, None)
    memory = Memory()
    buffer, _ = refill_tree_with_context_logits(NS(candidates=[[10]]), root_token=10,
        context=(90, 10), memory=memory, branch_overlay=(), max_nodes=3, breadth=2,
        spine_first=True, max_depth=6, collect_rank_stats=True)
    tree = EchoQ1Tree.from_buffer(buffer, 10)
    calls = memory.lookups
    memory.row[:] = [99, 11, 12, 100]  # Current verifier promotes its answer.
    path = tree.select_greedy_path_from_predictions((99,) * tree.node_count)
    selection = describe_tree_selection(tree, path, 6)
    assert selection['next_token_cached_rank'] == 3
    assert memory.lookups == calls  # No post-verification query or synchronization.


def test_leaf_or_cap_snapshot_is_not_counted_as_rejection():
    from dataclasses import replace
    tree = replace(branch_tree(), draft_topk=((11, 12, 99), (), (), (), (15,)),
        draft_topk_sources=('overlay', None, None, None, 'overlay'))
    ledger, _, selection = cohort(tree=tree)
    assert selection['stop_reason'] == 'candidate_leaf' and selection['next_token_cached_rank'] == 1
    assert not any('q1_first_miss_cached_rank_' in key for key in ledger.metrics())


def test_snapshot_metadata_length_is_validated():
    tree = branch_tree()
    buffer = NS(tree_candidates=tree.tokens, position_ids=tree.depths,
        attn_mask=tree.ancestor_mask, retrieve_indices=tree.paths,
        candidates=[[tree.tokens[i] for i in path] for path in tree.paths],
        node_draft_topk=((11, 12),))
    with pytest.raises(ValueError, match='snapshots do not align'):
        EchoQ1Tree.from_buffer(buffer, 10)


def test_disabled_structure_ledger_has_no_new_metrics_or_records():
    ledger = TreeSurvivalLedger(True)
    ledger.add(lane(2, (90, 10)), (10, 11), 4, {})
    ledger.close()
    assert 'structure' not in ledger.records[0]
    assert not any('structure' in key for key in ledger.metrics())


def test_enabled_but_no_tree_admitted_is_instrumented_zero_not_missing():
    ledger = TreeSurvivalLedger(collect_structure=True)
    assert ledger.metrics()['q1_tree_survival_structure_calls'] == 0
    assert ledger.metrics()['q1_tree_survival_structure_candidate_nodes'] == 0


def test_offline_summary_checks_and_keeps_legacy_requests_uninstrumented():
    script = Path(__file__).resolve().parents[1] / 'scripts/summarize_tree_structure.py'
    spec = importlib.util.spec_from_file_location('summarize_structure_test', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ledger, _, _ = cohort()
    ledger.close()
    metrics = dict(ledger.metrics(), q1_tree_calls=1, q1_tree_nodes=5, q1_tree_accepted=3,
        q1_tree_survival_records=ledger.records, decode_tokens=5, pipeline_cycles=8, decode_seconds=1)
    record = dict(arm='recorded', prompt_id=0, round=0, metrics=metrics)
    report = module.summarize([record, {**record, 'arm': 'legacy', 'metrics': {}}])
    assert report['arms'][0]['calls'] == 1
    assert report['arms'][0]['depth_rows'][1]['selected'] == 1
    assert not report['arms'][1]['instrumentation_present']
    broken = {**record, 'metrics': {**metrics, 'q1_tree_nodes': 6}}
    with pytest.raises(ValueError, match='accounting inconsistency'):
        module.summarize([broken])

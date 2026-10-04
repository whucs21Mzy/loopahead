from copy import deepcopy
from dataclasses import replace
import inspect
from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.echo_tree import EchoQ1Tree, refill_tree_with_context_logits
from sglang_recurrent.loopspec.q1_evidence import Q1TopKEvidence
from sglang_recurrent.loopspec.q1_root_graft import Q1RootGraft, replace_deep_leaf, parents_of, shape
from sglang_recurrent.loopspec.tree_survival import TreeSurvivalLedger
from test_q1_computed import executor


def make(paths, ranks=False):
    history = NS(candidates=paths)
    memory = NS(lookup_topk=lambda *a, **kw: (None, None))
    buffer, _ = refill_tree_with_context_logits(history, root_token=paths[0][0], context=(paths[0][0],),
        memory=memory, branch_overlay=(), max_nodes=32, breadth=4, spine_first=True,
        max_depth=20, collect_rank_stats=ranks, q1_priority=True)
    return EchoQ1Tree.from_buffer(buffer, paths[0][0])


def path_set(tree, depth=None):
    return {tuple(tree.tokens[i] for i in path[:n]) for path in tree.paths
            for n in range(1, min(len(path), depth + 1 if depth is not None else len(path)) + 1)}


@pytest.mark.parametrize('ranks', [False, True])
@pytest.mark.parametrize('depth', [3, 5, 13])
def test_one_leaf_paid_same_width_shallow_edges_and_causal_masks_preserved(depth, ranks):
    chain = [30, *range(40, 40 + depth)]
    old = make([chain, [30, 60, 61], [30, 70]], ranks)
    row = (40, 60, 90, 70)
    new, receipt = replace_deep_leaf(old, 90, row, 'witness')
    assert new.node_count == old.node_count and max(new.depths) <= max(old.depths)
    assert path_set(old, 2) <= path_set(new, 2)
    assert path_set(old) - path_set(new) == {tuple(chain)}
    assert path_set(new) - path_set(old) == {(30, 90)}
    assert receipt['donor_depth'] == depth
    for i, parent in enumerate(parents_of(new)):
        if parent is not None:
            assert parent < i and new.depths[i] == new.depths[parent] + 1
            assert {j for j, value in enumerate(new.ancestor_mask[i]) if value} == {
                j for j, value in enumerate(new.ancestor_mask[parent]) if value} | {i}
    if ranks:
        node = new.tokens.index(90)
        assert new.cached_q1_ranks[node] == 3 and new.draft_topk[node] == ()
        assert new.draft_topk[0] == row  # Frozen proposals, not verifier logits.


def test_short_trees_duplicates_and_invalid_min_depth_never_create_extra_work():
    old = make([[30, 40, 50], [30, 60]])
    assert replace_deep_leaf(old, 90, (40, 90), 'witness') == (old, None)
    old = make([[30, 40, 50, 60]])
    assert replace_deep_leaf(old, 40, (40, 90), 'witness') == (old, None)
    with pytest.raises(ValueError, match='shallow'):
        replace_deep_leaf(old, 90, (40, 90), 'witness', min_depth=2)


def test_donor_parent_becomes_a_valid_leaf_and_no_fictitious_continuation():
    old = make([[30, 40, 50, 60]])
    new, _ = replace_deep_leaf(old, 90, (40, 90), 'witness')
    assert {tuple(new.tokens[i] for i in p) for p in new.paths} == {(30, 40, 50), (30, 90)}
    pred = [90 if i == 0 else 99 for i in range(new.node_count)]
    accepted = new.select_greedy_path_from_predictions(pred)
    assert accepted.tokens == (30, 90) and accepted.next_token == 99


def test_missing_optional_rank_fields_are_not_required():
    old = make([[30, 40, 50, 60]], True)
    old = replace(old, cached_q1_ranks=(), rank_sources=(), draft_topk_sources=())
    new, _ = replace_deep_leaf(old, 90, (40, 90), 'witness')
    assert new.draft_topk[0] == (40, 90)


def make_memory():
    memory = executor(context_witness_mode='shadow', suffix_backoff=1, suffix_min_support=1).tree_memory
    memory.commit((1, 2, 3), (40, 60, 70, 80), 4, cycle=1)
    memory.context_witness.publish((1, 2, 3), (90, 91, 92, 93), 90,
        input_index=1, position=3, source='ordinary', available_cycle=1)
    return memory


def test_existing_and_new_evidence_ablation_is_read_only_and_causal():
    memory = make_memory()
    lane = NS(context=(1, 2, 3, 4, 3), index=3, q1_tree_logit_overlay=())
    old = make([[3, 40, 41, 42, 43, 44], [3, 60], [3, 70]])
    before = repr(vars(memory)), deepcopy(vars(memory.context_witness)), deepcopy(vars(memory.computed_logits))
    cover, repair = Q1RootGraft('cover'), Q1RootGraft('repair')
    a, ra = cover.propose(old, memory, lane, cycle=2)
    b, rb = repair.propose(old, memory, lane, cycle=2)
    assert ra['token'] == 80 and not ra['new_q1_evidence']
    assert rb['token'] == 90 and rb['new_q1_evidence']
    assert before == (repr(vars(memory)), vars(memory.context_witness), vars(memory.computed_logits))
    # No record-only counterfactual receipt or LRU changes from planning.
    assert not memory.context_witness.receipts
    repair.selected(rb, NS(tokens=(3, 90), next_token=91))
    assert repair.counts['added_q1_selected'] == repair.counts['novel_q1_selected'] == 1
    assert not repair.counts['removed_leaf_requested']
    cover.selected(ra, NS(tokens=ra['donor_tokens'][:-1], next_token=ra['donor_tokens'][-1]))
    assert cover.counts['removed_leaf_requested'] == 1


def test_full_context_row_and_unavailable_source_cannot_be_misused():
    memory = make_memory()
    old = make([[3, 40, 41, 42, 43, 44], [3, 60], [3, 70]])
    lane = NS(context=(1, 2, 3, 4, 3), index=3, q1_tree_logit_overlay=())
    before = Q1RootGraft('repair').propose(old, memory, lane, cycle=0)
    assert before[1]['token'] == 80  # Future source at cycle 1 is invisible.
    memory.computed_logits.publish(lane.context, (90, 91), input_index=3, position=5,
        source='ordinary', available_cycle=2)
    planner = Q1RootGraft('repair')
    assert planner.propose(old, memory, lane, cycle=2) == (old, None)
    assert planner.counts['exact_root_skipped'] == 1


def test_novel_admission_preserves_old_rank_four_and_keeps_repair_when_genuinely_new():
    memory = make_memory()
    old = make([[3, 40, 41, 42, 43, 44], [3, 60], [3, 70]])
    lane = NS(context=(1, 2, 3, 4, 3), index=3, q1_tree_logit_overlay=())
    planner = Q1RootGraft('novel')
    # The old row is present but the witness is not causally available yet.
    assert planner.propose(old, memory, lane, cycle=0) == (old, None)
    assert planner.counts['no_novel_candidate'] == 1
    new, receipt = planner.propose(old, memory, lane, cycle=2)
    repair, other = Q1RootGraft('repair').propose(old, memory, lane, cycle=2)
    assert new == repair and receipt['token'] == other['token'] == 90
    assert receipt['new_q1_evidence'] and new.node_count == old.node_count
    planner.selected(receipt, NS(tokens=receipt['donor_tokens'][:-1],
                                 next_token=receipt['donor_tokens'][-1]))
    assert planner.counts['novel_removed_leaf_requested'] == 1


def test_novel_gate_does_not_jump_over_higher_rank_missing_candidates():
    memory = make_memory()
    old = make([[3, 40, 41, 42, 43, 44]])  # Rank two is absent.
    lane = NS(context=(1, 2, 3, 4, 3), index=3, q1_tree_logit_overlay=())
    assert Q1RootGraft('repair').propose(old, memory, lane, cycle=2)[1]['token'] == 60
    assert Q1RootGraft('novel').propose(old, memory, lane, cycle=2) == (old, None)


def test_final_credit_requires_full_prefix_physical_owner_and_own_final():
    root = NS(branch=4, index=3, context=(1, 2, 30), token=30)
    receipt = dict(root_index=3, token=90, new_q1_evidence=True)
    m = TreeSurvivalLedger(keep_records=True)
    m.add(root, (30, 90), 8, {'root_graft': receipt}, next_token=99)
    child = NS(branch=8, index=4, context=(1, 2, 30, 90), token=90,
        prefetched_q1=NS(coverage_cohort=(5, 3)))
    m.cache_used(child)
    m.committed(root, 90)
    assert not m.counts.get('root_graft_added_cached_final_inputs')
    child.prefetched_q1.coverage_cohort = (4, 3)
    m.cache_used(child)
    m.committed(child, 99)
    assert m.counts['root_graft_added_cached_final_inputs'] == m.counts['root_graft_novel_cached_final_inputs'] == 1


def test_no_credit_for_correct_last_output_without_cached_input_final():
    root = NS(branch=4, index=3, context=(1, 2, 30), token=30)
    m = TreeSurvivalLedger(True)
    m.add(root, (30, 90), 8, {'root_graft': dict(root_index=3, token=90, new_q1_evidence=True)})
    m.committed(root, 90)
    m.close()
    assert m.counts['root_graft_added_cached_final_inputs'] == 0


def test_optional_shape_follows_real_post_graft_tree():
    old = make([[30, 40, 50, 60]])
    memory = NS(_lookup_topk_base=lambda *a, **kw: (None, None))
    assert shape(old, memory, (30,), (), 1)['main_spine_nodes'] == 4
    new, _ = replace_deep_leaf(old, 90, (40, 90), 'witness')
    values = shape(new, memory, (30,), (), 1, root_row=(40, 90))
    assert values == dict(main_spine_nodes=3, non_spine_nodes=1, branching_points=1,
                          leaf_nodes=2, max_depth=3)


def test_runtime_graft_is_before_launch_and_never_skips_remaining_loops():
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
    source = inspect.getsource(LosslessLoopSpecExecutor.launch_prefetch_q1_tree)
    assert source.index('graft.propose(') < source.index('self.request.launch_q1_tree(')
    assert 'lane.stage =' not in inspect.getsource(Q1RootGraft)

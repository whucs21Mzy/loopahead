from types import SimpleNamespace as NS

import torch

from sglang_recurrent.loopspec.decisions import GreedyDecisionPolicy, WindowGreedyDecisionPolicy
from sglang_recurrent.loopspec.echo_tree import (EchoQ1TwoTierMemory,
    refill_tree_with_context_logits, EchoQ1Tree, merge_q1_deeper_topk,
    uncommitted_prefix_gap, deliver_overlay_to_descendants)
from sglang_recurrent.loopspec.pipeline import PipelineLane


def test_q1_q2_rows_share_one_compact_tensor_and_keep_argmax():
    policy = GreedyDecisionPolicy.__new__(GreedyDecisionPolicy)
    policy.target_topk_width, policy.q1_topk_width, policy.q2_topk_width = 0, 4, 4
    logits = torch.tensor([[9., 8., 7., 6., 0.], [0., 1., 2., 3., 4.], [5., 5., 5., 5., 5.]])
    values = policy._choices(logits, {20: "q2", 5: "q1", 3: "final"})
    assert values.shape == (3, 5)
    assert values[:, 0].tolist() == [0, 4, 0]
    assert values[0, 1:].tolist() == [0, 1, 2, 3]
    assert values[1, 1:].tolist() == [4, 3, 2, 1]
    assert values[2, 1:].tolist() == [-1] * 4


def test_q2_only_and_final_endpoints_do_not_select_unsampled_q1():
    policy = GreedyDecisionPolicy.__new__(GreedyDecisionPolicy)
    policy.target_topk_width, policy.q1_topk_width, policy.q2_topk_width = 0, 0, 2
    result = policy._choices(torch.tensor([[1., 2., 3.], [3., 2., 1.]]), {4: "q1", 7: "q2"})
    assert result.tolist() == [[2, -1, -1], [0, 0, 1]]


def test_window_uses_the_same_multilevel_snapshot_packing():
    policy = WindowGreedyDecisionPolicy.__new__(WindowGreedyDecisionPolicy)
    policy.target_topk_width, policy.q1_topk_width, policy.q2_topk_width = 0, 4, 4
    logits = torch.tensor([[1., 4., 2., 3., 0.]])
    batch = policy.queue(NS(next_token_logits=logits), {12: "q2"}, [])
    logits.zero_()
    assert batch.choices.tolist() == [[1, 1, 3, 2, 0]]


class Automaton:
    def __init__(self):
        self.inserted = []
    def insert(self, tokens):
        self.inserted.append(tuple(tokens))
    def build(self):
        pass


def test_q2_topk_novel_choice_is_used_even_when_argmax_agrees():
    assert merge_q1_deeper_topk((7, 8, 9, 10), (7, 20, 21, 8), 4) == (7, 8, 20, 9)
    assert merge_q1_deeper_topk((7, 8, 9, 10), (7, 8, 9, 10), 4) == (7, 8, 9, 10)


def test_q2_interleave_protects_q1_argmax_and_moves_q2_to_side_budget():
    assert merge_q1_deeper_topk((7, 8, 9, 10), (20, 21, 22, 23), 4,
                              policy="interleave") == (7, 20, 8, 21)
    assert merge_q1_deeper_topk((7, 8, 9, 10), (7, 20, 21, 8), 4,
                              policy="interleave") == (7, 8, 20, 9)


def test_prefix_gap_counts_completion_not_prompt_and_excludes_known_input():
    assert uncommitted_prefix_gap(1, 201, 200) == 0  # known c0
    assert uncommitted_prefix_gap(2, 201, 200) == 1  # c1 is still provisional
    assert uncommitted_prefix_gap(7, 203, 200) == 4
    assert uncommitted_prefix_gap(7, 207, 200) == 0
    import pytest
    with pytest.raises(ValueError):
        uncommitted_prefix_gap(7, 199, 200)


def test_late_overlay_delivery_requires_real_ancestry_and_full_prefix():
    source = PipelineLane(16, 1, 3, branch=10, context=(1, 2, 3))
    source.q1_tree_logit_overlay = (((1, 2, 3), (7, 20, 8, 21), 8),)
    child = PipelineLane(8, 2, 7, branch=11, parent_branch=10, context=(1, 2, 3, 7))
    grandchild = PipelineLane(4, 3, 8, branch=12, parent_branch=11, context=(1, 2, 3, 7, 8))
    sibling = PipelineLane(8, 2, 7, branch=13, parent_branch=9, context=child.context)
    bad_prefix = PipelineLane(8, 2, 7, branch=14, parent_branch=10, context=(1, 2, 30, 7))
    bad_index = PipelineLane(8, 3, 7, branch=15, parent_branch=10, context=child.context)
    lanes = [source, child, grandchild, sibling, bad_prefix, bad_index]
    parents = {11: 10, 12: 11, 13: 9, 14: 10, 15: 10}
    assert deliver_overlay_to_descendants(source, lanes, parents) == 2
    assert child.q1_tree_logit_overlay == grandchild.q1_tree_logit_overlay == source.q1_tree_logit_overlay
    assert not sibling.q1_tree_logit_overlay and not bad_prefix.q1_tree_logit_overlay
    assert not bad_index.q1_tree_logit_overlay
    assert deliver_overlay_to_descendants(source, lanes, parents) == 0


def test_prefix_gate_does_not_change_authoritative_history_and_reopens_on_commit():
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
    ex = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
    ex.echo_q1_tree_warmup_tokens = 0
    ex.echo_q1_tree_min_history_support = 1
    ex.echo_q1_tree_max_uncommitted_gap = 1
    ex.echo_q1_tree_block_ready_gate = False
    ex.q1_tree_skipped_prefix_gap = 0
    ex.tree_memory = NS(committed_tokens=[1, 2, 3], history_support=lambda context: 1)
    ex.request = NS(prefill_len=2)
    ex._q1_tree_yield_gate = NS(should_launch=lambda key: True)
    lane = PipelineLane(0, 4, 7, context=(1, 2, 3, 4, 5, 7))
    assert not ex.should_prefetch_q1_tree(lane)
    assert ex.tree_memory.committed_tokens == [1, 2, 3]
    assert ex.q1_tree_skipped_prefix_gap == 1
    ex.tree_memory.committed_tokens.extend([4, 5])
    assert ex.should_prefetch_q1_tree(lane)
    ex.echo_q1_tree_max_uncommitted_gap = -1
    assert ex.should_prefetch_q1_tree(PipelineLane(0, 20, 7))


def test_q2_overlay_preserves_q1_head_without_authoritative_insert():
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
    ex = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
    ex.echo_q1_tree = ex.echo_ordinary_q1_topk = ex.echo_ordinary_q2_topk = True
    ex.echo_q1_tree_target_logits = True
    ex.tree_memory = EchoQ1TwoTierMemory(Automaton(), [1, 2, 3], 3)
    ex.echo_q1_tree_overlay_delay_cycles = 0
    ex.tree_max_breadth = 4
    ex.metrics = {"pipeline_cycles": 4}
    ex.decisions = NS(topk_offset=1)
    ex.ordinary_q1_topk_rows = ex.ordinary_q2_topk_rows = ex.ordinary_q2_topk_changed_rows = 0
    lane = PipelineLane(stage=3, index=1, token=3, context=(1, 2, 3))
    ex._record_endpoint_topk(lane, "q1", [7, 7, 8, 9, 10])
    ex._record_endpoint_topk(lane, "q2", [20, 20, 21, 22, 23])
    assert lane.q1_topk == (7, 8, 9, 10)
    assert lane.q2_topk == (20, 21, 22, 23)
    assert lane.q1_tree_logit_overlay[-1][1] == (7, 8, 20, 9)
    assert ex.tree_memory.lookup_topk(lane.context) == (None, None)
    assert ex.tree_memory.automaton.inserted == [(1, 2, 3)]
    assert ex.ordinary_q2_topk_rows == ex.ordinary_q2_topk_changed_rows == 1
    ex._record_endpoint_topk(lane, "final", [30, 30, 31, 32, 33])
    assert lane.final_topk == (30, 31, 32, 33)
    assert ex.tree_memory.promoted_topk_rows == 0


def test_breadth_layout_clips_history_even_without_logit_refill():
    buffer = NS(candidates=[[3, 4, 5, 6, 7]])
    memory = EchoQ1TwoTierMemory(Automaton(), [1, 2, 3], 3)
    result, stats = refill_tree_with_context_logits(buffer, root_token=3, context=(1, 2, 3),
        memory=memory, branch_overlay=(), max_nodes=8, breadth=4, max_depth=3,
        spine_first=False, collect_shape_stats=True)
    tree = EchoQ1Tree.from_buffer(result, 3)
    assert tree.tokens == (3, 4, 5)
    assert stats.max_depth == 3


def test_breadth_refill_obeys_depth_and_node_budget():
    memory = EchoQ1TwoTierMemory(Automaton(), [1, 2, 3], 3)
    for ctx, topk in (((1, 2, 3), (4, 7, 8, 9)), ((2, 3, 4), (5, 6)), ((2, 3, 7), (10, 11))):
        memory.commit(ctx, topk, topk[0])
    result, stats = refill_tree_with_context_logits(NS(candidates=[[3]]), root_token=3,
        context=(1, 2, 3), memory=memory, branch_overlay=(), max_nodes=4, breadth=4,
        max_depth=2, spine_first=False, collect_shape_stats=True)
    tree = EchoQ1Tree.from_buffer(result, 3)
    assert tree.node_count <= 4
    assert max(result.position_ids) == 1
    assert stats.branching_points == 1

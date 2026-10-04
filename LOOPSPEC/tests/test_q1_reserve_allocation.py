"""Same GPU budget, causal draft-only changes to off-spine allocation."""
from types import SimpleNamespace as NS
import pytest

from sglang_recurrent.loopspec.echo_tree import EchoQ1Tree, refill_tree_with_context_logits


class Memory:
    def lookup_topk(self, context, overlay, current_cycle=None):
        return (context[-1] + 1, context[-1] + 100, context[-1] + 200), 'overlay'


def build(policy, budget=8, depth=6, reserve=2, history=None):
    buffer, stats = refill_tree_with_context_logits(
        NS(candidates=history or [[1]]), root_token=1, context=(90, 1),
        memory=Memory(), branch_overlay=(), current_cycle=3,
        max_nodes=budget, breadth=3, spine_first=True, max_depth=depth,
        spine_reserve_nodes=reserve, q1_priority=True, reserve_policy=policy,
        collect_shape_stats=True)
    return EchoQ1Tree.from_buffer(buffer, 1), stats


def test_spread_and_continuation_preserve_spine_but_allocate_backups_differently():
    trees = {policy: build(policy)[0] for policy in ('breadth', 'spread', 'continuation')}
    for tree in trees.values():
        assert tree.node_count == 8
        assert tuple(range(1, 7)) in [tuple(tree.tokens[i] for i in p) for p in tree.paths]
    assert set(trees['breadth'].tokens) == {1, 2, 3, 4, 5, 6, 101, 201}
    assert set(trees['spread'].tokens) == {1, 2, 3, 4, 5, 6, 101, 102}
    assert set(trees['continuation'].tokens) == {1, 2, 3, 4, 5, 6, 101, 102}
    spread = [tuple(trees['spread'].tokens[i] for i in p) for p in trees['spread'].paths]
    continuation = [tuple(trees['continuation'].tokens[i] for i in p) for p in trees['continuation'].paths]
    assert (1, 2, 102) in spread and (1, 101, 102) not in spread
    assert (1, 101, 102) in continuation and (1, 2, 102) not in continuation


@pytest.mark.parametrize('policy', ['breadth', 'spread', 'continuation', 'boundary'])
@pytest.mark.parametrize('budget', [1, 2, 4, 8, 16])
@pytest.mark.parametrize('depth', [1, 3, 6, 14])
def test_ancestor_closure_and_cap_for_all_sizes(policy, budget, depth):
    history = [[1, 50, 51, 52, 53], [1, 60]]
    tree, stats = build(policy, budget, depth, min(2, budget-1), history)
    assert 1 <= tree.node_count <= budget
    assert max(tree.depths) < depth
    for path in tree.paths:
        assert path[0] == 0
        assert tuple(tree.depths[i] for i in path) == tuple(range(len(path)))
    assert stats.main_spine_nodes + stats.non_spine_nodes == tree.node_count
    assert history == [[1, 50, 51, 52, 53], [1, 60]]


def test_invalid_policy_rejected():
    with pytest.raises(ValueError, match='policy'):
        build('oracle')


def test_boundary_covers_root_and_last_expandable_edge_not_a_guessed_tail():
    tree, stats = build('boundary')
    paths = [tuple(tree.tokens[i] for i in p) for p in tree.paths]
    assert tree.node_count == 8 and (1,2,3,4,5,6) in paths
    assert (1,101) in paths and (1,2,3,4,5,105) in paths
    assert (1,101,102) not in paths
    c=dict(stats.repair_statistics)
    assert c['boundary_root_heads']==c['boundary_frontier_heads']==1


def test_boundary_prefers_available_full_context_before_weak_deeper_alias():
    class Evidence(Memory):
        def lookup_topk(self,context,overlay,current_cycle=None):
            row, _=super().lookup_topk(context,overlay,current_cycle)
            return row, 'computed' if context[-1]==3 else 'overlay_backoff'
    buffer,stats=refill_tree_with_context_logits(NS(candidates=[[1]]),root_token=1,
        context=(90,1),memory=Evidence(),branch_overlay=(),current_cycle=3,
        max_nodes=8,breadth=3,spine_first=True,max_depth=6,spine_reserve_nodes=2,
        q1_priority=True,reserve_policy='boundary')
    tree=EchoQ1Tree.from_buffer(buffer,1)
    assert (1,2,3,103) in [tuple(tree.tokens[i] for i in p) for p in tree.paths]
    assert dict(stats.repair_statistics)['boundary_exact_heads']==1

from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch

from sglang_recurrent.loopspec.echo_tree import EchoQ1Tree
from sglang_recurrent.loopspec.ouro_root_repairs import (
    OuroRootRepairs, append_repair_roots, repair_tokens,
)
from sglang_recurrent.loopspec.q1_future import FutureQ1Logits
from sglang_recurrent.loopspec.q1_state_reuse import Q1StateReuse, tree_input_contexts
from sglang_recurrent.loopspec.pipeline import PipelineLane


def pair():
    parent = PipelineLane(2, 2, 8, branch=1, parent_branch=0,
        context=(7, 8), first_token=9, q1_topk=(9, 20, 30, 40))
    root = PipelineLane(0, 3, 9, branch=2, parent_branch=1, origin_stage=0,
        context=(7, 8, 9))
    return root, parent


def branching():
    tokens = (9, 10, 11, 12, 13, 14, 15, 16)
    paths = ((0, 1, 3, 4, 6, 7), (0, 2, 5))
    ancestors, depths = {}, {}
    for path in paths:
        for i, node in enumerate(path):
            ancestors[node], depths[node] = set(path[:i+1]), i
    return EchoQ1Tree(tokens, tuple(depths[n] for n in range(8)),
        tuple(tuple(m in ancestors[n] for m in range(8)) for n in range(8)),
        paths, ('history',)*8)


@pytest.mark.parametrize('maximum', [1, 2])
def test_only_real_complete_parent_q1_candidates(maximum):
    root, parent = pair()
    args = dict(maximum=maximum, committed_index=1, proposal_stage=0)
    assert repair_tokens(root, parent, **args) == (20, 30)[:maximum]
    parent.second_token = 30
    assert repair_tokens(root, parent, **args) == (30, 20)[:maximum]
    parent.second_token = 99  # unknown q1 evidence is not an allowed extra row
    assert repair_tokens(root, parent, **args) == (20, 30)[:maximum]


@pytest.mark.parametrize('fault', ['prefix', 'index', 'branch', 'token', 'pending', 'topk', 'committed'])
def test_never_use_suffix_alias_or_wrong_parent(fault):
    root, parent = pair()
    if fault == 'prefix': root.context = (99, 8, 9)
    if fault == 'index': parent.index = 1
    if fault == 'branch': parent.branch = 99
    if fault == 'token': parent.token = 99
    if fault == 'pending': parent.stage = 0
    if fault == 'topk': parent.q1_topk = ()
    assert repair_tokens(root, parent, maximum=2,
        committed_index=3 if fault == 'committed' else 1, proposal_stage=0) == ()


@pytest.mark.parametrize('alternates', [(20,), (20, 30)])
def test_fixed_budget_retains_main_spine_and_disjoint_absolute_root_positions(alternates):
    original = branching()
    forest = append_repair_roots(original, alternates, budget=8)
    assert forest.node_count == 8
    assert tuple(forest.tokens[n] for n in max(forest.paths, key=len)) == (9, 10, 12, 13, 15, 16)
    assert tuple(forest.tokens[n] for n in forest.repair_roots) == alternates
    assert all(forest.depths[n] == 0 for n in forest.repair_roots)
    assert forest.absolute_positions(10)[list(forest.repair_roots)].tolist() == [10]*len(alternates)
    for n in forest.repair_roots:
        assert [i for i, visible in enumerate(forest.ancestor_mask[n]) if visible] == [n]
    assert not any(forest.ancestor_mask[n][r] for n in range(8-len(alternates)) for r in forest.repair_roots)
    ancestors, sums = forest.decode_ancestors(8)
    for n in forest.repair_roots:
        assert ancestors[n, 0] == n and sums[n+1] - sums[n] == 1
    identities = tree_input_contexts((7, 8, 9), 3, forest)
    assert tuple(identities[n] for n in forest.repair_roots) == tuple(((7, 8, t), 3) for t in alternates)


def test_auxiliary_rows_never_form_an_accepted_main_path():
    forest = append_repair_roots(branching(), (20, 30), budget=8)
    # Main root predicts an auxiliary token; it MUST stop, not treat the
    # same-position repair input as a causal successor or accepted token.
    selected = forest.select_greedy_path_from_predictions([20]*8)
    assert selected.node_indices == (0,) and selected.next_token == 20
    assert all(n not in forest.repair_roots for path in forest.paths for n in path)


def test_root_only_cache_snapshots_real_auxiliary_rows_and_owns_only_their_slots():
    retained, released = [], []
    cache = Q1StateReuse(lambda slots:retained.extend(slots),
                         lambda slots:released.extend(slots), mode='reuse', scope='tree_roots')
    forest = append_repair_roots(branching(), (20,), budget=8)
    hidden = torch.arange(32).reshape(8, 4).float()
    before = hidden.clone()
    cache.capture_tree(NS(index=3, context=(7, 8, 9)), forest, hidden, None,
        (('core', 0, NS(seq_len=6, pending_parent_req_pool_idx=None), 6, tuple(range(10, 18))),),
        ((100, 101),)*8, [100]*8, position=6, cycle=2, read_bound=0,
        selected_nodes=(0,))
    hidden.fill_(999)
    assert set(cache.entries) == {(7, 8, 20)} and retained == [17]
    entry = cache.entries[(7, 8, 20)]
    assert torch.equal(entry.hidden, before[7]) and entry.position == 6
    assert entry.roles == (('core', 0, 17),) and entry.input_index == 3
    child = PipelineLane(0, 3, 20, branch=5, parent_branch=1, origin_stage=2, context=(7, 8, 20))
    assert cache.find(child, position=6, cycle=3, read_bound=0) is entry
    child.context = (99, 8, 20)
    assert cache.find(child, position=6, cycle=3, read_bound=0) is None
    cache.close()
    assert released == [17]


def test_future_logits_remain_exact_context_and_never_appear_below_main_root():
    forest = append_repair_roots(branching(), (20,), budget=8)
    cache = FutureQ1Logits()
    cache.stage((7, 8, 9), forest, ((100,),)*8, (0,), available_cycle=2, bonus_token=100)
    assert cache.lookup((7, 8, 20), cycle=2) == (100,)
    assert cache.lookup((7, 8, 9, 20), cycle=2) is None
    cache.prune((7, 8, 9))
    assert cache.lookup((7, 8, 20), cycle=2) is None


def test_forest_attention_equals_independent_same_prefix_roots():
    forest = append_repair_roots(branching(), (20, 30), budget=8)
    gen = torch.Generator().manual_seed(1)
    prefix, width = 5, 8
    q = torch.randn(width, 7, generator=gen, dtype=torch.float64)
    k = torch.randn(prefix+width, 7, generator=gen, dtype=torch.float64)
    v = torch.randn(prefix+width, 7, generator=gen, dtype=torch.float64)
    mask = forest.custom_mask(prefix).reshape(width, prefix+width)
    result = (q @ k.T).masked_fill(~mask, float('-inf')).softmax(-1) @ v
    for root in forest.repair_roots:
        visible = list(range(prefix)) + [prefix + root]
        native = (q[root] @ k[visible].T).softmax(-1) @ v[visible]
        torch.testing.assert_close(result[root], native, atol=1e-12, rtol=1e-12)


def test_policy_is_inactive_on_authoritative_root_and_never_expands_node_budget():
    root, parent = pair()
    policy = OuroRootRepairs(2)
    tree = branching()
    assert policy.propose(tree, root, parent, budget=8,
        committed_index=3, proposal_stage=0) is tree
    forest = policy.propose(tree, root, parent, budget=8, committed_index=1, proposal_stage=0)
    assert forest.node_count == tree.node_count
    assert policy.counts['auxiliary_rows'] == policy.counts['displaced_rows'] == 2


@pytest.mark.parametrize('tokens,budget', [((9,), 8), ((20, 20), 8), ((20, 30, 40), 8), ((20,), 0), ((-1,), 8)])
def test_invalid_forests_fail_before_gpu_work(tokens, budget):
    with pytest.raises(ValueError):
        append_repair_roots(branching(), tokens, budget=budget)


def test_cache_rejects_any_auxiliary_root_that_sees_a_different_alternative():
    forest = append_repair_roots(branching(), (20,), budget=8)
    mask = [list(row) for row in forest.ancestor_mask]
    mask[7][0] = True
    with pytest.raises(ValueError, match='only itself'):
        tree_input_contexts((7, 8, 9), 3, replace(forest, ancestor_mask=tuple(tuple(r) for r in mask)))

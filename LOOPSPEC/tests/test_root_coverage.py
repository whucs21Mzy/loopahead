import importlib
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.echo_tree import EchoQ1Tree, refill_tree_with_context_logits
from sglang_recurrent.loopspec.q1_evidence import Q1TopKEvidence


class Memory:
    def __init__(self, rows):
        self.rows, self.lookups = rows, []
    def lookup_topk_evidence(self, context, overlay, current_cycle=None):
        self.lookups.append((context, current_cycle))
        value = self.rows.get(context)
        if isinstance(value, Q1TopKEvidence):
            return value
        return Q1TopKEvidence(tuple(value) if value else None,
            'overlay' if value else None, len(context) if value else 0,
            'full_context' if value else 'none')


def build(rows, *, budget=8, depth=6, breadth=3, weak='all', stats=True, history=None):
    m = Memory(rows)
    b, s = refill_tree_with_context_logits(NS(candidates=history or [[1]]),
        root_token=1, context=(90,1), memory=m, branch_overlay=(), current_cycle=5,
        max_nodes=budget, max_depth=depth, breadth=breadth, spine_first=True,
        q1_priority=True, spine_reserve_nodes=0, reserve_policy='root_cover',
        root_weak_tail=weak, collect_rank_stats=stats, collect_shape_stats=True)
    return EchoQ1Tree.from_buffer(b, 1), dict(s.repair_statistics), m


def routes(tree):
    return [tuple(tree.tokens[i] for i in route) for route in tree.paths]


def main_rows():
    rows = {(90,) + tuple(range(1,t+1)): (t+1,) for t in range(1,6)}
    rows[(90,1)] = (2,101,201,301)
    return rows


def test_true_root_top3_cannot_be_displaced_by_top2_tails():
    rows = main_rows()
    rows.update({(90,1,101): (111,), (90,1,101,111): (112,),
                 (90,1,2): (3,102,202)})
    tree, stats, _ = build(rows)
    assert (1,2,3,4,5,6) in routes(tree)
    assert (1,101) in routes(tree) and (1,201) in routes(tree)
    assert 102 not in tree.tokens and 111 not in tree.tokens and 301 not in tree.tokens
    assert tree.node_count == 8
    assert stats['root_cover_rank2_selected'] == stats['root_cover_rank3_selected'] == 1


def test_root_top3_does_not_require_any_candidate_continuation():
    tree, stats, _ = build({(90,1): (2,101,201)}, weak='context')
    assert tree.tokens == (1,2,101,201) and tree.node_count == 4
    assert stats['root_cover_tail_nodes'] == 0


def test_root_coverage_comes_before_any_continuation_even_with_zero_spine_reserve():
    tree, _, _ = build(main_rows(), budget=4)
    assert tree.tokens == (1,2,101,201)


def test_real_context_tail_wins_over_lexical_main_tail():
    rows = main_rows()
    rows[(90,1,2)] = Q1TopKEvidence((3,), 'backoff', 1, 'suffix')
    rows.update({(90,1,101): (111,), (90,1,101,111): (112,),
                 (90,1,101,111,112): (113,), (90,1,101,111,112,113): (114,)})
    tree, stats, _ = build(rows)
    assert (1,101,111,112,113,114) in routes(tree)
    assert (1,2) in routes(tree) and (1,201) in routes(tree)
    assert stats['root_cover_tail_full_context_nodes'] == 4
    assert stats.get('root_cover_tail_suffix_one_nodes', 0) == 0


@pytest.mark.parametrize('span,allowed', [(1,False),(2,True),(3,True)])
def test_context_ablation_filters_weak_tails_not_root_alternatives(span, allowed):
    row = Q1TopKEvidence((2,101,201), 'backoff', 1, 'suffix')
    rows = {(90,1):row, (90,1,2):Q1TopKEvidence((3,), 'backoff', span, 'suffix')}
    tree, stats, _ = build(rows, weak='context')
    assert set((2,101,201)) <= set(tree.tokens)
    assert (3 in tree.tokens) == allowed
    assert stats['root_cover_weak_tail_blocked'] == int(not allowed)


def test_no_logits_never_invents_ranks_or_third_history_candidate():
    tree, stats, _ = build({}, history=[[1,11,12],[1,21,22,23],[1,31]])
    assert (1,21,22,23) in routes(tree) and (1,11,12) in routes(tree)
    assert 31 not in tree.tokens and stats['root_cover_rank3_selected'] == 0
    assert stats['root_cover_tail_history_nodes'] == 3


@pytest.mark.parametrize('budget', [1,2,3,4,6,8,16])
@pytest.mark.parametrize('depth', [1,2,4,6])
def test_budget_and_ancestry_never_change(budget, depth):
    tree, _, _ = build(main_rows(), budget=budget, depth=depth)
    assert tree.node_count <= budget and max(tree.depths) < depth
    for path in tree.paths:
        for offset, node in enumerate(path):
            assert {i for i,v in enumerate(tree.ancestor_mask[node]) if v} == set(path[:offset+1])


def test_diagnostics_do_not_issue_more_queries_or_rewrite_cached_rank():
    a, s1, m1 = build(main_rows(), stats=False)
    b, s2, m2 = build(main_rows(), stats=True)
    assert (a.tokens, a.paths, a.ancestor_mask) == (b.tokens, b.paths, b.ancestor_mask)
    assert s1 == s2 and m1.lookups == m2.lookups
    assert len(m1.lookups) == len(set(m1.lookups))
    assert b.cached_q1_ranks[b.tokens.index(201)] == 3


def test_benchmark_tail_ablation_only_changes_one_switch():
    sys.path.insert(0, str(Path(__file__).parents[1]/'scripts'))
    bm = importlib.import_module('benchmark_raven_root_coverage')
    specs = {s['name']:s for s in bm.arms(timing_only=True)}
    a,b = specs['root3_all'],specs['root3_context']
    assert {k:v for k,v in a.items() if k not in ('name','env')} == {
        k:v for k,v in b.items() if k not in ('name','env')}
    assert {k for k in a['env'] if a['env'][k] != b['env'][k]} == {'LOOPSPEC_Q1_TREE_ROOT_WEAK_TAIL'}
    assert (a['nodes'],a['depth'],a['K'],a['gate']) == (8,6,8,2)
    assert a['env']['LOOPSPEC_RAVEN_JOINT_Q1_K'] == '1'
    assert a['env']['LOOPSPEC_RAVEN_JOINT_Q1_POST'] == '1'

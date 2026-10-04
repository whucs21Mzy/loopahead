from types import SimpleNamespace as NS
import importlib
from pathlib import Path
import sys

import pytest

from sglang_recurrent.loopspec.echo_tree import EchoQ1Tree, refill_tree_with_context_logits


class Memory:
    def __init__(self, rows):
        self.rows = rows
        self.lookups = []
    def lookup_topk(self, context, overlay, current_cycle=None):
        self.lookups.append((context, current_cycle))
        row = self.rows.get(context)
        return (row, 'overlay') if row else (None, None)


def build(rows, *, budget=16, min_tail=2, span=3, breadth=3, history=None, stats=True):
    memory = Memory(rows)
    buffer, refill = refill_tree_with_context_logits(NS(candidates=history or [[1]]),
        root_token=1, context=(90, 1), memory=memory, branch_overlay=(),
        current_cycle=5, max_nodes=budget, breadth=breadth, spine_first=True,
        max_depth=6, spine_reserve_nodes=2, q1_priority=True,
        reserve_policy='context_repair', shallow_repair_depth=2,
        repair_span=span, repair_min_tail=min_tail,
        collect_shape_stats=True, collect_rank_stats=stats)
    return EchoQ1Tree.from_buffer(buffer, 1), dict(refill.repair_statistics), memory


def main_rows():
    return {(90,) + tuple(range(1, token+1)): (token+1,) for token in range(1, 6)}


def routes(tree):
    return [tuple(tree.tokens[i] for i in route) for route in tree.paths]


def test_context_specific_third_gate_does_not_apply_globally():
    rows = main_rows()
    rows.update({(90, 1): (2, 101, 201, 301), (90, 1, 2): (3, 102, 202, 302),
        (90, 1, 201): (211,), (90, 1, 201, 211): (212,)})
    tree, stats, _ = build(rows)
    assert 201 in tree.tokens and 202 not in tree.tokens and 301 not in tree.tokens
    assert (1, 201, 211, 212) in routes(tree)
    assert (1, 2, 3, 4, 5, 6) in routes(tree)
    assert stats['repair_third_considered'] == 2
    assert stats['repair_third_eligible'] == stats['repair_third_opened'] == 1
    assert stats['repair_third_short'] == 1


@pytest.mark.parametrize('min_tail,opens', [(0, True), (1, True), (2, False)])
def test_gate_requires_actual_candidate_context_continuations(min_tail, opens):
    rows = main_rows()
    rows.update({(90, 1): (2, 101, 201), (90, 1, 201): (211,)})
    tree, stats, _ = build(rows, min_tail=min_tail)
    assert (201 in tree.tokens) == opens
    assert stats['repair_third_opened'] == int(opens)


def test_budget_goes_to_first_repair_tail_before_next_sibling():
    rows = main_rows()
    rows.update({(90, 1): (2, 101, 201), (90, 1, 101): (111,),
        (90, 1, 101, 111): (112,), (90, 1, 201): (211,),
        (90, 1, 201, 211): (212,)})
    tree, stats, _ = build(rows, budget=9)
    assert tree.node_count == 9
    assert (1, 101, 111, 112) in routes(tree)
    assert 201 not in tree.tokens
    assert stats['repair_tail_nodes'] == 2
    assert stats['repair_third_budget_skipped'] == 1


def test_never_partially_admits_third_bundle_when_budget_is_short():
    rows = main_rows()
    rows.update({(90, 1): (2, 101, 201), (90, 1, 201): (211,),
        (90, 1, 201, 211): (212,)})
    tree, stats, _ = build(rows, budget=8)
    assert (1, 2, 3, 4, 5, 6) in routes(tree)
    assert tree.node_count <= 8 and 201 not in tree.tokens
    assert stats['repair_third_eligible'] == stats['repair_third_budget_skipped'] == 1


def test_raven_eight_node_budget_can_keep_six_node_spine_and_two_node_repair():
    rows = main_rows()
    rows.update({(90, 1): (2, 101, 201), (90, 1, 101): (111,),
        (90, 1, 101, 111): (112,), (90, 1, 201): (211,)})
    tree, stats, _ = build(rows, budget=8, span=2, min_tail=1)
    assert tree.node_count == 8
    assert (1, 2, 3, 4, 5, 6) in routes(tree)
    assert (1, 101, 111) in routes(tree)
    assert 201 not in tree.tokens and 112 not in tree.tokens
    assert stats['repair_bundles'] == stats['repair_tail_nodes'] == 1
    assert stats['repair_third_eligible'] == stats['repair_third_budget_skipped'] == 1


def test_spare_budget_extends_admitted_narrow_tail():
    rows = main_rows()
    rows.update({(90, 1): (2, 101), (90, 1, 101): (111, 999),
        (90, 1, 101, 111): (112,), (90, 1, 101, 111, 112): (113,),
        (90, 1, 101, 111, 112, 113): (114,)})
    tree, stats, _ = build(rows)
    assert (1, 101, 111, 112, 113, 114) in routes(tree)
    assert 999 not in tree.tokens and stats['repair_tail_nodes'] == 4


def test_missing_q1_row_preserves_longest_existing_history_spine():
    tree, stats, _ = build({}, history=[[1, 11, 12], [1, 21, 22, 23, 24, 25]])
    assert (1, 21, 22, 23, 24, 25) in routes(tree)
    assert stats['repair_spine_history_fallbacks'] == 1
    assert stats['repair_third_considered'] == 0


def test_missing_all_context_evidence_never_invents_continuation():
    tree, stats, _ = build({})
    assert tree.tokens == (1,)
    assert stats['repair_bundles'] == stats['repair_tail_nodes'] == 0


@pytest.mark.parametrize('budget', [6, 8, 9, 12, 16])
@pytest.mark.parametrize('min_tail', [0, 1, 2])
def test_budget_depth_and_causal_ancestry_invariants(budget, min_tail):
    class Complete:
        def lookup_topk(self, context, overlay, current_cycle=None):
            return tuple(context[-1] + d for d in (1, 100, 200, 300)), 'overlay_backoff'
    buffer, _ = refill_tree_with_context_logits(NS(candidates=[[1]]), root_token=1,
        context=(90, 1), memory=Complete(), branch_overlay=(), max_nodes=budget,
        breadth=3, spine_first=True, max_depth=6, spine_reserve_nodes=0 if budget == 6 else 2,
        q1_priority=True, reserve_policy='context_repair', repair_min_tail=min_tail)
    tree = EchoQ1Tree.from_buffer(buffer, 1)
    assert tree.node_count <= budget and max(tree.depths) < 6
    assert (1, 2, 3, 4, 5, 6) in routes(tree)
    parents = {c:p for route in tree.paths for p,c in zip(route, route[1:])}
    for parent in range(tree.node_count):
        assert sum(p == parent for p in parents.values()) <= (3 if tree.depths[parent] < 2 else 1)
    for path in tree.paths:
        for offset, node in enumerate(path):
            assert {i for i, visible in enumerate(tree.ancestor_mask[node]) if visible} == set(path[:offset+1])


def test_cycle_aware_cached_queries_are_not_repeated_for_diagnostics():
    rows = main_rows()
    rows.update({(90, 1): (2, 101, 201), (90, 1, 201): (211,),
        (90, 1, 201, 211): (212,)})
    a, stats1, m1 = build(rows, stats=False)
    b, stats2, m2 = build(rows, stats=True)
    assert (a.tokens, a.paths, a.ancestor_mask) == (b.tokens, b.paths, b.ancestor_mask)
    assert stats1 == stats2 and m1.lookups == m2.lookups
    assert len(m1.lookups) == len({ctx for ctx, cycle in m1.lookups})
    assert all(cycle == 5 for ctx, cycle in m1.lookups)
    assert not a.draft_topk and b.draft_topk[0] == (2, 101, 201)


@pytest.mark.parametrize('span,min_tail,breadth', [(0, 0, 3), (3, -1, 3), (3, 3, 3), (3, 2, 4)])
def test_invalid_repair_settings_fail_safely(span, min_tail, breadth):
    with pytest.raises(ValueError):
        build({}, span=span, min_tail=min_tail, breadth=breadth)


def benchmark_arms(root, *, timing_only=False):
    sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
    return {a['name']:a for a in importlib.import_module(
        'benchmark_ouro_context_repair').arms(root, timing_only=timing_only)}


def test_gate_ablation_only_changes_min_tail_and_preserves_pipeline(tmp_path):
    arms = benchmark_arms(tmp_path)
    control = arms['repair_all']
    for n in (1, 2):
        spec = arms['repair_tail' + str(n)]
        assert {k:v for k,v in spec.items() if k not in ('name','env')} == {
            k:v for k,v in control.items() if k not in ('name','env')}
        assert {k for k in spec['env'] if spec['env'][k] != control['env'][k]} == {
            'LOOPSPEC_Q1_TREE_REPAIR_MIN_TAIL'}
        assert (spec['nodes'], spec['depth'], spec['K'], spec['gate']) == (16,6,1,2)
        assert spec['env']['LOOPSPEC_OURO_JOINT_Q1_CORE'] == 'joined'
        assert spec['env']['LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS'] == '4,8,16'
        assert not spec.get('q1_only')


def test_timing_only_disables_diagnostics_not_gate(tmp_path):
    spec = benchmark_arms(tmp_path, timing_only=True)['repair_tail2']
    assert spec['env']['LOOPSPEC_Q1_TREE_STRUCTURE_LEDGER'] == '0'
    assert spec['env']['LOOPSPEC_Q1_TREE_SURVIVAL_RECORDS'] == '0'
    assert spec['env']['LOOPSPEC_Q1_TREE_REPAIR_MIN_TAIL'] == '2'

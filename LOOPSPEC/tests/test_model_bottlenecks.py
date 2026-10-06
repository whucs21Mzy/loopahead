from types import SimpleNamespace as NS
from pathlib import Path
import sys

import pytest

from sglang_recurrent.loopspec.ordinary_core_k import selected_core_k_widths
from sglang_recurrent.loopspec.ordinary_repair import OrdinaryRepairPolicy
from sglang_recurrent.loopspec.ordinary_prewarm import PrewarmEstimate
from test_ordinary_repair import parent


@pytest.mark.parametrize('S,K,q2', [(32,8,16),(32,4,16),(24,3,12),(4,1,2)])
def test_selective_admission_uses_full_path_risk_and_preserves_nearby_heads(S,K,q2):
    p = OrdinaryRepairPolicy(step_size=K, mode='top2_critical', stages=S,
        second_loop=q2, min_gain=0, frontier_window=2, min_survival=.05)
    rows = [parent(branch=i, index=i, stage=K) for i in range(1,5)]
    p.critical.estimate = lambda row, token, rows: PrewarmEstimate(
        token, .06 if row.branch != 2 else .03, 4, 5)
    candidates = p.candidates(rows, 0)
    assert [row.branch for row in candidates] == [1]
    assert p.counts['frontier_window_skips'] == 2
    assert p.counts['survival_skips'] == 1
    assert not any(row.q1_repair_offered for row in rows)
    # Moving FINAL unlocks a preserved CPU offer; no rewind or early commit.
    assert [row.branch for row in p.candidates(rows[2:], 2)] == [3,4]


@pytest.mark.parametrize('kw', [dict(frontier_window=-1), dict(min_survival=float('nan')),
    dict(min_survival=float('inf')), dict(min_survival=-.1)])
def test_invalid_selective_repair_settings_fail_closed(kw):
    with pytest.raises(ValueError):
        OrdinaryRepairPolicy(step_size=8, mode='top2_critical', stages=32, **kw)


def test_extra_K_graphs_only_capture_supported_explicit_widths_without_padding():
    assert selected_core_k_widths(range(1,33),16,'17,24') == (*range(1,18),24)
    assert selected_core_k_widths(range(1,33),16,'') == tuple(range(1,17))
    assert selected_core_k_widths([1,4,16,17],16,'17,17') == (1,4,16,17)
    for value in ('0','33','bad'):
        with pytest.raises(ValueError): selected_core_k_widths(range(1,33),16,value)


def test_cache_snapshot_cap_keeps_earliest_computed_divergence_and_exact_leases():
    import torch
    from sglang_recurrent.loopspec.echo_tree import EchoQ1Tree
    from sglang_recurrent.loopspec.q1_state_reuse import Q1StateReuse
    tree = EchoQ1Tree(tokens=(5,6,7,8,9), depths=(0,1,1,2,2),
        paths=((0,1,3),(0,2,4)), ancestor_mask=(
            (True,False,False,False,False),(True,True,False,False,False),
            (True,False,True,False,False),(True,True,False,True,False),
            (True,False,True,False,True)))
    pinned, released = [], []
    cache = Q1StateReuse(lambda slots:pinned.extend(slots), lambda slots:released.extend(slots),
        mode='reuse', scope='tree_heads', per_tree=1)
    hidden = torch.arange(20).reshape(5,4)
    records = [('core',0,NS(seq_len=6,pending_parent_req_pool_idx=None),6,(10,11,12,13,14))]
    cache.capture_tree(parent(index=3,context=(90,4,5)),tree,hidden,None,records,
        ((6,7),)*5,(6,8,9,1,2),position=6,cycle=1,read_bound=0,selected_nodes=(0,1))
    assert list(cache.entries) == [(90,4,5,7)]
    assert pinned == [12] and not released
    assert cache.counts['early_tree_eligible_snapshot_rows'] == 2
    assert cache.counts['early_tree_budget_omitted_rows'] == 1
    assert cache.counts['early_tree_snapshot_rows'] == 1
    cache.close()
    assert released == [12]


sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
@pytest.mark.parametrize('track,model,preset', [
    ('huginn','huginn-0125','raven_huginn_best.json'),
    ('olmo','Recurrent-OLMo-2-0425-train-recurrence-32','raven_olmo_s32_k4.json'),
    ('llama','Raven-Llama-3.2','raven_llama_repair_lean.json'),
    ('tiny','Recurrent-TinyLlama-3T-train-recurrence-32','raven_tinyllama_repair_lean.json')])
def test_profiles_preserve_full_target_and_fixed_tree_budget(track,model,preset,tmp_path):
    from benchmark_model_bottlenecks import specs
    root = Path(__file__).parents[1]
    arms = specs(root/'models'/model,track=track,preset=root/'configs'/preset,
                 cost_profile=tmp_path if track == 'olmo' else None)
    for s in arms:
        assert s['second'] == 16
        if s['arm'] == 'fusion':
            assert (s['nodes'],s['depth']) == (8,6)
            assert s['env']['LOOPSPEC_RAVEN_JOINT_Q1_CORE'] == 'joined'
    if track == 'olmo':
        assert all(s['env']['LOOPSPEC_RAVEN_ORDINARY_K_EXTRA_WIDTHS'].startswith('17,18,19')
                   for s in arms if s['arm'] == 'fusion' and s['name'] != 'fusion_k16')
        assert all(s['env']['LOOPSPEC_RAVEN_ORDINARY_K_EXTRA_WIDTHS'] == ''
                   for s in arms if s['arm'] != 'fusion')
        assert next(s for s in arms if s['name'] == 'fusion_k16')['env']['LOOPSPEC_RAVEN_ORDINARY_K_EXTRA_WIDTHS'] == ''
    if track == 'huginn':
        assert all(s['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR'] != 'off'
                   for s in arms if s['arm'] == 'fusion')


@pytest.mark.parametrize('track,name', [
    ('base','Ouro-1.4B'),('base','Ouro-2.6B'),
    ('thinking','Ouro-1.4B-Thinking'),('thinking','Ouro-2.6B-Thinking')])
def test_ouro_bottleneck_profiles_use_matched_operators_and_no_added_tree_rows(track,name):
    from benchmark_model_bottlenecks import specs
    arms = specs(Path(__file__).parents[1]/'models'/name,track=track)
    native = arms[0]
    assert native['env']['LOOPSPEC_OURO_NORM_FUSION'] == 'both'
    for s in arms[1:]:
        assert (s['K'],s['second'],s['nodes'],s['depth']) == (1,2,8,6)
        assert s['env']['LOOPSPEC_Q1_TREE_BONUS_PROBE'] == '0'
        assert s['env']['LOOPSPEC_OURO_NORM_FUSION'] == native['env']['LOOPSPEC_OURO_NORM_FUSION']


def test_active_row_admission_never_discards_existing_progress_or_cached_q1():
    from test_ordinary_repair import leaf
    p = OrdinaryRepairPolicy(step_size=8, mode='top2_critical', stages=32,
        second_loop=16, min_gain=0, max_active_rows=2)
    root, other = parent(), parent(branch=3)
    assert p.candidates([root,other],0)
    assert p.offer(root,[root,other]) is None
    assert not root.q1_repair_offered and p.counts['active_width_skips'] == 1
    other.q1_repair_parked = True
    assert p.offer(root,[root,other]) == 7
    existing = leaf(stage=16,state=8)
    assert p.offer(root,[root,other,existing]) is None
    assert (existing.stage,existing.state) == (16,8)


def test_raven_and_ouro_finish_trees_pass_actual_selected_nodes_to_cache():
    # Integration guard: without the selected path, tree_heads has no parent
    # anchors on Raven (and all/offpath copies already-progressing main rows).
    import ast
    path=Path(__file__).parents[1]/'sglang_recurrent/loopspec/request.py'
    tree=ast.parse(path.read_text())
    calls=[node for node in ast.walk(tree) if isinstance(node,ast.Call)
        and isinstance(node.func,ast.Attribute) and node.func.attr=='capture_tree']
    assert len(calls)==2
    for call in calls:
        kw=next(k for k in call.keywords if k.arg=='selected_nodes')
        assert ast.unparse(kw.value)=='path.node_indices'


@pytest.mark.parametrize('S,K',[(4,1),(12,2),(32,8),(32,4)])
def test_direct_conflict_parking_keeps_q2_alternative_and_preserves_final_authority(S,K):
    from test_ordinary_conflict import frontier
    from test_conflict_pipeline import ScriptedExecutor
    from sglang_recurrent.loopspec.ordinary_conflict import OrdinaryConflictParking
    from sglang_recurrent.loopspec.pipeline import continue_pipelined
    lanes,parents=frontier(K,S)
    saved=[vars(x).copy() for x in lanes]
    p=OrdinaryConflictParking(S,K,K-1,2*K-1,mode='park_deep',
        hold_mode='until_final',include_direct=True)
    assert p.plan(lanes,parents,cycle=1).held_branches=={1,2,3}
    assert [vars(x) for x in lanes]==saved
    ref=ScriptedExecutor(S,K,2*K)
    tested=ScriptedExecutor(S,K,2*K,mode='park_deep',hold='until_final')
    tested._ordinary_conflict.include_direct=True
    assert continue_pipelined(1,35,tested,initial_context=(90,))==continue_pipelined(
        1,35,ref,initial_context=(90,))
    assert ref.final_ids==tested.final_ids


def test_cost_rewards_separate_core_row_share_from_potential_wavefront_period_saving():
    from test_tree_cost_admission import policy,receipt
    share,wide=policy(step=4,full=1.3),policy(step=4,full=1.3,reward='wavefront')
    for p in (share,wide): p.settled(receipt(useful=2))
    assert not share.decide(normal=4,tree=8,prefix=200).launch
    assert wide.decide(normal=4,tree=8,prefix=200).launch
    assert wide.metrics()['q1_tree_cost_wavefront_reward']==1

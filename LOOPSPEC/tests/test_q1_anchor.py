from collections import Counter
from dataclasses import replace
import inspect
from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
from sglang_recurrent.loopspec.pipeline import PipelineLane, PipelineSchedule
from sglang_recurrent.loopspec.q1_anchor import (
    anchor_is_live, anchor_role_receipt, completed_q1_anchor, successor_history,
)
from sglang_recurrent.loopspec.q1_computed import ComputedQ1Logits


def setup_pair(S=32, K=8, *, prediction=40, topk=(40, 41)):
    parent = PipelineLane(K, 1, 30, state=17, branch=2, context=(10, 20, 30),
        first_token=prediction, q1_topk=topk)
    child = PipelineLane(0, 2, prediction, branch=3, parent_branch=2,
        origin_stage=K - 1, context=parent.context + (prediction,))
    cache = ComputedQ1Logits()
    cache.publish(parent.context, topk, input_index=1, position=11,
        source='ordinary', available_cycle=3)
    kwargs = dict(steps=K, stages=S, prefill_len=10, cycle=3,
        committed_length=1, committed_context=(10, 20))
    return parent, child, cache, kwargs


def receipt(parent, child, cache, kwargs):
    return completed_q1_anchor(parent, child, cache, **kwargs)


def role_manager(anchor, K, *, pre=True, post=True):
    def cursor(stage):
        return NS(seq_len=anchor.position + 1, req_pool_idx=100 + stage,
            pending_parent_req_pool_idx=None, owned_kv_slots=[200 + stage])
    node = NS(pre_cursors={0: cursor(0)} if pre else {},
        core_cursors={i: cursor(i) for i in range(K)},
        post_cursors={K - 1: cursor(K)} if post else {})
    return NS(_branch_nodes={anchor.branch: node})


@pytest.mark.parametrize('S,K', [(4, 1), (16, 2), (32, 4), (32, 8), (64, 8)])
def test_reuse_retains_hidden_slot_progress_and_consumes_only_known_edge(S, K):
    parent, child, cache, kw = setup_pair(S, K)
    before = replace(parent), replace(child), dict(cache.counts)
    anchor = receipt(parent, child, cache, kw)
    assert anchor.state == 17 and anchor.stage == K and anchor.position == 11
    assert anchor_is_live(anchor, parent, child, steps=K, stages=S)
    assert (parent, child, dict(cache.counts)) == before
    # The anchor readout predicts child; it is NOT child's own q1 readout.
    assert cache.lookup(child.context, cycle=3, record=False) is None


@pytest.mark.parametrize('target,field,value', [
    ('parent', 'branch', 99), ('parent', 'index', 5), ('parent', 'state', None),
    ('parent', 'stage', 0), ('parent', 'stage', 9), ('parent', 'stage', 32),
    ('parent', 'first_token', 41), ('parent', 'token', 99),
    ('parent', 'context', (99, 20, 30)), ('parent', 'q1_topk', (40, 99)),
    ('parent', 'q1_block_suspended', True),
    ('child', 'stage', 8), ('child', 'state', 18),
    ('child', 'parent_branch', 99), ('child', 'index', 5),
    ('child', 'origin_stage', 15), ('child', 'token', 41),
    ('child', 'context', (99, 20, 30, 40)),
    ('child', 'prefetched_q1', object()),
])
def test_identity_ancestry_and_progress_fail_closed(target, field, value):
    parent, child, cache, kw = setup_pair()
    setattr(parent if target == 'parent' else child, field, value)
    assert receipt(parent, child, cache, kw) is None


@pytest.mark.parametrize('change', [dict(cycle=2), dict(prefill_len=11),
    dict(committed_length=2), dict(committed_context=(99, 20))])
def test_metadata_availability_and_full_committed_prefix_guard(change):
    parent, child, cache, kw = setup_pair()
    assert receipt(parent, child, cache, {**kw, **change}) is None
    cache.rows.clear()
    assert receipt(parent, child, cache, kw) is None


def test_native_argmax_not_topk_tie_order_controls_first_edge():
    parent, child, cache, kw = setup_pair(prediction=41, topk=(40, 41))
    anchor = receipt(parent, child, cache, kw)
    assert anchor.prediction == 41 and anchor.topk[0] == 40
    history, paths = successor_history(NS(candidates=[[30, 40, 99], [30, 41, 50]]), anchor)
    assert paths == 1 and history.candidates == [[41, 50]]


def test_liveness_accepts_progress_not_recycled_state_or_changed_ancestry():
    parent, child, cache, kw = setup_pair()
    anchor = receipt(parent, child, cache, kw)
    parent.stage = 24
    assert anchor_is_live(anchor, parent, child, steps=8, stages=32)
    for change in [dict(state=99), dict(stage=0), dict(stage=32),
                   dict(q1_topk=(40, 99)), dict(context=(99, 20, 30)),
                   dict(q1_block_suspended=True)]:
        assert not anchor_is_live(anchor, replace(parent, **change), child, steps=8, stages=32)
    assert not anchor_is_live(anchor, None, child, steps=8, stages=32)


@pytest.mark.parametrize('pre,post,K', [(False, False, 1), (True, True, 8), (True, False, 4)])
def test_per_role_kv_receipt_is_read_only_and_exact(pre, post, K):
    parent, child, cache, kw = setup_pair(32, K)
    anchor = receipt(parent, child, cache, kw)
    manager = role_manager(anchor, K, pre=pre, post=post)
    roles = anchor_role_receipt(manager, anchor, steps=K, pre_attention=pre, post_attention=post)
    assert len(roles) == K + int(pre) + int(post)
    assert all(row[3] == 12 for row in roles)
    source = inspect.getsource(anchor_role_receipt)
    assert 'get_cursor(' not in source and '.clone(' not in source and '.wait(' not in source
    assert '.synchronize(' not in source and '.cpu(' not in source


@pytest.mark.parametrize('role,stage,change', [
    ('pre', 0, dict(seq_len=11)), ('core', 3, dict(seq_len=13)),
    ('post', 7, dict(pending_parent_req_pool_idx=99)),
    ('core', 7, dict(owned_kv_slots=[])),
])
def test_missing_lazy_or_long_role_cursor_cannot_authorize_reuse(role, stage, change):
    parent, child, cache, kw = setup_pair()
    anchor = receipt(parent, child, cache, kw)
    manager = role_manager(anchor, 8)
    cursor = getattr(manager._branch_nodes[2], role + '_cursors')[stage]
    for key, value in change.items():
        setattr(cursor, key, value)
    assert anchor_role_receipt(manager, anchor, steps=8, pre_attention=True, post_attention=True) is None


def test_successor_history_drops_virtual_root_and_known_wrong_branches():
    parent, child, cache, kw = setup_pair()
    anchor = receipt(parent, child, cache, kw)
    history, paths = successor_history(NS(candidates=[[30], [30, 41, 90], [30, 40, 50], [30, 40, 50]]),
        anchor, fallback=NS(candidates=[[40, 60], [40, 50]]))
    assert paths == 2 and history.candidates == [[40, 50], [40, 60]]
    from sglang_recurrent.loopspec.echo_tree import EchoQ1Tree
    tree = EchoQ1Tree.from_buffer(history, 40)
    assert tree.tokens == (40, 50, 60) and tree.paths == ((0, 1), (0, 2))
    assert successor_history(NS(candidates=[[30, 41]]), anchor)[0].candidates == [[40]]
    with pytest.raises(ValueError, match='different input root'):
        successor_history(NS(candidates=[[99, 40]]), anchor)
    with pytest.raises(ValueError, match='successor history root mismatch'):
        successor_history(NS(candidates=[[30]]), anchor, fallback=NS(candidates=[[41]]))


def test_combined_anchor_history_cannot_exceed_successor_gpu_budget():
    from sglang_recurrent.loopspec.echo_tree import EchoQ1Tree
    parent, child, cache, kw = setup_pair()
    anchor = receipt(parent, child, cache, kw)
    buffer, _ = successor_history(NS(candidates=[[30, 40, 50, 60, 70]]), anchor,
        fallback=NS(candidates=[[40, 80, 90]]), max_nodes=4, max_depth=3)
    tree = EchoQ1Tree.from_buffer(buffer, 40)
    assert tree.tokens == (40, 50, 80, 60) and max(tree.depths) == 2


def executor_for_pair(mode='prefer'):
    parent, child, cache, kw = setup_pair()
    ex = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
    ex.schedule = PipelineSchedule(32, 8, 2, live_row_capacity=64)
    ex._q1_tree_anchor_mode, ex._q1_anchor_counts = mode, Counter()
    ex._q1_anchor_live = {parent.branch: parent, child.branch: child}
    ex._tree_committed_length = kw['committed_length']
    ex._tree_committed_context = kw['committed_context']
    ex.tree_memory = NS(computed_logits=cache)
    ex.metrics = dict(pipeline_cycles=2)
    ex.request = NS(prefill_len=10, branch_manager=None, has_pre_attention=True, has_post_attention=True)
    ex._tree_root_policy, ex.echo_q1_tree = 'reliable', True
    ex._tree_known_lanes = {}
    ex._tree_root_counts = Counter()
    ex.max_new_tokens, ex.echo_q1_tree_depth, ex.echo_q1_block_bonus_tree_cache = 30, 6, False
    ex.should_prefetch_q1_tree = lambda _: True
    return ex, parent, child, cache


def test_root_selector_uses_completed_parent_without_rewinding_either_lane():
    ex, parent, child, cache = executor_for_pair()
    before = replace(parent)
    chosen = ex.select_next_q1_tree_root((parent, child), 1, (10, 20))
    assert chosen is child and child.pending_q1_tree_max_accept == 6
    assert child.q1_expansion_anchor.state == parent.state == 17 and parent == before
    assert cache.counts['hits'] == 0  # Selection is a peek, not consumption.
    assert ex._q1_anchor_counts['eligible'] == ex._q1_anchor_counts['selected'] == 1


def test_consumption_checks_live_state_kv_and_records_real_cache_access():
    ex, parent, child, cache = executor_for_pair()
    child.q1_expansion_anchor = ex._computed_q1_anchor(child)
    ex.request.branch_manager = role_manager(child.q1_expansion_anchor, 8)
    anchor = ex._consume_q1_anchor(child)
    assert anchor.branch == parent.branch and cache.counts['hit_ordinary'] == 1
    assert ex._q1_anchor_counts['consumed'] == 1
    assert ex._q1_anchor_counts['borrowed_roles'] == 10
    assert parent.state == 17 and parent.stage == 8
    parent.state = 99
    assert ex._consume_q1_anchor(child) is None
    assert cache.counts['hits'] == 1 and ex._q1_anchor_counts['stale_receipt'] == 1


def test_no_silent_cache_hit_when_role_kv_is_missing():
    ex, parent, child, cache = executor_for_pair()
    child.q1_expansion_anchor = ex._computed_q1_anchor(child)
    ex.request.branch_manager = NS(_branch_nodes={})
    assert ex._consume_q1_anchor(child) is None
    assert cache.counts['hits'] == 0 and ex._q1_anchor_counts['kv_unavailable'] == 1


def test_only_mode_does_not_pick_unanchored_stage0_root():
    ex, parent, child, cache = executor_for_pair('only')
    cache.rows.clear()
    assert ex.select_next_q1_tree_root((parent, child), 1, (10, 20)) is None
    assert child.pending_q1_tree_max_accept == 0 and parent.stage == 8


def test_publisher_absolute_position_matches_real_last_prompt_position():
    from test_q1_computed import executor
    ex = executor()
    assert ex._publish_computed_q1((1, 2, 3), 1, 3, (4, 5), source='ordinary')
    cached = ex.tree_memory.computed_logits.rows[(1, 2, 3)]
    assert cached.position == ex.request.prefill_len + 1


def test_anchor_never_installs_parent_hidden_on_child_or_adds_readbacks():
    selection = inspect.getsource(LosslessLoopSpecExecutor._computed_q1_anchor)
    consumption = inspect.getsource(LosslessLoopSpecExecutor._consume_q1_anchor)
    for source in (selection, consumption):
        assert '.cpu(' not in source and '.clone(' not in source and '.synchronize(' not in source
        assert '.forward(' not in source and 'child.state =' not in source and 'parent.stage =' not in source
    launch = inspect.getsource(LosslessLoopSpecExecutor.launch_prefetch_q1_tree)
    assert 'lane, tree, max_accept=verify_depth' in launch
    assert 'pending.prefix != anchor.position + 1' in launch
    assert 'pending.computed_anchor = anchor' in launch


def test_benchmark_pairs_change_only_anchor_mode():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from benchmark_raven_q1_anchor import arms, FLAG
    specs = {spec['name']: spec for spec in arms(timing_only=True)}
    control = specs['computed_control']
    for name in ('completed_anchor_prefer', 'completed_anchor_only'):
        arm = specs[name]
        assert {k: v for k, v in arm.items() if k not in ('name', 'env')} == {
            k: v for k, v in control.items() if k not in ('name', 'env')}
        assert {k: v for k, v in arm['env'].items() if k != FLAG} == {
            k: v for k, v in control['env'].items() if k != FLAG}
        assert arm['nodes'] == 8 and arm['depth'] == 6 and arm['K'] == 8


def test_launch_graph_contains_only_successors_and_leaves_anchor_progress_intact():
    from unittest.mock import Mock
    from test_q1_continuation_bridge import executor_and_tail
    ex, child = executor_and_tail()
    parent = ex._tree_known_lanes[child.parent_branch]
    parent.q1_topk = (child.token, 99)
    cache = ComputedQ1Logits()
    cache.publish(parent.context, parent.q1_topk, input_index=parent.index,
        position=ex.request.prefill_len + parent.index, source='ordinary', available_cycle=6)
    ex.tree_memory.computed_logits = cache
    ex._q1_anchor_live, ex._q1_anchor_counts = {parent.branch: parent}, Counter()
    child.q1_expansion_anchor = ex._computed_q1_anchor(child)
    ex.request.branch_manager = role_manager(child.q1_expansion_anchor, 2, pre=False, post=False)
    ex.echo_q1_tree_nodes, ex.echo_q1_tree_depth = 8, 6
    ex.tree_memory.retrieve_history = Mock(side_effect=lambda ctx, budget, chain, **kw:
        NS(candidates=[([parent.token, child.token, 13, 14] if ctx == parent.context
                        else [child.token, 13, 14])[:budget]]))
    ex.request.launch_q1_tree.return_value = NS(prefix=ex.request.prefill_len + child.index,
                                               graph_width=4)
    before = replace(parent)
    tree, pending = ex.launch_prefetch_q1_tree(child, max_accept=6)
    args, kwargs = ex.request.launch_q1_tree.call_args
    assert args == (child, tree) and tree.tokens == (12, 13, 14)
    assert kwargs['requested_budget'] == 8 and kwargs['max_accept'] == 6
    assert parent == before and parent.stage == 8 and child.stage == 0 and child.state is None
    assert pending.prefix == pending.computed_anchor.position + 1
    assert ex._q1_anchor_counts['suffix_nodes'] == 3
    assert ex._q1_anchor_counts['cached_logical_roots'] == 1
    assert child.q1_expansion_anchor is None and cache.counts['hits'] == 1


def test_generation_log_preserves_anchor_counts_and_no_fake_future_hits():
    import json
    from unittest.mock import Mock
    from sglang_recurrent.server.metrics import log_decode_metrics
    logger = Mock()
    stats = dict(pipeline_cycles=1, pre_rows=1, recurrent_rows=1, post_rows=1,
        verified_proposals=1, first_rejections=0, second_verifications=0,
        second_acceptances=0, second_rejections=0, q1_tree_anchor_consumed=5,
        q1_tree_anchor_launches=5, q1_tree_coverage_computed_hits=5)
    log_decode_metrics(logger, 1, 1., stats)
    args = logger.info.call_args.args
    payload = json.loads(args[1])
    assert payload['q1_tree_anchor_consumed'] == payload['q1_tree_anchor_launches'] == 5
    assert payload['q1_tree_coverage_computed_hits'] == 5


def repair_executor(*, selected=True):
    from sglang_recurrent.loopspec.repair_wavefront import RepairWavefront
    ex, parent, child, cache = executor_for_pair('repair')
    wavefront = RepairWavefront('keep')
    if selected:
        wavefront.rows[parent.branch] = wavefront.identity(parent)
    ex._ordinary_repair = NS(wavefront=wavefront, receipts={}, span=2)
    return ex, parent, child, cache


def test_repair_anchor_reexpands_real_bonus_missing_from_the_old_tree():
    ex, parent, child, cache = repair_executor()
    # Old tree verified head 30 but its only child 99 is not native bonus 40.
    old_tree = NS(candidates=[[30, 99, 100]])
    before = replace(parent)
    chosen = ex.select_next_q1_tree_root((parent, child), 1, (10, 20))
    anchor = chosen.q1_expansion_anchor
    history, paths = successor_history(old_tree, anchor)
    assert chosen is child and history.candidates == [[40]] and paths == 0
    assert parent == before and parent.state == 17 and parent.stage == 8
    assert cache.lookup(child.context, cycle=3, record=False) is None
    # The new verifier computes 40, not 30 again or its stale guessed 99.
    assert history.tree_candidates == [40] and child.state is None and child.stage == 0


@pytest.mark.parametrize('fault', ['not_selected', 'parked_parent', 'dormant_parent',
                                 'parked_child', 'dormant_child', 'changed_receipt'])
def test_repair_anchor_does_not_expand_unselected_or_parked_alternatives(fault):
    ex, parent, child, cache = repair_executor(selected=fault != 'not_selected')
    if fault == 'parked_parent': parent.q1_repair_parked = True
    if fault == 'dormant_parent': parent.q1_repair_dormant = True
    if fault == 'parked_child': child.q1_repair_parked = True
    if fault == 'dormant_child': child.q1_repair_dormant = True
    if fault == 'changed_receipt':
        ex._ordinary_repair.wavefront.rows[parent.branch] = (parent.index, 99, parent.context)
        with pytest.raises(RuntimeError, match='full input changed'):
            ex._computed_q1_anchor(child)
        return
    assert ex._computed_q1_anchor(child) is None
    assert not cache.counts['hits']


def test_repair_anchor_follows_selected_saved_readout_descendants_without_rewind():
    ex, parent, child, cache = repair_executor()
    child.stage, child.state = 8, 18
    child.first_token, child.q1_topk = 50, (50, 51)
    grandchild = PipelineLane(0, 3, 50, branch=4, parent_branch=child.branch,
        origin_stage=7, context=child.context + (50,))
    ex._ordinary_repair.wavefront.follow(parent, child)
    cache.publish(child.context, child.q1_topk, input_index=2, position=12,
                  source='ordinary', available_cycle=3)
    before = replace(parent), replace(child)
    chosen = ex.select_next_q1_tree_root((parent, child, grandchild), 1, (10, 20))
    assert chosen is grandchild and chosen.q1_expansion_anchor.branch == child.branch
    assert (parent, child) == before and child.stage == 8 and child.state == 18


def test_repair_anchor_final_ledger_excludes_cached_anchor_and_bonus_guesses():
    from sglang_recurrent.loopspec.tree_survival import TreeSurvivalLedger
    ex, parent, child, cache = repair_executor()
    ledger = TreeSurvivalLedger(keep_records=True)
    ledger.add(child, (40, 50), 8, {}, next_token=60)
    ledger.committed(parent, 40)
    assert ledger.counts['root_selected'] == 1 and ledger.counts['final_nodes'] == 0
    ledger.committed(child, 50)
    tail = PipelineLane(8, 3, 50, branch=4, parent_branch=child.branch,
        context=child.context + (50,))
    ledger.committed(tail, 60)
    assert ledger.counts['final_nodes'] == 2 and ledger.counts['final_nonroot_nodes'] == 1
    assert ledger.counts['complete'] == 1 and not ledger.active


def test_repair_anchor_benchmark_isolates_scheduling_and_cached_birth():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from benchmark_repair_q1_anchor import arms, FLAG, CONTINUATION
    specs = {s['name']: s for s in arms()}
    for name, control in (('repair_anchor_selected', 'repair_first_control'),
                          ('repair_anchor_cached', 'repair_cached_control')):
        a, b = specs[name], specs[control]
        assert {k: v for k, v in a.items() if k not in ('name', 'env')} == {
            k: v for k, v in b.items() if k not in ('name', 'env')}
        assert {k: v for k, v in a['env'].items() if k != FLAG} == {
            k: v for k, v in b['env'].items() if k != FLAG}
        assert a['env'][FLAG] == 'repair'
        assert (a['nodes'], a['depth'], a['K'], a['second']) == (8, 6, 8, 16)
        assert a['env']['LOOPSPEC_RAVEN_Q1_SIBLING_CAPACITY'] == '4'
        assert a['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_LEAVES'] == '4'
    assert specs['repair_anchor_selected']['env'][CONTINUATION] == 'keep'
    assert specs['repair_anchor_cached']['env'][CONTINUATION] == 'cached'


def test_early_anchor_requires_already_admitted_own_q1_head_and_actual_bonus_tail():
    from sglang_recurrent.loopspec.q1_anchor import repair_anchor_scope
    ex, parent, child, cache = repair_executor(selected=False)
    ex._q1_tree_anchor_mode = 'repair_early'
    parent.q1_repair_dormant = child.q1_repair_dormant = True
    parent.q1_repair_computed_causal = True
    child.q1_repair_depth = 1
    policy = ex._ordinary_repair
    policy.receipts = {r.branch: (r.index, r.token, r.context) for r in (parent, child)}
    before = replace(parent), replace(child), dict(policy.receipts)
    assert not repair_anchor_scope(parent, child, policy)
    anchor = ex._computed_q1_anchor(child)
    assert anchor and anchor.prediction == child.token
    assert (parent, child, policy.receipts) == before
    for target, field, value in [(parent, 'q1_repair_computed_causal', False),
                                 (parent, 'q1_repair_parked', True),
                                 (child, 'q1_repair_parked', True),
                                 (child, 'q1_repair_depth', 2),
                                 (child, 'token', 99)]:
        old = getattr(target, field)
        setattr(target, field, value)
        assert ex._computed_q1_anchor(child) is None
        setattr(target, field, old)
    policy.receipts.pop(child.branch)
    assert ex._computed_q1_anchor(child) is None


@pytest.mark.parametrize('K', [1, 2, 3, 8])
@pytest.mark.parametrize('fault', [None, 'progressed', 'wrong_edge', 'wrong_context', 'missing_role', 'disabled'])
def test_repair_suffix_handoff_preserves_real_states_and_all_role_provenance(K, fault):
    from sglang_recurrent.loopspec.pipeline import PrefetchedQ1Node, _attach_ordinary_readout_cache
    parent, child, cache, kw = setup_pair(4*K, K)
    roles = (('pre', 0, 50), *(('core', s, 60+s) for s in range(K)), ('post', K-1, 80))
    node = PrefetchedQ1Node(child.token, 27, 50, 60, (50, 51),
        roles[:-1] if fault == 'missing_role' else roles)
    tail = PrefetchedQ1Node(50, 28, 60, 61, (60, 61), roles)
    parent.stage = 3*K  # q1 prefix remains valid as anchor advances normally.
    parent.prefetched_q1_suffix = (node, tail)
    if fault == 'progressed': child.stage, child.state = K, 99
    if fault == 'wrong_edge': child.token = 41
    if fault == 'wrong_context': child.context = (99, 20, 30, 40)
    seen = []
    ex = NS(_q1_tree_anchor_mode='off' if fault == 'disabled' else 'repair_early',
        schedule=PipelineSchedule(4*K, K, 2, live_row_capacity=64),
        request=NS(has_pre_attention=True, has_post_attention=True),
        materialize_prefetched_q1=lambda lane: seen.append((lane.token, lane.state)),
        _q1_anchor_counts=Counter(), echo_q1_tree=False)
    before = replace(parent), replace(child)
    result = _attach_ordinary_readout_cache(ex, parent, child)
    if fault:
        assert not result and not seen and (parent, child) == before
    else:
        assert result and seen == [(40, 27)]
        assert parent.state == 17 and parent.stage == 3*K
        assert not parent.prefetched_q1_suffix
        assert child.stage == 0 and child.state == 27 and child.prefetched_q1 is node
        assert child.prefetched_q1_suffix == (tail,) and child.q1_repair_computed_causal
        assert ex._q1_anchor_counts['repair_suffix_handoffs'] == 1


def test_early_benchmark_changes_no_tree_or_dormant_row_cap():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from benchmark_repair_q1_anchor import arms, FLAG
    specs = {s['name']: s for s in arms()}
    a, b = specs['repair_anchor_early'], specs['repair_anchor_selected']
    assert {k: v for k, v in a['env'].items() if k != FLAG} == {
        k: v for k, v in b['env'].items() if k != FLAG}
    assert a['nodes'] == b['nodes'] == 8 and a['depth'] == b['depth'] == 6
    assert a['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_SPAN'] == '2'
    assert a['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_LEAVES'] == '4'


@pytest.mark.parametrize('K', [1, 2, 3, 8])
@pytest.mark.parametrize('existing_stage', [None, 0, 2])
def test_restore_attaches_real_cache_or_preserves_existing_higher_progress(K, existing_stage):
    from sglang_recurrent.loopspec.pipeline import PrefetchedQ1Node, _restore_ordinary_readout_children
    from sglang_recurrent.loopspec.repair_wavefront import RepairWavefront
    parent, child, cache, kw = setup_pair(4*K, K)
    parent.stage = 2*K
    roles = (('pre', 0, 50), *(('core', s, 60+s) for s in range(K)), ('post', K-1, 80))
    node = PrefetchedQ1Node(child.token, 27, 50, 60, (50, 51), roles)
    parent.prefetched_q1_suffix = (node,)
    wavefront = RepairWavefront('cached')
    wavefront.rows[parent.branch] = wavefront.identity(parent)
    rows = [parent]
    if existing_stage is not None:
        child.stage = existing_stage*K
        child.state = 99 if existing_stage else None
        rows.append(child)
    calls = []
    ex = NS(_q1_tree_anchor_mode='repair_early', _q1_anchor_counts=Counter(),
        schedule=PipelineSchedule(4*K, K, 2, live_row_capacity=64),
        _ordinary_repair=NS(wavefront=wavefront), metrics={'pipeline_cycles': 3},
        request=NS(has_pre_attention=True, has_post_attention=True),
        materialize_prefetched_q1=lambda lane: calls.append(lane), echo_q1_tree=False)
    following = _restore_ordinary_readout_children(ex, parent, rows, {2: None}, 4, 20)
    successor = next(r for r in rows if r.parent_branch == parent.branch)
    assert parent.state == 17 and parent.stage == 2*K
    assert wavefront.contains(successor)
    if existing_stage == 2:
        assert successor is child and child.stage == 2*K and child.state == 99
        assert not calls and parent.prefetched_q1_suffix == (node,)
    else:
        assert successor.stage == 0 and successor.state == 27 and calls == [successor]
        assert successor.prefetched_q1 is node and not parent.prefetched_q1_suffix
        assert following == (5 if existing_stage is None else 4)

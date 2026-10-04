from collections import Counter
from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.q1_sibling_cache import Q1SiblingCache, SiblingState, sibling_candidates
from sglang_recurrent.loopspec.pipeline import (
    PipelineLane, PrefetchedQ1Node, _reuse_raven_q2_siblings, continue_pipelined)
from test_conflict_pipeline import ScriptedExecutor


def entry(token=9, cycle=1, root=1, slots=(10, 11), context=(7, 8)):
    return SiblingState(root, 2, context, token, 10, (12, 10), 'hidden', 'injected',
                        (('pre', 0, slots[0]), ('core', 0, slots[1])), cycle)


def child(**kwargs):
    values = dict(stage=0, index=3, token=9, branch=4, parent_branch=2,
                  origin_stage=15, context=(7, 8, 9))
    return PipelineLane(**(values | kwargs))


def test_candidates_are_only_direct_off_path_children_of_accepted_prefix():
    root = PipelineLane(0, 1, 7, context=(90, 7), branch=1)
    tree = NS(tokens=(7, 8, 9, 10, 11, 12), paths=((0, 1, 3), (0, 2, 4), (0, 1, 5)))
    assert sibling_candidates(root, tree, (0, 1, 3)) == (
        (1, (90, 7), 2), (2, (90, 7, 8), 5))
    with pytest.raises(ValueError):
        sibling_candidates(root, tree, (0, 3))


def test_optional_suffix_is_a_causal_greedy_path_not_all_offpath_descendants():
    root = PipelineLane(0, 1, 7, context=(90, 7), branch=1)
    tree = NS(tokens=(7, 8, 9, 10, 11, 12), paths=((0, 1, 3), (0, 2, 4), (0, 2, 5)))
    assert sibling_candidates(root, tree, (0, 1, 3), (8, 10, 12, 0, 0, 0)) == (
        (1, (90, 7), 2), (2, (90, 7, 9), 5))
    assert sibling_candidates(root, tree, (0, 1, 3), (8, 10, 99, 0, 0, 0)) == ((1, (90, 7), 2),)
    with pytest.raises(ValueError):
        sibling_candidates(root, tree, (0, 1, 3), (8,))


@pytest.mark.parametrize('chain', [False, True])
def test_q2_head_and_computed_q1_suffix_join_same_stage_without_extra_forward(chain):
    lane = child()
    def lookup(row, parents):
        return (PrefetchedQ1Node(row.token, row.branch, row.token+1, row.branch+100)
                if row.token <= 11 else None)
    ex = NS(schedule=NS(max_rows=64, second_stage=15, proposal_stage=7),
        _q1_sibling_cache=NS(suffix=not chain, chain=chain), reuse_q2_sibling=lookup)
    rows, parents = [lane], {4: 2}
    assert _reuse_raven_q2_siblings(ex, rows, parents, 5, 30) == 8
    assert [row.token for row in rows] == [9, 10, 11, 12]
    assert [row.stage for row in rows] == [8, 8, 8, 0]
    assert [row.origin_stage for row in rows] == [15, 7, 7, 7]
    assert rows[-1].context == (7, 8, 9, 10, 11, 12)


@pytest.mark.parametrize('fault', ['context', 'index', 'token', 'root', 'stage', 'state', 'age', 'future'])
def test_exact_identity_and_lifetime(fault):
    released = []
    cache = Q1SiblingCache(released.extend, ttl=3)
    e = entry(root=99 if fault == 'root' else 1, cycle=7 if fault == 'future' else 1)
    cache.add(e)
    changes = {'context': {'context': (99, 8, 9)}, 'index': {'index': 4},
               'token': {'token': 10}, 'stage': {'stage': 8}, 'state': {'state': 0}}
    assert cache.find(child(**changes.get(fault, {})), {2: 1, 1: None}, 5 if fault == 'age' else 2) is None
    cache.close()
    assert sorted(released) == [10, 11]


def test_ownership_exactly_once_on_transfer_eviction_expiry_and_close():
    released = []
    cache = Q1SiblingCache(released.extend, capacity=2, ttl=2)
    a, b, c = entry(), entry(10, slots=(12, 13)), entry(11, slots=(14, 15))
    cache.add(a); cache.add(b); cache.add(c)
    assert released == [10, 11]
    assert cache.find(child(token=10, context=(7, 8, 10)), {2: 1}, 2) is b
    cache.transfer(b)
    with pytest.raises(RuntimeError):
        cache.transfer(b)
    cache.expire(4); cache.close(); cache.close()
    assert released == [10, 11, 14, 15]
    assert cache.metrics()['q1_sibling_cache_pending_slots'] == 0
    assert cache.counts['transferred_slots'] == 2


def test_installation_and_eventual_final_use_are_distinct():
    cache = Q1SiblingCache(lambda slots: None)
    a, b = child(), child(branch=5)
    cache.promoted(a); cache.promoted(b)
    cache.committed(a)
    cache.retain([])
    assert cache.counts['final_used'] == cache.counts['pruned_or_unconsumed'] == 1
    cache.close()
    assert cache.counts['pruned_or_unconsumed'] == 1
    assert cache.metrics()['q1_sibling_cache_unsettled_promotions'] == 0


def test_profile_is_opt_in_and_metrics_idempotent():
    cache = Q1SiblingCache(lambda slots: None)
    assert cache.begin_span('noop', gpu=True) is None  # never touches CUDA
    cache.end_span(None)
    assert not cache.counts
    cache.profile = True
    span = cache.begin_span('cpu')
    cache.end_span(span)
    first = cache.metrics()
    assert first['q1_sibling_cache_cpu_calls'] == 1
    assert first['q1_sibling_cache_cpu_host_seconds'] > 0
    assert first == cache.metrics()


def test_promotion_keeps_q2_origin_births_q1_child_and_forwards_its_overlay():
    lane = child()
    cached = PrefetchedQ1Node(9, 5, 10, 11, (12, 10))
    seen = []
    ex = NS(schedule=NS(max_rows=64, second_stage=15, proposal_stage=7),
        reuse_q2_sibling=lambda row, parents: cached,
        extend_q1_tree_overlay=lambda row, node: setattr(row, 'q1_tree_logit_overlay', ('q1',)))
    rows, parents = [lane], {4: 2}
    assert _reuse_raven_q2_siblings(ex, rows, parents, 5, 30) == 6
    assert lane.stage == 8 and lane.origin_stage == 15 and lane.state == 5
    assert lane.first_token == 10  # argmax, not topk[0]=12
    assert rows[1].token == 10 and rows[1].origin_stage == 7 and rows[1].stage == 0
    assert rows[1].context == (7, 8, 9, 10) and rows[1].q1_tree_logit_overlay == ('q1',)


class ReuseExecutor(ScriptedExecutor):
    def __init__(self, *args):
        super().__init__(*args)
        from sglang_recurrent.loopspec.pipeline import PipelineSchedule
        self.schedule = PipelineSchedule(self.schedule.stages, self.schedule.step_size,
                                        self.schedule.second_step, live_row_capacity=64)
        self.hits = 0

    def reuse_q2_sibling(self, lane, parents):
        # Simulate a genuinely computed q1 entry; no skipped unseen role.
        self.roles[lane.branch] = self.schedule.step_size
        self.hits += 1
        _, first, _ = self.predictions(lane.token, lane.index)
        return PrefetchedQ1Node(lane.token, lane.branch, first, 1000 + lane.branch)


@pytest.mark.parametrize('schedule', [(32, 8, 16), (12, 2, 4), (24, 3, 12)])
def test_full_pipeline_uses_same_final_ids_and_reduces_wait_with_real_q1_cache(schedule):
    old, new = ScriptedExecutor(*schedule), ReuseExecutor(*schedule)
    baseline = continue_pipelined(1, 65, old, initial_context=(90,))
    result = continue_pipelined(1, 65, new, initial_context=(90,))
    assert baseline == result == list(range(1, 66))
    assert new.final_ids == old.final_ids
    assert new.hits > 0 and new.metrics['pipeline_cycles'] < old.metrics['pipeline_cycles']


@pytest.mark.parametrize('fault', [None, 'missing', 'length', 'pending', 'existing', 'store_only'])
@pytest.mark.parametrize('scope', ['all', 'repair'])
@pytest.mark.parametrize('anchor_mode', ['off', 'repair', 'repair_early'])
def test_runtime_transfer_checks_all_prefixes_before_mutation(monkeypatch, fault, scope, anchor_mode):
    import torch
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
    monkeypatch.setenv('LOOPSPEC_RAVEN_Q1_SIBLING_CHECK', '1')
    released, acquired, publications = [], [], []
    cache = Q1SiblingCache(released.extend, store_only=fault == 'store_only', scope=scope)
    roles = (('pre', 0, 20), ('core', 0, 21), ('core', 1, 22), ('post', 1, 23))
    e = SiblingState(1, 2, (7, 8), 9, 10, (12, 10), torch.ones(4), torch.ones(4)*2, roles, 1)
    cache.add(e)
    mapping = torch.zeros((20, 32), dtype=torch.int32)
    parent = NS(pre_cursors={}, core_cursors={}, post_cursors={})
    for i, (role, stage, _) in enumerate(roles):
        mapping[i, :6] = torch.arange(6) + i*20
        getattr(parent, role+'_cursors')[stage] = NS(req_pool_idx=i, seq_len=6,
            pending_parent_req_pool_idx=None, owned_kv_slots=[])
    nodes = {2: parent}
    if fault == 'missing':
        del parent.core_cursors[1]
    if fault == 'length':
        parent.core_cursors[1].seq_len = 5
    if fault == 'pending':
        parent.core_cursors[1].pending_parent_req_pool_idx = 0
    if fault == 'existing':
        nodes[4] = NS()
    destinations = []
    def cursors(role, stages, branches, parents):
        target = NS(req_pool_idx=4+len(destinations), seq_len=6,
                    pending_parent_req_pool_idx=0, owned_kv_slots=[])
        destinations.append(target)
        return [target]
    bank, inject = torch.zeros((8, 4)), torch.zeros((8, 4))
    lane = child(origin_stage=1 if scope == 'repair' else 3, q1_repair_dormant=scope == 'repair')
    ex = NS(_q1_sibling_cache=cache, schedule=NS(second_stage=3, proposal_stage=1, step_size=2),
        _q1_tree_anchor_mode=anchor_mode, _q1_anchor_counts=Counter(),
        _publish_computed_q1=lambda *a, **kw: publications.append((a, kw)),
        _ordinary_repair=NS(receipts={lane.branch:(lane.index,lane.token,lane.context)}),
        _branch_parents={2: 1, 1: None}, metrics={'pipeline_cycles': 2},
        _state_slots=NS(acquire=lambda: acquired.append(5) or 5),
        request=NS(prefill_len=3, branch_manager=NS(_branch_nodes=nodes, get_or_create_cursors=cursors),
            runner=NS(req_to_token_pool=NS(req_to_token=mapping),
                decode_cuda_graph_runner=NS(recurrent_hidden_bank=bank, recurrent_injected_bank=inject))))
    result = LosslessLoopSpecExecutor.reuse_q2_sibling(ex, lane, {2: None, 4: 2})
    if fault:
        assert result is None and not acquired and not destinations and len(cache.entries) == 1
        assert bank.count_nonzero() == 0
        assert not publications  # Missing/lazy KV cannot publish an anchor row.
    else:
        assert result.prediction == 10 and result.state == 5 and acquired == [5]
        assert torch.equal(bank[5], e.hidden) and torch.equal(inject[5], e.injected)
        assert [c.owned_kv_slots for c in destinations] == [[20], [21], [22], [23]]
        assert all(c.seq_len == 7 and c.pending_parent_req_pool_idx is None for c in destinations)
        assert not cache.entries and cache.counts['checked_roles'] == 4
        cache.close()
        assert not released  # ownership has moved to child cursors, never freed twice
        if scope == 'repair' and anchor_mode in ('repair', 'repair_early'):
            assert publications == [((lane.context, lane.index, lane.token, e.topk),
                dict(source='cached', produced_cycle=2, prediction=e.prediction))]
            assert ex._q1_anchor_counts['repair_promoted_rows'] == 1
            assert lane.context + (e.prediction,) != publications[0][0][0]
        else:
            assert not publications

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch

from sglang_recurrent.loopspec.branching.decode_slots import DecodeSlotPool
from sglang_recurrent.loopspec.q1_state_reuse import (
    CompletedQ1State, Q1StateReuse, tree_input_contexts, validate_q1_initial_state,
)
from sglang_recurrent.loopspec.pipeline import PipelineLane, _reuse_raven_q2_siblings


def pool():
    result = DecodeSlotPool.__new__(DecodeSlotPool)
    result.live, result.shared_refs, result.recycled = set(range(10, 60)), {}, []
    return result


def row(**changes):
    entry = CompletedQ1State((7, 8, 9), 3, 6, 10, (12, 10),
        torch.ones(4), torch.ones(4) * 2,
        (('pre', 0, 20), ('core', 0, 21), ('core', 1, 22), ('post', 1, 23)),
        1, 4, 'ordinary')
    return replace(entry, **changes)


def lane(**changes):
    values = dict(stage=0, index=3, token=9, branch=4, parent_branch=2,
                  origin_stage=7, context=(7, 8, 9))
    return PipelineLane(**(values | changes))


@pytest.mark.parametrize('pre', [None, NS(), NS(init_std=float('nan')),
    NS(init_std=0.01, initial_state_seed=None, initial_hidden_by_position=None),
    NS(init_std=0.01, initial_state_seed=0, initial_hidden_by_position=None)])
def test_state_reuse_rejects_unknown_or_fresh_random_initial_hidden(pre):
    with pytest.raises(ValueError, match='initial|stochastic'):
        validate_q1_initial_state(pre)


@pytest.mark.parametrize('pre', [NS(init_std=None), NS(init_std=0.0),
    NS(init_std=-1.0), NS(init_std=0.01, initial_state_seed=0,
                         initial_hidden_by_position=object())])
def test_state_reuse_accepts_only_explicit_deterministic_initial_hidden(pre):
    validate_q1_initial_state(pre)


def test_read_only_leases_survive_producer_release_and_are_recycled_only_once():
    p = pool()
    p.retain([20, 21]); p.retain([20])
    p.release([20, 21])
    assert {20, 21} <= p.live and p.recycled == []
    p.release([20, 21]); assert p.recycled == [21] and 20 in p.live
    p.release([20]); assert p.recycled == [21, 20] and not p.shared_refs
    with pytest.raises(RuntimeError):
        p.release([20])


@pytest.mark.parametrize('slots', [[20, 99], [20, 20]])
def test_pin_validation_is_atomic(slots):
    p = pool()
    with pytest.raises(RuntimeError):
        p.retain(slots)
    assert not p.shared_refs and not p.recycled


@pytest.mark.parametrize('fault', ['context', 'token', 'index', 'position', 'future', 'bound', 'stage', 'state'])
def test_complete_identity_and_actual_read_bound(fault):
    p = pool(); cache = Q1StateReuse(p.retain, p.release, mode='reuse')
    entry = row(cycle=5 if fault == 'future' else 1)
    cache.add(entry)
    changes = dict(context=dict(context=(99, 8, 9)), token=dict(token=8),
                   index=dict(index=4), stage=dict(stage=2), state=dict(state=3))
    assert cache.find(lane(**changes.get(fault, {})), position=7 if fault == 'position' else 6,
        cycle=2, read_bound=5 if fault == 'bound' else 4) is None
    cache.close(); assert not p.shared_refs  # original cursors still own slots


def test_store_control_snapshots_and_pins_but_never_skips_model_work():
    p = pool(); cache = Q1StateReuse(p.retain, p.release, mode='store')
    cache.add(row())
    assert cache.find(lane(), position=6, cycle=2, read_bound=4) is None
    assert cache.counts['store_only_matches'] == 1 and p.shared_refs
    cache.close(); assert not p.shared_refs


def test_install_transfer_prune_and_close_preserve_exclusive_cursor_leases():
    p = pool(); cache = Q1StateReuse(p.retain, p.release, mode='reuse')
    e = row(); cache.add(e)
    # Original producer can be pruned while the detached state remains valid.
    p.release([20, 21, 22, 23]); assert not p.recycled
    child = lane()
    assert cache.find(child, position=6, cycle=2, read_bound=4) is e
    cache.installed(e, child, steps=2)
    assert not cache.entries and not p.shared_refs and not p.recycled
    with pytest.raises(RuntimeError):
        cache.installed(e, child, steps=2)
    cache.committed(child, 10)
    assert cache.counts['final_used'] == 1 and cache.counts['avoided_core_row_iterations'] == 2
    cache.close(); p.release([20, 21, 22, 23])
    assert p.recycled == [20, 21, 22, 23]


def test_origin_replacement_capacity_expiry_and_wrong_final_prefix():
    p = pool(); cache = Q1StateReuse(p.retain, p.release, mode='reuse', capacity=1, ttl=2)
    a = row(); cache.add(a)
    assert not cache.add(a) and all(v == 1 for v in p.shared_refs.values())
    with pytest.raises(ValueError):
        cache.add(row(position=7))
    b = row(context=(7, 8, 10), roles=tuple((r, s, slot+10) for r, s, slot in a.roles))
    cache.add(b); assert not any(s in p.shared_refs for s in range(20, 24))
    cache.expire(4); assert not p.shared_refs
    cache.add(row(cycle=4))
    cache.committed(lane(index=2, token=8, context=(7, 8)), 10)
    assert not cache.entries and not p.shared_refs
    assert not cache.add(row(cycle=5))


def test_eos_or_rejection_closes_pins_and_unsettled_promotions_idempotently():
    p = pool(); cache = Q1StateReuse(p.retain, p.release, mode='reuse')
    e = row(); cache.add(e); cache.installed(e, lane(), steps=2)
    cache.add(row(context=(7, 8, 10)))
    cache.retain([], 2); cache.close()
    assert cache.counts['pruned_or_unconsumed'] == 1
    assert not cache.receipts and not cache.entries
    # Producer + transferred cursor still own the first entry's slots.
    p.release([20, 21, 22, 23]); p.release([20, 21, 22, 23])
    assert not p.shared_refs and p.recycled == [20, 21, 22, 23]


@pytest.mark.parametrize('mode', ['off', 'prompt', 'committed'])
def test_read_bound_is_pure_and_agrees_with_actual_post_plan(mode):
    from sglang_recurrent.loopspec.q1_final_prefix import Q1FinalPrefixPolicy
    policy = Q1FinalPrefixPolicy((10, 20, 30), mode=mode, q1_stage=7, final_stage=31)
    policy.bind(7, (20, 30))
    child = lane(index=2, token=8, context=(20, 30, 7, 8))
    before = dict(policy.counters)
    bound = policy.read_bound(child, input_position=4)
    assert policy.counters == before
    assert bound == policy.plan(child, stage=7, input_position=4)
    assert policy.read_bound(child, input_position=5) == 0
    assert policy.read_bound(lane(index=2, token=9, context=(20, 30, 99, 9)), input_position=4) == 0


def test_same_tokens_after_final_publication_are_not_same_q1_readout_identity():
    from sglang_recurrent.loopspec.q1_final_prefix import Q1FinalPrefixPolicy
    policy = Q1FinalPrefixPolicy((10, 20, 30), mode='committed', q1_stage=7, final_stage=31)
    policy.bind(7, (20, 30))
    child = lane(index=2, token=8, context=(20, 30, 7, 8))
    p = pool(); cache = Q1StateReuse(p.retain, p.release, mode='reuse')
    e = row(context=child.context, input_index=2, position=4, read_bound=3)
    cache.add(e)
    assert cache.find(child, position=4, cycle=2, read_bound=policy.read_bound(child, input_position=4)) is e
    policy.commit(lane(index=1, token=7, context=(20, 30, 7)), 8,
                  cursor_length=4, pending_parent=None, stage=31)
    assert cache.find(child, position=4, cycle=2, read_bound=policy.read_bound(child, input_position=4)) is None
    assert cache.counts['read_bound_misses'] == 1


@pytest.mark.parametrize('fault', [None, 'missing', 'pending', 'length'])
def test_normal_q1_snapshot_survives_bank_advance_and_missing_producers_do_not_pin(fault):
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
    p = pool(); cache = Q1StateReuse(p.retain, p.release, mode='reuse')
    node = NS(pre_cursors={}, core_cursors={}, post_cursors={})
    for role, stage, slot in row().roles:
        getattr(node, role+'_cursors')[stage] = NS(seq_len=7,
            pending_parent_req_pool_idx=None, owned_kv_slots=[slot])
    if fault == 'missing': del node.core_cursors[1]
    if fault == 'pending': node.core_cursors[1].pending_parent_req_pool_idx = 0
    if fault == 'length': node.core_cursors[1].seq_len = 6
    bank, injected = torch.ones((8, 4)), torch.ones((8, 4))*2
    ex = NS(_q1_state_reuse=cache, schedule=NS(step_size=2, proposal_stage=1),
        metrics={'pipeline_cycles': 2}, request=NS(prefill_len=3,
        has_pre_attention=True, has_post_attention=True,
        branch_manager=NS(_branch_nodes={4:node}), runner=NS(
        decode_cuda_graph_runner=NS(recurrent_hidden_bank=bank, recurrent_injected_bank=injected))))
    ex._completed_q1_roles = lambda: LosslessLoopSpecExecutor._completed_q1_roles(ex)
    child = lane(q1_topk=(12, 10))
    LosslessLoopSpecExecutor._remember_completed_q1(ex, child, 5, 10, read_bound=4)
    bank.fill_(99); injected.fill_(99)
    if fault:
        assert not cache.entries and not p.shared_refs
    else:
        e = cache.entries[child.context]
        assert torch.equal(e.hidden, torch.ones(4)) and torch.equal(e.injected, torch.ones(4)*2)
        assert e.cycle == 3 and e.prediction == 10 and e.roles == row().roles
        assert cache.counts['snapshot_bytes'] == 32


def tree():
    return NS(tokens=(9, 10, 11, 12, 13), depths=(0, 1, 1, 2, 2),
              paths=((0, 1, 3), (0, 2, 4)))


def test_tree_registry_contains_complete_contexts_for_all_branches_not_ngram_aliases():
    assert tree_input_contexts((7, 8, 9), 3, tree()) == (
        ((7, 8, 9), 3), ((7, 8, 9, 10), 4), ((7, 8, 9, 11), 4),
        ((7, 8, 9, 10, 12), 5), ((7, 8, 9, 11, 13), 5))
    with pytest.raises(ValueError):
        tree_input_contexts((7, 8, 99), 3, tree())
    with pytest.raises(ValueError):
        tree_input_contexts((7, 8, 9), 3, NS(tokens=tree().tokens, depths=tree().depths,
                                           paths=((0, 1, 3), (0, 2, 3))))


def test_ouro_offpath_capture_has_no_injection_or_selected_path_lease():
    p = pool()
    cache = Q1StateReuse(p.retain, p.release, mode='reuse', capacity=32, scope='tree_offpath')
    hidden = torch.arange(8*4).reshape(8, 4).float()
    cursor = NS(seq_len=6, pending_parent_req_pool_idx=None)
    records = (('core', 0, cursor, 6, tuple(range(10, 18))),)
    predictions, topk = (10, 12, 13, 99, 98), ((10, 11), (12,), (13,), (99,), (98,))
    cache.capture_tree(lane(), tree(), hidden, None, records, topk, predictions,
        position=6, cycle=2, read_bound=0, selected_nodes=(0, 1, 3))
    assert set(p.shared_refs) == {12, 14}
    assert len(cache.entries) == 2 and all(e.injected is None for e in cache.entries.values())
    hidden.fill_(99)
    offpath = lane(index=5, token=13, context=(7, 8, 9, 11, 13), branch=50)
    entry = cache.find(offpath, position=8, cycle=2, read_bound=0)
    assert entry.roles == (('core', 0, 14),)
    assert torch.equal(entry.hidden, torch.arange(16, 20).float())
    p.release(range(10, 18))
    assert p.live.issuperset({12, 14}) and 10 not in p.live
    cache.installed(entry, offpath, steps=1)
    cache.close()
    assert not p.shared_refs and 14 in p.live and 12 not in p.live
    p.release([14])


def test_ouro_ordinary_publication_does_not_snapshot_already_progressing_rows():
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
    p = pool()
    cache = Q1StateReuse(p.retain, p.release, mode='store', scope='tree_offpath')
    ex = NS(_q1_state_reuse=cache)
    LosslessLoopSpecExecutor._remember_completed_q1(ex, lane(), 0, 0, read_bound=0)
    assert not cache.entries and not p.shared_refs


def test_ouro_repair_heads_never_pin_speculative_offpath_descendants_or_main_nodes():
    p = pool()
    cache = Q1StateReuse(p.retain, p.release, mode='reuse', scope='tree_heads')
    hidden = torch.arange(8*4).reshape(8, 4).float()
    cursor = NS(seq_len=6, pending_parent_req_pool_idx=None)
    records = (('core', 0, cursor, 6, tuple(range(10, 18))),)
    cache.capture_tree(lane(), tree(), hidden, None, records,
        ((10, 11), (12,), (13,), (99,), (98,)), (10, 12, 13, 99, 98),
        position=6, cycle=2, read_bound=0, selected_nodes=(0, 1, 3))
    assert set(p.shared_refs) == {12}
    assert set(cache.entries) == {(7, 8, 9, 11)}
    assert cache.counts['early_tree_snapshot_rows'] == 1
    assert cache.counts['snapshot_bytes'] == 4*4
    hidden.fill_(999)
    assert torch.equal(cache.entries[(7, 8, 9, 11)].hidden, torch.arange(8, 12).float())
    cache.close()
    assert not p.shared_refs


def test_ouro_state_reuse_installs_only_core_role_and_retains_hidden_progress(monkeypatch):
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
    p = pool()
    cache = Q1StateReuse(p.retain, p.release, mode='reuse', scope='tree_offpath')
    entry = row(injected=None, roles=(('core', 0, 21),), read_bound=0, source='tree')
    cache.add(entry)
    mapping = torch.zeros((20, 32), dtype=torch.int32)
    mapping[0, :6] = torch.arange(6) + 10
    parent = NS(core_cursors={0:NS(req_pool_idx=0, seq_len=6,
        pending_parent_req_pool_idx=None, owned_kv_slots=[])})
    nodes = {2:parent}
    def cursors(role, stages, branches, parents):
        target = NS(req_pool_idx=4, seq_len=6, pending_parent_req_pool_idx=0, owned_kv_slots=[])
        nodes[4] = NS(core_cursors={0:target})
        return [target]
    bank = torch.zeros((8, 4))
    ex = NS(_q1_state_reuse=cache, schedule=NS(step_size=1, proposal_stage=0),
        _branch_parents={}, metrics={'pipeline_cycles':2}, _state_slots=NS(acquire=lambda:5),
        request=NS(prefill_len=3, has_pre_attention=False, has_post_attention=False,
            q1_final_prefix_policy=None,
            branch_manager=NS(_branch_nodes=nodes, get_or_create_cursors=cursors),
            runner=NS(req_to_token_pool=NS(req_to_token=mapping), decode_cuda_graph_runner=NS(
                recurrent_hidden_bank=bank, recurrent_injected_bank=None))))
    ex._completed_q1_roles = lambda: LosslessLoopSpecExecutor._completed_q1_roles(ex)
    monkeypatch.setenv('LOOPSPEC_OURO_Q1_STATE_CHECK', '1')
    result = LosslessLoopSpecExecutor._reuse_completed_q1(ex, lane())
    assert result.state == 5 and result.prediction == entry.prediction
    assert torch.equal(bank[5], entry.hidden)
    assert torch.equal(mapping[4,:6], mapping[0,:6]) and mapping[4,6] == 21
    assert nodes[4].core_cursors[0].owned_kv_slots == [21]
    assert cache.counts['checked_state_transfers'] == 1
    assert cache.counts['avoided_core_row_iterations'] == 1


@pytest.mark.parametrize('fault', [None, 'padding', 'prefix', 'pending', 'alias', 'missing_topk'])
def test_early_tree_capture_preserves_future_and_offpath_states_before_consumption(fault):
    p = pool(); cache = Q1StateReuse(p.retain, p.release, mode='reuse', capacity=32)
    roles = [('core', 0), ('core', 1), ('post', 1)]
    records = []
    for i, (role, stage) in enumerate(roles):
        cursor = NS(seq_len=5 if fault == 'prefix' else 6,
                    pending_parent_req_pool_idx=0 if fault == 'pending' else None)
        ids = tuple(range(10+i*10, 18+i*10))
        if fault == 'alias' and i == 1: ids = records[0][-1]
        records.append((role, stage, cursor, 6, ids))
    hidden = torch.arange(8*4).reshape(8, 4).float()
    injected = hidden + 100
    predictions, topk = (10, 12, 13, 99, 98), ((10, 11), (12,), (13,), (99,), (98,))
    if fault == 'missing_topk': topk = topk[:-1]
    if fault in ('prefix', 'pending', 'alias', 'missing_topk'):
        with pytest.raises(ValueError):
            cache.capture_tree(lane(), tree(), hidden, injected, records, topk, predictions,
                               position=6, cycle=2, read_bound=4)
        assert not p.shared_refs and not cache.entries
        return
    cache.capture_tree(lane(), tree(), hidden, injected, records, topk, predictions,
                       position=6, cycle=2, read_bound=4)
    assert cache.counts['early_tree_nodes'] == 5
    assert cache.counts['snapshot_bytes'] == 5*4*4*2
    hidden.fill_(99); injected.fill_(99)
    # A future off-path input can now hit BEFORE its own lane ever ran.
    offpath = lane(index=5, token=13, context=(7, 8, 9, 11, 13), branch=50)
    entry = cache.find(offpath, position=8, cycle=2, read_bound=4)
    assert entry.prediction == 98 and torch.equal(entry.hidden, torch.arange(16, 20).float())
    assert entry.roles == (('core', 0, 14), ('core', 1, 24), ('post', 1, 34))
    # Drop the tree's original owner. Every real row remains cache-owned,
    # whereas padded output rows were never pinned and can be recycled.
    for *_, ids in records: p.release(ids)
    assert all(s in p.live for s in (14, 24, 34))
    assert all(s not in p.live for s in (15, 25, 35))
    cache.installed(entry, offpath, steps=2)
    cache.close()
    assert p.live.issuperset({14, 24, 34})
    p.release([14, 24, 34])
    assert not p.shared_refs


@pytest.mark.parametrize('fault', [None, 'missing', 'pending', 'length', 'existing', 'bound'])
def test_runtime_validates_every_role_before_installing_state(monkeypatch, fault):
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
    p = pool(); cache = Q1StateReuse(p.retain, p.release, mode='reuse')
    e = row(); cache.add(e)
    mapping = torch.zeros((20, 32), dtype=torch.int32)
    parent = NS(pre_cursors={}, core_cursors={}, post_cursors={})
    for i, (role, stage, _) in enumerate(e.roles):
        mapping[i, :6] = torch.arange(6) + i*20
        getattr(parent, role+'_cursors')[stage] = NS(req_pool_idx=i, seq_len=6,
            pending_parent_req_pool_idx=None, owned_kv_slots=[])
    if fault == 'missing': del parent.core_cursors[1]
    if fault == 'pending': parent.core_cursors[1].pending_parent_req_pool_idx = 0
    if fault == 'length': parent.core_cursors[1].seq_len = 5
    nodes, destinations, acquired = {2: parent}, [], []
    if fault == 'existing': nodes[4] = NS()
    def cursors(role, stages, branches, parents):
        target = NS(req_pool_idx=4+len(destinations), seq_len=6,
                    pending_parent_req_pool_idx=0, owned_kv_slots=[])
        destinations.append(target); return [target]
    bank, injected = torch.zeros((8, 4)), torch.zeros((8, 4))
    ex = NS(_q1_state_reuse=cache, schedule=NS(step_size=2, proposal_stage=1),
        _branch_parents={}, metrics={'pipeline_cycles': 2},
        _state_slots=NS(acquire=lambda: acquired.append(5) or 5),
        request=NS(prefill_len=3, has_pre_attention=True, has_post_attention=True,
            q1_final_prefix_policy=NS(read_bound=lambda *a, **kw: 5 if fault == 'bound' else 4),
            branch_manager=NS(_branch_nodes=nodes, get_or_create_cursors=cursors),
            runner=NS(req_to_token_pool=NS(req_to_token=mapping),
                decode_cuda_graph_runner=NS(recurrent_hidden_bank=bank, recurrent_injected_bank=injected))))
    ex._completed_q1_roles = lambda: LosslessLoopSpecExecutor._completed_q1_roles(ex)
    result = LosslessLoopSpecExecutor._reuse_completed_q1(ex, lane())
    if fault:
        assert result is None and not acquired and not destinations
        assert not bank.count_nonzero() and len(cache.entries) == 1
        assert all(v == 1 for v in p.shared_refs.values())
    else:
        assert result.state == 5 and result.prediction == 10 and result.q1_read_bound == 4
        assert torch.equal(bank[5], e.hidden) and torch.equal(injected[5], e.injected)
        assert [c.owned_kv_slots for c in destinations] == [[20], [21], [22], [23]]
        assert all(c.seq_len == 7 and c.pending_parent_req_pool_idx is None for c in destinations)
        assert cache.counts['avoided_core_row_iterations'] == 2


@pytest.mark.parametrize('schedule', [(32, 8, 16), (12, 2, 4), (24, 3, 12)])
@pytest.mark.parametrize('origin', ['q1', 'q2', 'final'])
def test_all_real_birth_origins_can_reuse_but_advanced_lanes_are_never_rewound(schedule, origin):
    from sglang_recurrent.loopspec.pipeline import PrefetchedQ1Node
    s, k, q2 = schedule
    child = lane(origin_stage={'q1':k-1, 'q2':q2-1, 'final':s-1}[origin])
    advanced = lane(stage=2*k, state=7, branch=6)
    def reuse(row, parents):
        return PrefetchedQ1Node(row.token, 5, 10, 21, (12, 10)) if row.branch == 4 else None
    ex = NS(_q1_state_reuse=NS(), schedule=NS(max_rows=64, second_stage=q2-1, proposal_stage=k-1),
            reuse_q2_sibling=reuse)
    rows, parents = [child, advanced], {4: 2, 6: 2}
    assert _reuse_raven_q2_siblings(ex, rows, parents, 8, 30) == 9
    assert child.stage == k and child.state == 5
    assert child.origin_stage == {'q1':k-1, 'q2':q2-1, 'final':s-1}[origin]
    assert advanced.stage == 2*k and advanced.state == 7
    assert rows[-1].token == 10 and rows[-1].context == child.context + (10,)

from types import SimpleNamespace as NS
from contextlib import nullcontext
from unittest.mock import patch
import pytest
import torch
from sglang_recurrent.loopspec.pipeline import PipelineLane
from sglang_recurrent.loopspec.request import RecurrentRequest, Q1TreeVerification
from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
from sglang_recurrent.loopspec.echo_tree import EchoQ1Tree, EchoQ1TwoTierMemory


@pytest.mark.parametrize('steps', [1, 4, 8, 16])
@pytest.mark.parametrize('fails', [False, True])
def test_bonus_extends_owned_role_prefix_then_restores_logical_root(steps, fails):
    keys = [('pre', 0), *[('core', stage) for stage in range(steps)], ('post', steps-1)]
    root = PipelineLane(0, 3, 10, branch=7, parent_branch=2, context=(1, 2, 10))
    cursors = {key: NS(seq_len=24, owned_kv_slots=[100 + 10*i + j for j in range(3)])
               for i, key in enumerate(keys)}
    class Manager:
        def get_or_create_cursors(self, role, stages, branches, parents):
            assert branches == [7] and parents == [2]
            return [cursors[(role, stages[0])]]
    request = RecurrentRequest.__new__(RecurrentRequest)
    request.prefill_len = 20
    request.endpoint_stages = (steps-1,)
    request.branch_manager = Manager()
    request.runner = NS(decode_cuda_graph_runner=NS(raven_q1_tree_parallel=True, q1_tree_graph_width=lambda n: 1))
    accepted = NS(path=NS(tokens=(10, 11, 12), next_token=13),
        role_kv_slots=tuple(tuple((role, stage, cursors[(role, stage)].owned_kv_slots[j])
                                  for role, stage in keys) for j in range(3)))
    def launch(lane, tree, max_accept):
        assert all(cursor.seq_len == 26 for cursor in cursors.values())
        assert lane.token == 13 and lane.index == 6 and lane.context == (1, 2, 10, 11, 12, 13)
        assert tree.tokens == (13,) and max_accept == 1
        if fails:
            raise RuntimeError('probe launch failed')
        return NS(raven_parallel_roles=tuple((role, stage, cursor, 26, (999,))
                  for (role, stage), cursor in cursors.items()))
    request.launch_q1_tree = launch
    def finish(pending):
        for cursor in cursors.values():
            cursor.seq_len = 27
            cursor.owned_kv_slots.append(999)
        return 'bonus-result'
    request.finish_q1_tree = finish
    if fails:
        with pytest.raises(RuntimeError, match='probe launch failed'):
            request.verify_q1_tail_bonus(root, accepted)
    else:
        assert request.verify_q1_tail_bonus(root, accepted)[0] == 'bonus-result'
        assert all(cursor.owned_kv_slots[-1] == 999 for cursor in cursors.values())
    assert all(cursor.seq_len == 24 for cursor in cursors.values())
    assert root.stage == 0 and root.state is None


def test_bonus_rejects_missing_role_ownership_before_launch():
    request = RecurrentRequest.__new__(RecurrentRequest)
    request.prefill_len = 20
    request.endpoint_stages = (0,)
    cursor = NS(seq_len=24, owned_kv_slots=[])
    request.branch_manager = NS(get_or_create_cursors=lambda *args: [cursor])
    request.runner = NS(decode_cuda_graph_runner=NS(raven_q1_tree_parallel=True, q1_tree_graph_width=lambda n: 1))
    accepted = NS(path=NS(tokens=(10,), next_token=11), role_kv_slots=((('pre', 0, 100),),))
    with pytest.raises(RuntimeError, match='complete selected role prefix'):
        request.verify_q1_tail_bonus(PipelineLane(0, 3, 10, branch=7), accepted)
    assert cursor.seq_len == 24


@pytest.mark.parametrize('steps', [1, 4, 8, 16])
def test_bonus_reservation_uses_one_shared_allocator_batch(steps):
    request = RecurrentRequest.__new__(RecurrentRequest)
    request.endpoint_stages = (steps-1,)
    calls, released = [], []
    graph = NS(decode_slots=NS(allocate=lambda n: calls.append(n) or list(range(100, 100+n)),
                               free_slots=None, allocation_cursor=None),
               release_decode_slots=lambda slots: released.extend(slots))
    request.runner = NS(device='cpu', decode_cuda_graph_runner=graph)
    def allocate(ring, cursor, markers, caches):
        caches.copy_(torch.arange(100, 100+markers.numel()))
    with patch('sglang_recurrent.loopspec.request.allocate_decode_slots', side_effect=allocate) as allocator:
        rows = request.reserve_q1_bonus_roles()
    assert calls == [steps+2] and allocator.call_count == 1
    assert [(role, stage) for role, stage, _, _ in rows] == [
        ('pre', 0), *[('core', stage) for stage in range(steps)], ('post', steps-1)]
    assert all(cache.tolist() == list(slots) for _, _, slots, cache in rows)
    request.release_q1_bonus_roles(rows)
    assert released == list(range(100, 100+steps+2))


@pytest.mark.parametrize('fails', [False, True])
def test_async_bonus_finish_preserves_logical_root_and_commits_only_on_finish(fails):
    request = RecurrentRequest.__new__(RecurrentRequest)
    cursor = NS(seq_len=24, owned_kv_slots=[100])
    pending = NS(bonus_logical_prefixes=((cursor, 24),),
                 raven_parallel_roles=(('core', 0, cursor, 26, (999,)),))
    def finish(task):
        assert cursor.seq_len == 26
        if fails:
            raise RuntimeError('finish failure')
        cursor.seq_len = 27
        cursor.owned_kv_slots.append(999)
        return 'result'
    request.finish_q1_tree = finish
    assert cursor.owned_kv_slots == [100]
    if fails:
        with pytest.raises(RuntimeError, match='finish failure'):
            request.finish_q1_tail_bonus(pending)
    else:
        assert request.finish_q1_tail_bonus(pending) == 'result'
        assert cursor.owned_kv_slots == [100, 999]
    assert cursor.seq_len == 24
    cursor.seq_len = 25
    with pytest.raises(RuntimeError, match='advanced before'):
        request.finish_q1_tail_bonus(pending)


@pytest.mark.parametrize('eligible', [True, False])
def test_early_prepare_snapshots_replay_buffers_and_does_not_wait_for_bonus(eligible):
    root = PipelineLane(0, 3, 10, branch=7, context=(1, 10), pending_q1_tree_max_accept=6)
    verified = Q1TreeVerification(NS(tokens=(10, 11), next_token=12),
        torch.ones(2, 3), ((11,), (12,)), (1, 2), injected=torch.full((2, 3), 2.))
    log = []
    stream = NS(wait_event=lambda event: log.append('reservation-ready'))
    pending = NS(bonus_prepared=False, bonus_reservation_ready=object(),
        bonus_reservations=(('pre', 0, (100,), None),), future_root_lane=root,
        prepared_verification=None, bonus_pending=None, host_wait_seconds=0.)
    executor = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
    executor._q1_tree_bonus_probe_min = 2 if eligible else 3
    executor.max_new_tokens = 64
    executor._q1_tree_bonus_core_group = True
    executor.q1_tree_host_wait_seconds = 0.
    executor._q1_tree_coverage = dict(bonus_unused_roles=0, bonus_prepare_host_seconds=0.,
        bonus_batch_candidate_nodes=0, bonus_batch_multi_calls=0,
        bonus_candidate_checks=0, bonus_candidate_short=0)
    def finish(task):
        assert task is pending, 'early phase must not finish bonus'
        log.append('finish-main')
        return verified
    def launch(root, accepted, **kwargs):
        assert kwargs['core_group'] and kwargs['role_reservations']
        verified.hidden.fill_(77)
        verified.injected.fill_(88)
        log.append('launch-bonus')
        return NS()
    executor.request = NS(runner=NS(decode_cuda_graph_runner=NS(q1_tree_stream=stream, q1_tree_graph_width=lambda n: n)),
        finish_q1_tree=finish, launch_q1_tail_bonus=launch,
        trim_q1_bonus_roles=lambda rows, width: rows,
        queue_q1_tree_selection=lambda task: log.append('queue-bonus-selection'),
        release_q1_bonus_roles=lambda rows: log.append('release-unused'))
    with patch('torch.cuda.stream', return_value=nullcontext()):
        executor.prepare_prefetch_q1_bonus((None, pending))
    assert log == (['reservation-ready', 'finish-main', 'launch-bonus', 'queue-bonus-selection']
                   if eligible else ['reservation-ready', 'finish-main', 'release-unused'])
    assert pending.bonus_prepared and pending.bonus_reservations == ()
    assert pending.prepared_verification.hidden.tolist() == [[1.]*3]*2
    assert pending.prepared_verification.injected.tolist() == [[2.]*3]*2
    assert executor._q1_tree_coverage['bonus_unused_roles'] == (0 if eligible else 1)
    with pytest.raises(RuntimeError, match='twice'):
        executor.prepare_prefetch_q1_bonus((None, pending))


@pytest.mark.parametrize('steps', [1, 4, 8, 16])
def test_batched_bonus_reservation_trims_width_without_reallocating(steps):
    request = RecurrentRequest.__new__(RecurrentRequest)
    request.endpoint_stages = (steps-1,)
    released = []
    graph = NS(decode_slots=NS(allocate=lambda n: list(range(100, 100+n)),
                               free_slots=None, allocation_cursor=None),
               release_decode_slots=lambda slots: released.extend(slots))
    request.runner = NS(device='cpu', decode_cuda_graph_runner=graph)
    def allocate(ring, cursor, markers, caches):
        caches.copy_(torch.arange(100, 100+markers.numel()))
    with patch('sglang_recurrent.loopspec.request.allocate_decode_slots', side_effect=allocate) as allocator:
        original = request.reserve_q1_bonus_roles(4)
        trimmed = request.trim_q1_bonus_roles(original, 1)
    assert allocator.call_count == 1
    assert all(len(slots) == 1 and cache.numel() == 1 for _, _, slots, cache in trimmed)
    assert len(released) == (steps+2)*3
    request.release_q1_bonus_roles(trimmed)
    assert sorted(released) == list(range(100, 100+(steps+2)*4))
    with pytest.raises(ValueError, match='narrower'):
        request.trim_q1_bonus_roles(trimmed, 2)


@pytest.mark.parametrize('remaining', [1, 2, 4])
def test_bonus_row_proposals_use_full_future_context_and_reserved_capacity(remaining):
    executor = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
    executor._q1_tree_bonus_nodes = 4
    executor.max_new_tokens = 64
    executor._q1_tree_rebuild_links = executor._q1_tree_match_tail = False
    executor.metrics = {'pipeline_cycles': 2}
    inserted = []
    automaton = NS(insert=lambda row: inserted.append(row), build=lambda: None)
    memory = EchoQ1TwoTierMemory(automaton, [], 3, future_logits_mode='all')
    queries = []
    def history(context, budget, chain, **kwargs):
        queries.append(tuple(context))
        return NS(candidates=[[context[-1]]])
    memory.retrieve_history = history
    executor.tree_memory = memory
    memory.future_logits.stage((1, 2, 10, 11, 12), EchoQ1Tree.from_chain((12, 13, 14, 15)),
        ((13,), (14,), (15,), (16,)), (0, 1, 2, 3), available_cycle=3, bonus_token=16)
    root = PipelineLane(0, 3, 10, branch=7, context=(1, 2, 10), pending_q1_tree_max_accept=2+remaining)
    tree, limit = executor._bonus_probe_tree(NS(future_root_lane=root),
        NS(path=NS(tokens=(10, 11), next_token=12)))
    assert tree.tokens == (12, 13, 14, 15)[:remaining] and limit == remaining
    assert queries == ([] if remaining == 1 else [(1, 2, 10, 11, 12)])
    assert inserted == [] and memory.promoted_topk_rows == 0

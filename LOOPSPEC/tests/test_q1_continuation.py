from collections import Counter
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch

from sglang_recurrent.loopspec.echo_tree import EchoQ1Tree, EchoQ1TwoTierMemory
from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
from sglang_recurrent.loopspec.pipeline import PipelineLane, PipelineSchedule, PrefetchedQ1Node
from sglang_recurrent.loopspec.q1_continuation import NativeQ1WavefrontAudit, Q1ContinuationPrefix, continuation_main_budget
from sglang_recurrent.loopspec.request import Q1TreeVerification, RecurrentRequest


def role_rows(tokens, K, first=100):
    keys = [('pre', 0), *[('core', s) for s in range(K)], ('post', K - 1)]
    return tuple(tuple((r, s, first + j * len(keys) + i) for i, (r, s) in enumerate(keys))
                 for j in range(len(tokens)))


def verified(tokens, prediction, K=8, first=100):
    return Q1TreeVerification(NS(tokens=tuple(tokens), next_token=prediction,
        node_indices=tuple(range(len(tokens))), node_sources=('history',) * len(tokens)),
        torch.ones((len(tokens), 3)), tuple((99, prediction) for _ in tokens),
        tuple(first + i for i in range(len(tokens))), injected=torch.ones((len(tokens), 3)) * 2,
        role_kv_slots=role_rows(tokens, K, first))


@pytest.mark.parametrize('total,steps,expected', [(8, 0, 8), (8, 1, 4), (8, 2, 4),
    (16, 1, 8), (16, 2, 8), (4, 2, 1)])
def test_main_budget_reserves_actual_captured_rows(total, steps, expected):
    width = lambda n: next(w for w in (1, 4, 8, 16) if w >= n)
    assert continuation_main_budget(total, steps, width) == expected
    if steps:
        assert width(expected) + steps <= total


@pytest.mark.parametrize('total,steps', [(0, 1), (1, 1), (2, 2), (8, 3), (8, -1)])
def test_invalid_or_unfittable_budget_is_rejected(total, steps):
    with pytest.raises(ValueError):
        continuation_main_budget(total, steps, lambda n: n)


@pytest.mark.parametrize('K', [1, 2, 4, 8, 16])
def test_prefix_binds_actual_input_and_causally_appends_native_prediction(K):
    root = PipelineLane(0, 1, 10, branch=7, context=(1, 2, 10))
    prefix = Q1ContinuationPrefix.from_verified(root, verified((10, 11), 12, K))
    assert prefix.path is prefix and prefix.next_context == (1, 2, 10, 11, 12)
    new = prefix.append(verified((12,), 201, K, 1000))
    assert new.tokens == (10, 11, 12) and new.next_context == (1, 2, 10, 11, 12, 201)
    # Native next token 201 differs from top-k's first entry 99.
    assert new.next_token == 201 and prefix.tokens == (10, 11)
    assert new.root_index == 1 and root.stage == 0 and root.state is None


def test_prefix_rejects_missing_aliasing_and_wrong_context_role_state():
    root = PipelineLane(0, 1, 10, branch=7, context=(1, 2, 10))
    main = verified((10, 11), 12)
    prefix = Q1ContinuationPrefix.from_verified(root, main)
    for bad in [verified((13,), 14, first=1000), verified((12, 13), 14, first=1000),
                replace(verified((12,), 13), role_kv_slots=()),
                verified((12,), 13, K=4, first=1000), verified((12,), 13, first=100)]:
        with pytest.raises(ValueError):
            prefix.append(bad)
    with pytest.raises(ValueError, match='root identity'):
        Q1ContinuationPrefix.from_verified(replace(root, context=(99,)), main)


def native_executor(S=32, K=8, *, steps=2, pending_limit=6, cap=64, prepared=False):
    ex = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
    ex.schedule = PipelineSchedule(S, K, 2)
    ex._q1_tree_native_tail_steps, ex._q1_tree_bonus_probe_min = steps, 2
    ex.max_new_tokens, ex.echo_q1_tree_nodes = cap, 8
    ex.echo_q1_tree_overlay_delay_cycles = 0
    ex.metrics, ex._q1_tree_coverage = {'pipeline_cycles': 2}, Counter()
    ex.tree_memory = EchoQ1TwoTierMemory(NS(insert=lambda _: None, build=lambda: None),
        (1, 2, 10), 3, computed_logits_mode='available')
    ex._state_slots = NS(acquire=iter(range(2, 20)).__next__)
    graph = NS(recurrent_hidden_bank=torch.zeros((20, 3)),
               recurrent_injected_bank=torch.zeros((20, 3)))
    graph.recurrent_hidden_bank[:2].fill_(1.)
    owner = PipelineLane(0, 1, 10, branch=7, context=(1, 2, 10), pending_q1_tree_max_accept=pending_limit)
    main = verified((10, 11), 12, K)
    tasks, calls = [], []
    event = NS(elapsed_time=lambda _: 1.)
    def task(index, token, prefix_context):
        return NS(graph_width=1, tree=EchoQ1Tree.from_chain((token,)), max_accept=1,
            host_wait_seconds=.0001, started=event, model_done=event, done=event,
            index=index, token=token, context=prefix_context)
    def launch(root, prefix, **kwargs):
        assert root is owner and root.stage == 0 and root.state is None
        assert kwargs == dict(core_group=True, tree=EchoQ1Tree.from_chain((prefix.next_token,)), max_accept=1)
        calls.append(prefix.next_context)
        t = task(root.index + len(prefix.tokens), prefix.next_token, prefix.next_context)
        tasks.append(t)
        return t
    def finish(t):
        return verified((t.token,), 201 if t.token == 12 else 202, K, first=1000 + t.index * 100)
    ex.request = NS(prefill_len=7, runner=NS(decode_cuda_graph_runner=graph),
        launch_q1_tail_bonus=launch, queue_q1_tree_selection=lambda _: None,
        finish_q1_tail_bonus=finish)
    pending = NS(future_root_lane=owner, graph_width=4, bonus_prepared=prepared,
                 bonus_pending=None, native_tail_segments=())
    if prepared:
        pending.bonus_pending = task(3, 12, (1, 2, 10, 11, 12))
    return ex, owner, main, pending, tasks, calls


@pytest.mark.parametrize('S,K', [(4, 1), (16, 2), (32, 4), (32, 8), (64, 16)])
@pytest.mark.parametrize('prepared', [False, True])
def test_two_real_tail_inputs_keep_main_progress_and_publish_own_context_rows(S, K, prepared):
    ex, owner, main, pending, tasks, calls = native_executor(S, K, prepared=prepared)
    old = replace(owner)
    result = [NS(token=10), NS(token=11)]
    segments, next_token = ex._finish_native_q1_tail(pending, main, result)
    assert len(segments) == 2 and len(result) == 4 and next_token == 202
    assert [row.token for row in result[2:]] == [12, 201]
    assert [row.prediction for row in result[2:]] == [201, 202]
    assert calls == ([(1, 2, 10, 11, 12, 201)] if prepared else
                     [(1, 2, 10, 11, 12), (1, 2, 10, 11, 12, 201)])
    assert owner == old
    cache = ex.tree_memory.computed_logits
    assert cache.rows[(1, 2, 10, 11, 12)].input_index == 3
    assert cache.rows[(1, 2, 10, 11, 12, 201)].position == 11
    assert cache.lookup((1, 2, 10, 11, 12, 201, 202), cycle=3, record=False) is None
    assert ex._q1_tree_coverage['bonus_probe_calls'] == ex._q1_tree_coverage['native_tail_inputs'] == 2
    assert ex._q1_tree_coverage['native_tail_second_steps'] == 1
    assert torch.equal(ex.request.runner.decode_cuda_graph_runner.recurrent_hidden_bank[0], main.hidden[0])


@pytest.mark.parametrize('limit,cap,expected', [(3, 64, 1), (6, 4, 1), (2, 64, 0)])
def test_native_tail_does_not_overrun_reserved_lanes_or_request_cap(limit, cap, expected):
    ex, owner, main, pending, tasks, calls = native_executor(pending_limit=limit, cap=cap)
    result = [NS(token=10), NS(token=11)]
    segments, _ = ex._finish_native_q1_tail(pending, main, result)
    assert len(segments) == len(result) - 2 == expected
    assert owner.stage == 0 and owner.state is None


def test_native_rollout_does_not_wait_for_or_run_q2_or_final():
    import inspect
    source = inspect.getsource(LosslessLoopSpecExecutor._finish_native_q1_tail)
    assert '.synchronize(' not in source and '.cpu(' not in source
    assert '.recurrent_cycle(' not in source and '.post_batch(' not in source
    assert 'root.stage =' not in source and 'root.state =' not in source


@pytest.mark.parametrize('prepared', [False, True])
@pytest.mark.parametrize('matched,context_matches', [(False, True), (True, True), (False, False)])
def test_actual_parent_final_blocks_extra_tail_work_without_new_reads(prepared, matched, context_matches):
    ex, owner, main, pending, tasks, calls = native_executor(prepared=prepared)
    owner.parent_branch = 3
    context = owner.context[:-1] if context_matches else (5, 7)
    ex._native_tail_final_edges = {3: (owner.index - 1, context, owner.token if matched else 99)}
    result = [NS(token=10), NS(token=11)]
    blocked = not matched and context_matches
    segments, _ = ex._finish_native_q1_tail(pending, main, result)
    assert len(segments) == (int(prepared) if blocked else 2)
    assert ex._q1_tree_coverage['native_tail_parent_rejects'] == int(blocked)
    assert ex._q1_tree_coverage['native_tail_second_reject_skips'] == (2 - int(prepared) if blocked else 0)
    assert all(row.native_tail for row in result[2:])


@pytest.mark.parametrize('S,K', [(4, 1), (16, 2), (32, 4), (32, 8), (64, 16)])
def test_wavefront_receipts_keep_completed_progress_and_count_final_use(S, K):
    audit = NativeQ1WavefrontAudit(S, K)
    parent = PipelineLane(K, 1, 10, state=1, branch=1, context=(7, 10))
    lane = PipelineLane(K, 2, 11, state=2, branch=2, parent_branch=1, context=(7, 10, 11))
    cached = PrefetchedQ1Node(11, 2, 12, 100, native_tail=True)
    audit.born(lane, cached)
    for stage in range(K, S, K):
        parent.stage = lane.stage = stage
        audit.observe([parent, lane])
    audit.committed(lane)
    audit.retain(())
    counts = audit.metrics()
    assert counts['q1_tree_coverage_native_wavefront_births'] == 1
    assert counts['q1_tree_coverage_native_wavefront_final_used'] == 1
    assert counts['q1_tree_coverage_native_wavefront_first_remaining_aligned'] == 1
    assert counts['q1_tree_coverage_native_wavefront_ordinary_row_cycles'] == S // K - 1
    assert counts['q1_tree_coverage_native_wavefront_pending'] == 0


@pytest.mark.parametrize('change', ['context', 'index', 'state', 'rewind'])
def test_wavefront_rejects_state_replacement_or_progress_rollback(change):
    audit = NativeQ1WavefrontAudit(32, 8)
    lane = PipelineLane(8, 2, 11, state=2, branch=2, context=(7, 10, 11))
    audit.born(lane, PrefetchedQ1Node(11, 2, 12, 100, native_tail=True))
    lane.stage = 16
    audit.observe([lane])
    setattr(lane, {'context': 'context', 'index': 'index', 'state': 'state', 'rewind': 'stage'}[change],
            {'context': (9, 10, 11), 'index': 3, 'state': 3, 'rewind': 8}[change])
    with pytest.raises(RuntimeError, match='regressed'):
        audit.observe([lane])


def test_wavefront_normal_pruning_and_final_authority_conserve_births():
    audit = NativeQ1WavefrontAudit(32, 8)
    lane = PipelineLane(0, 2, 11, state=2, branch=2, context=(7, 10, 11))
    cached = PrefetchedQ1Node(11, 2, 12, 100, native_tail=True)
    audit.born(lane, cached)  # stage zero cache consumption, then normal promotion
    with pytest.raises(RuntimeError):
        audit.committed(lane)
    lane.stage = 8
    audit.observe([lane])
    with pytest.raises(RuntimeError, match='full ordinary verification'):
        audit.committed(lane)
    audit.retain(())
    counts = audit.metrics()
    assert counts['q1_tree_coverage_native_wavefront_pruned_or_stopped'] == 1
    assert counts['q1_tree_coverage_native_wavefront_pending'] == 0


@pytest.mark.parametrize('K', [1, 2, 4, 8, 16])
def test_repeated_tail_ownership_preserves_root_cursor_and_exposes_exact_prefix(K):
    root = PipelineLane(0, 1, 10, branch=7, context=(1, 2, 10))
    main = verified((10, 11), 12, K)
    prefix = Q1ContinuationPrefix.from_verified(root, main)
    keys = [('pre', 0), *[('core', stage) for stage in range(K)], ('post', K - 1)]
    cursors = {key: NS(seq_len=22, owned_kv_slots=[dict(((r, s), slot) for r, s, slot in row)[key]
                   for row in main.role_kv_slots]) for key in keys}
    request = RecurrentRequest.__new__(RecurrentRequest)
    request.prefill_len, request.endpoint_stages = 20, (K - 1,)
    request.branch_manager = NS(get_or_create_cursors=lambda role, stages, branches, parents:
        [cursors[(role, stages[0])]])
    request.runner = NS(decode_cuda_graph_runner=NS(raven_q1_tree_parallel=True,
        q1_tree_graph_width=lambda n: 1))
    launches = []
    def launch(lane, tree, max_accept):
        assert root.stage == 0 and root.state is None
        assert lane.context == prefix.next_context
        assert lane.index == root.index + len(prefix.tokens)
        actual_prefix = 21 + len(prefix.tokens)
        assert all(c.seq_len == actual_prefix for c in cursors.values())
        assert tree.tokens == (prefix.next_token,) and max_accept == 1
        launches.append(tuple(lane.context))
        tail = verified((lane.token,), lane.token + 1, K, first=1000 + lane.index * 100)
        return NS(tail=tail, raven_parallel_roles=tuple((r, s, cursors[(r, s)],
            actual_prefix, (slot,)) for r, s, slot in tail.role_kv_slots[0]))
    request.launch_q1_tree = launch
    def finish(task):
        for r, s, slot in task.tail.role_kv_slots[0]:
            cursors[(r, s)].owned_kv_slots.append(slot)
            cursors[(r, s)].seq_len += 1
        return task.tail
    request.finish_q1_tree = finish
    for _ in range(2):
        pending = request.launch_q1_tail_bonus(root, prefix)
        assert all(c.seq_len == 22 for c in cursors.values())
        tail = request.finish_q1_tail_bonus(pending)
        prefix = prefix.append(tail)
        assert all(c.seq_len == 22 and len(c.owned_kv_slots) == len(prefix.tokens)
                   for c in cursors.values())
    assert launches == [(1, 2, 10, 11, 12), (1, 2, 10, 11, 12, 13)]

from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.request import RecurrentRequest
from sglang_recurrent.loopspec.stable_wavefront import (
    PostReceipt, RavenStableWavefrontGraphs, stable_rows, bind_native_attention_views,
)


@pytest.mark.parametrize('stages,K,endpoints,rows', [
    ([8, 16, 24], 8, (7, 15, 31), (0, 2)),
    ([4, 8, 12], 4, (3, 7, 15), (0, 2)),
    ([12, 24, 36], 12, (11, 23, 47), (0, 2)),
    ([2, 4, 6], 2, (1, 3, 7), (0, 2)),
])
def test_stable_keeps_general_loop_count_stride_and_exact_readout_order(stages, K, endpoints, rows):
    assert stable_rows(stages, rows, stride=K, endpoints=endpoints)
    assert not stable_rows([0, *stages[1:]], rows, stride=K, endpoints=endpoints)
    assert not stable_rows(stages, rows[::-1], stride=K, endpoints=endpoints)
    assert not stable_rows(stages, rows[:1], stride=K, endpoints=endpoints)


def receipt():
    return PostReceipt((0, 2), (15, 31), (7, 9), (6, 8), (2, 4, 6), 'logits')


@pytest.mark.parametrize('field', ['rows', 'stages', 'branches', 'parents', 'slots'])
def test_receipt_never_consumes_an_unmatched_lane_position_parent_or_state(field):
    r = receipt()
    fields = {k: getattr(r, k) for k in ('rows', 'stages', 'branches', 'parents', 'slots')}
    assert r.consume(**fields) == 'logits'
    fields[field] = (*fields[field][:-1], 999)
    with pytest.raises(RuntimeError, match='actual consumer'):
        r.consume(**fields)


def test_consuming_post_skips_replay_but_keeps_single_use_receipt_and_call_accounting():
    request = object.__new__(RecurrentRequest)
    request._stable_post_pending = receipt()
    output = request.post(None, [0, 2], [15, 31], [7, 9], [6, 8], [2, 4, 6])
    assert output == 'logits' and request._stable_post_pending is None
    assert request.ordinary_post_calls == request.stable_wavefront_consumed_posts == 1
    assert not hasattr(request, 'batches')  # no second allocation or H2D/replay


def test_mismatch_and_cross_cycle_receipt_are_errors_not_a_second_post_fallback():
    request = object.__new__(RecurrentRequest)
    request._stable_post_pending = receipt()
    with pytest.raises(RuntimeError, match='actual consumer'):
        request.post(None, [0, 2], [15, 31], [7, 99], [6, 8], [2, 4, 6])
    assert request._stable_post_pending is not None
    with pytest.raises(RuntimeError, match='crossed a decode cycle'):
        request.begin_decode_cycle()


def stable():
    graph = object.__new__(RavenStableWavefrontGraphs)
    graph.enabled = True
    graph.core = NS(stride=8, causal=True)
    graph.shapes = {(3, 2): 'captured'}
    request = NS(_ordinary_causal_positions={1: 4}, endpoint_stages=(7, 15, 31))
    return graph, request


@pytest.mark.parametrize('field', ['_joint_q1_pending', '_joint_q1_post_pending', '_raven_private_controller'])
def test_new_tree_post_or_private_dependency_retains_existing_overlap_path(field):
    graph, request = stable()
    assert graph.supports(request, [8, 16, 24], [0, 2], 8)
    setattr(request, field, NS())
    assert not graph.supports(request, [8, 16, 24], [0, 2], 8)


def test_new_birth_uncaptured_width_or_different_causal_mode_fall_back():
    graph, request = stable()
    assert not graph.supports(request, [0, 16, 24], [0, 2], 8)
    assert not graph.supports(request, [8, 24], [0, 1], 8)
    assert not graph.supports(request, [8, 16, 24], [0, 2], 4)
    request._ordinary_causal_positions = None
    assert not graph.supports(request, [8, 16, 24], [0, 2], 8)


def test_pre_completed_births_are_safe_but_uninitialized_or_missing_readouts_are_not():
    graph, request = stable()
    assert not graph.supports(request, [0, 8, 24], [0, 1, 2], 8)
    graph.shapes[3, 3] = 'captured'
    assert graph.supports(request, [0, 8, 24], [0, 1, 2], 8, prepared_rows=[0])
    assert not graph.supports(request, [0, 8, 24], [0, 1, 2], 8, prepared_rows=[1])
    assert not graph.supports(request, [0, 8, 24], [1, 2], 8, prepared_rows=[0])


def test_core_dispatch_adds_no_work_and_preserves_native_model_batch_count():
    graph, _ = stable()
    calls = []
    graph.execute = lambda *args: calls.append(args[1:]) or 'core batch'
    request = object.__new__(RecurrentRequest)
    request._ordinary_causal_positions = {1: 4}
    request.endpoint_stages = (7, 15, 31)
    request.ordinary_core_fused_cycles = request.ordinary_core_graph_launches = 0
    request.runner = NS(decode_cuda_graph_runner=NS(raven_stable_wavefront=graph))
    result = request.recurrent_cycle([8, 16, 24], [3, 4, 5], [1, 2, 3], [0, 1, 2],
                                     [6, 7, 8], 8, post_rows=[0, 2])
    assert result == 'core batch' and len(calls) == 1
    assert request.ordinary_core_model_batches == 8
    assert request.ordinary_core_graph_launches == request.ordinary_core_fused_cycles == 1
    assert request.stable_wavefront_attempts == 1


def test_core_post_view_widths_are_rebound_on_every_capture_warmup_without_gpu_refill():
    widths = []
    attention = NS(_build_cuda_graph_forward_metadata=lambda size, mode, spec, swa:
                   widths.append(size) or ('native views', size))
    for _ in range(3):
        bind_native_attention_views(attention, NS(batch_size=5, forward_mode='decode', spec_info=None))
        assert attention.forward_metadata == ('native views', 5)
        bind_native_attention_views(attention, NS(batch_size=2, forward_mode='decode', spec_info=None))
        assert attention.forward_metadata == ('native views', 2)
    assert widths == [5, 2, 5, 2, 5, 2]


def test_prepared_births_at_uncaptured_width_are_classified_as_width_not_birth():
    graph, _ = stable()
    request = object.__new__(RecurrentRequest)
    request._ordinary_causal_positions = {1: 4}
    request.endpoint_stages = (7, 15, 31)
    request.ordinary_core_fused_cycles = request.ordinary_core_graph_launches = 0
    request.runner = NS(decode_cuda_graph_runner=NS(raven_stable_wavefront=graph))
    request.recurrent = lambda *args: 'fallback'
    result = request.recurrent_cycle([0, 8], [1, 2], [3, 4], [0, 3], [5, 6],
                                     8, post_rows=[0, 1], prepared_rows=[0])
    assert result == 'fallback'
    assert request.stable_wavefront_fallback_width == 1
    assert not getattr(request, 'stable_wavefront_fallback_birth', 0)

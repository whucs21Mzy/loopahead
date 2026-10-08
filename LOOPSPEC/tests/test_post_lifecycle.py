"""CPU checks for the deferred POST milestone; no GPU permission required."""
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
from contextlib import nullcontext

import pytest
import torch

from sglang_recurrent.loopspec.request import RecurrentRequest


def setup_request(enabled=True, supported=True, steps=8):
    request = RecurrentRequest.__new__(RecurrentRequest)
    merged = NS(enabled=enabled, supports=Mock(return_value=supported),
                execute=Mock(return_value=('normal_logits', 'tree_logits')))
    request.runner = NS(device='cpu', decode_cuda_graph_runner=NS(raven_joint_post=merged))
    request.endpoint_stages = (steps - 1, 2 * steps - 1, 4 * steps - 1)
    request._joint_q1_post_pending = None
    request.has_post_attention = True
    request.branch_manager = NS(get_or_create_cursors=Mock(return_value=['c0', 'c1']))
    request.batches = NS(begin_cycle=Mock())
    request._decode = Mock(return_value=('ordinary_fallback', 'batch'))
    pending = NS(joint_core_steps=steps, graph_width=8, q1_logits=None,
                 model_done=Mock(), selection_queued=False, joint_normal_width=2)
    request._joint_q1_pending = pending
    request._queue_standalone_joint_q1_post = Mock(
        side_effect=lambda p: setattr(p, 'q1_logits', 'standalone_logits'))
    return request, merged, pending


@pytest.mark.parametrize('steps', [1, 2, 4, 8, 16])
def test_core_done_is_not_post_done_and_is_generic_in_k(steps):
    request, _, pending = setup_request(steps=steps)
    request._finish_joint_q1_core(pending)
    assert request._joint_q1_pending is None
    assert request._joint_q1_post_pending is pending
    assert pending.q1_logits is None
    pending.model_done.record.assert_not_called()
    request._queue_standalone_joint_q1_post.assert_not_called()


def test_disabled_keeps_original_queue():
    request, _, pending = setup_request(enabled=False)
    request._finish_joint_q1_core(pending)
    request._queue_standalone_joint_q1_post.assert_called_once_with(pending)
    assert request._joint_q1_post_pending is None
    assert request._joint_q1_pending is None


def test_second_tree_cannot_overwrite_unconsumed_post():
    request, _, pending = setup_request()
    request._finish_joint_q1_core(pending)
    with pytest.raises(RuntimeError, match='already has a pending tree'):
        request._finish_joint_q1_core(NS(joint_core_steps=8))


def test_joined_post_selects_endpoint_state_rows_and_records_actual_stream():
    request, merged, pending = setup_request()
    request._finish_joint_q1_core(pending)
    with patch('torch.cuda.current_stream', return_value='ordinary_stream'):
        out = request.post('core_batch', [2, 0], [31, 15], [3, 1], [2, None], [10, 11, 12])
    assert out == 'normal_logits'
    request.branch_manager.get_or_create_cursors.assert_called_once_with(
        'post', [31, 15], [3, 1], [2, None])
    merged.execute.assert_called_once_with(request, pending, ['c0', 'c1'], ['c0', 'c1'], [12, 10])
    assert pending.q1_logits == 'tree_logits'
    pending.model_done.record.assert_called_once_with('ordinary_stream')
    assert request._joint_q1_post_pending is None
    request._decode.assert_not_called()
    assert request.joint_post_calls == request.joint_post_model_batches_saved == 1
    assert request.joint_post_normal_rows == 2
    assert request.joint_post_tree_rows == 8


def test_unsupported_post_width_flushes_tree_then_ordinary_post():
    request, merged, pending = setup_request(supported=False)
    request._finish_joint_q1_core(pending)
    assert request.post('batch', [0, 1], [7, 31], [1, 2], [None, 1], [10, 11]) == 'ordinary_fallback'
    request._queue_standalone_joint_q1_post.assert_called_once_with(pending)
    merged.execute.assert_not_called()
    assert request._joint_q1_post_pending is None
    assert request.joint_post_fallback_calls == 1


def test_first_consumer_flush_is_idempotent_but_rejects_wrong_tree():
    request, _, pending = setup_request()
    request._finish_joint_q1_core(pending)
    with pytest.raises(RuntimeError, match='different tree'):
        request._flush_joint_q1_post(NS())
    request._flush_joint_q1_post(pending)
    request._flush_joint_q1_post(pending)
    request._queue_standalone_joint_q1_post.assert_called_once_with(pending)


def test_pending_post_cannot_leak_into_next_cycle():
    request, _, pending = setup_request()
    request._finish_joint_q1_core(pending)
    with pytest.raises(RuntimeError, match='crossed a decode cycle'):
        request.begin_decode_cycle()
    request._flush_joint_q1_post(pending)
    request.begin_decode_cycle()
    request.batches.begin_cycle.assert_called_once()


def test_failed_merge_does_not_claim_post_completion():
    request, merged, pending = setup_request()
    request._finish_joint_q1_core(pending)
    merged.execute.side_effect = ValueError('KV identity mismatch')
    with pytest.raises(ValueError, match='KV identity'):
        request.post('batch', [0, 1], [7, 31], [1, 2], [None, 1], [10, 11])
    assert request._joint_q1_post_pending is pending
    assert pending.q1_logits is None
    pending.model_done.record.assert_not_called()


def test_selection_without_ordinary_endpoint_flushes_before_reading_logits():
    request, _, pending = setup_request()
    request._finish_joint_q1_core(pending)
    request._queue_standalone_joint_q1_post = Mock(side_effect=lambda p: setattr(
        p, 'q1_logits', torch.tensor([[0., 1.], [1., 0.]])))
    tree_stream = NS(wait_event=Mock())
    request.runner.decode_cuda_graph_runner.q1_tree_stream = tree_stream
    pending.tree = NS(node_count=2)
    pending.tree_tokens = torch.tensor([1, 0])
    pending.paths_gpu = torch.tensor([[0, 1]])
    pending.lengths_gpu = torch.tensor([2])
    pending.max_accept, pending.breadth = 1, 1
    pending.retain_future_logits = False
    pending.topk_host = torch.empty((1, 1), dtype=torch.int32)
    pending.compact_host = torch.empty(3, dtype=torch.int32)
    pending.done, pending.keepalive = Mock(), ()
    with patch('torch.cuda.stream', return_value=nullcontext()), patch(
        'sglang_recurrent.loopspec.request.select_prediction_path_gpu',
        return_value=torch.tensor([1, 0, 1], dtype=torch.int32)) as select:
        request.queue_q1_tree_selection(pending)
    assert request._joint_q1_post_pending is None and pending.selection_queued
    tree_stream.wait_event.assert_called_once_with(pending.model_done)
    pending.done.record.assert_called_once_with(tree_stream)
    assert pending.topk_host.tolist() == [[1]]
    assert select.call_args.args[0].tolist() == [1, 0]


def test_standalone_fallback_records_model_done_only_after_post_submission():
    request, _, pending = setup_request()
    del request._queue_standalone_joint_q1_post
    calls = []
    graph = request.runner.decode_cuda_graph_runner
    graph.q1_tree_stream = NS(wait_event=Mock(side_effect=lambda event: calls.append('wait')))
    graph.execute_raven_q1_role = Mock(side_effect=lambda *args, **kwargs: calls.append('post') or 'tree_logits')
    ready = NS(record=Mock(side_effect=lambda stream: calls.append('core_ready')))
    pending.model_done.record.side_effect = lambda stream: calls.append('model_done')
    pending.raven_parallel_roles = [('post', 7, NS(req_pool_idx=11), 25, ())]
    pending.joint_metadata = [('positions', 'mask', 'cache')]
    pending.keepalive, pending.hidden, pending.reference_injected = ('ids',), 'hidden', 'injected'
    with patch('torch.cuda.Event', return_value=ready), patch('torch.cuda.current_stream', return_value='normal'), \
         patch('torch.cuda.stream', return_value=nullcontext()):
        request._queue_standalone_joint_q1_post(pending)
    assert calls == ['core_ready', 'wait', 'post', 'model_done']
    assert graph.execute_raven_q1_role.call_args.kwargs == {'q1_final_prefix_limits': 0}
    assert pending.q1_logits == 'tree_logits'

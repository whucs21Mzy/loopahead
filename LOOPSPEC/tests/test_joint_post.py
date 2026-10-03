from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import pytest
import torch

from sglang_recurrent.loopspec.joint_post import RavenJointPostGraphs, validate_joint_post, _finite_max
from sglang_recurrent.loopspec.metadata import MetadataRow, payload_size, payload_views


def task(steps=8, width=4):
    tree_cursor = NS(req_pool_idx=9, pending_parent_req_pool_idx=None, seq_len=10, owned_kv_slots=[])
    return NS(joint_core_steps=steps, graph_width=width,
        tree=NS(depths=(0, 1, 1), node_count=3),
        raven_parallel_roles=(('post', steps - 1, tree_cursor, 10, tuple(range(30, 30 + width))),),
        joint_metadata=((torch.arange(width), torch.ones(width, width), torch.arange(30, 30 + width)),),
        joint_ids=(10, 11, 12, 0), joint_ancestors=torch.eye(width, dtype=torch.int32),
        joint_sums=torch.arange(width + 1, dtype=torch.int32),
        hidden=torch.arange(width * 2, dtype=torch.float32).view(width, 2),
        reference_injected=torch.ones(width, 2), keepalive=(torch.tensor([10, 11, 12, 0]),))


def ordinary():
    return [NS(req_pool_idx=2, pending_parent_req_pool_idx=1, seq_len=5, owned_kv_slots=[]),
            NS(req_pool_idx=4, pending_parent_req_pool_idx=2, seq_len=6, owned_kv_slots=[])]


@pytest.mark.parametrize('steps', [1, 2, 8, 16, 32])
def test_joint_post_validates_dynamic_endpoint_and_disjoint_roles(steps):
    pending, cursors = task(steps), ordinary()
    result = validate_joint_post(NS(endpoint_stages=(steps - 1,)), pending, cursors, cursors, [0, 1])
    assert result[0] is pending.raven_parallel_roles[-1][2]
    assert result[1:] == (10, (30, 31, 32, 33))
    assert cursors[0].seq_len == 5 and not cursors[0].owned_kv_slots


@pytest.mark.parametrize('mutation,error', [
    ('incomplete', 'every q1'), ('role', 'endpoint mismatch'),
    ('stage', 'endpoint mismatch'), ('width', 'reservation width'),
    ('alias', 'disjoint'), ('pending_prefix', 'materialized'),
    ('moved_prefix', 'reserved prefix'),
    ('views', 'one upload'), ('destination', 'changed ordinary'),
])
def test_joint_post_invalid_metadata_fails_before_mutation(mutation, error):
    pending, cursors = task(), ordinary()
    views = list(cursors)
    role, stage, cursor, prefix, reserved = pending.raven_parallel_roles[-1]
    if mutation == 'incomplete': pending.joint_core_steps -= 1
    if mutation == 'role': role = 'core'
    if mutation == 'stage': stage += 1
    if mutation == 'width': reserved = reserved[:-1]
    if mutation == 'alias': cursor.req_pool_idx = 2
    if mutation == 'pending_prefix': cursor.pending_parent_req_pool_idx = 1
    if mutation == 'moved_prefix': cursor.seq_len += 1
    if mutation == 'views': views.pop()
    if mutation == 'destination': views[0] = NS(req_pool_idx=6)
    pending.raven_parallel_roles = ((role, stage, cursor, prefix, reserved),)
    with pytest.raises((ValueError, RuntimeError), match=error):
        validate_joint_post(NS(endpoint_stages=(7,)), pending, cursors, views, [0, 1])
    assert [cursor.seq_len for cursor in cursors] == [5, 6]


def test_supports_requires_enabled_and_exact_width():
    graph = RavenJointPostGraphs.__new__(RavenJointPostGraphs)
    graph.shapes, graph.enabled = {(2, 4): object()}, True
    assert graph.supports(2, 4)
    assert not graph.supports(1, 4)
    assert not graph.supports(2, 8)
    graph.enabled = False
    assert not graph.supports(2, 4)


@pytest.mark.parametrize('checked_shapes', [None, set(), {(2, 4)}, {(1, 4)}])
def test_execute_preserves_tree_cursor_core_states_and_advances_only_ordinary(checked_shapes):
    graph = RavenJointPostGraphs.__new__(RavenJointPostGraphs)
    pending, cursors = task(), ordinary()
    original_hidden = pending.hidden.clone()
    original_injected = pending.reference_injected.clone()
    original_tree_cursor = pending.raven_parallel_roles[-1][2]
    shape = NS(payload=object(), tree_hidden=torch.empty_like(pending.hidden),
        ancestors=torch.empty_like(pending.joint_ancestors), sums=torch.empty_like(pending.joint_sums),
        prefix=torch.zeros(1, dtype=torch.int32), cache=torch.zeros(6, dtype=torch.int64),
        key='key', batch=object())
    staging = NS(stage=MagicMock())
    request = NS(endpoint_stages=(7,), batches=NS(_acquire=lambda key, factory: staging))
    if checked_shapes is not None:
        request._joint_post_checked_shapes = checked_shapes.copy()
    graph.graph = NS(decode_slots=NS(allocate=lambda count: [20, 21]))
    logits = torch.arange(6 * 7).view(6, 7)
    graph.backend = NS(replay=MagicMock(return_value=logits))
    graph.enabled, graph.check, graph.shapes = True, True, {(2, 4): shape}
    graph._compare = MagicMock(return_value=logits)
    output, tree_logits = graph.execute(request, pending, cursors, cursors, [0, 1])
    assert torch.equal(output.next_token_logits, logits[:2])
    assert torch.equal(tree_logits, logits[2:])
    assert output.next_token_logits.data_ptr() == logits.data_ptr()
    assert [cursor.seq_len for cursor in cursors] == [6, 7]
    assert [cursor.owned_kv_slots for cursor in cursors] == [[20], [21]]
    assert all(cursor.pending_parent_req_pool_idx is None for cursor in cursors)
    assert original_tree_cursor.seq_len == 10 and not original_tree_cursor.owned_kv_slots
    assert torch.equal(pending.hidden, original_hidden)
    assert torch.equal(pending.reference_injected, original_injected)
    staged_views, staged_tokens, _, staged_slots = staging.stage.call_args.args
    assert [view.seq_len for view in staged_views[2:]] == [10, 11, 11, 10]
    assert staged_tokens == [0, 0, 10, 11, 12, 0]
    assert staged_slots == [0, 1, -1, -1, -1, -1]
    assert torch.equal(shape.cache[2:], torch.arange(30, 34))
    assert graph._compare.call_count == int((2, 4) not in (checked_shapes or set()))
    assert (2, 4) in request._joint_post_checked_shapes


def test_replay_failure_does_not_advance_cursor_ownership():
    graph = RavenJointPostGraphs.__new__(RavenJointPostGraphs)
    pending, cursors = task(), ordinary()
    shape = NS(payload=object(), tree_hidden=torch.empty_like(pending.hidden),
        ancestors=torch.empty_like(pending.joint_ancestors), sums=torch.empty_like(pending.joint_sums),
        prefix=torch.zeros(1, dtype=torch.int32), cache=torch.zeros(6, dtype=torch.int64),
        key='key', batch=object())
    request = NS(endpoint_stages=(7,), batches=NS(_acquire=lambda key, factory: NS(stage=lambda *args: None)))
    graph.graph = NS(decode_slots=NS(allocate=lambda count: [20, 21]))
    graph.backend = NS(replay=MagicMock(side_effect=RuntimeError('failed replay')))
    graph.enabled, graph.check, graph.shapes = True, False, {(2, 4): shape}
    with pytest.raises(RuntimeError, match='failed replay'):
        graph.execute(request, pending, cursors, cursors, [0, 1])
    assert [cursor.seq_len for cursor in cursors] == [5, 6]
    assert not any(cursor.owned_kv_slots for cursor in cursors)


def test_post_model_reads_core_hidden_and_gathers_real_ordinary_token_position():
    graph = RavenJointPostGraphs.__new__(RavenJointPostGraphs)
    payload = torch.zeros(payload_size(6), dtype=torch.uint8)
    values, _ = payload_views(payload, 6)
    values[MetadataRow.STATE_INPUT] = torch.tensor([2, 0, -1, -1, -1, -1])
    values[MetadataRow.TOKEN] = torch.tensor([0, 0, 10, 11, 12, 0])
    values[MetadataRow.POSITION] = torch.tensor([5, 6, 10, 11, 11, 10])
    batch = NS(input_ids=values[MetadataRow.TOKEN], positions=values[MetadataRow.POSITION],
               req_pool_indices=values[MetadataRow.REQUEST])
    shape = NS(normal=2, tree=4, payload=payload, hidden=torch.zeros(6, 2),
        tree_hidden=torch.arange(8).view(4, 2).float(), batch=batch,
        cache=torch.zeros(6, dtype=torch.int64), prefix=torch.zeros(1),
        ancestors=torch.zeros(4, 4), sums=torch.arange(5),
        attn=NS(init_forward_metadata_out_graph=lambda batch: None,
                req_to_token=torch.zeros(10, 20), kv_indptr=None, cuda_graph_kv_indices=None))
    hidden_bank = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
    original = hidden_bank.clone()
    outputs = []
    def forward(state, token_ids, forward_batch):
        assert state.injected is None
        assert torch.equal(state.hidden[:2], hidden_bank[[2, 0]])
        assert torch.equal(state.hidden[2:], shape.tree_hidden)
        assert token_ids.tolist() == [102, 100, 10, 11, 12, 0]
        assert state.positions.tolist() == [7, 5, 10, 11, 11, 10]
        outputs.append(state)
        return NS(next_token_logits='logits')
    graph.graph = NS(recurrent_hidden_bank=hidden_bank,
        recurrent_token_bank=torch.tensor([100, 101, 102]),
        recurrent_position_bank=torch.tensor([5, 6, 7]),
        decode_slots=NS(free_slots=None, allocation_cursor=None),
        model_runner=NS(req_to_token_pool=NS(req_to_token=None), model=NS(post_executor=forward)))
    calls = []
    def copy_rows(source, destination, indices, *, gather):
        assert gather
        calls.append((source, destination))
        valid = indices >= 0
        destination[valid] = source[indices[valid]]
    with patch('sglang_recurrent.loopspec.joint_post.copy_state_rows', side_effect=copy_rows), \
         patch('sglang_recurrent.loopspec.joint_post.allocate_decode_slots'), \
         patch('sglang_recurrent.loopspec.joint_post.update_causal_request_mapping'), \
         patch('sglang_recurrent.loopspec.joint_post._fill_tree_indices', MagicMock()), \
         patch('sglang_recurrent.loopspec.joint_post.forward_context', return_value=nullcontext()):
        assert graph._run(shape) == 'logits'
    assert len(calls) == 3  # Hidden, real token and position. No injection/scatter.
    assert torch.equal(hidden_bank, original)


@pytest.mark.parametrize('corruption', [None, 'logits', 'kv', 'hidden'])
def test_original_reference_diagnostic_restores_ring_and_mapping(corruption):
    graph = RavenJointPostGraphs.__new__(RavenJointPostGraphs)
    pending, cursors = task(), ordinary()
    mapping = torch.arange(12 * 20).view(12, 20)
    original_mapping = mapping.clone()
    ring = torch.tensor(17)
    key, value = torch.zeros(40, 2), torch.zeros(40, 2)
    logits = torch.arange(6 * 7).view(6, 7).float()
    batch = NS(batch_size=6, input_ids=torch.zeros(6), positions=torch.zeros(6),
        req_pool_indices=torch.zeros(6), seq_lens=torch.zeros(6), orig_seq_lens=torch.zeros(6),
        out_cache_loc=torch.zeros(6), seq_lens_cpu=torch.zeros(6))
    shape = NS(normal=2, tree=4, hidden=torch.zeros(6, 2), batch=batch, key='key')
    hidden_bank = torch.arange(8).view(4, 2).float()
    trace = []
    def ordinary_reference(batch):
        trace.append('ordinary')
        assert batch.batch_size == 2 and not batch.loopspec_all_logits
        mapping[[2, 4]] = -1
        ring.add_(2)
        key[[20, 21]], value[[20, 21]] = 1, 2
        return NS(next_token_logits=logits[:2])
    def tree_reference(*args):
        trace.append('tree')
        key[30:34], value[30:34] = 1, 2
        return logits[2:]
    def replay(key_arg, batch_arg):
        trace.append('joined')
        assert torch.equal(mapping, original_mapping)
        assert ring.item() == 17
        ring.add_(2)
        if corruption == 'kv': key[30, 0] += 1
        if corruption == 'hidden': pending.hidden[0, 0] += 1
        return logits + (1 if corruption == 'logits' else 0)
    graph.graph = NS(recurrent_hidden_bank=hidden_bank,
        decode_slots=NS(allocation_cursor=ring), direct_graph_payload=lambda role, n: object(),
        execute_exact=ordinary_reference, execute_raven_q1_role=tree_reference,
        model_runner=NS(req_to_token_pool=NS(req_to_token=mapping),
            token_to_kv_pool=NS(get_key_buffer=lambda layer: key, get_value_buffer=lambda layer: value),
            model=NS(attention_layers={'post': [NS(layer_id=1)]})))
    graph.backend = NS(replay=replay)
    request = NS(batches=NS(_acquire=lambda name, factory: NS(stage=lambda *args: None)))
    args = (request, pending, shape, cursors, [0, 1], [20, 21], [30, 31, 32, 33])
    if corruption:
        with pytest.raises(RuntimeError, match='differs from original'):
            graph._compare(*args)
    else:
        assert torch.equal(graph._compare(*args), logits)
    assert trace == ['ordinary', 'tree', 'joined']
    assert request.joint_post_checks == 1
    assert request.joint_post_logits_max_error == int(corruption == 'logits')
    assert request.joint_post_kv_max_error == int(corruption == 'kv')
    assert request.joint_post_hidden_max_error == int(corruption == 'hidden')
    assert ring.item() == 19  # No duplicate allocation after diagnostic.


@pytest.mark.parametrize('errors', [(0., float('nan')), (float('nan'), 0.),
                                    (0., float('inf')), (float('-inf'), 0.)])
def test_diagnostic_never_silently_ignores_nonfinite_errors(errors):
    with pytest.raises(RuntimeError, match='non-finite logits'):
        _finite_max(errors, 'logits')


def test_finite_diagnostic_aggregation():
    assert _finite_max([], 'KV') == 0
    assert _finite_max([0., 0.5, 0.25], 'KV') == 0.5

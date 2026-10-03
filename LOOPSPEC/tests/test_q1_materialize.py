from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from sglang_recurrent.loopspec.q1_materialize import (
    _MaterializeUpload, materialize_role_paths, role_path_metadata,
    scatter_states, state_scatter_metadata,
)


def records(steps=2, width=8, prefix=11):
    keys = [('pre', 0), *(('core', stage) for stage in range(steps)), ('post', steps-1)]
    return [(role, stage, NS(req_pool_idx=index + 1, seq_len=prefix,
                             pending_parent_req_pool_idx=None, owned_kv_slots=[]),
             prefix, tuple(range(100 + index * width, 100 + (index + 1) * width)))
            for index, (role, stage) in enumerate(keys)]


@pytest.mark.parametrize('steps', [1, 2, 4, 8, 16])
@pytest.mark.parametrize('nodes', [(0,), (0, 3), (0, 2, 7)])
def test_role_pack_preserves_exact_selected_slots_without_cursor_mutation(steps, nodes):
    roles = records(steps)
    packed, selected = role_path_metadata(roles, nodes, (steps+3, 32))
    count = steps + 2
    assert packed[:count] == tuple(range(1, count+1))
    assert packed[count:2*count] == (11,) * count
    assert packed[2*count:] == tuple(100 + row * 8 + node
                                      for row in range(count) for node in nodes)
    assert selected == {(role, stage): tuple(slots[node] for node in nodes)
                        for role, stage, _, _, slots in roles}
    assert all(cursor.seq_len == 11 and cursor.owned_kv_slots == []
               and cursor.pending_parent_req_pool_idx is None
               for _, _, cursor, _, _ in roles)


@pytest.mark.parametrize('nodes', [(), (1,), (0, -1), (0, 8), (0, 0), (0, 1.5), (False,)])
def test_role_pack_rejects_invalid_accepted_indices(nodes):
    with pytest.raises(ValueError):
        role_path_metadata(records(), nodes, (10, 32))


@pytest.mark.parametrize('change,match', [
    ('duplicate_role', 'role/stage'), ('duplicate_req', 'destinations'),
    ('negative_req', 'destinations'), ('oob_req', 'destinations'),
    ('advanced', 'advanced'), ('pending', 'materialized'),
    ('different_prefix', 'same root'), ('overflow', 'capacity'),
    ('negative_prefix', 'capacity'), ('width', 'width'),
    ('duplicate_slot', 'unique'), ('alias_slot', 'alias'),
])
def test_role_validation_rejects_stale_aliasing_or_truncated_paths(change, match):
    roles = records()
    role, stage, cursor, prefix, slots = roles[1]
    if change == 'duplicate_role': role, stage = roles[0][:2]
    elif change == 'duplicate_req': cursor.req_pool_idx = roles[0][2].req_pool_idx
    elif change == 'negative_req': cursor.req_pool_idx = -1
    elif change == 'oob_req': cursor.req_pool_idx = 10
    elif change == 'advanced': cursor.seq_len += 1
    elif change == 'pending': cursor.pending_parent_req_pool_idx = 0
    elif change == 'different_prefix': prefix += 1; cursor.seq_len = prefix
    elif change == 'overflow': prefix = 31
    elif change == 'negative_prefix': prefix = -1
    elif change == 'width': slots = slots[:-1]
    elif change == 'duplicate_slot': slots = (slots[0], *slots[:-1])
    elif change == 'alias_slot': slots = (roles[0][-1][0], *slots[1:])
    roles[1] = role, stage, cursor, prefix, slots
    with pytest.raises(ValueError, match=match):
        role_path_metadata(roles, (0, 2, 4), (10, 32))


def states(injected=True):
    verified = NS(hidden=torch.arange(5 * 7, dtype=torch.float32).view(5, 7),
                  injected=torch.randn(5, 7) if injected else None)
    return verified, torch.zeros(12, 7), torch.zeros(12, 7) if injected else None


@pytest.mark.parametrize('with_injected', [False, True])
def test_state_metadata_accepts_nonconsecutive_exact_rows(with_injected):
    verified, hidden, injected = states(with_injected)
    before = hidden.clone()
    packed, include = state_scatter_metadata(verified, (0, 4, 2), (9, 1, 11), hidden, injected)
    assert packed == (0, 4, 2, 9, 1, 11) and include is with_injected
    assert torch.equal(before, hidden)


@pytest.mark.parametrize('nodes,slots', [
    ((), ()), ((0, 0), (1, 2)), ((0, 1), (2, 2)), ((0,), ()),
    ((-1,), (2,)), ((5,), (2,)), ((0,), (12,)), ((0,), (-1,)),
])
def test_state_metadata_rejects_invalid_row_selection(nodes, slots):
    verified, hidden, injected = states()
    with pytest.raises(ValueError):
        state_scatter_metadata(verified, nodes, slots, hidden, injected)


@pytest.mark.parametrize('change,match', [
    ('hidden_width', 'shape'), ('hidden_dtype', 'dtype'),
    ('hidden_noncontiguous', 'contiguous'), ('injected_width', 'shapes'),
    ('source_destination_alias', 'alias'), ('destination_alias', 'alias'),
])
def test_state_metadata_rejects_shape_dtype_or_storage_alias(change, match):
    verified, hidden, injected = states()
    if change == 'hidden_width': hidden = torch.zeros(12, 8)
    elif change == 'hidden_dtype': hidden = hidden.double()
    elif change == 'hidden_noncontiguous': verified.hidden = torch.zeros(7, 5).T
    elif change == 'injected_width': verified.injected = torch.zeros(5, 8)
    elif change == 'source_destination_alias': verified.hidden = hidden[:5]
    elif change == 'destination_alias': injected = hidden
    with pytest.raises(ValueError, match=match):
        state_scatter_metadata(verified, (0, 2), (6, 7), hidden, injected)


def test_packed_upload_protects_pinned_source_and_cross_stream_device_consumption():
    log = []
    upload = _MaterializeUpload.__new__(_MaterializeUpload)
    upload.host = torch.empty(4, dtype=torch.int64)
    upload.host_values = upload.host.numpy()
    upload.device_payload = torch.empty(4, dtype=torch.int64)
    upload._upload_pending = True
    upload._upload_finished = NS(synchronize=lambda: log.append('upload-wait'),
                                record=lambda stream: log.append('upload-record'))
    upload._consumer_pending = True
    upload._consumed = NS(record=lambda stream: log.append('consumer-record'))
    stream = NS(wait_event=lambda event: log.append('consumer-wait'))
    with patch('torch.cuda.current_stream', return_value=stream):
        assert upload.stage((1, 2, 3, 4)).tolist() == [1, 2, 3, 4]
        upload.record_consumed()
    assert log == ['upload-wait', 'consumer-wait', 'upload-record', 'consumer-record']
    assert upload._upload_pending and upload._consumer_pending
    with pytest.raises(ValueError, match='size changed'):
        upload.stage((1, 2))


class ReusingPool:
    def __init__(self): self.slots = {}
    def _acquire(self, key, factory):
        if key not in self.slots: self.slots[key] = factory()
        return self.slots[key]


def request_for(mapping, hidden_bank=None, injected_bank=None):
    return NS(batches=ReusingPool(), runner=NS(req_to_token_pool=NS(req_to_token=mapping),
        decode_cuda_graph_runner=NS(recurrent_hidden_bank=hidden_bank,
                                   recurrent_injected_bank=injected_bank)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='explicit opt-in GPU run')
@pytest.mark.parametrize('steps', [1, 8, 16])
@pytest.mark.parametrize('nodes', [(0,), (0, 2, 4, 7)])
def test_gpu_bulk_mapping_matches_scalar_and_preserves_all_other_cells(steps, nodes):
    roles = records(steps, prefix=7)
    mapping = torch.full((steps+4, 32), -9, dtype=torch.int32, device='cuda')
    expected = mapping.cpu()
    for _, _, cursor, prefix, reserved in roles:
        expected[cursor.req_pool_idx, prefix:prefix+len(nodes)] = torch.tensor(
            [reserved[node] for node in nodes])
    request = request_for(mapping)
    selected = materialize_role_paths(request, roles, nodes)
    assert torch.equal(mapping.cpu(), expected)
    assert len(selected) == steps+2
    assert request.q1_materialize_role_rows == (steps+2)*len(nodes)
    assert request.q1_materialize_path_nodes == len(nodes)
    assert request.q1_materialize_metadata_uploads == 1
    assert all(cursor.seq_len == 7 and not cursor.owned_kv_slots
               for _, _, cursor, _, _ in roles)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='explicit opt-in GPU run')
@pytest.mark.parametrize('width', [7, 256, 769])
@pytest.mark.parametrize('with_injected', [False, True])
def test_gpu_state_scatter_is_exact_and_leaves_unselected_rows_untouched(width, with_injected):
    verified = NS(hidden=torch.randn(8, width, device='cuda', dtype=torch.bfloat16),
                  injected=torch.randn(8, width, device='cuda', dtype=torch.bfloat16)
                  if with_injected else None)
    hidden = torch.randn(17, width, device='cuda', dtype=torch.bfloat16)
    injected = torch.randn_like(hidden) if with_injected else None
    expected_hidden = hidden.clone()
    expected_injected = injected.clone() if with_injected else None
    nodes, slots = (0, 3, 7), (12, 1, 9)
    for node, slot in zip(nodes, slots):
        expected_hidden[slot].copy_(verified.hidden[node])
        if with_injected: expected_injected[slot].copy_(verified.injected[node])
    request = request_for(None, hidden, injected)
    scatter_states(request, verified, nodes, slots)
    assert torch.equal(hidden, expected_hidden)
    if with_injected: assert torch.equal(injected, expected_injected)
    assert request.q1_materialize_state_rows == 3
    assert request.q1_materialize_state_calls == request.q1_materialize_metadata_uploads == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason='explicit opt-in GPU run')
def test_gpu_reused_payload_is_safe_across_two_streams():
    verified = NS(hidden=torch.randn(8, 513, device='cuda'), injected=None)
    bank = torch.zeros(32, 513, device='cuda')
    expected = bank.clone()
    request = request_for(None, bank, None)
    producer = torch.cuda.current_stream()
    ready = torch.cuda.Event()
    ready.record(producer)
    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(first):
        first.wait_event(ready)
        scatter_states(request, verified, (0, 2, 4), (1, 3, 5))
    with torch.cuda.stream(second):
        second.wait_event(ready)
        scatter_states(request, verified, (1, 3, 7), (8, 9, 10))
    first.synchronize()
    second.synchronize()
    for node, slot in zip((0, 2, 4, 1, 3, 7), (1, 3, 5, 8, 9, 10)):
        expected[slot].copy_(verified.hidden[node])
    assert torch.equal(bank, expected)

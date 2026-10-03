"""Bulk copies for an already selected q1 path; no model or lane mutation.

Only accepted physical-slot IDs and endpoint hidden/injected rows are moved.
The caller retains every cursor/ownership check, release, and stage transition.
No prefix aliasing or full parent mapping copy is introduced here.
"""
from numbers import Integral

import torch
import triton
import triton.language as tl

from .metadata import _PinnedUploadSlot


def _indices(values, name, *, nonempty=True):
    result = tuple(values)
    if ((nonempty and not result)
            or any(not isinstance(value, Integral) or isinstance(value, bool)
                   or value < 0 for value in result)):
        raise ValueError(f'{name} must contain nonnegative integer indices')
    if len(set(result)) != len(result):
        raise ValueError(f'{name} must be unique')
    return tuple(map(int, result))


def role_path_metadata(records, nodes, mapping_shape):
    """Validate everything before returning packed, CPU-only mapping metadata.

    Layout: request rows[R], prefixes[R], chosen physical IDs[R, N].
    Records are the pending tree's (role, stage, cursor, prefix, reserved IDs).
    This function neither creates a cursor nor changes existing ownership.
    """
    nodes = _indices(nodes, 'accepted nodes')
    if nodes[0] != 0:
        raise ValueError('accepted path must begin at tree root zero')
    records = tuple(records)
    if not records or len(mapping_shape) != 2 or min(mapping_shape) < 1:
        raise ValueError('nonempty role records and two-dimensional mapping required')
    requests, prefixes, selected = [], [], {}
    roles, physical, captured_width = set(), set(), None
    for record in records:
        if len(record) != 5:
            raise ValueError('invalid q1 role record')
        role, stage, cursor, prefix, reserved = record
        if (role not in ('pre', 'core', 'post')
                or not isinstance(stage, Integral) or isinstance(stage, bool)
                or stage < 0 or (role, stage) in roles):
            raise ValueError('q1 role/stage keys must be distinct and valid')
        roles.add((role, stage))
        reserved = _indices(reserved, 'reserved physical slots')
        if captured_width is None:
            captured_width = len(reserved)
        if len(reserved) != captured_width or max(nodes) >= len(reserved):
            raise ValueError('accepted nodes exceed uniform captured role width')
        if physical.intersection(reserved):
            raise ValueError('q1 roles alias physical KV ownership')
        physical.update(reserved)
        req = cursor.req_pool_idx
        if (not isinstance(req, Integral) or isinstance(req, bool)
                or not 0 <= req < mapping_shape[0] or req in requests):
            raise ValueError('role mapping destinations must be distinct and in bounds')
        if (not isinstance(prefix, Integral) or isinstance(prefix, bool)
                or prefix < 0 or prefix + len(nodes) > mapping_shape[1]):
            raise ValueError('accepted path exceeds mapping capacity')
        if prefixes and prefix != prefixes[0]:
            raise ValueError('q1 role prefixes must identify the same root position')
        if cursor.seq_len != prefix:
            raise ValueError('q1 role cursor advanced during verification')
        if cursor.pending_parent_req_pool_idx is not None:
            raise ValueError('q1 role prefix must already be materialized')
        requests.append(int(req))
        prefixes.append(int(prefix))
        selected[(role, stage)] = tuple(reserved[node] for node in nodes)
    packed = (*requests, *prefixes,
              *(slot for chosen in selected.values() for slot in chosen))
    return packed, selected


def state_scatter_metadata(verified, nodes, destinations, hidden_bank, injected_bank):
    """Check selected source/destination rows without reading any GPU values."""
    nodes = _indices(nodes, 'source nodes')
    destinations = _indices(destinations, 'destination state slots')
    if len(nodes) != len(destinations):
        raise ValueError('source and destination state row counts differ')
    hidden = verified.hidden
    if (hidden.ndim != 2 or hidden_bank.ndim != 2 or hidden.shape[1] < 1
            or hidden.shape[1] != hidden_bank.shape[1]
            or max(nodes) >= hidden.shape[0]
            or max(destinations) >= hidden_bank.shape[0]):
        raise ValueError('state source/destination shape or row bounds mismatch')
    pairs = [(hidden, hidden_bank)]
    injected = getattr(verified, 'injected', None)
    include_injected = injected is not None and injected_bank is not None
    if include_injected:
        if injected.shape != hidden.shape or injected_bank.shape != hidden_bank.shape:
            raise ValueError('injected state shapes must match corresponding hidden states')
        pairs.append((injected, injected_bank))
    sources, targets = [], []
    for source, target in pairs:
        if (source.dtype != hidden.dtype or target.dtype != hidden.dtype
                or source.device != hidden.device or target.device != hidden.device
                or not source.is_contiguous() or not target.is_contiguous()):
            raise ValueError('state tensors must be contiguous and match device/dtype')
        sources.append(source.untyped_storage().data_ptr())
        targets.append(target.untyped_storage().data_ptr())
    if set(sources).intersection(targets) or len(set(targets)) != len(targets):
        raise ValueError('state source and destination storage must not alias')
    return (*nodes, *destinations), include_injected


class _MaterializeUpload(_PinnedUploadSlot):
    """One pinned upload plus GPU payload, safe across ordinary/private streams."""
    def __init__(self, size, device):
        super().__init__()
        self.host = torch.empty(size, dtype=torch.int64, pin_memory=True)
        self.host_values = self.host.numpy()
        self.device_payload = torch.empty(size, dtype=torch.int64, device=device)
        self._consumed = torch.cuda.Event()
        self._consumer_pending = False

    def stage(self, values):
        if len(values) != self.host.numel():
            raise ValueError('materialization payload size changed')
        self._wait_for_upload()
        # The host may be reused after H2D, but the device payload must not be
        # overwritten while a previous stream is still consuming its indices.
        if self._consumer_pending:
            torch.cuda.current_stream(self.device_payload.device).wait_event(self._consumed)
            self._consumer_pending = False
        self.host_values[:] = values
        self.device_payload.copy_(self.host, non_blocking=True)
        self._record_upload(self.device_payload.device)
        return self.device_payload

    def record_consumed(self):
        self._consumed.record(torch.cuda.current_stream(self.device_payload.device))
        self._consumer_pending = True


@triton.jit
def _materialize_role_paths_kernel(mapping, packed, STRIDE: tl.constexpr,
                                   ROLES: tl.constexpr, NODES: tl.constexpr,
                                   TILE: tl.constexpr):
    role = tl.program_id(0)
    offsets = tl.arange(0, TILE)
    request = tl.load(packed + role)
    prefix = tl.load(packed + ROLES + role)
    selected = tl.load(packed + 2 * ROLES + role * NODES + offsets,
                       mask=offsets < NODES, other=0)
    tl.store(mapping + request * STRIDE + prefix + offsets, selected,
             mask=offsets < NODES)


@triton.jit
def _scatter_selected_states_kernel(hidden, hidden_bank, injected, injected_bank,
                                    packed, NODES: tl.constexpr, WIDTH: tl.constexpr,
                                    INJECTED: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.program_id(1) * TILE + tl.arange(0, TILE)
    source = tl.load(packed + row)
    destination = tl.load(packed + NODES + row)
    values = tl.load(hidden + source * WIDTH + columns, mask=columns < WIDTH, other=0)
    tl.store(hidden_bank + destination * WIDTH + columns, values, mask=columns < WIDTH)
    if INJECTED:
        values = tl.load(injected + source * WIDTH + columns, mask=columns < WIDTH, other=0)
        tl.store(injected_bank + destination * WIDTH + columns, values, mask=columns < WIDTH)


def materialize_role_paths(request, records, nodes):
    """Queue all chosen role mapping writes; return the chosen CPU slot tuples.

    Caller must have waited for tree completion and must still own every
    reserved slot. No ownership/cursor/free-list operation is performed here.
    """
    records, nodes = tuple(records), tuple(nodes)
    mapping = request.runner.req_to_token_pool.req_to_token
    packed, selected = role_path_metadata(records, nodes, mapping.shape)
    if mapping.device.type != 'cuda' or mapping.stride(1) != 1:
        raise ValueError('role mapping must have contiguous CUDA rows')
    if mapping.dtype not in (torch.int32, torch.int64):
        raise ValueError('role mapping must store int32/int64 physical indices')
    if max(packed) > torch.iinfo(mapping.dtype).max:
        raise ValueError('role mapping index overflows its dtype')
    upload = request.batches._acquire(('q1_materialize_roles', len(records), len(nodes)),
        lambda: _MaterializeUpload(len(packed), mapping.device))
    payload = upload.stage(packed)
    _materialize_role_paths_kernel[(len(records),)](
        mapping, payload, mapping.stride(0), len(records), len(nodes),
        triton.next_power_of_2(len(nodes)))
    upload.record_consumed()
    for name, count in (('role_calls', 1), ('role_rows', len(records) * len(nodes)),
                        ('path_nodes', len(nodes)), ('metadata_uploads', 1)):
        key = 'q1_materialize_' + name
        setattr(request, key, getattr(request, key, 0) + count)
    return selected


def scatter_states(request, verified, nodes, destinations):
    """Queue selected core endpoint states into caller-reserved state-bank rows.

    The source must remain valid until this stream has finished its copies;
    subsequent graph reuse must follow this stream or wait on its ready event.
    """
    nodes, destinations = tuple(nodes), tuple(destinations)
    graph = request.runner.decode_cuda_graph_runner
    hidden_bank = graph.recurrent_hidden_bank
    injected_bank = graph.recurrent_injected_bank
    packed, include_injected = state_scatter_metadata(
        verified, nodes, destinations, hidden_bank, injected_bank)
    if hidden_bank.device.type != 'cuda':
        raise ValueError('state scatter requires CUDA banks')
    upload = request.batches._acquire(('q1_materialize_states', len(nodes)),
        lambda: _MaterializeUpload(len(packed), hidden_bank.device))
    payload = upload.stage(packed)
    width = hidden_bank.shape[1]
    tile = min(256, triton.next_power_of_2(width))
    _scatter_selected_states_kernel[(len(nodes), triton.cdiv(width, tile))](
        verified.hidden, hidden_bank,
        verified.injected if include_injected else verified.hidden,
        injected_bank if include_injected else hidden_bank,
        payload, len(nodes), width, include_injected, tile)
    upload.record_consumed()
    for name, count in (('state_calls', 1), ('state_rows', len(nodes)),
                        ('metadata_uploads', 1)):
        key = 'q1_materialize_' + name
        setattr(request, key, getattr(request, key, 0) + count)

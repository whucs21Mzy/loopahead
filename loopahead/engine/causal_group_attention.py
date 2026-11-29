"""Shared-prefix attention for adjacent, same-role causal chains.

Negative parent-row metadata is the existing proof of a same-stage edge; token
positions alone are NOT sufficient. KV ownership, writes, loop depths, model
batch widths and per-query split boundaries are unchanged. Only index packing
and the reads inside attention are grouped. This prototype is default off.
Ordinary and optional joined-q1 paths are covered; standalone tree graphs,
pre/post attention and independent block verification retain their backends.
"""
import os
from types import MethodType

import torch
import triton
import triton.language as tl


def contiguous_groups(parents, copies, positions, *, maximum=4, minimum_context=512):
    """CPU oracle: conservative adjacent chains, no gap padding or fork mixing."""
    n = len(positions)
    if (maximum not in (2, 4, 8) or minimum_context < 0
            or len(parents) != n or len(copies) != n):
        raise ValueError('invalid causal attention group metadata/configuration')
    groups = []
    for i in range(n):
        edge = (i % maximum != 0 and parents[i] == -i and copies[i] > 0
                and positions[i] == positions[i-1] + 1
                and positions[i-1] >= minimum_context)
        if edge:
            groups[-1].append(i)
        else:
            groups.append([i])
    return tuple(tuple(g) for g in groups)


@triton.jit
def _plan_groups(PARENTS, COPIES, POS, SEQ, OWN_SEQ, LENGTHS, GROUP_PTR, QUERY_PTR,
                 N: tl.constexpr, TILE: tl.constexpr, MAXIMUM: tl.constexpr,
                 MIN_CONTEXT: tl.constexpr, STATS=None):
    i = tl.arange(0, TILE)
    pos = tl.load(POS + i, i < N, 0)
    prev = tl.load(POS + i - 1, (i > 0) & (i < N), -2)
    parent = tl.load(PARENTS + i, i < N, 0)
    copies = tl.load(COPIES + i, i < N, 0)
    edge = ((i < N) & (i % MAXIMUM != 0) & (parent == -i) & (copies > 0)
            & (pos == prev + 1) & (prev >= MIN_CONTEXT))
    head = (i < N) & ~edge
    lengths = tl.where(head, 1, 0)
    continuing = head
    for step in tl.static_range(1, MAXIMUM):
        j = i + step
        jp = tl.load(POS + j, j < N, 0)
        pp = tl.load(POS + j - 1, j < N, -2)
        par = tl.load(PARENTS + j, j < N, 0)
        cp = tl.load(COPIES + j, j < N, 0)
        continuing &= ((j < N) & (j % MAXIMUM != 0) & (par == -j)
                       & (cp > 0) & (jp == pp + 1) & (pp >= MIN_CONTEXT))
        lengths += continuing.to(tl.int32)
    seq = tl.load(SEQ + i, i < N, 0).to(tl.int32)
    terminal_seq = tl.load(SEQ + i + tl.maximum(lengths - 1, 0), i < N, 0)
    total = tl.cumsum(seq)
    packed = tl.cumsum(tl.where(head, terminal_seq, 0).to(tl.int32))
    tl.store(LENGTHS + i, lengths, i < N)
    tl.store(OWN_SEQ + i, seq, i < N)
    tl.store(QUERY_PTR, 0)
    tl.store(QUERY_PTR + i + 1, total, i < N)
    tl.store(GROUP_PTR, 0)
    tl.store(GROUP_PTR + i + 1, packed, i < N)
    if STATS is not None:
        # One CTA, on the ordered ordinary stream. Aggregate in the metadata
        # kernel; never read group lengths back during a decode cycle.
        tl.store(STATS + 0, tl.load(STATS + 0) + 1)
        tl.store(STATS + 1, tl.load(STATS + 1) + N)
        tl.store(STATS + 2, tl.load(STATS + 2) + tl.sum(head.to(tl.int64), 0))
        tl.store(STATS + 3, tl.load(STATS + 3) + tl.sum((lengths > 1).to(tl.int64), 0))
        tl.store(STATS + 4, tl.load(STATS + 4) + tl.sum(tl.where(lengths > 1, lengths, 0).to(tl.int64), 0))
        tl.store(STATS + 5, tl.load(STATS + 5) + tl.sum(seq.to(tl.int64), 0))
        tl.store(STATS + 6, tl.load(STATS + 6) + tl.sum(tl.where(head, terminal_seq, 0).to(tl.int64), 0))


@triton.jit
def _pack_groups(MAPPING, REQUESTS, LENGTHS, GROUP_PTR, INDICES,
                 STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    length = tl.load(LENGTHS + row)
    if length > 0:
        terminal = row + length - 1
        request = tl.load(REQUESTS + terminal)
        begin = tl.load(GROUP_PTR + row)
        end = tl.load(GROUP_PTR + row + 1)
        offsets = tl.arange(0, BLOCK)
        for tile in range(tl.cdiv(end - begin, BLOCK)):
            pos = tile * BLOCK + offsets
            slots = tl.load(MAPPING + request * STRIDE + pos, pos < end - begin, 0)
            tl.store(INDICES + begin + pos, slots, pos < end - begin)


@triton.jit
def _group_attention(Q, K, V, MID, LSE, SEQ, SPLITS, LENGTHS, GROUP_PTR, INDICES,
                     SCALE: tl.constexpr, QROW: tl.constexpr, QHEAD: tl.constexpr,
                     KROW: tl.constexpr, KHEAD: tl.constexpr,
                     VROW: tl.constexpr, VHEAD: tl.constexpr,
                     MROW: tl.constexpr, MHEAD: tl.constexpr, MSPLIT: tl.constexpr,
                     LROW: tl.constexpr, LHEAD: tl.constexpr, LSPLIT: tl.constexpr,
                     GQA: tl.constexpr, D: tl.constexpr, DV: tl.constexpr,
                     BD: tl.constexpr, BV: tl.constexpr, BM: tl.constexpr,
                     BN: tl.constexpr, CAP: tl.constexpr, NATIVE_SINGLE: tl.constexpr):
    group, kvhead, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    count = tl.load(LENGTHS + group)
    if GQA == 1 and NATIVE_SINGLE and count == 1:
        # Match the native MHA algorithm for non-grouped rows. Compiled
        # reductions/layouts can still round differently; not bitwise parity.
        # Its BF16 elementwise Q*K is NOT the tensor-core dot's arithmetic.
        seq = tl.load(SEQ + group)
        splits = tl.load(SPLITS + group)
        stride = tl.cdiv(tl.cdiv(seq, splits), 32) * 32
        lo, hi = stride * split, tl.minimum(stride * (split+1), seq)
        if hi > lo:
            ds, dvs = tl.arange(0, BD), tl.arange(0, BV)
            q = tl.load(Q + group*QROW + kvhead*QHEAD + ds, ds < D, 0)
            acc = tl.zeros((BV,), tl.float32)
            maximum = -float('inf')
            denominator = 0.
            cache_begin = tl.load(GROUP_PTR + group)
            for block in range(lo, hi, 64):
                pos = block + tl.arange(0, 64)
                slot = tl.load(INDICES + cache_begin + pos, pos < hi, 0)
                keys = tl.load(K + slot[:, None]*KROW + kvhead*KHEAD + ds[None, :],
                               (pos[:, None] < hi) & (ds[None, :] < D), 0)
                scores = tl.sum(q[None, :] * keys, 1) * SCALE
                if CAP > 0:
                    scores = CAP * (2 * tl.sigmoid(2 * scores / CAP) - 1)
                scores = tl.where(pos < hi, scores, -float('inf'))
                updated = tl.maximum(maximum, tl.max(scores, 0))
                rescale = tl.exp(maximum - updated)
                weights = tl.exp(scores - updated)
                values = tl.load(V + slot[:, None]*VROW + kvhead*VHEAD + dvs[None, :],
                                 (pos[:, None] < hi) & (dvs[None, :] < DV), 0)
                acc = acc * rescale + tl.sum(weights[:, None] * values, 0)
                denominator = denominator * rescale + tl.sum(weights, 0)
                maximum = updated
            tl.store(MID + group*MROW + kvhead*MHEAD + split*MSPLIT + dvs,
                     acc / denominator, dvs < DV)
            tl.store(LSE + group*LROW + kvhead*LHEAD + split*LSPLIT,
                     maximum + tl.log(denominator))
    elif count > 0:
        m = tl.arange(0, BM)
        row = group + m // GQA
        head = kvhead * GQA + m % GQA
        valid = m < count * GQA
        seq = tl.load(SEQ + row, valid, 0).to(tl.int32)
        splits = tl.load(SPLITS + row, valid, 1)
        # Retain EACH query's native split boundaries, even across a /32 edge.
        stride = tl.cdiv(tl.cdiv(seq, splits), 32) * 32
        lo = stride * split
        hi = tl.minimum(lo + stride, seq)
        active = valid & (hi > lo)
        begin = tl.min(tl.where(active, lo, 2147483647), 0)
        end = tl.max(tl.where(active, hi, 0), 0)
        ds, dvs = tl.arange(0, BD), tl.arange(0, BV)
        q = tl.load(Q + row[:, None] * QROW + head[:, None] * QHEAD + ds[None, :],
                    valid[:, None] & (ds[None, :] < D), 0)
        acc = tl.zeros((BM, BV), tl.float32)
        maximum = tl.full((BM,), -float('inf'), tl.float32)
        denominator = tl.zeros((BM,), tl.float32)
        cache_begin = tl.load(GROUP_PTR + group)
        for block in range(begin, end, BN):
            pos = block + tl.arange(0, BN)
            slot = tl.load(INDICES + cache_begin + pos, pos < end, 0)
            keys = tl.load(K + slot[None, :] * KROW + kvhead * KHEAD + ds[:, None],
                           (pos[None, :] < end) & (ds[:, None] < D), 0)
            scores = tl.dot(q, keys) * SCALE
            if CAP > 0:
                scores = CAP * (2 * tl.sigmoid(2 * scores / CAP) - 1)
            visible = active[:, None] & (pos[None, :] >= lo[:, None]) & (pos[None, :] < hi[:, None])
            scores = tl.where(visible, scores, -float('inf'))
            updated = tl.maximum(maximum, tl.max(scores, 1))
            safe = tl.where(updated == -float('inf'), 0., updated)
            rescale = tl.exp(maximum - safe)
            weights = tl.exp(scores - safe[:, None])
            values = tl.load(V + slot[:, None] * VROW + kvhead * VHEAD + dvs[None, :],
                             (pos[:, None] < end) & (dvs[None, :] < DV), 0)
            acc = acc * rescale[:, None] + tl.dot(weights.to(values.dtype), values)
            denominator = denominator * rescale + tl.sum(weights, 1)
            maximum = updated
        tl.store(MID + row[:, None] * MROW + head[:, None] * MHEAD + split * MSPLIT + dvs[None, :],
                 acc / denominator[:, None], active[:, None] & (dvs[None, :] < DV))
        tl.store(LSE + row * LROW + head * LHEAD + split * LSPLIT,
                 maximum + tl.log(denominator), active)


class CausalGroupAttention:
    def __init__(self, backend, *, maximum=4, minimum_context=512, native_singletons=True,
                 token_grouping=True, shared_counts=None):
        if maximum not in (2, 4, 8) or minimum_context < 0:
            raise ValueError('causal attention maximum must be 2/4/8 and context nonnegative')
        if (backend.use_mla or backend.use_sliding_window_kv_pool
                or backend.sliding_window_size not in (None, -1, 0) or backend.use_pdl):
            raise ValueError('causal group attention requires non-SWA/page1/plain KV Triton')
        self.backend, self.maximum, self.minimum_context = backend, maximum, minimum_context
        self.native_singletons = native_singletons
        self.token_grouping = token_grouping
        n = backend.cuda_graph_num_kv_splits.numel()
        self.lengths = torch.zeros(n, device=backend.device, dtype=torch.int32)
        self.sequence_lengths = torch.zeros_like(self.lengths)
        self.indptr = torch.zeros(n+1, device=backend.device, dtype=torch.int32)
        self.counts = (torch.zeros(7, device=backend.device, dtype=torch.int64)
                       if shared_counts is None else shared_counts)
        # Existing cuda_graph_kv_indices is enough: compact groups never need
        # more indices than the original per-query packing.
        backend.init_forward_metadata_out_graph = MethodType(self._metadata_hook, backend)
        backend.decode_attention_fwd = self.decode

    def _metadata_hook(self, backend, batch, in_capture=False):
        n = batch.batch_size
        if (not batch.forward_mode.is_decode_or_idle()
                or getattr(batch, 'loopahead_group_parents', None) is None):
            raise ValueError('group attention accepts only ordinary recurrent causal metadata')
        _plan_groups[(1,)](batch.loopahead_group_parents, batch.loopahead_group_copies,
            batch.positions, batch.seq_lens, self.sequence_lengths, self.lengths, self.indptr, backend.kv_indptr,
            n, triton.next_power_of_2(n), self.maximum if self.token_grouping else 1,
            self.minimum_context, self.counts)
        # Joint trees have private ancestry slots, not suffix entries in the
        # request mapping. Their heads are packed by _fill_tree_indices.
        packed_rows = getattr(batch, 'loopahead_group_pack_rows', n)
        _pack_groups[(packed_rows,)](backend.req_to_token, batch.req_pool_indices, self.lengths,
            self.indptr, backend.cuda_graph_kv_indices, backend.req_to_token.stride(0), 256)
        backend.get_num_kv_splits(backend.cuda_graph_num_kv_splits[:n], batch.seq_lens)
        backend.forward_metadata = backend._build_cuda_graph_forward_metadata(
            n, batch.forward_mode, None, None)

    def decode(self, q, k, v, o, indptr, indices, mid, lse, splits, max_splits,
               scale, k_scale, v_scale, *, logit_cap=0., sinks=None,
               xai_temperature_len=-1, has_mla=False, use_pdl=False):
        if has_mla or use_pdl or xai_temperature_len > 0:
            raise ValueError('unsupported causal group attention model feature')
        n, h, d = q.shape
        gqa = h // k.shape[1]
        if (h % k.shape[1] or d > 256 or v.shape[-1] > 256
                or k.dtype not in (torch.float16, torch.bfloat16)
                or q.dtype != k.dtype or v.dtype != k.dtype):
            raise ValueError('unsupported causal group head/dtype layout')
        _group_attention[(n, k.shape[1], max_splits)](q, k, v, mid, lse, self.sequence_lengths,
            splits, self.lengths, self.indptr, indices, scale * k_scale,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
            mid.stride(0), mid.stride(1), mid.stride(2), lse.stride(0), lse.stride(1), lse.stride(2),
            gqa, d, v.shape[-1], triton.next_power_of_2(d), triton.next_power_of_2(v.shape[-1]),
            max(16, triton.next_power_of_2(self.maximum*gqa)), 32, logit_cap, self.native_singletons,
            num_warps=4, num_stages=2)
        from sglang.srt.layers.attention.triton_ops.decode_attention import _decode_softmax_reducev_fwd
        _decode_softmax_reducev_fwd(mid, lse, q, o, v_scale, v, indptr, splits,
                                   max_splits, sinks=sinks, use_pdl=False)

    def reset(self):
        self.counts.zero_()

    def metrics(self, prefix='causal_group_attention_'):
        # Request-end only, after the executor's existing CUDA synchronize.
        names = ('metadata_batches', 'queries', 'prefix_groups', 'multi_groups',
                 'grouped_queries', 'native_packed_indices', 'packed_indices')
        return {prefix + key: value
                for key, value in zip(names, self.counts.cpu().tolist())}


def joint_tree_views(tree, normal, width, request, prefix):
    """Hints for one q1 role only; never mutate its actual private KV cursor.

    A tree edge is certified by the complete ancestor mask, not depth/position
    coincidence. Sibling and padding rows are always separate group roots.
    The joint mapper/allocator uses ONLY ordinary rows; these negative tree
    references authorize shared attention reads, not timeline inheritance.
    """
    from types import SimpleNamespace
    if prefix < 0 or normal < 1 or width < tree.node_count:
        raise ValueError('invalid grouped joint tree dimensions')
    parents = {0: None}
    for path in tree.paths:
        if not path or path[0] != 0:
            raise ValueError('grouped tree path needs the actual input root')
        for parent, child in zip(path, path[1:]):
            if (not 0 <= parent < child < tree.node_count
                    or tree.depths[child] != tree.depths[parent] + 1
                    or (child in parents and parents[child] != parent)):
                raise ValueError('grouped tree edge is not topological/causal')
            parents[child] = parent
    if set(parents) != set(range(tree.node_count)):
        raise ValueError('grouped tree has unreachable nodes')
    for child, parent in parents.items():
        expected = tuple(j == child or (parent is not None and tree.ancestor_mask[parent][j])
                         for j in range(tree.node_count))
        if tuple(tree.ancestor_mask[child]) != expected:
            raise ValueError('grouped tree edge changed complete ancestry')
    return [SimpleNamespace(req_pool_idx=request,
        seq_len=prefix + (tree.depths[row] if row < tree.node_count else 0),
        pending_parent_req_pool_idx=(None if parents.get(row) is None
                                     else -(normal + parents[row] + 1)))
        for row in range(width)]


def configure_joint_group_attention(graph, width):
    flag = os.environ.get('LOOPAHEAD_CAUSAL_GROUP_JOINT', '0')
    if flag not in ('0', '1'):
        raise ValueError('joint causal attention grouping must be 0/1')
    if flag == '0':
        return None
    source = getattr(graph, 'causal_group_attn_backend', None)
    if source is None:
        raise ValueError('joint causal grouping requires the opt-in ordinary group backend')
    from .raven_private_decode import private_triton_backend
    policy = source.loopahead_group_attention
    counts = getattr(graph, 'joint_group_attention_counts', None)
    if counts is None:
        counts = graph.joint_group_attention_counts = torch.zeros(7, device=source.device,
                                                                 dtype=torch.int64)
    backend = private_triton_backend(graph.attn_backend, max_rows=width)
    backend.loopahead_group_attention = CausalGroupAttention(backend, maximum=policy.maximum,
        minimum_context=policy.minimum_context, native_singletons=policy.native_singletons,
        token_grouping=policy.token_grouping, shared_counts=counts)
    return backend


def configure_causal_group_attention(graph):
    mode = os.environ.get('LOOPAHEAD_CAUSAL_GROUP_ATTENTION', 'off')
    if mode not in ('off', 'grouped', 'tensorcore_single'):
        raise ValueError('causal group attention must be off/grouped/tensorcore_single')
    if mode == 'off':
        return None
    from .ordinary_causal import ordinary_causal_enabled
    from .raven_private_decode import private_triton_backend
    if (not ordinary_causal_enabled() or graph.model_runner.server_args.page_size != 1
            or graph.model_runner.tp_group.world_size != 1
            or graph.model_runner.server_args.enable_torch_compile
            or graph.model_runner.server_args.enable_lora):
        raise ValueError('causal group attention requires TP1/page1/eager captured ordinary causal wavefront')
    if os.environ.get('LOOPAHEAD_SINGLETON_VERIFY_ATTENTION', '0') == '1':
        raise ValueError('causal group attention cannot be combined with singleton TARGET_VERIFY diagnostics')
    backend = private_triton_backend(graph.attn_backend)
    maximum = int(os.environ.get('LOOPAHEAD_CAUSAL_GROUP_MAX_ROWS', '4'))
    minimum = int(os.environ.get('LOOPAHEAD_CAUSAL_GROUP_MIN_CONTEXT', '512'))
    native_singletons = os.environ.get('LOOPAHEAD_CAUSAL_GROUP_NATIVE_SINGLETONS', '1')
    if native_singletons not in ('0', '1'):
        raise ValueError('causal group native singletons must be 0/1')
    backend.loopahead_group_attention = CausalGroupAttention(backend,
        maximum=maximum, minimum_context=minimum,
        native_singletons=native_singletons == '1' and mode != 'tensorcore_single',
        token_grouping=mode != 'tensorcore_single')
    return backend

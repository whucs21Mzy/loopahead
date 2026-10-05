"""Opt-in CUDA checks: branch/depth isolation and each query's own causal cut.

Run outside the sandbox on an assigned idle GPU; CPU CI skips these tests.
"""
from types import SimpleNamespace as NS

import pytest
import torch
import triton

from sglang_recurrent.loopspec.causal_group_attention import (
    CausalGroupAttention, _pack_groups, _plan_groups, contiguous_groups,
)
from sglang.srt.layers.attention.triton_ops.decode_attention import decode_attention_fwd
from sglang.srt.layers.attention.triton_backend import create_flashinfer_kv_indices_triton


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires assigned CUDA GPU')


@pytest.mark.parametrize('heads,kvheads,d,dv', [(4, 4, 128, 128), (4, 2, 96, 64)])
@pytest.mark.parametrize('splits', [1, 8, 'mixed'])
@pytest.mark.parametrize('cap', [0., 3.])
@pytest.mark.parametrize('native_singletons', [True, False])
def test_mixed_causal_chains_match_reference_and_ignore_future_siblings(heads, kvheads, d, dv, splits, cap, native_singletons):
    n, stride, device = 9, 1160, 'cuda'
    positions = torch.tensor([1023, 1024, 1025, 1024, 1110, 1111, 1112, 1113, 1114], device=device)
    parents = torch.tensor([90, -1, -2, -1, 93, -5, -6, 94, -8], device=device)
    copies = torch.where(parents < 0, positions, 0)
    seq = (positions+1).int()
    mapping = torch.arange(1, n*stride+1, device=device).reshape(n, stride)
    # Explicit physical timelines: branch 3 forks from 0; rows 4 and 7 have
    # independent role/stage prefixes despite their consecutive positions.
    for i, parent in enumerate(parents.tolist()):
        if parent < 0:
            source = -parent-1
            mapping[i, :int(positions[i])].copy_(mapping[source, :int(positions[i])])
    requests = torch.arange(n, device=device)
    generator = torch.Generator(device=device).manual_seed(173)
    q = torch.randn((n, heads, d), device=device, dtype=torch.bfloat16, generator=generator)
    k = torch.randn((n*stride+1, kvheads, d), device=device, dtype=q.dtype, generator=generator)
    v = torch.randn((n*stride+1, kvheads, dv), device=device, dtype=q.dtype, generator=generator)
    maximum = 8 if splits == 'mixed' else splits
    split_counts = [1, 8, 3, 1, 8, 2, 4, 1, 8] if splits == 'mixed' else [splits]*n
    backend = NS(use_mla=False, use_sliding_window_kv_pool=False, sliding_window_size=None,
        use_pdl=False, device=device, cuda_graph_num_kv_splits=torch.tensor(split_counts,
        device=device, dtype=torch.int32), kv_indptr=torch.zeros(n+1, device=device, dtype=torch.int32),
        cuda_graph_kv_indices=torch.zeros(n*stride, device=device, dtype=torch.int64))
    group = CausalGroupAttention(backend, maximum=4, minimum_context=0, native_singletons=native_singletons)
    native_ptr = torch.zeros_like(backend.kv_indptr)
    native_indices = torch.zeros_like(backend.cuda_graph_kv_indices)
    torch.cumsum(seq, 0, dtype=torch.int32, out=native_ptr[1:])
    create_flashinfer_kv_indices_triton[(n,)](mapping, requests, seq, native_ptr, None, native_indices, stride)
    _plan_groups[(1,)](parents, copies, positions, seq, group.sequence_lengths, group.lengths,
        group.indptr, backend.kv_indptr, n, triton.next_power_of_2(n), 4, 0, group.counts)
    _pack_groups[(n,)](mapping, requests, group.lengths, group.indptr,
        backend.cuda_graph_kv_indices, stride, 256)
    expected = contiguous_groups(parents.tolist(), copies.tolist(), positions.tolist(), minimum_context=0)
    assert expected == ((0, 1, 2), (3,), (4, 5, 6), (7,), (8,))
    assert torch.equal(native_ptr, backend.kv_indptr)
    counts = group.metrics()
    assert counts['causal_group_attention_queries'] == n
    assert counts['causal_group_attention_prefix_groups'] == len(expected)
    assert counts['causal_group_attention_grouped_queries'] == 6
    assert counts['causal_group_attention_packed_indices'] < int(native_ptr[-1])
    for rows in expected:
        begin, end = int(group.indptr[rows[0]]), int(group.indptr[rows[0]+1])
        assert torch.equal(backend.cuda_graph_kv_indices[begin:end], mapping[rows[-1], :int(seq[rows[-1]])])
    middle = torch.empty((n, heads, maximum, dv), device=device, dtype=torch.float32)
    lse = torch.empty((n, heads, maximum), device=device, dtype=torch.float32)
    output = torch.empty((n, heads, dv), device=device, dtype=q.dtype)
    native = torch.empty_like(output)
    scale = d**-.5
    decode_attention_fwd(q, k, v, native, native_ptr, native_indices, middle, lse,
        backend.cuda_graph_num_kv_splits, maximum, scale, .75, 1.25, logit_cap=cap)

    def run():
        group.decode(q, k, v, output, backend.kv_indptr, backend.cuda_graph_kv_indices, middle,
            lse, backend.cuda_graph_num_kv_splits, maximum, scale, .75, 1.25, logit_cap=cap)

    run()
    reference = []
    for i in range(n):
        physical = mapping[i, :int(seq[i])]
        keys = k.index_select(0, physical).float().repeat_interleave(heads//kvheads, 1)
        values = v.index_select(0, physical).float().repeat_interleave(heads//kvheads, 1)
        scores = torch.einsum('hd,khd->hk', q[i].float(), keys)*scale*.75
        if cap: scores = cap*torch.tanh(scores/cap)
        reference.append(torch.einsum('hk,khd->hd', scores.softmax(-1), values)*1.25)
    reference = torch.stack(reference)
    assert torch.isfinite(output).all()
    assert torch.allclose(output.float(), reference, atol=.006, rtol=.015)
    assert torch.allclose(native.float(), reference, atol=.006, rtol=.015)
    before = output.clone()
    # Poison a future on the main chain. Earlier queries, its sibling fork,
    # and all other stages must be exactly unaffected by this KV change.
    physical = int(mapping[2, 1025])
    k[physical].fill_(100.)
    v[physical].fill_(100.)
    run()
    unaffected = [0, 1, 3, 4, 5, 6, 7, 8]
    assert torch.equal(before[unaffected], output[unaffected])
    group.reset()
    assert not any(group.metrics().values())


@pytest.mark.parametrize('splits', [1, 8])
@pytest.mark.parametrize('kind', ['chain_padding', 'fork'])
def test_joint_private_tree_indices_share_only_causal_paths(splits, kind):
    from sglang_recurrent.loopspec.causal_group_attention import joint_tree_views
    from sglang_recurrent.loopspec.echo_tree import EchoQ1Tree
    from sglang_recurrent.loopspec.joint_core import _fill_tree_indices
    n, t, stride, heads, d = 4, 8, 1300, 4, 96
    device, prefix = 'cuda', 1200
    if kind == 'chain_padding':
        tree = EchoQ1Tree.from_chain(range(6))
    else:
        paths = ((0, 1, 3, 4, 5, 6, 7), (0, 2))
        depths = (0, 1, 1, 2, 3, 4, 5, 6)
        masks = []
        for i in range(t):
            route = next(path for path in paths if i in path)
            ancestors = route[:route.index(i)+1]
            masks.append(tuple(j in ancestors for j in range(t)))
        tree = EchoQ1Tree(tuple(range(t)), depths, tuple(masks), paths)
    width = n+t
    views = joint_tree_views(tree, n, t, n, prefix)
    positions = torch.tensor([1000+i for i in range(n)]+[v.seq_len for v in views], device=device)
    parents = torch.tensor([30]+[-i for i in range(1,n)]+[
        n if v.pending_parent_req_pool_idx is None else v.pending_parent_req_pool_idx
        for v in views], device=device)
    copies = torch.tensor([0]+[1000+i for i in range(1,n)]+[
        0 if v.pending_parent_req_pool_idx is None else v.seq_len for v in views], device=device)
    seq = (positions+1).int()
    mapping = torch.arange(1,(n+1)*stride+1,device=device).reshape(n+1,stride)
    for row in range(1,n): mapping[row,:int(positions[row])].copy_(mapping[row-1,:int(positions[row])])
    requests = torch.tensor(list(range(n))+[n]*t, device=device)
    tree_slots = torch.arange((n+1)*stride+1,(n+1)*stride+t+1,device=device)
    ancestors, sums = (tensor.to(device) for tensor in tree.decode_ancestors(t))
    generator = torch.Generator(device=device).manual_seed(273)
    q = torch.randn((width,heads,d),device=device,dtype=torch.bfloat16,generator=generator)
    k = torch.randn(((n+1)*stride+t+1,heads,d),device=device,dtype=q.dtype,generator=generator)
    v = torch.randn(k.shape,device=device,dtype=q.dtype,generator=generator)
    groups, outputs = [], []
    for grouped in (False, True):
        backend = NS(use_mla=False,use_sliding_window_kv_pool=False,sliding_window_size=None,
            use_pdl=False,device=device,cuda_graph_num_kv_splits=torch.full((width,),splits,
            device=device,dtype=torch.int32),kv_indptr=torch.zeros(width+1,device=device,dtype=torch.int32),
            cuda_graph_kv_indices=torch.zeros(width*stride,device=device,dtype=torch.int64))
        group = CausalGroupAttention(backend,maximum=4,minimum_context=0,native_singletons=False)
        _plan_groups[(1,)](parents,copies,positions,seq,group.sequence_lengths,group.lengths,
            group.indptr,backend.kv_indptr,width,triton.next_power_of_2(width),4 if grouped else 1,0)
        _pack_groups[(n,)](mapping,requests,group.lengths,group.indptr,backend.cuda_graph_kv_indices,stride,256)
        _fill_tree_indices[(t,)](mapping,requests[n:],torch.tensor([prefix],device=device),tree_slots,
            ancestors,sums,group.indptr,backend.cuda_graph_kv_indices,n,t,stride,triton.next_power_of_2(t),group.lengths)
        mid = torch.empty((width,heads,splits,d),device=device,dtype=torch.float32)
        lse = torch.empty((width,heads,splits),device=device,dtype=torch.float32)
        output = torch.empty_like(q)
        group.decode(q,k,v,output,backend.kv_indptr,backend.cuda_graph_kv_indices,mid,lse,
            backend.cuda_graph_num_kv_splits,splits,d**-.5,1.,1.)
        groups.append((group,backend,mid,lse))
        outputs.append(output)
    # Same tensor-core algorithm, same model row count and exact same causal
    # inputs. Packing by terminal ancestry must not change a single output bit.
    assert torch.equal(outputs[0],outputs[1])
    assert torch.isfinite(outputs[1]).all()
    group,backend,mid,lse = groups[1]
    assert group.indptr[-1] < backend.kv_indptr[-1]
    references = []
    for row in range(width):
        physical = (mapping[row,:int(seq[row])] if row<n else
            torch.cat((mapping[n,:prefix],tree_slots[ancestors[row-n,:int(sums[row-n+1]-sums[row-n])]])))
        scores = torch.einsum('hd,khd->hk',q[row].float(),k[physical].float())*d**-.5
        references.append(torch.einsum('hk,khd->hd',scores.softmax(-1),v[physical].float()))
    assert torch.allclose(outputs[1].float(),torch.stack(references),atol=.003,rtol=.015)
    before = outputs[1].clone()
    poisoned = tree.node_count-1
    k[tree_slots[poisoned]].fill_(100.)
    v[tree_slots[poisoned]].fill_(100.)
    group.decode(q,k,v,outputs[1],backend.kv_indptr,backend.cuda_graph_kv_indices,mid,lse,
        backend.cuda_graph_num_kv_splits,splits,d**-.5,1.,1.)
    unaffected = [i for i in range(width) if i != n+poisoned]
    assert torch.equal(before[unaffected],outputs[1][unaffected])

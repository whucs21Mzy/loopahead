"""Fixed-input paged-KV SGLang DECODE vs same-stage causal chain grouping.

Reports attention-only AND metadata+attention CUDA graph event time, alongside
FP32 attention reference error. No projection/model/scheduler changes are timed.
The index-count reduction is measured, NOT claimed as measured DRAM bytes.
"""
import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sglang_recurrent.loopspec.causal_group_attention import (
    CausalGroupAttention, contiguous_groups, _plan_groups, _pack_groups,
)
from sglang.srt.layers.attention.triton_ops.decode_attention import decode_attention_fwd
from sglang.srt.layers.attention.triton_backend import create_flashinfer_kv_indices_triton


def timing(graph, repetitions):
    samples = []
    for _ in range(7):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repetitions):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / repetitions)
    return dict(median_us=statistics.median(samples), samples_us=samples)


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3): fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream): fn()
    return graph


def case(n, context, heads, kvheads, dimension, maximum, splits, repetitions, chain_length=8):
    device, dtype = 'cuda', torch.bfloat16
    stride = context + n + 32
    # True causal chain length is independent of the attention tile size: a
    # 2/4/8-row tuning comparison must keep the SAME Q/K/V and physical maps.
    # Different chains still have independent physical KV, just like roles.
    capacity = ((n + chain_length - 1)//chain_length) * stride + 1
    mapping = torch.stack([torch.arange(stride, device=device) + (i//chain_length)*stride+1
                           for i in range(n)]).long()
    positions = torch.tensor([context + i%chain_length for i in range(n)], device=device)
    seq = (positions+1).int()
    requests = torch.arange(n, device=device)
    parents = torch.tensor([100+i if i%chain_length == 0 else -i for i in range(n)], device=device)
    copies = torch.where(parents < 0, positions, 0)
    generator = torch.Generator(device=device).manual_seed(173)
    q = torch.randn((n, heads, dimension), device=device, dtype=dtype, generator=generator)
    k = torch.randn((capacity, kvheads, dimension), device=device, dtype=dtype, generator=generator)
    v = torch.randn(k.shape, device=device, dtype=dtype, generator=generator)
    baseline_indices = torch.zeros(n*stride, device=device, dtype=torch.int64)
    baseline_ptr = torch.zeros(n+1, device=device, dtype=torch.int32)
    backend = NS(use_mla=False, use_sliding_window_kv_pool=False,
        sliding_window_size=None, use_pdl=False, device=device,
        cuda_graph_num_kv_splits=torch.full((n,), splits, device=device, dtype=torch.int32),
        kv_indptr=torch.zeros(n+1, device=device, dtype=torch.int32),
        cuda_graph_kv_indices=torch.zeros_like(baseline_indices))
    # BOTH timed tensor-core arms compile the same first-stage kernel variant.
    # An inactive native-singleton branch can still change register/layout
    # decisions, so it must not confound a grouping-only comparison.
    group = CausalGroupAttention(backend, maximum=maximum, minimum_context=0,
                                 native_singletons=False)
    # Same tensor-core math but no token grouping: separate algorithm/kernel
    # differences from shared-prefix grouping, especially for native MHA.
    control_backend = NS(**vars(backend))
    control_backend.kv_indptr = torch.zeros_like(backend.kv_indptr)
    control_backend.cuda_graph_kv_indices = torch.zeros_like(baseline_indices)
    control = CausalGroupAttention(control_backend, maximum=maximum,
                                  minimum_context=0, native_singletons=False)
    middle = torch.empty((n, heads, splits, dimension), device=device, dtype=torch.float32)
    lse = torch.empty((n, heads, splits), device=device, dtype=torch.float32)
    output, grouped_output, control_output = torch.empty_like(q), torch.empty_like(q), torch.empty_like(q)
    scale = dimension**-.5

    def native_meta():
        torch.cumsum(seq, 0, dtype=baseline_ptr.dtype, out=baseline_ptr[1:])
        create_flashinfer_kv_indices_triton[(n,)](mapping, requests, seq, baseline_ptr,
            None, baseline_indices, stride)

    def grouped_meta():
        import triton
        _plan_groups[(1,)](parents, copies, positions, seq, group.sequence_lengths,
            group.lengths, group.indptr, backend.kv_indptr, n,
            triton.next_power_of_2(n), maximum, 0)
        _pack_groups[(n,)](mapping, requests, group.lengths, group.indptr,
                          backend.cuda_graph_kv_indices, stride, 256)

    def native():
        decode_attention_fwd(q, k, v, output, baseline_ptr, baseline_indices, middle,
            lse, backend.cuda_graph_num_kv_splits, splits, scale, 1., 1.)

    def grouped():
        group.decode(q, k, v, grouped_output, backend.kv_indptr,
            backend.cuda_graph_kv_indices, middle, lse,
            backend.cuda_graph_num_kv_splits, splits, scale, 1., 1.)

    def control_meta():
        import triton
        _plan_groups[(1,)](parents, copies, positions, seq, control.sequence_lengths,
            control.lengths, control.indptr, control_backend.kv_indptr, n,
            triton.next_power_of_2(n), 1, 0)
        _pack_groups[(n,)](mapping, requests, control.lengths, control.indptr,
                          control_backend.cuda_graph_kv_indices, stride, 256)

    def singleton_tensorcore():
        control.decode(q, k, v, control_output, control_backend.kv_indptr,
            control_backend.cuda_graph_kv_indices, middle, lse,
            backend.cuda_graph_num_kv_splits, splits, scale, 1., 1.)

    native_meta(); grouped_meta(); control_meta(); native(); grouped(); singleton_tensorcore()
    torch.cuda.synchronize()
    oracle = contiguous_groups(parents.tolist(), copies.tolist(), positions.tolist(),
                                maximum=maximum, minimum_context=0)
    expected_lengths = [0]*n
    for rows in oracle: expected_lengths[rows[0]] = len(rows)
    assert group.lengths.tolist() == expected_lengths
    assert torch.equal(baseline_ptr, backend.kv_indptr)
    # FP32 masked reference over actual physical IDs, independently per query.
    references = []
    for i in range(n):
        physical = mapping[i,:int(seq[i])]
        keys = k.index_select(0, physical).float().repeat_interleave(heads//kvheads, dim=1)
        values = v.index_select(0, physical).float().repeat_interleave(heads//kvheads, dim=1)
        scores = torch.einsum('hd,khd->hk', q[i].float(), keys) * scale
        references.append(torch.einsum('hk,khd->hd', scores.softmax(-1), values))
    reference = torch.stack(references)
    errors = dict(native_reference_max=float((output.float()-reference).abs().max()),
        grouped_reference_max=float((grouped_output.float()-reference).abs().max()),
        grouped_native_max=float((grouped_output.float()-output.float()).abs().max()),
        grouped_tensorcore_single_max=float((grouped_output.float()-control_output.float()).abs().max()),
        native_finite=bool(torch.isfinite(output).all()), grouped_finite=bool(torch.isfinite(grouped_output).all()))
    assert errors['native_finite'] and errors['grouped_finite']
    assert torch.allclose(grouped_output.float(), reference, atol=.006, rtol=.015), errors
    graphs = dict(native_attention=capture(native), grouped_attention=capture(grouped),
        native_total=capture(lambda:(native_meta(),native())),
        grouped_total=capture(lambda:(grouped_meta(),grouped())),
        tensorcore_single_attention=capture(singleton_tensorcore),
        tensorcore_single_total=capture(lambda:(control_meta(),singleton_tensorcore())))
    measurements = {name:timing(graph, repetitions) for name,graph in graphs.items()}
    return dict(rows=n, context=context, heads=heads, kvheads=kvheads, head_dim=dimension,
        maximum_group=maximum, causal_chain_length=chain_length, splits=splits, actual_groups=len(oracle),
        native_packed_indices=int(baseline_ptr[-1]), grouped_packed_indices=int(group.indptr[-1]),
        errors=errors, timing=measurements,
        attention_speedup=measurements['native_attention']['median_us']/measurements['grouped_attention']['median_us'],
        total_speedup=measurements['native_total']['median_us']/measurements['grouped_total']['median_us'],
        grouping_only_attention_speedup=measurements['tensorcore_single_attention']['median_us']/measurements['grouped_attention']['median_us'],
        grouping_only_total_speedup=measurements['tensorcore_single_total']['median_us']/measurements['grouped_total']['median_us'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--contexts',default='512,2048,8192')
    parser.add_argument('--rows',default='1,4,8,16')
    parser.add_argument('--splits',default='1,8')
    parser.add_argument('--layout',choices=['ouro','huginn','llama'],default='ouro')
    parser.add_argument('--maximum',type=int,default=4,choices=[2,4,8])
    parser.add_argument('--chain-length',type=int,default=8,choices=[4,8,16])
    parser.add_argument('--repetitions',type=int,default=100)
    args=parser.parse_args()
    args.root.mkdir(parents=True,exist_ok=False)
    heads, kvheads, dimension = dict(ouro=(16,16,128),huginn=(55,55,96),llama=(32,8,64))[args.layout]
    report=[]
    for context in map(int,args.contexts.split(',')):
        for n in map(int,args.rows.split(',')):
            for splits in map(int,args.splits.split(',')):
                result=case(n,context,heads,kvheads,dimension,args.maximum,splits,args.repetitions,args.chain_length)
                report.append(result)
                (args.root/'report.json').write_text(json.dumps(report,indent=2))
                print(json.dumps({k:result[k] for k in ('rows','context','splits','attention_speedup','total_speedup','errors')}),flush=True)
    source=Path(__file__).resolve().parents[1]/'sglang_recurrent/loopspec/causal_group_attention.py'
    (args.root/'complete.json').write_text(json.dumps(dict(completed=True,
        gpu=torch.cuda.get_device_name(),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        model_speedup_claim=False,scope=__doc__),indent=2))


if __name__=='__main__': main()

"""Explicit host GPU test; default CPU test runs do not touch CUDA."""
import os

import pytest


@pytest.mark.skipif(os.environ.get('LOOPSPEC_TEST_GPU') != '1', reason='explicit host GPU test')
def test_index_overlay_matches_cpu_reference_and_is_graph_replayable():
    import torch
    from sglang_recurrent.loopspec.q1_final_prefix import overlay_reference
    from sglang_recurrent.loopspec.q1_final_prefix_gpu import _overlay
    lens = [1, 8, 300, 601, 17]
    ptr = [0]
    for length in lens:
        ptr.append(ptr[-1] + length)
    raw = list(range(ptr[-1]))
    final = list(range(10000, 10600))
    limits = [0, 7, 257, 600, 0]
    indices = torch.tensor(raw, dtype=torch.int32, device='cuda')
    indptr = torch.tensor(ptr, dtype=torch.int32, device='cuda')
    slots = torch.tensor(final, dtype=torch.int32, device='cuda')
    bounds = torch.tensor(limits, dtype=torch.int32, device='cuda')
    def run():
        _overlay[(len(lens),)](indices, indptr, slots, bounds, BLOCK=256)
    run()
    torch.cuda.synchronize()
    assert indices.tolist() == overlay_reference(raw, ptr, final, limits)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    indices.copy_(torch.tensor(raw, dtype=torch.int32, device='cuda'))
    bounds.zero_()
    graph.replay()
    assert indices.tolist() == raw
    bounds.copy_(torch.tensor(limits, dtype=torch.int32, device='cuda'))
    graph.replay()
    assert indices.tolist() == overlay_reference(raw, ptr, final, limits)
    assert slots.tolist() == final and indptr.tolist() == ptr

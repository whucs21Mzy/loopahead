"""Production joint-tree KV lists + native DECODE attention for repair roots.

Only run outside the sandbox on an assigned idle card. Same-position alternate
roots must not see the main root; batch attention must equal a one-row replay.
"""
import pytest
import torch
import triton

from test_ouro_root_repairs import branching
from sglang_recurrent.loopspec.ouro_root_repairs import append_repair_roots
from sglang_recurrent.loopspec.decode_tree_attention import _build_decode_tree_indices
from sglang_recurrent.loopspec.joint_core import _fill_tree_indices
from sglang.srt.layers.attention.triton_ops.decode_attention import decode_attention_fwd


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires assigned CUDA GPU')


@pytest.mark.parametrize('prefix', [0, 127, 1536])
@pytest.mark.parametrize('splits', [1, 4])
@pytest.mark.parametrize('alternates', [(20,), (20, 30)])
def test_independent_root_attention_and_joint_kv_lists_are_native_decode(prefix, splits, alternates):
    forest = append_repair_roots(branching(), alternates, budget=8)
    n, width, heads, kvheads, dim, device = 4, 8, 4, 2, 64, 'cuda'
    stride = prefix + width + 1
    mapping = torch.arange(1, 2*stride+1, device=device, dtype=torch.int32).reshape(2, stride)
    request = torch.tensor([1], dtype=torch.int32, device=device)
    prefix_gpu = torch.tensor([prefix], dtype=torch.int32, device=device)
    slots = torch.arange(2*stride+1, 2*stride+1+width, device=device)
    ancestors, sums = (x.to(device) for x in forest.decode_ancestors(width))
    ptr = torch.empty(width+1, dtype=torch.int32, device=device)
    indices = torch.empty(width*(prefix+width), dtype=torch.int64, device=device)
    seq = torch.empty(width, dtype=torch.int32, device=device)
    _build_decode_tree_indices[(width,)](mapping, request, prefix_gpu, slots,
        ancestors, sums, ptr, indices, seq, width, stride, 256, triton.next_power_of_2(width))
    # Exercise the actual joined ordinary+tree production index builder too.
    normal_count = 17
    joint_ptr = torch.empty(n+width+1, dtype=torch.int32, device=device)
    joint_ptr[:n+1] = torch.tensor([0, 4, 8, 12, normal_count], dtype=torch.int32, device=device)
    joint_ptr[n:].copy_(ptr+normal_count)
    joint_indices = torch.full((normal_count+indices.numel(),), -1, dtype=torch.int64, device=device)
    _fill_tree_indices[(width,)](mapping, request, prefix_gpu, slots, ancestors, sums,
        joint_ptr, joint_indices, n, width, stride, triton.next_power_of_2(width))
    size = int(ptr[-1])
    assert torch.equal(joint_indices[normal_count:normal_count+size], indices[:size])
    assert torch.all(joint_indices[:normal_count] == -1)  # ordinary KV is untouched
    for root in forest.repair_roots:
        begin, end = ptr[root:root+2].tolist()
        assert end-begin == prefix+1
        assert torch.equal(indices[begin:end], torch.cat((mapping[1,:prefix].long(), slots[root:root+1])))
    gen = torch.Generator(device=device).manual_seed(351)
    q = torch.randn((width, heads, dim), dtype=torch.bfloat16, device=device, generator=gen)
    k = torch.randn((2*stride+width+1, kvheads, dim), dtype=q.dtype, device=device, generator=gen)
    v = torch.randn(k.shape, dtype=q.dtype, device=device, generator=gen)
    output = torch.empty_like(q)
    mid = torch.empty((width, heads, splits, dim), dtype=torch.float32, device=device)
    lse = torch.empty((width, heads, splits), dtype=torch.float32, device=device)
    counts = torch.full((width,), splits, dtype=torch.int32, device=device)
    decode_attention_fwd(q, k, v, output, ptr, indices, mid, lse, counts,
                         splits, dim**-.5, 1., 1.)
    for root in forest.repair_roots:
        begin, end = ptr[root:root+2].tolist()
        native = torch.empty_like(output[root:root+1])
        decode_attention_fwd(q[root:root+1], k, v, native,
            torch.tensor([0,end-begin], device=device, dtype=torch.int32),
            indices[begin:end], mid[:1], lse[:1], counts[:1], splits, dim**-.5, 1., 1.)
        assert torch.equal(output[root:root+1], native)
    # Changing the main-root KV can affect its own descendants, never these
    # independent alternatives or the shared prompt prefix.
    before = output.clone()
    k[slots[0]].fill_(100.)
    v[slots[0]].fill_(100.)
    decode_attention_fwd(q, k, v, output, ptr, indices, mid, lse, counts,
                         splits, dim**-.5, 1., 1.)
    assert torch.equal(before[list(forest.repair_roots)], output[list(forest.repair_roots)])

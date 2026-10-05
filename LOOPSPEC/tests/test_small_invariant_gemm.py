import pytest
import torch

from sglang_recurrent.modeling.invariant_gemm import small_invariant_mm


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("bias_enabled", [False, True])
@pytest.mark.parametrize("rows", [1, 3, 16, 17, 32, 64])
@pytest.mark.parametrize("tile", [16, 32])
def test_matches_upstream_and_every_singleton(rows, bias_enabled, tile):
    from sglang.srt.batch_invariant_ops.batch_invariant_ops import _matmul_persistent_triton
    generator = torch.Generator(device="cuda").manual_seed(41)
    # K/N boundary tiles and non-contiguous operands are deliberate.
    a = torch.randn(rows, 2 * 193, device="cuda", dtype=torch.bfloat16,
                    generator=generator)[:, ::2]
    b = torch.randn(137, 193, device="cuda", dtype=a.dtype, generator=generator).T
    bias = (torch.randn(137, device="cuda", dtype=a.dtype, generator=generator)
            if bias_enabled else None)
    out = small_invariant_mm(a, b, bias, block_rows=tile)
    expected = _matmul_persistent_triton(a, b, bias)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    for row in range(rows):
        assert torch.equal(out[row:row+1].view(torch.int16),
                           small_invariant_mm(a[row:row+1], b, bias, block_rows=tile).view(torch.int16))

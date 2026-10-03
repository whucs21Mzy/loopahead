"""Released Huginn bias rounding and shared Q/K strides survive fusion."""
import pytest
import torch
from sglang_recurrent.modeling.raven_ops import HuginnRotaryEmbedding


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rows", [1, 3, 16, 32])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("with_bias", [False, True])
def test_fused_rope_equals_released_torch_path(rows, dtype, with_bias):
    torch.manual_seed(4)
    heads, dim = 55, 96
    rope = HuginnRotaryEmbedding(dim, 4096, 50000).cuda()
    packed = torch.randn(rows, heads * dim * 3, dtype=dtype, device="cuda")
    q, k, _ = packed.chunk(3, -1)
    bias = torch.randn(2, 1, heads, dim, dtype=dtype, device="cuda") if with_bias else None
    positions = (torch.arange(rows, device="cuda") * 127) % 4096
    rope.fused = False
    expected = rope.forward_with_bias(positions, q, k, bias)
    rope.fused = True
    actual = rope.forward_with_bias(positions, q, k, bias)
    for result, reference in zip(actual, expected):
        assert result.stride() == reference.stride()
        assert torch.equal(result.view(torch.int16), reference.view(torch.int16))


def test_fused_option_preserves_cpu_fallback_and_bias_rounding():
    rope = HuginnRotaryEmbedding(4, 10, 50000)
    rope.fused = True
    q, k = torch.randn(2, 4).bfloat16(), torch.randn(2, 4).bfloat16()
    bias = torch.randn(2, 1, 1, 4).bfloat16()
    positions = torch.tensor([0, 9])
    actual = rope.forward_with_bias(positions, q, k, bias)
    expected = rope(positions, q + bias[0].reshape(1, -1), k + bias[1].reshape(1, -1))
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)

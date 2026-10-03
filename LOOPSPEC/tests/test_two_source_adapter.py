from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch
from torch import nn

from sglang_recurrent.modeling.two_source_adapter import (
    adapter_policy_supported, adapter_shapes, try_two_source_adapter, two_source_adapter,
)


@pytest.mark.parametrize('rows', [1, 4, 8, 16, 17, 24, 32, 64])
@pytest.mark.parametrize('hidden', [1, 31, 32, 33, 65, 5280])
def test_shape_validation_includes_split_inside_original_k_tile(rows, hidden):
    assert adapter_shapes((rows, hidden), (rows, hidden), (193, 2*hidden)) == (rows, hidden, 193)


@pytest.mark.parametrize('shapes', [
    ((0, 7), (0, 7), (7, 14)), ((65, 7), (65, 7), (7, 14)),
    ((1, 0), (1, 0), (7, 0)), ((1, 7), (1, 8), (7, 15)),
    ((1, 7), (1, 7), (7, 13)), ((1, 7), (1, 7), (0, 14)),
    ((1, 7, 1), (1, 7, 1), (7, 14)), ((1, 7), (1, 7), (14,)),
])
def test_bad_shapes_rejected_before_launch(shapes):
    with pytest.raises(ValueError, match='matching H/H'):
        adapter_shapes(*shapes)


def plain_adapter(hidden=7):
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    return NS(tp_size=1, quant_config=None, quant_method=UnquantizedLinearMethod(),
              skip_bias_add=False, weight=torch.zeros(hidden, 2*hidden, dtype=torch.bfloat16), bias=None)


@pytest.mark.parametrize('field,value', [
    ('tp_size', 2), ('quant_config', object()), ('quant_method', object()),
    ('skip_bias_add', True), ('weight', None),
])
def test_module_policy_rejects_semantic_changes(field, value):
    adapter = plain_adapter()
    assert adapter_policy_supported(adapter, invariant_enabled=True, canonical_gemm_active=True)
    setattr(adapter, field, value)
    assert not adapter_policy_supported(adapter, invariant_enabled=True, canonical_gemm_active=True)


@pytest.mark.parametrize('invariant,canonical', [(False, False), (False, True), (True, False)])
def test_module_policy_requires_the_existing_numerical_target(invariant, canonical):
    assert not adapter_policy_supported(plain_adapter(), invariant_enabled=invariant,
                                        canonical_gemm_active=canonical)


def test_cpu_input_falls_back_without_launch_even_when_enabled():
    adapter = plain_adapter()
    with patch('sglang.srt.batch_invariant_ops.is_batch_invariant_mode_enabled', return_value=True), \
         patch('sglang_recurrent.modeling.invariant_gemm._installed', True), \
         patch('sglang.srt.server_args.get_global_server_args', return_value=NS(enable_lora=False)), \
         patch('sglang_recurrent.modeling.two_source_adapter.two_source_adapter', side_effect=AssertionError('no launch')):
        assert try_two_source_adapter(adapter, torch.zeros(2, 7, dtype=torch.bfloat16),
                                      torch.zeros(2, 7, dtype=torch.bfloat16)) is None


def test_direct_kernel_rejects_non_cuda_inputs():
    with pytest.raises(ValueError, match='CUDA BF16'):
        two_source_adapter(torch.zeros(2, 7), torch.zeros(2, 7), torch.zeros(7, 14))


class SimpleAdapter(nn.Module):
    def __init__(self): super().__init__(); self.inputs = []
    def forward(self, x): self.inputs.append(x.clone()); return x[:, :3] + x[:, 3:], None


def test_raven_default_and_unsupported_paths_retain_original_adapter(monkeypatch):
    from sglang_recurrent.modeling.contracts import RecurrentState
    from sglang_recurrent.modeling.raven import RavenRecurrentExecutor
    monkeypatch.setenv('LOOPSPEC_RAVEN_TWO_SOURCE_ADAPTER', '1')
    adapter = SimpleAdapter()
    model = RavenRecurrentExecutor(adapter, nn.ModuleList())
    hidden, injected = torch.randn(2, 3), torch.randn(2, 3)
    with patch('sglang_recurrent.modeling.two_source_adapter.try_two_source_adapter', return_value=None):
        state = model(RecurrentState(hidden, torch.arange(2), injected), NS())
    assert torch.equal(state.hidden, hidden + injected)
    assert torch.equal(adapter.inputs[0], torch.cat((hidden, injected), -1))
    assert state.injected is injected


def test_raven_opt_in_fast_path_does_not_construct_concatenated_input(monkeypatch):
    from sglang_recurrent.modeling.contracts import RecurrentState
    from sglang_recurrent.modeling.raven import RavenRecurrentExecutor
    monkeypatch.setenv('LOOPSPEC_RAVEN_TWO_SOURCE_ADAPTER', '1')
    monkeypatch.setenv('LOOPSPEC_RAVEN_TWO_SOURCE_ADAPTER_CHECK', '0')
    adapter = SimpleAdapter()
    model = RavenRecurrentExecutor(adapter, nn.ModuleList())
    hidden, injected, result = torch.randn(2, 3), torch.randn(2, 3), torch.randn(2, 3)
    with patch('sglang_recurrent.modeling.two_source_adapter.try_two_source_adapter', return_value=result) as fast, \
         patch('torch.cat', side_effect=AssertionError('cat must not run')):
        state = model(RecurrentState(hidden, torch.arange(2), injected), NS())
    assert state.hidden is result and state.injected is injected and not adapter.inputs
    assert fast.call_args.kwargs['checked_shapes'] is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason='explicit opt-in GPU run')
@pytest.mark.parametrize('rows', [1, 4, 8, 16, 17, 24, 32, 64])
@pytest.mark.parametrize('hidden', [7, 32, 33, 65, 5280])
def test_gpu_exact_cat_reference_including_huginn_half_tile_boundary(rows, hidden):
    from sglang_recurrent.modeling.invariant_gemm import small_invariant_mm
    generator = torch.Generator(device='cuda').manual_seed(rows*10000 + hidden)
    a = torch.randn(rows, hidden, device='cuda', dtype=torch.bfloat16, generator=generator)
    injected = torch.randn_like(a)
    weight = torch.randn(193, 2*hidden, device='cuda', dtype=a.dtype, generator=generator)
    bias = torch.randn(193, device='cuda', dtype=a.dtype, generator=generator)
    tile = 32 if 16 < rows <= 32 else 16
    expected = small_invariant_mm(torch.cat((a, injected), -1), weight.T, bias, block_rows=tile)
    actual = two_source_adapter(a, injected, weight, bias, block_rows=tile)
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='explicit opt-in GPU run')
@pytest.mark.parametrize('rows', [1, 17])
def test_gpu_actual_huginn_adapter_matrix(rows):
    from sglang_recurrent.modeling.invariant_gemm import small_invariant_mm
    hidden = 5280
    a = torch.randn(rows, hidden, device='cuda', dtype=torch.bfloat16)
    injected = torch.randn_like(a)
    weight = torch.randn(hidden, hidden*2, device='cuda', dtype=a.dtype) * 0.01
    tile = 32 if rows == 17 else 16
    expected = small_invariant_mm(torch.cat((a, injected), -1), weight.T, block_rows=tile)
    actual = two_source_adapter(a, injected, weight, block_rows=tile)
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='explicit opt-in GPU run')
def test_gpu_noncontiguous_sources_and_weight_keep_cat_order():
    from sglang_recurrent.modeling.invariant_gemm import small_invariant_mm
    a = torch.randn(17, 66, device='cuda', dtype=torch.bfloat16)[:, ::2]
    injected = torch.randn(33, 17, device='cuda', dtype=a.dtype).T
    weight = torch.randn(66, 193, device='cuda', dtype=a.dtype).T
    expected = small_invariant_mm(torch.cat((a, injected), -1), weight.T, block_rows=32)
    actual = two_source_adapter(a, injected, weight, block_rows=32)
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='explicit opt-in GPU run')
def test_gpu_capture_replay_uses_new_hidden_and_injected_values():
    from sglang_recurrent.modeling.invariant_gemm import small_invariant_mm
    a = torch.randn(4, 65, device='cuda', dtype=torch.bfloat16)
    injected = torch.randn_like(a)
    weight = torch.randn(129, 130, device='cuda', dtype=a.dtype)
    two_source_adapter(a, injected, weight)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = two_source_adapter(a, injected, weight)
    a.normal_(); injected.normal_()
    graph.replay()
    expected = small_invariant_mm(torch.cat((a, injected), -1), weight.T)
    assert torch.equal(actual, expected)

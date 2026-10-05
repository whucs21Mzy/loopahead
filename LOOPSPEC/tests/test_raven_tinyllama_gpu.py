"""Assigned-GPU tests at TinyLlama's actual released projection/GQA widths."""
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from sglang_recurrent.modeling.invariant_gemm import projection_tile, small_invariant_mm
from sglang_recurrent.modeling.two_source_adapter import two_source_adapter


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires assigned CUDA GPU')
MODEL = Path(__file__).resolve().parents[1] / 'models/Recurrent-TinyLlama-3T-train-recurrence-32'


@pytest.fixture(scope='module')
def trained_weights():
    names = ['transformer.adapter.weight', 'transformer.core_block.0.attn.Wqkv.weight',
             'transformer.core_block.0.mlp.fc.weight', 'transformer.core_block.0.mlp.proj.weight']
    with safe_open(MODEL / 'model.safetensors', framework='pt', device='cpu') as source:
        return {name: source.get_tensor(name).to(device='cuda', dtype=torch.bfloat16) for name in names}


@pytest.mark.parametrize('rows', [1, 4, 8, 16, 17, 24, 32, 64])
def test_actual_tinyllama_adapter_no_cat_retains_identical_canonical_projection(rows, trained_weights):
    generator = torch.Generator(device='cuda').manual_seed(130 + rows)
    hidden = torch.randn(rows, 2048, dtype=torch.bfloat16, device='cuda', generator=generator)
    injected = torch.randn(rows, 2048, dtype=torch.bfloat16, device='cuda', generator=generator)
    weight = trained_weights['transformer.adapter.weight']
    tile = projection_tile(rows, 'adaptive32')
    expected = small_invariant_mm(torch.cat((hidden, injected), -1), weight.T, block_rows=tile)
    actual = two_source_adapter(hidden, injected, weight, block_rows=tile)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize('rows', [1, 8, 17, 24, 32])
@pytest.mark.parametrize('component,input_width,output_width', [
    ('attn.Wqkv', 2048, 2560), ('mlp.fc', 2048, 11264), ('mlp.proj', 5632, 2048),
])
def test_tinyllama_real_gqa_and_mlp_projection_row_invariance(rows, component, input_width,
                                                           output_width, trained_weights):
    generator = torch.Generator(device='cuda').manual_seed(190 + rows)
    x = torch.randn(rows, input_width, dtype=torch.bfloat16, device='cuda', generator=generator)
    weight = trained_weights[f'transformer.core_block.0.{component}.weight']
    actual = small_invariant_mm(x, weight.T, block_rows=projection_tile(rows, 'adaptive32'))
    expected = torch.cat([small_invariant_mm(row[None], weight.T, block_rows=16) for row in x])
    assert actual.shape == (rows, output_width)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    if component == 'attn.Wqkv':
        q, k, v = actual.split([2048, 256, 256], -1)
        assert q.reshape(rows, 32, 64).shape == (rows, 32, 64)
        assert k.reshape(rows, 4, 64).shape == v.reshape(rows, 4, 64).shape == (rows, 4, 64)


def test_tinyllama_adapter_and_gqa_projection_graph_replay_consumes_new_state(trained_weights):
    hidden = torch.randn(8, 2048, dtype=torch.bfloat16, device='cuda')
    injected = torch.randn_like(hidden)
    adapter = trained_weights['transformer.adapter.weight']
    qkv = trained_weights['transformer.core_block.0.attn.Wqkv.weight']
    def forward():
        state = two_source_adapter(hidden, injected, adapter, block_rows=16)
        return small_invariant_mm(state, qkv.T, block_rows=16)
    forward()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = forward()
    hidden.normal_()
    injected.normal_()
    graph.replay()
    expected = forward()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))

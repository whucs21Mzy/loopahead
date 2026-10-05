"""Both released checkpoint formats retain strict reference weight coverage."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import raven_reference_loader as loader


class Reference(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.projection = nn.Linear(3, 2, bias=False)
        self.norm = nn.Parameter(torch.empty(2))


@pytest.fixture
def reference(monkeypatch):
    monkeypatch.setattr(loader, 'get_class_from_dynamic_module', lambda *a, **k: Reference)
    return SimpleNamespace(tie_embeddings=False)


def weights():
    return {'projection.weight': torch.arange(6).float().reshape(2, 3),
            'norm': torch.tensor([2., 3.])}


@pytest.mark.parametrize('sharded', [False, True])
def test_single_and_sharded_original_class_strict_coverage(tmp_path, reference, sharded):
    state = weights()
    if sharded:
        mapping = {}
        for i, (key, value) in enumerate(state.items()):
            name = f'model-{i}.safetensors'
            save_file({key: value}, tmp_path / name)
            mapping[key] = name
        (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': mapping}))
    else:
        save_file(state, tmp_path / 'model.safetensors')
    previous = torch.get_default_dtype()
    model, module = loader.load_released_raven(tmp_path, reference, dtype=torch.bfloat16, device='cpu')
    assert isinstance(model, Reference) and not model.training
    assert module is sys.modules[Reference.__module__]
    assert torch.get_default_dtype() == previous
    for key, value in model.state_dict().items():
        assert value.dtype == torch.bfloat16
        torch.testing.assert_close(value, state[key].bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize('case,match', [('missing', 'coverage mismatch'),
                                     ('extra', 'unexpected reference weights'),
                                     ('shape', 'size mismatch')])
def test_single_file_does_not_weaken_weight_validation(tmp_path, reference, case, match):
    state = weights()
    if case == 'missing':
        state.pop('norm')
    elif case == 'extra':
        state['untrained.extra'] = torch.ones(2)
    else:
        state['norm'] = torch.ones(3)
    save_file(state, tmp_path / 'model.safetensors')
    with pytest.raises((ValueError, RuntimeError), match=match):
        loader.load_released_raven(tmp_path, reference, dtype=torch.float32, device='cpu')


def test_shard_index_cannot_claim_a_tensor_absent_from_serialized_weights(tmp_path, reference):
    save_file(weights(), tmp_path / 'part.safetensors')
    mapping = {k: 'part.safetensors' for k in weights()}
    mapping['absent'] = 'part.safetensors'
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': mapping}))
    with pytest.raises(ValueError, match='index does not match'):
        loader.load_released_raven(tmp_path, reference, dtype=torch.float32, device='cpu')


def test_missing_checkpoint_format_is_explicit(tmp_path, reference):
    with pytest.raises(FileNotFoundError, match='model.safetensors'):
        loader.load_released_raven(tmp_path, reference, dtype=torch.float32, device='cpu')


def test_reference_constructor_failure_restores_default_dtype(tmp_path, reference, monkeypatch):
    def broken(config):
        raise RuntimeError('constructor failure')
    monkeypatch.setattr(loader, 'get_class_from_dynamic_module', lambda *a, **k: broken)
    previous = torch.get_default_dtype()
    with pytest.raises(RuntimeError, match='constructor failure'):
        loader.load_released_raven(tmp_path, reference, dtype=torch.bfloat16, device='cpu')
    assert torch.get_default_dtype() == previous

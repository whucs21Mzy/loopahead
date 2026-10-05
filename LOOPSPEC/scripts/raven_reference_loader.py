"""Strict local loading for untied released Raven HF4 models.

Its constructor omits HF5 post_init metadata required by from_pretrained.
Instantiate the ORIGINAL class, then load every checkpoint tensor strictly.
No model forward, attention, normalization, or cache code is replaced.
"""
import json
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file
from transformers.dynamic_module_utils import get_class_from_dynamic_module


def load_released_raven(path, config, *, dtype, device='cuda'):
    path = Path(path)
    cls = get_class_from_dynamic_module('raven_modeling_minimal.RavenForCausalLM',
                                       str(path), local_files_only=True)
    if config.tie_embeddings:
        raise ValueError('strict HF4-constructor loader currently requires untied Raven weights')
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        model = cls(config)
    finally:
        torch.set_default_dtype(previous)
    expected = set(model.state_dict())
    index_path = path / 'model.safetensors.index.json'
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text())['weight_map']
        shards = sorted(set(weight_map.values()))
        if not shards:
            raise ValueError('empty reference checkpoint index')
    elif (path / 'model.safetensors').is_file():
        # TinyLlama publishes one file, unlike the sharded Llama/OLMo models.
        # Coverage and shapes must remain just as strict in this format.
        weight_map = None
        shards = ['model.safetensors']
    else:
        raise FileNotFoundError('reference requires model.safetensors or its shard index')
    loaded = set()
    for shard in shards:
        state = load_file(str(path / shard), device='cpu')
        if loaded & state.keys():
            raise ValueError('duplicate checkpoint tensor')
        for key in state:
            if weight_map is not None and weight_map.get(key) != shard:
                raise ValueError(f'checkpoint index/shard disagreement: {key}')
        result = model.load_state_dict(state, strict=False)
        if result.unexpected_keys:
            raise ValueError(f'unexpected reference weights: {result.unexpected_keys}')
        loaded.update(state)
        del state
    if weight_map is not None and loaded != set(weight_map):
        raise ValueError('reference checkpoint index does not match serialized tensors')
    if loaded != expected:
        raise ValueError(f'reference weight coverage mismatch: missing={expected-loaded}, extra={loaded-expected}')
    return model.eval().to(device), sys.modules[cls.__module__]


def load_released_raven_llama(path, config, *, dtype, device='cuda'):
    """Compatibility entry point for existing Raven-Llama diagnostics."""
    return load_released_raven(path, config, dtype=dtype, device=device)

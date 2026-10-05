"""TinyLlama is an eight-layer recurrent Llama/GQA model, not Huginn/OLMo."""
import json
from math import prod
from pathlib import Path
import sys

import pytest
from safetensors import safe_open

from sglang_recurrent.integrations.huggingface import (
    RavenConfig, align_raven_special_token_ids, load_recurrent_tokenizer,
)
from sglang_recurrent.modeling.contracts import build_recurrent_spec, recurrence_count
from sglang_recurrent.modeling.raven import _raven_decoder_config, map_raven_weight

REPO = Path(__file__).resolve().parents[1]
MODEL = REPO / 'models/Recurrent-TinyLlama-3T-train-recurrence-32'
PRESET = REPO / 'configs/raven_tinyllama_s32_k8.json'
sys.path.insert(0, str(REPO / 'scripts'))
from raven_best_preset import best_specs, load_preset


def config():
    cfg = RavenConfig(**json.loads((MODEL / 'config.json').read_text()))
    cfg._name_or_path = str(MODEL)
    return cfg


def test_single_file_checkpoint_actual_block_geometry_and_complete_mapping():
    cfg = config()
    assert not (MODEL / 'model.safetensors.index.json').exists()
    assert build_recurrent_spec(cfg).block_layout == 'raven_pre'
    assert recurrence_count(cfg) == 32
    assert cfg.n_layers_in_prelude + 32 * cfg.n_layers_in_recurrent_block + cfg.n_layers_in_coda == 264
    destinations = set()
    with safe_open(MODEL / 'model.safetensors', framework='pt', device='cpu') as weights:
        keys = list(weights.keys())
        assert len(keys) == 100
        assert sum(prod(weights.get_slice(k).get_shape()) for k in keys) == 844171264
        assert weights.get_slice('transformer.adapter.weight').get_shape() == [2048, 4096]
        for role, count in [('prelude', 4), ('core_block', 8), ('coda', 4)]:
            for index in range(count):
                prefix = f'transformer.{role}.{index}'
                assert weights.get_slice(prefix + '.attn.Wqkv.weight').get_shape() == [2560, 2048]
                assert weights.get_slice(prefix + '.mlp.fc.weight').get_shape() == [11264, 2048]
                assert prefix + '.norm_3.weight' not in keys
        for key in keys:
            target, shard = map_raven_weight(key, 'raven_pre')
            assert target is not None and target not in destinations and shard is None
            assert '.norm_1.' not in target and '.norm_2.' not in target
            destinations.add(target)


def test_native_gqa_and_unscaled_tinyllama_rope_not_stale_huginn_base():
    native = _raven_decoder_config(config(), 'raven_pre')
    assert (native.hidden_size, native.intermediate_size, native.num_attention_heads,
            native.num_key_value_heads, native.head_dim) == (2048, 5632, 32, 4, 64)
    assert native.rope_parameters == {'rope_theta': 10000., 'rope_type': 'default'}
    assert native.max_position_embeddings == 2048 and native.rms_norm_eps == 1e-5
    assert native.init_values['embed_scale'] == 1. and not native.qk_bias


def test_tokenizer_overrides_out_of_vocabulary_eos_without_mutating_download():
    before = (MODEL / 'config.json').read_bytes()
    generation = (MODEL / 'generation_config.json').read_bytes()
    cfg = config()
    assert cfg.eos_token_id == 65505
    tokenizer = load_recurrent_tokenizer(MODEL, local_files_only=True)
    align_raven_special_token_ids(cfg, tokenizer)
    assert (cfg.bos_token_id, cfg.eos_token_id, cfg.pad_token_id) == (1, 2, None)
    assert len(tokenizer) == cfg.vocab_size == 32000 and tokenizer.chat_template is None
    assert tokenizer.encode('Q: 17 times 23?\nA:', add_special_tokens=True)[0] == 1
    from benchmark_raven_final_work import make_manifest
    cases = make_manifest(MODEL)
    assert len(cases) == 4 and all(c['eos_token_ids'] == [2] for c in cases)
    assert all(c['input_ids'][0] == 1 and c['template_variant'].startswith('base_raw') for c in cases)
    assert (MODEL / 'config.json').read_bytes() == before
    assert (MODEL / 'generation_config.json').read_bytes() == generation


def test_full_feature_profile_keeps_target_and_matches_numeric_controls():
    native, fusion = best_specs(MODEL, preset=PRESET)
    assert native['K'] == fusion['K'] == 8 and native['second'] == fusion['second'] == 16
    assert fusion['nodes'] == 8 and fusion['depth'] == 6 and fusion['updates'] == 'q1'
    assert load_preset(PRESET)[0]['total_loops'] == 32
    for name in ('LOOPSPEC_RAVEN_ORDINARY_CORE_K', 'LOOPSPEC_RAVEN_ORDINARY_K_CARRY',
                 'LOOPSPEC_RAVEN_JOINT_Q1_K', 'LOOPSPEC_RAVEN_JOINT_Q1_POST',
                 'LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE', 'LOOPSPEC_RAVEN_Q1_SIBLING_REUSE'):
        assert fusion['env'][name] == '1'
    assert fusion['env']['LOOPSPEC_RAVEN_JOINT_Q1_CORE'] == 'joined'
    assert fusion['env']['LOOPSPEC_RAVEN_Q1_FINAL_PREFIX'] == 'committed'
    assert fusion['env']['LOOPSPEC_RAVEN_JOINT_Q1_K_MAX_NORMAL'] == '16'
    assert fusion['env']['LOOPSPEC_RAVEN_JOINT_Q1_M16_WIDTHS'] == ''
    for name in ('LOOPSPEC_RAVEN_FUSED_RMS', 'LOOPSPEC_RAVEN_SMALL_INVARIANT_GEMM',
                 'LOOPSPEC_RAVEN_TWO_SOURCE_ADAPTER', 'LOOPSPEC_RAVEN_SMALL_GEMM_TILE'):
        assert native['env'][name] == fusion['env'][name]
    assert native['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR'] == 'off'
    assert native['env']['LOOPSPEC_RAVEN_Q1_SIBLING_REUSE'] == '0'
    assert 'LOOPSPEC_OLMO_QK_ROPE' not in fusion['env']


@pytest.mark.parametrize('other', ['huginn-0125', 'Raven-Llama-3.2',
                                  'Recurrent-OLMo-2-0425-train-recurrence-32'])
def test_tinyllama_specific_profile_cannot_silently_target_another_geometry(other):
    with pytest.raises(ValueError, match='requires'):
        best_specs(REPO / 'models' / other, preset=PRESET)

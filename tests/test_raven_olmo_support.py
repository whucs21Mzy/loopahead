"""Released recurrent OLMo geometry, post-norm math and full-vector Q/K norms."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.models.olmo2 import Olmo2Attention, Olmo2DecoderLayer
from loopahead.integrations.huggingface import (
    RavenConfig, align_raven_special_token_ids, load_recurrent_tokenizer,
)
from loopahead.modeling.contracts import build_recurrent_spec, recurrence_count
from loopahead.modeling.raven import (
    MaterializedOlmoDecoderLayer, _raven_decoder_config, map_raven_weight,
)
from loopahead.modeling.raven_ops import OlmoRotaryEmbedding


MODEL = Path(__file__).resolve().parents[1] / 'models/Recurrent-OLMo-2-0425-train-recurrence-32'


def config():
    result = RavenConfig(**json.loads((Path(__file__).parent / 'fixtures/olmo.json').read_text()))
    result._name_or_path = str(Path(__file__).parent / 'fixtures/olmo')
    return result


def test_olmo_checkpoint_geometry_layout_rope():
    cfg = config()
    assert build_recurrent_spec(cfg).block_layout == 'olmo_post'
    native = _raven_decoder_config(cfg, 'olmo_post')
    assert (native.hidden_size, native.num_attention_heads, native.num_key_value_heads,
            native.head_dim, native.intermediate_size) == (2048, 16, 16, 128, 8192)
    assert (cfg.n_layers_in_prelude, cfg.n_layers_in_recurrent_block,
            cfg.n_layers_in_coda, recurrence_count(cfg)) == (4, 6, 4, 32)
    assert native.rope_parameters['rope_type'] == 'default'
    assert native.rope_parameters['rope_theta'] == 500000
    assert cfg.init_values['embed_scale'] == 1.0 and not cfg.tie_embeddings


@pytest.mark.skipif(not (MODEL / 'tokenizer.json').is_file(), reason='released tokenizer not downloaded')
def test_olmo_released_tokenizer():
    cfg = config()
    tokenizer = load_recurrent_tokenizer(MODEL, local_files_only=True)
    align_raven_special_token_ids(cfg, tokenizer)
    assert (cfg.bos_token_id, cfg.eos_token_id, cfg.pad_token_id) == (100257, 100257, 100277)
    assert tokenizer.chat_template is None


@pytest.mark.parametrize('role,target', [('prelude','pre_executor'),
    ('core_block','recurrent_executor'), ('coda','post_executor')])
def test_olmo_trained_norms_map_to_post_norm_and_full_qk_weights(role, target):
    names = {'norm_1': 'post_attention_layernorm', 'norm_2': 'post_feedforward_layernorm',
             'attn.q_norm': 'self_attn.q_norm', 'attn.k_norm': 'self_attn.k_norm'}
    for source, destination in names.items():
        assert map_raven_weight(f'transformer.{role}.0.{source}.weight', 'olmo_post') == (
            f'{target}.blocks.0.{destination}.weight', None)


@pytest.mark.parametrize('field,value,error', [('qk_bias',True,'Q/K bias'),
    ('injection_type','add','injection'), ('head_dim',64,'head_dim')])
def test_olmo_unsupported_math_fails_closed(field, value, error):
    cfg = config()
    setattr(cfg, field, value)
    with pytest.raises(ValueError, match=error):
        _raven_decoder_config(cfg, 'olmo_post')


def test_olmo_adapter_bias_does_not_invent_attention_bias_weights():
    cfg = config()
    cfg.bias = True
    native = _raven_decoder_config(cfg, 'olmo_post')
    assert not native.attention_bias
    assert cfg.bias  # Caller config/checkpoint is not mutated.


def test_olmo_scaled_rope_is_not_silently_replaced_with_default():
    cfg = config()
    cfg.rope_parameters = {'rope_type': 'linear', 'rope_theta': 500000., 'factor': 2.}
    with pytest.raises(ValueError, match='unscaled FP32'):
        _raven_decoder_config(cfg, 'olmo_post')


def _tiny_block(monkeypatch):
    monkeypatch.setattr('sglang.srt.layers.activation.get_global_server_args',
                        lambda: SimpleNamespace(rl_on_policy_target=None))
    def base_init(self, config, **kwargs):
        nn.Module.__init__(self)
        self.post_attention_layernorm = RMSNorm(config.hidden_size)
        self.post_feedforward_layernorm = RMSNorm(config.hidden_size)
        attention = Olmo2Attention.__new__(Olmo2Attention)
        nn.Module.__init__(attention)
        attention.tp_size = 1
        attention.alt_stream = None
        attention.q_norm = RMSNorm(config.hidden_size)
        attention.k_norm = RMSNorm(config.hidden_size)
        self.self_attn = attention
        self.mlp = nn.Module()
        self.mlp.act_fn = SiluAndMul()
    monkeypatch.setattr(Olmo2DecoderLayer, '__init__', base_init)
    cfg = SimpleNamespace(hidden_size=8, num_attention_heads=2, num_key_value_heads=1,
                          head_dim=4, rms_norm_eps=1e-5, max_position_embeddings=20,
                          rope_theta=500000.)
    return MaterializedOlmoDecoderLayer(cfg).bfloat16()


def _released_norm(x, module):
    return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True)
                                   + module.variance_epsilon)).to(x.dtype) * module.weight


def test_olmo_qk_norm_is_full_vector_not_per_head_and_casts_before_weight(monkeypatch):
    torch.manual_seed(37)
    block = _tiny_block(monkeypatch)
    attn = block.self_attn
    assert attn.q_norm.weight.numel() == 8 and attn.k_norm.weight.numel() == 4
    for norm in (attn.q_norm, attn.k_norm, block.post_attention_layernorm,
                 block.post_feedforward_layernorm):
        assert norm.cast_x_before_out_mul
        with torch.no_grad():
            norm.weight.copy_(torch.randn_like(norm.weight) * .3 + 1.)
    # Packed, strided Q/K slices exercise the same native TP1 norm entry point.
    packed = torch.randn(3, 16).bfloat16()
    q, k = packed[:, :8], packed[:, 8:12]
    actual_q, actual_k = attn._apply_qk_norm(q, k)
    torch.testing.assert_close(actual_q, _released_norm(q, attn.q_norm), atol=0, rtol=0)
    torch.testing.assert_close(actual_k, _released_norm(k, attn.k_norm), atol=0, rtol=0)
    per_head = q.reshape(3, 2, 4).float()
    per_head = (per_head * torch.rsqrt(per_head.square().mean(-1, keepdim=True)+1e-5))
    assert not torch.equal(actual_q, per_head.reshape_as(q).to(q.dtype) * attn.q_norm.weight)
    gate_up = torch.randn(3, 16).bfloat16()
    gate, up = gate_up.chunk(2, -1)
    torch.testing.assert_close(block.mlp.act_fn(gate_up), torch.nn.functional.silu(gate)*up,
                               atol=0, rtol=0)


def test_olmo_residual_is_added_after_normalizing_each_sublayer_output(monkeypatch):
    torch.manual_seed(11)
    block = _tiny_block(monkeypatch)
    class Attention(nn.Module):
        def forward(self, positions, hidden_states, forward_batch):
            return hidden_states * .2 + .3
    block.self_attn = Attention()
    block.mlp = nn.Linear(8, 8, bias=False).bfloat16()
    for norm in (block.post_attention_layernorm, block.post_feedforward_layernorm):
        with torch.no_grad():
            norm.weight.copy_(torch.randn_like(norm.weight) * .3 + 1.)
        norm._forward_method = norm.forward_native
    x = torch.randn(3, 8).bfloat16()
    middle = x + _released_norm(x*.2+.3, block.post_attention_layernorm)
    expected = middle + _released_norm(block.mlp(middle), block.post_feedforward_layernorm)
    torch.testing.assert_close(block(torch.arange(3), x, None), expected, atol=0, rtol=0)


def test_olmo_best_kernel_hook_covers_all_four_norms_not_only_block_outputs(monkeypatch):
    installed = []
    monkeypatch.setenv('LOOPAHEAD_RAVEN_FUSED_RMS', '1')
    monkeypatch.setattr('loopahead.modeling.raven_norm.install_raven_rmsnorm',
                        lambda norm: installed.append(norm))
    block = _tiny_block(monkeypatch)
    assert set(installed) == {block.post_attention_layernorm, block.post_feedforward_layernorm,
                              block.self_attn.q_norm, block.self_attn.k_norm}


@pytest.mark.parametrize('dispatch', [False, True])
def test_olmo_qk_attention_really_consumes_installed_norm_dispatch(monkeypatch, dispatch):
    monkeypatch.setenv('LOOPAHEAD_RAVEN_FUSED_RMS', '1')
    monkeypatch.setenv('LOOPAHEAD_OLMO_QK_NORM_DISPATCH', str(int(dispatch)))
    block = _tiny_block(monkeypatch)
    q, k = torch.randn(3, 8).bfloat16(), torch.randn(3, 4).bfloat16()
    calls = []
    for name, norm in [('q', block.self_attn.q_norm), ('k', block.self_attn.k_norm)]:
        def forward(x, *, label=name, module=norm):
            calls.append(label)
            return module.forward_native(x)
        norm._forward_method = forward
    actual = block.self_attn._apply_qk_norm(q, k)
    assert calls == (['q', 'k'] if dispatch else [])
    for value, x, norm in zip(actual, (q, k), (block.self_attn.q_norm, block.self_attn.k_norm)):
        torch.testing.assert_close(value, _released_norm(x, norm), rtol=0, atol=0)


def test_olmo_fused_rope_is_opt_in_and_keeps_cpu_math(monkeypatch):
    from loopahead.modeling.raven_rope import olmo_rope
    monkeypatch.setenv('LOOPAHEAD_RAVEN_FUSED_ROPE', '1')
    rope = OlmoRotaryEmbedding(4, 8, 500000.)
    assert rope.fused
    q = torch.randn(2, 8)
    k = torch.randn(2, 4)
    pos = torch.tensor([0, 7])
    a = rope(pos, q, k)
    rope.fused = False
    for actual, expected in zip(a, rope(pos, q, k)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match='CUDA'):
        olmo_rope(pos, q, k, rope.cos_sin_cache, 4)


def test_olmo_rotary_empty_batch_does_not_infer_an_ambiguous_head_dimension():
    rope = OlmoRotaryEmbedding(4, 8, 500000.)
    q, k = rope(torch.empty(0, dtype=torch.int64), torch.empty(0, 8), torch.empty(0, 4))
    assert q.shape == (0, 8) and k.shape == (0, 4)


def test_olmo_half_rope_retains_fp32_table_and_released_product_rounding():
    torch.manual_seed(21)
    rope = OlmoRotaryEmbedding(128, 64, 500000).bfloat16()
    assert rope.inv_freq.dtype == rope.cos_sin_cache.dtype == torch.float32
    positions = torch.tensor([0, 17, 63])
    q = torch.randn(3, 256).bfloat16()
    k = torch.randn(3, 128).bfloat16()
    cos, sin = rope.cos_sin_cache[positions].chunk(2, -1)
    cos = torch.cat((cos, cos), -1).unsqueeze(1)
    sin = torch.cat((sin, sin), -1).unsqueeze(1)
    for actual, value in zip(rope(positions, q, k), (q, k)):
        heads = value.reshape(3, -1, 128)
        first, second = heads.chunk(2, -1)
        rotated = torch.cat((-second, first), -1)
        expected = (heads*cos + rotated*sin).to(value.dtype).reshape_as(value)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    saved = rope.cos_sin_cache.clone()
    rope.half()
    torch.testing.assert_close(rope.cos_sin_cache, saved, rtol=0, atol=0)

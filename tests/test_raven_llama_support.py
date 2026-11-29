import json
from pathlib import Path

import torch
import pytest
from torch import nn

from loopahead.integrations.huggingface import (
    RavenConfig, align_raven_special_token_ids, load_recurrent_tokenizer,
)
from loopahead.modeling.contracts import build_recurrent_spec
from loopahead.modeling.raven import MaterializedLlamaDecoderLayer, _raven_decoder_config
from sglang.srt.layers.layernorm import RMSNorm


MODEL = Path(__file__).resolve().parents[1] / 'models/Raven-Llama-3.2'


def checkpoint_config():
    return RavenConfig(**json.loads((Path(__file__).parent / 'fixtures/llama.json').read_text()))


def test_llama_checkpoint_geometry_scaled_rope():
    cfg = checkpoint_config()
    cfg._name_or_path = str(Path(__file__).parent / 'fixtures/llama')
    assert build_recurrent_spec(cfg).block_layout == 'raven_pre'
    native = _raven_decoder_config(cfg, 'raven_pre')
    assert (native.hidden_size, native.num_attention_heads, native.num_key_value_heads,
            native.head_dim, native.n_layers_in_recurrent_block) == (2048, 32, 8, 64, 6)
    assert native.rope_parameters['rope_type'] == 'llama3'
    assert native.rope_parameters['rope_theta'] == 500000
    assert native.rope_parameters['factor'] == 32


@pytest.mark.skipif(not (MODEL / 'tokenizer.json').is_file(), reason='released tokenizer not downloaded')
def test_llama_released_tokenizer():
    cfg = checkpoint_config()
    tokenizer = load_recurrent_tokenizer(MODEL, local_files_only=True)
    align_raven_special_token_ids(cfg, tokenizer)
    assert (cfg.bos_token_id, cfg.eos_token_id, cfg.pad_token_id) == (128000, 128001, None)
    assert tokenizer.chat_template is None


def test_pre_norm_residual_rounding_matches_released_materialized_block():
    # No native attention mocks influence normalization/residual arithmetic.
    torch.manual_seed(3)
    block = MaterializedLlamaDecoderLayer.__new__(MaterializedLlamaDecoderLayer)
    nn.Module.__init__(block)
    block.input_layernorm = RMSNorm(8, eps=1e-5, cast_x_before_out_mul=True).bfloat16()
    block.post_attention_layernorm = RMSNorm(8, eps=1e-5, cast_x_before_out_mul=True).bfloat16()
    class Attention(nn.Module):
        def forward(self, positions, hidden_states, forward_batch):
            return hidden_states * .2
    block.self_attn = Attention()
    block.mlp = nn.Linear(8, 8, bias=False).bfloat16()
    x = torch.randn(3, 8).bfloat16()
    def norm(x, module):
        return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True)
                                     + 1e-5)).to(x.dtype) * module.weight
    middle = x + norm(x, block.input_layernorm) * .2
    expected = middle + block.mlp(norm(middle, block.post_attention_layernorm))
    actual = block(torch.arange(3), x, None)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

"""Native SGLang modeling and weight mapping for Raven checkpoints."""

from copy import copy
from math import isfinite
from numbers import Real
import os
import logging

import torch
from torch import nn

from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ColumnParallelLinear
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.models.llama import LlamaDecoderLayer
from sglang.srt.models.olmo2 import Olmo2DecoderLayer
from sglang.srt.models.utils import WeightsMapper
from sglang.srt.utils import add_prefix

from .components import PostExecutor, PreExecutor
from .raven_ops import HuginnRotaryEmbedding


_RAVEN_ROOT_MAPPER = WeightsMapper(
    orig_to_new_prefix={
        "transformer.prelude.": "pre_executor.blocks.",
        "transformer.core_block.": "recurrent_executor.blocks.",
        "transformer.coda.": "post_executor.blocks.",
        "transformer.wte.weight": "pre_executor.embed_tokens.weight",
        "transformer.adapter.weight": "recurrent_executor.adapter.weight",
        "transformer.adapter.bias": "recurrent_executor.adapter.bias",
        "transformer.ln_f.weight": "post_executor.final_norm.weight",
        "lm_head.weight": "post_executor.lm_head.weight",
    }
)
_RAVEN_COMPONENT_MAPPERS = {
    layout: WeightsMapper(
        orig_to_new_substr={
            ".attn.Wqkv.": ".self_attn.qkv_proj.",
            ".attn.proj.": ".self_attn.o_proj.",
            ".attn.q_norm.": ".self_attn.q_norm.",
            ".attn.k_norm.": ".self_attn.k_norm.",
            ".mlp.fc.": ".mlp.gate_up_proj.",
            ".mlp.proj.": ".mlp.down_proj.",
            **norm_replacements,
        }
    )
    for layout, norm_replacements in {
        "raven_sandwich": {},
        "raven_pre": {
            ".norm_1.": ".input_layernorm.",
            ".norm_2.": ".post_attention_layernorm.",
        },
        "olmo_post": {
            ".norm_1.": ".post_attention_layernorm.",
            ".norm_2.": ".post_feedforward_layernorm.",
        },
    }.items()
}


class MaterializedLlamaDecoderLayer(LlamaDecoderLayer):
    """Native Llama layer with its deferred residual materialized."""

    def forward(self, positions, hidden_states, forward_batch):
        hidden_states, residual = super().forward(
            positions, hidden_states, forward_batch, residual=None
        )
        return hidden_states + residual


class RavenSandwichDecoderLayer(LlamaDecoderLayer):
    """Released Huginn's four-norm block, retaining native SGLang attention/KV."""

    def __init__(self, config, **kwargs):
        super().__init__(config=config, **kwargs)
        del self.input_layernorm, self.post_attention_layernorm
        for name in ("norm_1", "norm_2", "norm_3", "norm_4"):
            setattr(self, name, RMSNorm(config.hidden_size, eps=config.rms_norm_eps,
                                       cast_x_before_out_mul=True))
            if os.environ.get('LOOPSPEC_RAVEN_FUSED_RMS', '0') == '1':
                from .raven_norm import install_raven_rmsnorm
                install_raven_rmsnorm(getattr(self, name))
        # Released GatedMLP rounds SiLU to activation dtype before gate multiply.
        # The fused SGLang operator uses a different rounding boundary.
        self.mlp.act_fn._forward_method = self.mlp.act_fn.forward_native
        attention = self.self_attn
        attention.rotary_emb = HuginnRotaryEmbedding(
            attention.head_dim, config.max_position_embeddings, config.rope_theta)
        if config.qk_bias:
            if attention.num_heads != attention.num_kv_heads:
                raise ValueError("released Huginn Q/K bias requires equal Q/K head counts")
            bias = nn.Parameter(torch.zeros(2, 1, attention.num_heads, attention.head_dim))
            def load_bias(parameter, weight):
                from sglang.srt.runtime_context import get_parallel
                rank = get_parallel().tp_rank
                heads = attention.num_heads
                parameter.data.copy_(weight[:, :, rank * heads:(rank + 1) * heads])
            bias.weight_loader = load_bias
            attention.register_parameter("qk_bias", bias)

    def forward(self, positions, hidden_states, forward_batch):
        attention = self.self_attn
        qkv, _ = attention.qkv_proj(self.norm_1(hidden_states))
        q, k, v = qkv.split([attention.q_size, attention.kv_size, attention.kv_size], dim=-1)
        q, k = attention.rotary_emb.forward_with_bias(
            positions, q, k, getattr(attention, "qk_bias", None))
        out, _ = attention.o_proj(attention.attn(q, k, v, forward_batch))
        hidden_states = self.norm_2(hidden_states + out)
        return self.norm_4(hidden_states + self.mlp(self.norm_3(hidden_states)))


class RavenRecurrentExecutor(nn.Module):
    def __init__(self, adapter, blocks):
        super().__init__()
        self.adapter = adapter
        self.blocks = blocks
        self.two_source_adapter = os.environ.get('LOOPSPEC_RAVEN_TWO_SOURCE_ADAPTER', '0') == '1'
        self.two_source_adapter_checks = (
            set() if os.environ.get('LOOPSPEC_RAVEN_TWO_SOURCE_ADAPTER_CHECK', '0') == '1' else None)

    def forward(self, state, forward_batch):
        hidden = None
        if self.two_source_adapter:
            from .two_source_adapter import try_two_source_adapter
            hidden = try_two_source_adapter(self.adapter, state.hidden, state.injected,
                                            checked_shapes=self.two_source_adapter_checks)
        if hidden is None:
            hidden, _ = self.adapter(torch.cat((state.hidden, state.injected), dim=-1))
        for block in self.blocks:
            hidden = block(state.positions, hidden, forward_batch)
        state.hidden = hidden
        return state


def _validate_raven_serving_config(config):
    """Reject test-time noise until native serving implements it."""
    noise = getattr(config, "test_time_noise", 0)
    if (
        isinstance(noise, bool)
        or not isinstance(noise, Real)
        or not isfinite(float(noise))
        or float(noise) != 0.0
    ):
        raise ValueError(
            "Raven serving does not support test_time_noise; "
            f"expected a finite numeric zero, got {noise!r}"
        )


def _raven_decoder_config(config, block_layout):
    """Map Raven's remote config names to native SGLang decoder fields."""
    native = copy(config)
    native.rms_norm_eps = config.norm_eps
    native.hidden_act = "silu"
    native.attention_bias = bool(config.bias)
    if block_layout == "raven_sandwich":
        if config.bias or config.injection_type != "linear":
            raise ValueError("unsupported Huginn bias/injection configuration")
        parameters = dict(getattr(config, "rope_scaling", None) or {})
        parameters.update(getattr(config, "rope_parameters", None) or {})
        # SGLang/HF5 also exposes plain RoPE metadata through rope_scaling;
        # presence of the dictionary alone does not imply actual scaling.
        if parameters.get("rope_type", "default") != "default" or parameters.get("factor", 1) != 1:
            raise ValueError("Huginn SandwichBlock requires its released unscaled adjacent-pair RoPE")
        native.rope_is_neox_style = False
    if block_layout == "olmo_post":
        rope_parameters = dict(
            getattr(config, "rope_parameters", None) or {}
        )
        rope_theta = rope_parameters.get("rope_theta")
        if rope_theta is None:
            rope_theta = getattr(config, "rope_theta", None)
        if rope_theta is None:
            rope_theta = getattr(config, "rope_base", None)
        if rope_theta is None:
            raise ValueError("OLMo-layout Raven config requires a RoPE base")
        rope_parameters.setdefault("rope_theta", float(rope_theta))
        rope_parameters.setdefault("rope_type", "default")
        native.rope_parameters = rope_parameters
        native.rope_scaling = dict(
            getattr(config, "rope_scaling", None) or rope_parameters
        )
    return native


def build_raven(config, block_layout, quant_config, prefix):
    _validate_raven_serving_config(config)
    native = _raven_decoder_config(config, block_layout)
    block_class = {"raven_pre": MaterializedLlamaDecoderLayer,
                   "raven_sandwich": RavenSandwichDecoderLayer,
                   "olmo_post": Olmo2DecoderLayer}[block_layout]

    def blocks(count, name, layer_offset=0):
        return nn.ModuleList(
            block_class(
                config=native,
                layer_id=layer_offset + index,
                quant_config=quant_config,
                prefix=add_prefix(f"{name}.{index}", prefix),
            )
            for index in range(count)
        )

    embed_tokens = VocabParallelEmbedding(
        config.vocab_size,
        config.hidden_size,
        quant_config=quant_config,
        prefix=add_prefix("embed_tokens", prefix),
    )
    seed_value = os.environ.get("LOOPSPEC_RAVEN_POSITION_SEED")
    state_seed = int(seed_value) if seed_value is not None else None
    if state_seed is not None:
        logging.getLogger(__name__).warning(
            "Raven diagnostic position-indexed initial-state seed=%s; "
            "this is not the released global-RNG initialization policy", state_seed)
    pre = PreExecutor(
        embed_tokens,
        blocks(config.n_layers_in_prelude, "pre"),
        embed_scale=float(config.init_values["embed_scale"]),
        init_std=float(config.init_values["std"]),
        initial_state_seed=state_seed,
        initial_state_max_positions=config.max_position_embeddings,
    )
    recurrent = RavenRecurrentExecutor(
        ColumnParallelLinear(
            config.hidden_size * 2,
            config.hidden_size,
            bias=bool(config.bias),
            gather_output=True,
            quant_config=quant_config,
            prefix=add_prefix("adapter", prefix),
        ),
        blocks(
            config.n_layers_in_recurrent_block,
            "recurrent",
            config.n_layers_in_prelude,
        ),
    )
    post_blocks = blocks(
        config.n_layers_in_coda,
        "post",
        config.n_layers_in_prelude + config.n_layers_in_recurrent_block,
    )
    final_norm = RMSNorm(config.hidden_size, eps=config.norm_eps,
                         cast_x_before_out_mul=block_layout == "raven_sandwich")
    if block_layout == 'raven_sandwich' and os.environ.get('LOOPSPEC_RAVEN_FUSED_RMS', '0') == '1':
        from .raven_norm import install_raven_rmsnorm
        install_raven_rmsnorm(final_norm)
    lm_head = ParallelLMHead(
        config.vocab_size,
        config.hidden_size,
        quant_config=quant_config,
        prefix=add_prefix("lm_head", prefix),
    )
    if config.tie_embeddings:
        lm_head.tie_weights(embed_tokens)
    post = PostExecutor(post_blocks, final_norm, lm_head, config,
                        normalize_before_blocks=block_layout == "raven_sandwich")
    return pre, recurrent, post


def map_raven_weight(name, block_layout):
    target = _RAVEN_ROOT_MAPPER.apply_list([name])[0]
    if target == name:
        return None, None
    target = _RAVEN_COMPONENT_MAPPERS[block_layout].apply_list([target])[0]
    if block_layout == "raven_sandwich":
        target = target.replace(".attn.qk_bias", ".self_attn.qk_bias")
    return target, None

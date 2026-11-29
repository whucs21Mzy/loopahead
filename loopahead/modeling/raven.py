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
from .raven_ops import HuginnRotaryEmbedding, OlmoRotaryEmbedding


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
    """Raven-Llama pre-norm math with native SGLang GQA attention/KV.

    The released block materializes each residual before its next RMSNorm,
    and rounds the normalized activation before multiplying by the weight.
    Native Llama's deferred/fused residual path changes both boundaries.
    """

    def __init__(self, config, **kwargs):
        super().__init__(config=config, **kwargs)
        for name in ("input_layernorm", "post_attention_layernorm"):
            norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps,
                           cast_x_before_out_mul=True)
            if os.environ.get('LOOPAHEAD_RAVEN_FUSED_RMS', '0') == '1':
                from .raven_norm import install_raven_rmsnorm
                install_raven_rmsnorm(norm)
            setattr(self, name, norm)
        self.mlp.act_fn._forward_method = self.mlp.act_fn.forward_native

    def forward(self, positions, hidden_states, forward_batch):
        out = self.self_attn(positions=positions,
                             hidden_states=self.input_layernorm(hidden_states),
                             forward_batch=forward_batch)
        hidden_states = hidden_states + out
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class MaterializedOlmoDecoderLayer(Olmo2DecoderLayer):
    """Retrofitted OLMo post-norm blocks with released narrow-dtype boundaries.

    Q/K RMSNorm spans the entire projected vector, not each head. Native
    Olmo2 already gathers TP partitions before those norms and has the correct
    post-norm residual order; retain its attention, RoPE and KV implementation.
    The released Raven norms cast BEFORE multiplying the trained weights,
    and its MLP materializes SiLU before multiplying by the up projection.
    """

    def __init__(self, config, **kwargs):
        super().__init__(config=config, **kwargs)
        for name in ("post_attention_layernorm", "post_feedforward_layernorm"):
            norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps,
                           cast_x_before_out_mul=True)
            if os.environ.get('LOOPAHEAD_RAVEN_FUSED_RMS', '0') == '1':
                from .raven_norm import install_raven_rmsnorm
                install_raven_rmsnorm(norm)
            setattr(self, name, norm)
        attention = self.self_attn
        # These trained weights cover all heads, including full TP dimensions.
        attention.q_norm = RMSNorm(config.num_attention_heads * config.head_dim,
                                  eps=config.rms_norm_eps, cast_x_before_out_mul=True)
        attention.k_norm = RMSNorm(config.num_key_value_heads * config.head_dim,
                                  eps=config.rms_norm_eps, cast_x_before_out_mul=True)
        if os.environ.get('LOOPAHEAD_RAVEN_FUSED_RMS', '0') == '1':
            from .raven_norm import install_raven_rmsnorm
            for norm in (attention.q_norm, attention.k_norm):
                # Olmo2's original entry point uses native arithmetic even
                # without deterministic serving. Preserve that fallback;
                # do not implicitly opt into a different CUDA norm kernel.
                norm._forward_method = norm.forward_native
                install_raven_rmsnorm(norm)
            if (attention.tp_size == 1
                    and os.environ.get('LOOPAHEAD_OLMO_QK_NORM_DISPATCH', '1') == '1'):
                # Native Olmo2's TP1/non-alt-stream branch calls
                # forward_native directly, bypassing the installed dispatch.
                # Use the two existing norm modules, retaining trained full-
                # vector norms, parameter identity and native fallback. No
                # Q/K arithmetic is moved across the rotary/cast boundaries.
                attention._apply_qk_norm = lambda q, k: (
                    attention.q_norm(q), attention.k_norm(k))
        attention.rotary_emb = OlmoRotaryEmbedding(
            config.head_dim, config.max_position_embeddings, config.rope_theta)
        from .olmo_qk_rope import install_olmo_qk_norm_rope
        install_olmo_qk_norm_rope(attention)
        self.mlp.act_fn._forward_method = self.mlp.act_fn.forward_native
        from .olmo_silu import install_olmo_silu
        install_olmo_silu(self.mlp.act_fn)
        flag = os.environ.get('LOOPAHEAD_OLMO_POST_RESIDUAL', '0')
        if flag not in ('0', '1'):
            raise ValueError('OLMo post-residual fusion must be 0/1')
        self._olmo_post_residual = flag == '1'

    def forward(self, positions, hidden_states, forward_batch):
        if not self._olmo_post_residual:
            return super().forward(positions, hidden_states, forward_batch)
        from .olmo_post_residual import post_norm_and_residual
        out = self.self_attn(positions, hidden_states, forward_batch)
        hidden_states = post_norm_and_residual(
            self.post_attention_layernorm, out, hidden_states)
        out = self.mlp(hidden_states)
        return post_norm_and_residual(self.post_feedforward_layernorm, out,
                                       hidden_states, residual_first=True)


class RavenSandwichDecoderLayer(LlamaDecoderLayer):
    """Released Huginn's four-norm block, retaining native SGLang attention/KV."""

    def __init__(self, config, **kwargs):
        super().__init__(config=config, **kwargs)
        del self.input_layernorm, self.post_attention_layernorm
        for name in ("norm_1", "norm_2", "norm_3", "norm_4"):
            setattr(self, name, RMSNorm(config.hidden_size, eps=config.rms_norm_eps,
                                       cast_x_before_out_mul=True))
            if os.environ.get('LOOPAHEAD_RAVEN_FUSED_RMS', '0') == '1':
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
        self.two_source_adapter = os.environ.get('LOOPAHEAD_RAVEN_TWO_SOURCE_ADAPTER', '0') == '1'
        self.two_source_adapter_checks = (
            set() if os.environ.get('LOOPAHEAD_RAVEN_TWO_SOURCE_ADAPTER_CHECK', '0') == '1' else None)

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
        if config.qk_bias or config.injection_type != "linear":
            raise ValueError("unsupported OLMo-layout Raven Q/K bias or injection configuration")
        if config.hidden_size != config.num_attention_heads * config.head_dim:
            raise ValueError("OLMo-layout Raven requires hidden_size == Q heads * head_dim")
        # The released OLMo attention projections are bias-free; config.bias
        # describes the recurrent adapter, not the QKV/output projections.
        native.attention_bias = False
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
        if rope_parameters['rope_type'] != 'default' or rope_parameters.get('factor', 1) != 1:
            raise ValueError("OLMo-layout Raven requires released unscaled FP32 half-pair RoPE")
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
                   "olmo_post": MaterializedOlmoDecoderLayer}[block_layout]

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
    seed_value = os.environ.get("LOOPAHEAD_RAVEN_POSITION_SEED")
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
    released_norm = block_layout in ('raven_sandwich', 'raven_pre', 'olmo_post')
    final_norm = RMSNorm(config.hidden_size, eps=config.norm_eps,
                         cast_x_before_out_mul=released_norm)
    if released_norm and os.environ.get('LOOPAHEAD_RAVEN_FUSED_RMS', '0') == '1':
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

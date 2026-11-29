"""Native SGLang modeling and weight mapping for Ouro checkpoints."""

import os
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.models.gemma2 import Gemma2DecoderLayer
from sglang.srt.models.llama import LlamaAttention, LlamaMLP
from sglang.srt.models.utils import WeightsMapper
from sglang.srt.utils import add_prefix

from .components import PostExecutor, PreExecutor, map_packed_weight


_OURO_ROOT_MAPPER = WeightsMapper(
    orig_to_new_prefix={
        "model.embed_tokens.weight": "pre_executor.embed_tokens.weight",
        "model.norm.weight": "recurrent_executor.step_norm.weight",
        "model.early_exit_gate.": "recurrent_executor.early_exit_gate.",
        "model.layers.": "recurrent_executor.blocks.",
        "lm_head.weight": "post_executor.lm_head.weight",
    }
)
_OURO_NORM_MAPPER = WeightsMapper(
    orig_to_new_substr={
        ".input_layernorm_2.": ".post_attention_layernorm.",
        ".post_attention_layernorm.": ".pre_feedforward_layernorm.",
        ".post_attention_layernorm_2.": ".post_feedforward_layernorm.",
    }
)


def _use_fixed_projection_width(module: nn.Module, width: int) -> None:
    """Make one projection use the same GEMM shape for 1..width rows.

    This is an opt-in numerical-parity experiment. Padding changes only the
    number of independent GEMM rows, and the original projection still owns
    its parameters and weight-loader names.
    """
    original_forward = module.forward

    def fixed_width_forward(self, hidden: torch.Tensor, *args, **kwargs):
        if hidden.ndim != 2 or hidden.shape[0] >= width:
            return original_forward(hidden, *args, **kwargs)
        rows = hidden.shape[0]
        padded = F.pad(hidden, (0, 0, 0, width - rows))
        result = original_forward(padded, *args, **kwargs)
        if isinstance(result, tuple):
            return tuple(
                value[:rows]
                if isinstance(value, torch.Tensor)
                and value.ndim > 1 and value.shape[0] == width
                else value
                for value in result
            )
        return result[:rows]

    module.forward = MethodType(fixed_width_forward, module)


class OuroDecoderLayer(Gemma2DecoderLayer):
    """Ouro components with SGLang's complete Gemma2 residual flow."""

    def __init__(self, config, layer_id, quant_config, prefix):
        # Ouro shares Gemma2's residual flow, not its attention, GELU MLP, or
        # normalization parameters, so initialize only the common Module base.
        nn.Module.__init__(self)
        self.self_attn = LlamaAttention(
            config=config,
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            layer_id=layer_id,
            rope_theta=config.rope_theta,
            rope_scaling=getattr(config, "rope_scaling", None),
            rope_is_neox_style=True,
            max_position_embeddings=config.max_position_embeddings,
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
            bias=False,
        )
        self.mlp = LlamaMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=add_prefix("mlp", prefix),
        )
        self.input_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_feedforward_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_feedforward_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        fixed_width = int(os.environ.get("LOOPAHEAD_FIXED_PROJECTION_WIDTH", "0"))
        stable_projection = os.environ.get("LOOPAHEAD_STABLE_PROJECTION") == "1"
        stable_projection_kind = os.environ.get(
            "LOOPAHEAD_STABLE_PROJECTION_KIND", "both"
        )
        if fixed_width and stable_projection:
            raise ValueError(
                "LOOPAHEAD_STABLE_PROJECTION and LOOPAHEAD_FIXED_PROJECTION_WIDTH "
                "are mutually exclusive numerical experiments"
            )
        projection_policy = os.environ.get('LOOPAHEAD_OURO_PROJECTION_KERNEL', 'off')
        if projection_policy != 'off' and (fixed_width or stable_projection):
            raise ValueError('Ouro projection kernels cannot combine with fixed/stable projections')
        from .ouro_projection import install_ouro_projection
        from .ouro_pointwise import install_ouro_silu
        from .ouro_rope import install_ouro_rope
        from .ouro_rope_kv import install_ouro_rope_kv
        for kind, module in (('qkv', self.self_attn.qkv_proj), ('o', self.self_attn.o_proj),
                             ('down', self.mlp.down_proj)):
            install_ouro_projection(module, kind)
        install_ouro_silu(self.mlp.act_fn)
        install_ouro_rope(self.self_attn.rotary_emb)
        install_ouro_rope_kv(self.self_attn)
        from .ouro_norm import norm_fusion_policy
        self.ouro_norm_fusion = norm_fusion_policy()
        if fixed_width:
            if fixed_width < 1:
                raise ValueError("LOOPAHEAD_FIXED_PROJECTION_WIDTH must be positive")
            _use_fixed_projection_width(self.self_attn.o_proj, fixed_width)
            _use_fixed_projection_width(self.mlp.down_proj, fixed_width)
        if stable_projection:
            from .stable_projection import use_stable_projection

            if stable_projection_kind not in ("both", "o_proj", "down_proj"):
                raise ValueError(
                    "LOOPAHEAD_STABLE_PROJECTION_KIND must be both, o_proj, or down_proj"
                )
            if stable_projection_kind in ("both", "o_proj"):
                use_stable_projection(self.self_attn.o_proj)
            if stable_projection_kind in ("both", "down_proj"):
                use_stable_projection(self.mlp.down_proj)

    def forward(self, positions, hidden_states, forward_batch):
        from .ouro_norm import can_fuse_ouro_norm, fused_ouro_forward
        if can_fuse_ouro_norm(self, hidden_states):
            return fused_ouro_forward(self, positions, hidden_states, forward_batch)
        hidden_states, residual = Gemma2DecoderLayer.forward(
            self, positions, hidden_states, forward_batch, residual=None
        )
        return hidden_states + residual


class OuroRecurrentExecutor(nn.Module):
    def __init__(self, blocks, step_norm, early_exit_gate):
        super().__init__()
        self.blocks = blocks
        self.step_norm = step_norm
        # Fixed-depth serving retains but never evaluates this checkpoint head.
        self.early_exit_gate = early_exit_gate

    def forward(self, state, forward_batch):
        hidden = state.hidden
        for block in self.blocks:
            hidden = block(state.positions, hidden, forward_batch)
        state.hidden = self.step_norm(hidden)
        return state


def build_ouro(config, quant_config, prefix):
    embed_tokens = VocabParallelEmbedding(
        config.vocab_size,
        config.hidden_size,
        quant_config=quant_config,
        prefix=add_prefix("embed_tokens", prefix),
    )
    recurrent = OuroRecurrentExecutor(
        nn.ModuleList(
            OuroDecoderLayer(
                config,
                index,
                quant_config,
                add_prefix(f"recurrent.{index}", prefix),
            )
            for index in range(config.num_hidden_layers)
        ),
        RMSNorm(config.hidden_size, eps=config.rms_norm_eps),
        ReplicatedLinear(
            config.hidden_size,
            1,
            bias=True,
            quant_config=quant_config,
            prefix=add_prefix("early_exit_gate", prefix),
        ),
    )
    lm_head = ParallelLMHead(
        config.vocab_size,
        config.hidden_size,
        quant_config=quant_config,
        prefix=add_prefix("lm_head", prefix),
    )
    if config.tie_word_embeddings:
        lm_head.tie_weights(embed_tokens)
    post = PostExecutor(nn.ModuleList(), None, lm_head, config)
    return PreExecutor(embed_tokens, nn.ModuleList()), recurrent, post


def map_ouro_weight(name):
    target = _OURO_ROOT_MAPPER.apply_list([name])[0]
    if target == name:
        return None, None
    target = _OURO_NORM_MAPPER.apply_list([target])[0]
    return map_packed_weight(target)

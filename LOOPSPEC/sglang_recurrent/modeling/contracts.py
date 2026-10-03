"""Lightweight state and construction contracts for recurrent models."""

from dataclasses import dataclass
from typing import Any
import json
from pathlib import Path

import torch


@dataclass
class RecurrentState:
    """Tensors transferred between the pre, recurrent, and post executors.

    Executors may replace the hidden field as recurrence advances.
    This object contains no KV cache; ForwardBatch and the runtime
    provide the attention metadata and cache storage separately.
    """

    # Current token representations, shaped [num_tokens, hidden_size].
    hidden: torch.Tensor
    # Position within the sequence for each token, shaped [num_tokens].
    positions: torch.Tensor
    # Raven's pre output, shaped like hidden, reused as recurrent input.
    # Ouro does not use a separate injection tensor and leaves this as None.
    injected: torch.Tensor | None = None


@dataclass(frozen=True)
class RecurrentModelSpec:
    """Construction-time description of a recurrent checkpoint."""

    family: str  # "raven" or "ouro"; selects the model builder.
    block_layout: str | None = None


def raven_checkpoint_layout(config: Any) -> str:
    """Select blocks from explicit metadata or checkpoint keys, never head size."""
    explicit = getattr(config, "raven_block_layout", None)
    if explicit is not None:
        if explicit not in {"raven_sandwich", "raven_pre", "olmo_post"}:
            raise ValueError(f"unsupported Raven block layout: {explicit}")
        return explicit
    path = Path(getattr(config, "_name_or_path", "") or ".")
    index = path / "model.safetensors.index.json"
    keys = None
    if index.is_file():
        keys = json.loads(index.read_text())["weight_map"].keys()
    elif (path / "model.safetensors").is_file():
        from safetensors import safe_open
        with safe_open(path / "model.safetensors", framework="pt", device="cpu") as handle:
            keys = handle.keys()
    if keys is not None:
        keys = set(keys)
        if any(".norm_3.weight" in name for name in keys):
            if not any(".norm_4.weight" in name for name in keys):
                raise ValueError("incomplete Raven SandwichBlock normalization weights")
            return "raven_sandwich"
        if any(".attn.q_norm.weight" in name for name in keys):
            return "olmo_post"
        return "raven_pre"
    # Original Huginn explicitly enables trained Q/K bias. Other checkpoint
    # variants should supply a local checkpoint or explicit layout metadata.
    if getattr(config, "qk_bias", False):
        return "raven_sandwich"
    raise ValueError("Raven requires checkpoint keys or explicit raven_block_layout")


def build_recurrent_spec(config: Any) -> RecurrentModelSpec:
    """Return the model family and Raven decoder layout from an HF config.

    Reads model_type and Raven checkpoint structure. Ouro has no layout variant.
    Raises ValueError for an unsupported model_type.
    """
    if config.model_type == "ouro":
        return RecurrentModelSpec("ouro")
    if config.model_type != "huginn_raven":
        raise ValueError(
            f"unsupported recurrent model type: {config.model_type}"
        )
    return RecurrentModelSpec("raven", raven_checkpoint_layout(config))


def recurrence_count(config: Any) -> int:
    """Return the fixed number of recurrent iterations used during serving.

    Reads total_ut_steps for Ouro and mean_recurrence for Raven from an HF config,
    converting the value to int. This is an iteration count, not a layer count;
    it does not sample Raven's training-time recurrence distribution.
    """
    if config.model_type == "ouro":
        return int(config.total_ut_steps)
    return int(config.mean_recurrence)


__all__ = [
    "RecurrentModelSpec",
    "RecurrentState",
    "build_recurrent_spec",
    "recurrence_count",
]

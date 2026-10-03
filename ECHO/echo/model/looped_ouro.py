"""Ouro backend for ECHO with a recurrence-step split.

The original ECHO implementation splits an ordinary decoder at a physical
layer.  Ouro instead applies the same physical layer stack repeatedly.  This
module exposes the two operations ECHO needs without pretending that recurrent
steps are independent layers:

* ``forward_shallow_tree`` executes UT steps ``[0, shallow_steps)`` with tree
  attention.
* ``forward_deep`` resumes the accepted hidden states at UT step
  ``shallow_steps`` and executes the remaining recurrent steps linearly.

Each ``(ut_step, physical_layer)`` pair owns a distinct logical KV-cache slot,
matching Ouro's native ``current_ut * num_hidden_layers + layer_idx`` layout.
The implementation is intentionally independent from LoopSpec's request and
lane scheduler so the two approaches can be measured separately.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Optional

import torch
from torch import nn


class LoopedEchoCache:
    """A manipulable dynamic cache with one slot per logical recurrent layer.

    Hugging Face's dynamic Ouro cache can append, but ECHO additionally needs to
    compact a verified tree path and roll back a rejected tentative suffix.
    Keeping those operations here avoids depending on private cache internals.
    """

    def __init__(self, num_slots: int):
        if num_slots <= 0:
            raise ValueError("num_slots must be positive")
        self.key_cache: list[Optional[torch.Tensor]] = [None] * num_slots
        self.value_cache: list[Optional[torch.Tensor]] = [None] * num_slots

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del cache_kwargs
        if layer_idx < 0 or layer_idx >= len(self.key_cache):
            raise IndexError(
                f"logical cache slot {layer_idx} is outside [0, {len(self.key_cache)})"
            )
        old_key = self.key_cache[layer_idx]
        old_value = self.value_cache[layer_idx]
        if old_key is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            if old_value is None:
                raise RuntimeError("key/value cache became inconsistent")
            self.key_cache[layer_idx] = torch.cat((old_key, key_states), dim=2)
            self.value_cache[layer_idx] = torch.cat((old_value, value_states), dim=2)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]  # type: ignore[return-value]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        entry = self.key_cache[layer_idx]
        return 0 if entry is None else int(entry.shape[2])

    def get_usable_length(self, new_seq_length: int, layer_idx: int = 0) -> int:
        del new_seq_length
        return self.get_seq_length(layer_idx)

    def get_max_length(self) -> None:
        return None

    @property
    def is_compileable(self) -> bool:
        return False

    def truncate(
        self,
        length: int,
        slot_start: int = 0,
        slot_end: Optional[int] = None,
    ) -> None:
        """Drop cache entries after ``length`` in the selected logical slots."""
        if length < 0:
            raise ValueError("cache length must be non-negative")
        end = len(self.key_cache) if slot_end is None else slot_end
        for slot in range(slot_start, end):
            key = self.key_cache[slot]
            value = self.value_cache[slot]
            if key is None:
                continue
            if value is None:
                raise RuntimeError("key/value cache became inconsistent")
            if length > key.shape[2]:
                raise ValueError(
                    f"cannot extend slot {slot} from {key.shape[2]} to {length} by truncation"
                )
            self.key_cache[slot] = key[:, :, :length, :].contiguous()
            self.value_cache[slot] = value[:, :, :length, :].contiguous()

    def compact_tree(
        self,
        prefix_length: int,
        node_indices: torch.Tensor,
        slot_start: int,
        slot_end: int,
    ) -> None:
        """Replace a flattened tree suffix with one root-to-leaf path.

        ``node_indices`` are zero-based within the just-appended tree.  The
        prefix remains in place and selected nodes become a contiguous suffix.
        """
        node_indices = node_indices.to(dtype=torch.long).reshape(-1)
        for slot in range(slot_start, slot_end):
            key = self.key_cache[slot]
            value = self.value_cache[slot]
            if key is None or value is None:
                raise RuntimeError(f"logical slot {slot} was not populated by tree forward")
            src = node_indices.to(key.device) + prefix_length
            prefix_key = key[:, :, :prefix_length, :]
            prefix_value = value[:, :, :prefix_length, :]
            path_key = key.index_select(2, src)
            path_value = value.index_select(2, src)
            self.key_cache[slot] = torch.cat((prefix_key, path_key), dim=2)
            self.value_cache[slot] = torch.cat((prefix_value, path_value), dim=2)

    def assert_lengths(self, expected: int, slot_start: int, slot_end: int) -> None:
        lengths = {self.get_seq_length(slot) for slot in range(slot_start, slot_end)}
        if lengths != {expected}:
            raise RuntimeError(
                f"logical cache slots [{slot_start}, {slot_end}) have lengths "
                f"{sorted(lengths)}, expected {expected}"
            )


@dataclass
class LoopedForwardOutput:
    hidden_states: torch.Tensor
    logits: torch.Tensor


@dataclass
class SplitStageTimings:
    """Synchronized decode timings for a two-GPU shallow/deep split."""

    draft_seconds: float = 0.0
    transfer_seconds: float = 0.0
    target_seconds: float = 0.0
    draft_calls: int = 0
    target_calls: int = 0
    transferred_bytes: int = 0

    def as_dict(self) -> dict[str, float | int]:
        total = self.draft_seconds + self.transfer_seconds + self.target_seconds
        return {
            "draft_seconds": self.draft_seconds,
            "transfer_seconds": self.transfer_seconds,
            "target_seconds": self.target_seconds,
            "stage_total_seconds": total,
            "draft_calls": self.draft_calls,
            "target_calls": self.target_calls,
            "transferred_bytes": self.transferred_bytes,
        }


class SplitLoopedEchoCache:
    """Route shallow and deep logical KV slots to different devices."""

    def __init__(
        self,
        draft: LoopedEchoCache,
        target: LoopedEchoCache,
        shallow_slot_end: int,
        num_slots: int,
    ) -> None:
        self.draft = draft
        self.target = target
        self.shallow_slot_end = shallow_slot_end
        self.num_slots = num_slots

    def truncate(
        self,
        length: int,
        slot_start: int = 0,
        slot_end: Optional[int] = None,
    ) -> None:
        end = self.num_slots if slot_end is None else slot_end
        draft_end = min(end, self.shallow_slot_end)
        if slot_start < draft_end:
            self.draft.truncate(length, slot_start, draft_end)
        target_start = max(slot_start, self.shallow_slot_end)
        if target_start < end:
            self.target.truncate(length, target_start, end)

    def compact_tree(
        self,
        prefix_length: int,
        node_indices: torch.Tensor,
        slot_start: int,
        slot_end: int,
    ) -> None:
        draft_end = min(slot_end, self.shallow_slot_end)
        if slot_start < draft_end:
            self.draft.compact_tree(
                prefix_length, node_indices, slot_start, draft_end
            )
        target_start = max(slot_start, self.shallow_slot_end)
        if target_start < slot_end:
            self.target.compact_tree(
                prefix_length, node_indices, target_start, slot_end
            )

    def assert_lengths(self, expected: int, slot_start: int, slot_end: int) -> None:
        draft_end = min(slot_end, self.shallow_slot_end)
        if slot_start < draft_end:
            self.draft.assert_lengths(expected, slot_start, draft_end)
        target_start = max(slot_start, self.shallow_slot_end)
        if target_start < slot_end:
            self.target.assert_lengths(expected, target_start, slot_end)


class OuroLoopedEchoBackend(nn.Module):
    """Execute an Ouro model over an explicit range of recurrent steps."""

    def __init__(self, base_model: nn.Module, shallow_steps: int = 2):
        super().__init__()
        self.base_model = base_model
        self.decoder = base_model.model
        self.config = base_model.config
        self.num_layers = int(self.config.num_hidden_layers)
        self.total_steps = int(getattr(self.config, "total_ut_steps", 1))
        if not 0 < shallow_steps < self.total_steps:
            raise ValueError(
                f"shallow_steps must be in [1, {self.total_steps - 1}], got {shallow_steps}"
            )
        self.shallow_steps = int(shallow_steps)

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        shallow_steps: int = 2,
        torch_dtype: torch.dtype = torch.bfloat16,
        device_map: str | dict = "auto",
        attn_implementation: str = "sdpa",
        **kwargs,
    ) -> "OuroLoopedEchoBackend":
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
            device_map=device_map,
            attn_implementation=attn_implementation,
            **kwargs,
        )
        if getattr(model.config, "model_type", None) != "ouro":
            raise ValueError(
                f"expected an Ouro checkpoint, got model_type={model.config.model_type!r}"
            )
        model.eval()
        return cls(model, shallow_steps=shallow_steps)

    @property
    def device(self) -> torch.device:
        return next(self.base_model.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.base_model.parameters()).dtype

    @property
    def vocab_size(self) -> int:
        return int(self.config.vocab_size)

    @property
    def shallow_slot_end(self) -> int:
        return self.shallow_steps * self.num_layers

    @property
    def num_cache_slots(self) -> int:
        return self.total_steps * self.num_layers

    def new_cache(self) -> LoopedEchoCache:
        return LoopedEchoCache(self.num_cache_slots)

    @staticmethod
    def _attention_bias(
        allowed: torch.Tensor,
        dtype: torch.dtype,
        batch_size: int,
    ) -> torch.Tensor:
        """Convert a 2-D allowed-attention matrix to a 4-D additive bias."""
        if allowed.dtype != torch.bool:
            allowed = allowed.to(torch.bool)
        bias = torch.zeros(allowed.shape, dtype=dtype, device=allowed.device)
        bias.masked_fill_(~allowed, torch.finfo(dtype).min)
        return bias[None, None, :, :].expand(batch_size, 1, -1, -1)

    @classmethod
    def _linear_attention_bias(
        cls,
        batch_size: int,
        query_length: int,
        past_length: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        prefix = torch.ones((query_length, past_length), dtype=torch.bool, device=device)
        causal = torch.ones(
            (query_length, query_length), dtype=torch.bool, device=device
        ).tril()
        return cls._attention_bias(torch.cat((prefix, causal), dim=1), dtype, batch_size)

    @classmethod
    def _tree_attention_bias(
        cls,
        tree_mask: torch.Tensor,
        past_length: int,
        dtype: torch.dtype,
        batch_size: int,
    ) -> torch.Tensor:
        if tree_mask.ndim != 2 or tree_mask.shape[0] != tree_mask.shape[1]:
            raise ValueError("tree_mask must be a square [tree_nodes, tree_nodes] matrix")
        prefix = torch.ones(
            (tree_mask.shape[0], past_length),
            dtype=torch.bool,
            device=tree_mask.device,
        )
        allowed = torch.cat((prefix, tree_mask.to(torch.bool)), dim=1)
        return cls._attention_bias(allowed, dtype, batch_size)

    @torch.inference_mode()
    def forward_steps(
        self,
        *,
        step_start: int,
        step_end: int,
        cache: LoopedEchoCache,
        position_ids: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        hidden_states: Optional[torch.Tensor] = None,
        tree_mask: Optional[torch.Tensor] = None,
    ) -> LoopedForwardOutput:
        """Run the shared decoder stack for ``[step_start, step_end)``."""
        if (input_ids is None) == (hidden_states is None):
            raise ValueError("provide exactly one of input_ids or hidden_states")
        if not 0 <= step_start < step_end <= self.total_steps:
            raise ValueError(
                f"invalid recurrent step range [{step_start}, {step_end}) for {self.total_steps} steps"
            )
        if hidden_states is None:
            hidden_states = self.decoder.embed_tokens(input_ids)
        if position_ids.ndim == 1:
            position_ids = position_ids.unsqueeze(0)
        if position_ids.shape[:2] != hidden_states.shape[:2]:
            raise ValueError(
                f"position_ids shape {tuple(position_ids.shape)} does not match hidden states "
                f"{tuple(hidden_states.shape[:2])}"
            )

        first_slot = step_start * self.num_layers
        past_length = cache.get_seq_length(first_slot)
        query_length = hidden_states.shape[1]
        if tree_mask is None:
            attention_bias = self._linear_attention_bias(
                hidden_states.shape[0],
                query_length,
                past_length,
                hidden_states.dtype,
                hidden_states.device,
            )
        else:
            attention_bias = self._tree_attention_bias(
                tree_mask,
                past_length,
                hidden_states.dtype,
                hidden_states.shape[0],
            )

        position_embeddings = self.decoder.rotary_emb(hidden_states, position_ids)
        mask_mapping = {"full_attention": attention_bias}
        if getattr(self.decoder, "has_sliding_layers", False):
            # Ouro-1.4B is all-full-attention.  Refuse to silently apply an
            # incorrect tree mask if a future checkpoint enables SWA.
            if tree_mask is not None:
                raise NotImplementedError("tree attention with Ouro sliding-window layers")
            mask_mapping["sliding_attention"] = attention_bias

        for current_ut in range(step_start, step_end):
            expected_length = cache.get_seq_length(current_ut * self.num_layers)
            if expected_length != past_length:
                raise RuntimeError(
                    f"UT step {current_ut} has cache length {expected_length}, "
                    f"but step {step_start} has {past_length}"
                )
            for decoder_layer in self.decoder.layers[: self.num_layers]:
                hidden_states = decoder_layer(
                    hidden_states,
                    attention_mask=mask_mapping[decoder_layer.attention_type],
                    position_ids=position_ids,
                    past_key_value=cache,
                    use_cache=True,
                    cache_position=position_ids[0],
                    position_embeddings=position_embeddings,
                    current_ut=current_ut,
                )
            hidden_states = self.decoder.norm(hidden_states)

        return LoopedForwardOutput(
            hidden_states=hidden_states,
            logits=self.base_model.lm_head(hidden_states),
        )

    def prefill(
        self, input_ids: torch.Tensor, cache: Optional[LoopedEchoCache] = None
    ) -> tuple[LoopedEchoCache, LoopedForwardOutput]:
        cache = self.new_cache() if cache is None else cache
        position_ids = torch.arange(
            input_ids.shape[1], device=input_ids.device, dtype=torch.long
        ).unsqueeze(0)
        output = self.forward_steps(
            input_ids=input_ids,
            step_start=0,
            step_end=self.total_steps,
            cache=cache,
            position_ids=position_ids,
        )
        return cache, output

    def forward_shallow_tree(
        self,
        tree_tokens: torch.Tensor,
        tree_mask: torch.Tensor,
        tree_position_ids: torch.Tensor,
        prefix_length: int,
        cache: LoopedEchoCache,
    ) -> LoopedForwardOutput:
        if tree_tokens.ndim == 1:
            tree_tokens = tree_tokens.unsqueeze(0)
        if tree_position_ids.ndim == 1:
            tree_position_ids = tree_position_ids.unsqueeze(0)
        return self.forward_steps(
            input_ids=tree_tokens,
            step_start=0,
            step_end=self.shallow_steps,
            cache=cache,
            position_ids=tree_position_ids + prefix_length,
            tree_mask=tree_mask,
        )

    def forward_deep(
        self,
        shallow_hidden_states: torch.Tensor,
        prefix_length: int,
        cache: LoopedEchoCache,
    ) -> LoopedForwardOutput:
        positions = torch.arange(
            prefix_length,
            prefix_length + shallow_hidden_states.shape[1],
            device=shallow_hidden_states.device,
            dtype=torch.long,
        ).unsqueeze(0)
        return self.forward_steps(
            hidden_states=shallow_hidden_states,
            step_start=self.shallow_steps,
            step_end=self.total_steps,
            cache=cache,
            position_ids=positions,
        )

    def forward_token_ids(
        self,
        input_ids: torch.Tensor,
        prefix_length: int,
        cache: LoopedEchoCache,
    ) -> LoopedForwardOutput:
        """Run one or more linear tokens through every recurrent step."""
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        positions = torch.arange(
            prefix_length,
            prefix_length + input_ids.shape[1],
            device=input_ids.device,
            dtype=torch.long,
        ).unsqueeze(0)
        return self.forward_steps(
            input_ids=input_ids,
            step_start=0,
            step_end=self.total_steps,
            cache=cache,
            position_ids=positions,
        )


class SplitOuroLoopedEchoBackend(nn.Module):
    """Run shallow Ouro steps on one GPU and deep steps on another.

    Ouro shares the same 24 physical layer weights at every recurrent step, so
    stage separation requires one checkpoint replica on each device.  Only the
    accepted shallow hidden states cross devices; shallow and deep KV timelines
    remain local to their owning GPU.
    """

    def __init__(
        self,
        draft_backend: OuroLoopedEchoBackend,
        target_backend: OuroLoopedEchoBackend,
        *,
        profile_stages: bool = True,
    ) -> None:
        super().__init__()
        if draft_backend.total_steps != target_backend.total_steps:
            raise ValueError("draft and target Ouro models have different UT depths")
        if draft_backend.num_layers != target_backend.num_layers:
            raise ValueError("draft and target Ouro models have different layer counts")
        if draft_backend.shallow_steps != target_backend.shallow_steps:
            raise ValueError("draft and target backends use different split steps")
        if draft_backend.vocab_size != target_backend.vocab_size:
            raise ValueError("draft and target Ouro models have different vocabularies")
        if draft_backend.device == target_backend.device:
            raise ValueError("split Ouro backend requires two different devices")
        self.draft_backend = draft_backend
        self.target_backend = target_backend
        self.config = draft_backend.config
        self.num_layers = draft_backend.num_layers
        self.total_steps = draft_backend.total_steps
        self.shallow_steps = draft_backend.shallow_steps
        self.profile_stages = profile_stages
        self.timings = SplitStageTimings()

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        *,
        draft_device: str = "cuda:0",
        target_device: str = "cuda:1",
        shallow_steps: int = 2,
        torch_dtype: torch.dtype = torch.bfloat16,
        attn_implementation: str = "sdpa",
        profile_stages: bool = True,
        **kwargs,
    ) -> "SplitOuroLoopedEchoBackend":
        draft = OuroLoopedEchoBackend.from_pretrained(
            model_path,
            shallow_steps=shallow_steps,
            torch_dtype=torch_dtype,
            device_map=draft_device,
            attn_implementation=attn_implementation,
            **kwargs,
        )
        target = OuroLoopedEchoBackend.from_pretrained(
            model_path,
            shallow_steps=shallow_steps,
            torch_dtype=torch_dtype,
            device_map=target_device,
            attn_implementation=attn_implementation,
            **kwargs,
        )
        return cls(draft, target, profile_stages=profile_stages)

    @property
    def device(self) -> torch.device:
        return self.draft_backend.device

    @property
    def target_device(self) -> torch.device:
        return self.target_backend.device

    @property
    def vocab_size(self) -> int:
        return self.draft_backend.vocab_size

    @property
    def shallow_slot_end(self) -> int:
        return self.draft_backend.shallow_slot_end

    @property
    def num_cache_slots(self) -> int:
        return self.draft_backend.num_cache_slots

    def new_cache(self) -> SplitLoopedEchoCache:
        return SplitLoopedEchoCache(
            self.draft_backend.new_cache(),
            self.target_backend.new_cache(),
            self.shallow_slot_end,
            self.num_cache_slots,
        )

    def reset_stage_timings(self) -> None:
        self.timings = SplitStageTimings()

    def stage_timings(self) -> dict[str, float | int]:
        return self.timings.as_dict()

    def _time_cuda(self, device: torch.device, operation):
        if not self.profile_stages or device.type != "cuda":
            return operation(), 0.0
        with torch.cuda.device(device):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = operation()
            end.record()
            end.synchronize()
        return result, start.elapsed_time(end) / 1000.0

    def _transfer_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        byte_count = hidden_states.numel() * hidden_states.element_size()
        started = time.perf_counter()
        transferred = hidden_states.to(self.target_device, non_blocking=True)
        if self.profile_stages and self.target_device.type == "cuda":
            torch.cuda.synchronize(self.target_device)
        self.timings.transfer_seconds += time.perf_counter() - started
        self.timings.transferred_bytes += byte_count
        return transferred

    def prefill(
        self,
        input_ids: torch.Tensor,
        cache: Optional[SplitLoopedEchoCache] = None,
    ) -> tuple[SplitLoopedEchoCache, LoopedForwardOutput]:
        cache = self.new_cache() if cache is None else cache
        input_ids = input_ids.to(self.device)
        positions = torch.arange(
            input_ids.shape[1], device=self.device, dtype=torch.long
        ).unsqueeze(0)
        shallow = self.draft_backend.forward_steps(
            input_ids=input_ids,
            step_start=0,
            step_end=self.shallow_steps,
            cache=cache.draft,
            position_ids=positions,
        )
        target_hidden = shallow.hidden_states.to(self.target_device)
        target_positions = positions.to(self.target_device)
        deep = self.target_backend.forward_steps(
            hidden_states=target_hidden,
            step_start=self.shallow_steps,
            step_end=self.total_steps,
            cache=cache.target,
            position_ids=target_positions,
        )
        return cache, deep

    def forward_shallow_tree(
        self,
        tree_tokens: torch.Tensor,
        tree_mask: torch.Tensor,
        tree_position_ids: torch.Tensor,
        prefix_length: int,
        cache: SplitLoopedEchoCache,
    ) -> LoopedForwardOutput:
        def operation():
            return self.draft_backend.forward_shallow_tree(
                tree_tokens.to(self.device),
                tree_mask.to(self.device),
                tree_position_ids.to(self.device),
                prefix_length,
                cache.draft,
            )

        output, elapsed = self._time_cuda(self.device, operation)
        self.timings.draft_seconds += elapsed
        self.timings.draft_calls += 1
        return output

    def forward_deep(
        self,
        shallow_hidden_states: torch.Tensor,
        prefix_length: int,
        cache: SplitLoopedEchoCache,
    ) -> LoopedForwardOutput:
        target_hidden = self._transfer_hidden(shallow_hidden_states)

        def operation():
            return self.target_backend.forward_deep(
                target_hidden, prefix_length, cache.target
            )

        output, elapsed = self._time_cuda(self.target_device, operation)
        self.timings.target_seconds += elapsed
        self.timings.target_calls += 1
        return output

    def forward_token_ids(
        self,
        input_ids: torch.Tensor,
        prefix_length: int,
        cache: SplitLoopedEchoCache,
    ) -> LoopedForwardOutput:
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        input_ids = input_ids.to(self.device)
        positions = torch.arange(
            prefix_length,
            prefix_length + input_ids.shape[-1],
            device=self.device,
            dtype=torch.long,
        ).unsqueeze(0)

        def draft_operation():
            return self.draft_backend.forward_steps(
                input_ids=input_ids,
                step_start=0,
                step_end=self.shallow_steps,
                cache=cache.draft,
                position_ids=positions,
            )

        shallow, draft_elapsed = self._time_cuda(self.device, draft_operation)
        self.timings.draft_seconds += draft_elapsed
        self.timings.draft_calls += 1
        target_hidden = self._transfer_hidden(shallow.hidden_states)
        target_positions = positions.to(self.target_device)

        def target_operation():
            return self.target_backend.forward_steps(
                hidden_states=target_hidden,
                step_start=self.shallow_steps,
                step_end=self.total_steps,
                cache=cache.target,
                position_ids=target_positions,
            )

        deep, target_elapsed = self._time_cuda(
            self.target_device, target_operation
        )
        self.timings.target_seconds += target_elapsed
        self.timings.target_calls += 1
        return deep

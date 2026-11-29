"""Layout-specific rotary math; Huginn and OLMo retain FP32 products."""
import os
import torch
from torch import nn


class HuginnRotaryEmbedding(nn.Module):
    """Adjacent complex pairs; FP32 trig/products, then one cast to activation."""

    def __init__(self, head_dim, max_position, base):
        super().__init__()
        self.head_dim = head_dim
        self.is_neox_style = False
        self.fused = os.environ.get("LOOPAHEAD_RAVEN_FUSED_ROPE") == "1"
        inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        angles = torch.outer(torch.arange(max_position, dtype=torch.float32), inv)
        self.register_buffer("cos_sin_cache", torch.cat((angles.cos(), angles.sin()), -1), persistent=False)

    def _apply(self, fn, recurse=True):
        # Keep original FP32 values even when the model is converted to BF16.
        original = self.cos_sin_cache
        super()._apply(fn, recurse=recurse)
        self.cos_sin_cache = original.to(device=self.cos_sin_cache.device)
        return self

    def load_released_frequencies(self, frequencies):
        """Use the checkpoint's FP32 trig table, avoiding CPU/GPU trig drift.

        The released Huginn stores [1, positions, 1, half_dim, (cos,sin)].
        It is derived rather than trained, but recomputing it on a different
        device can cross a BF16 rounding boundary after rotating Q/K.
        """
        expected = (1, self.cos_sin_cache.shape[0], 1, self.head_dim // 2, 2)
        if tuple(frequencies.shape) != expected:
            raise ValueError(f"Huginn frequency table shape {tuple(frequencies.shape)} != {expected}")
        paired = frequencies[0, :, 0].float()
        self.cos_sin_cache.copy_(torch.cat((paired[..., 0], paired[..., 1]), -1))

    def forward_with_bias(self, positions, query, key, bias):
        if self.fused and query.is_cuda:
            from .raven_rope import huginn_rope
            return huginn_rope(positions, query, key, self.cos_sin_cache, self.head_dim, bias)
        if bias is not None:
            query = query + bias[0].reshape(1, -1)
            key = key + bias[1].reshape(1, -1)
        return self(positions, query, key)

    def forward(self, positions, query, key):
        if self.fused and query.is_cuda:
            from .raven_rope import huginn_rope
            return huginn_rope(positions, query, key, self.cos_sin_cache, self.head_dim)
        trig = self.cos_sin_cache.index_select(0, positions.reshape(-1))
        cos, sin = trig.chunk(2, -1)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        # Preserve the released implementation's shared Q/K output stride too:
        # separate contiguous Q/K tensors can select different SDPA kernels.
        q_heads = query.shape[-1] // self.head_dim
        values = torch.cat((query.reshape(len(positions), -1, self.head_dim),
                            key.reshape(len(positions), -1, self.head_dim)), dim=1)
        pairs = values.reshape(len(positions), -1, self.head_dim // 2, 2).float()
        real, imag = pairs[..., 0], pairs[..., 1]
        rotated = torch.stack((real * cos - imag * sin,
                               imag * cos + real * sin), -1).flatten(-2).to(query.dtype)
        q, k = rotated.split((q_heads, key.shape[-1] // self.head_dim), dim=1)
        return q.reshape(query.shape), k.reshape(key.shape)


class OlmoRotaryEmbedding(nn.Module):
    """Released OLMo half-pair RoPE: FP32 trig/products, then a single cast.

    Unlike Llama's narrow half-pair path, the imported HF OLMo rotary returns
    FP32 cos/sin and rotates narrow Q/K in FP32. Preserve the CPU-derived
    inverse frequencies, evaluate trig on the execution device, and never let
    model dtype conversion narrow the frequency table.
    """

    def __init__(self, head_dim, max_position, base):
        super().__init__()
        if head_dim < 2 or head_dim % 2 or max_position < 1 or base <= 0:
            raise ValueError('OLMo RoPE requires even positive head dimension, capacity and base')
        self.head_dim = head_dim
        self.max_position = max_position
        self.is_neox_style = True
        self.fused = os.environ.get('LOOPAHEAD_RAVEN_FUSED_ROPE', '0') == '1'
        inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device='cpu',
                                         dtype=torch.float32) / head_dim))
        # SGLang builds modules inside a target-device context and need not
        # subsequently call model.to(). Keep CPU-derived values, not CPU buffers.
        inv = inv.to(device=torch.empty(0).device)
        self.register_buffer('inv_freq', inv, persistent=False)
        self.register_buffer('cos_sin_cache', self._table(inv), persistent=False)

    def _table(self, inv):
        positions = torch.arange(self.max_position, device=inv.device, dtype=torch.float32)
        angles = torch.outer(positions, inv)
        return torch.cat((angles.cos(), angles.sin()), -1)

    def _apply(self, fn, recurse=True):
        inverse, table = self.inv_freq, self.cos_sin_cache
        super()._apply(fn, recurse=recurse)
        device = self.cos_sin_cache.device
        self.inv_freq = inverse.to(device=device)
        self.cos_sin_cache = (table if table.device == device else self._table(self.inv_freq))
        return self

    def forward(self, positions, query, key):
        if self.fused and query.is_cuda:
            from .raven_rope import olmo_rope
            return olmo_rope(positions, query, key, self.cos_sin_cache, self.head_dim)
        trig = self.cos_sin_cache.index_select(0, positions.reshape(-1))
        cos, sin = (value.unsqueeze(1) for value in trig.chunk(2, -1))
        def rotate(value):
            heads = value.reshape(len(positions), value.shape[-1] // self.head_dim,
                                  self.head_dim).float()
            first, second = heads.chunk(2, -1)
            return torch.cat((first*cos-second*sin, second*cos+first*sin), -1).to(value.dtype).reshape(value.shape)
        return rotate(query), rotate(key)

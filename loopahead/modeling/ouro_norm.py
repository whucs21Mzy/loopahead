"""Opt-in native-layout Ouro post-norm/consumer fusion.

No weight, recurrence, attention or projection changes. Preserve the narrow
post-norm rounding boundary and the backend's FP32 add-norm sum. Admission is
limited to measured D2048 narrow decode rows; CPU, prefill, batch-invariant/HF
norm targets and unsupported layouts retain the original decoder forward.
"""
from contextlib import contextmanager
import os

import torch


def norm_fusion_policy():
    mode = os.environ.get('LOOPAHEAD_OURO_NORM_FUSION', 'off')
    if mode not in ('off', 'post', 'both'):
        raise ValueError('Ouro norm fusion must be off/post/both')
    return mode


def _valid_inputs(x, residual, *weights):
    return (x.ndim == 2 and x.shape[1] == 2048 and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16) and x.is_contiguous()
        and residual.shape == x.shape and residual.device == x.device
        and residual.dtype == x.dtype and residual.is_contiguous()
        and all(w.shape == (2048,) and w.device == x.device
            and w.dtype == x.dtype and w.is_contiguous() for w in weights))


def ouro_post_norm_add(x, residual, weight, eps):
    """Return narrow RMSNorm(x)+residual without mutating either input."""
    if not _valid_inputs(x, residual, weight):
        raise ValueError('Ouro fused norm needs contiguous D2048 CUDA BF16/FP16 rows')
    out = torch.empty_like(x)
    if x.numel():
        from .ouro_norm_cute import launch_norm
        launch_norm(x, residual, weight, weight, out, float(eps), float(eps), False)
    return out


def ouro_post_norm_add_norm(x, residual, weight, eps, next_weight, next_eps):
    """Post norm then native fused add-norm; residual is updated in place."""
    if not _valid_inputs(x, residual, weight, next_weight):
        raise ValueError('Ouro fused norm needs contiguous D2048 CUDA BF16/FP16 rows')
    out = torch.empty_like(x)
    if x.numel():
        from .ouro_norm_cute import launch_norm
        launch_norm(x, residual, weight, next_weight, out, float(eps), float(next_eps), True)
    return out, residual


def can_fuse_ouro_norm(block, hidden):
    if (getattr(block, 'ouro_norm_fusion', 'off') == 'off'
            or hidden.ndim != 2 or not 1 <= hidden.shape[0] <= 64):
        return False
    norms = (block.input_layernorm, block.post_attention_layernorm,
             block.pre_feedforward_layernorm, block.post_feedforward_layernorm)
    if not _valid_inputs(hidden, hidden, *(n.weight for n in norms)):
        return False
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from flashinfer.norm import _USE_CUDA_NORM
    # These targets have different cast/reduction rules: never silently
    # replace them with the current non-invariant FlashInfer target.
    return not _USE_CUDA_NORM and not is_batch_invariant_mode_enabled() and all(
        not n.cast_x_before_out_mul and not n.fp32_residual
        and n.variance_size_override is None and n.override_orig_dtype is None
        for n in norms)


def fused_ouro_forward(block, positions, hidden, batch):
    residual = hidden
    hidden = block.input_layernorm(hidden)
    hidden = block.self_attn(positions=positions, hidden_states=hidden, forward_batch=batch)
    post, pre = block.post_attention_layernorm, block.pre_feedforward_layernorm
    if block.ouro_norm_fusion == 'both':
        hidden, residual = ouro_post_norm_add_norm(hidden, residual,
            post.weight, post.variance_epsilon, pre.weight, pre.variance_epsilon)
    else:
        hidden = post(hidden)
        hidden, residual = pre(hidden, residual)
    hidden = block.mlp(hidden)
    post = block.post_feedforward_layernorm
    return ouro_post_norm_add(hidden, residual, post.weight, post.variance_epsilon)


@contextmanager
def norm_dispatch(blocks, mode):
    """Diagnostic capture override; errors always restore serving policy."""
    if mode not in ('off', 'post', 'both'):
        raise ValueError('unknown Ouro norm capture mode')
    previous = [(b, b.ouro_norm_fusion) for b in blocks]
    try:
        for block, _ in previous:
            block.ouro_norm_fusion = mode
        yield
    finally:
        for block, original in previous:
            block.ouro_norm_fusion = original

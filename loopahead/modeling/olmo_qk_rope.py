"""OLMo full-vector Q/K RMSNorm + FP32 half-pair RoPE, without Q/K buffers.

The upstream deterministic mean remains a separate, unchanged kernel. Pack
only the FP32 squares; fuse the two normalization outputs with rotation while
retaining BOTH narrow casts (normalization, then trained-weight multiply).
No projection, attention, KV, or iteration arithmetic is changed.
"""
import os

import torch
import triton
import triton.language as tl


@triton.jit
def _qk_squares(Q, K, SQUARES, ROWS: tl.constexpr, D: tl.constexpr,
                QS: tl.constexpr, KS: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = idx // D, idx % D
    is_q = row < ROWS
    q = tl.load(Q + row * QS + col, (idx < ROWS * D), 0).to(tl.float32)
    k = tl.load(K + (row - ROWS) * KS + col,
                (idx < 2 * ROWS * D) & ~is_q, 0).to(tl.float32)
    value = tl.where(is_q, q, k)
    tl.store(SQUARES + idx, value * value, idx < 2 * ROWS * D)


@triton.jit
def _qk_rms_rope(Q, K, QW, KW, VAR, POS, TRIG, OUT_Q, OUT_K,
                 ROWS: tl.constexpr, HEADS: tl.constexpr, D: tl.constexpr,
                 QS: tl.constexpr, KS: tl.constexpr,
                 QEPS: tl.constexpr, KEPS: tl.constexpr, BLOCK: tl.constexpr):
    pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    per_row = 2 * HEADS * (D // 2)
    row, head = pair // per_row, pair % per_row // (D // 2)
    dim = pair % (D // 2)
    valid, is_q = row < ROWS, head < HEADS
    col = tl.where(is_q, head, head - HEADS) * D + dim
    q0 = tl.load(Q + row * QS + col, valid & is_q, 0).to(tl.float32)
    q1 = tl.load(Q + row * QS + col + D // 2, valid & is_q, 0).to(tl.float32)
    k0 = tl.load(K + row * KS + col, valid & ~is_q, 0).to(tl.float32)
    k1 = tl.load(K + row * KS + col + D // 2, valid & ~is_q, 0).to(tl.float32)
    wq0 = tl.load(QW + col, valid & is_q, 0).to(tl.float32)
    wq1 = tl.load(QW + col + D // 2, valid & is_q, 0).to(tl.float32)
    wk0 = tl.load(KW + col, valid & ~is_q, 0).to(tl.float32)
    wk1 = tl.load(KW + col + D // 2, valid & ~is_q, 0).to(tl.float32)
    variance = tl.load(VAR + tl.where(is_q, row, ROWS + row), valid, 0)
    inverse = tl.rsqrt(variance + tl.where(is_q, QEPS, KEPS))
    # RMSNorm casts normalized activation BEFORE trained weight multiply.
    a = (tl.where(is_q, q0, k0) * inverse).to(Q.dtype.element_ty).to(tl.float32)
    b = (tl.where(is_q, q1, k1) * inverse).to(Q.dtype.element_ty).to(tl.float32)
    # The weighted norm output is narrow BEFORE rotation's FP32 products.
    a = (a * tl.where(is_q, wq0, wk0)).to(Q.dtype.element_ty).to(tl.float32)
    b = (b * tl.where(is_q, wq1, wk1)).to(Q.dtype.element_ty).to(tl.float32)
    pos = tl.load(POS + row, valid, 0)
    cos = tl.load(TRIG + pos * D + dim, valid, 0)
    sin = tl.load(TRIG + pos * D + dim + D // 2, valid, 0)
    # disable_fp_fusion below retains the released separate products/no FMA.
    first, second = a * cos - b * sin, b * cos + a * sin
    out = row * HEADS * D + col
    tl.store(OUT_Q + out, first, valid & is_q)
    tl.store(OUT_Q + out + D // 2, second, valid & is_q)
    tl.store(OUT_K + out, first, valid & ~is_q)
    tl.store(OUT_K + out + D // 2, second, valid & ~is_q)


def supports_olmo_qk_norm_rope(positions, q, k, q_weight, k_weight, trig, head_dim):
    """Metadata-only check; TP/gather and norm arithmetic are checked by caller."""
    return (head_dim >= 2 and head_dim % 2 == 0 and q.ndim == k.ndim == 2
        and q.is_cuda and q.device == k.device == q_weight.device == k_weight.device
        and q.dtype == k.dtype == q_weight.dtype == k_weight.dtype
        and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and q.shape == k.shape and q.shape[1] >= head_dim
        and q.shape[1] % head_dim == 0 and q.stride(1) == k.stride(1) == 1
        and q_weight.shape == k_weight.shape == (q.shape[1],)
        and q_weight.is_contiguous() and k_weight.is_contiguous()
        and positions.ndim == 1 and positions.numel() == q.shape[0]
        and positions.is_contiguous() and positions.device == q.device
        and positions.dtype in (torch.int32, torch.int64)
        and trig.device == q.device and trig.dtype == torch.float32
        and trig.ndim == 2 and trig.shape[1] == head_dim and trig.is_contiguous())


def olmo_qk_norm_rope(positions, q, k, q_weight, k_weight, trig, head_dim,
                      q_eps, k_eps):
    """Three kernels, exact-width/packed input, separate contiguous Q/K output."""
    if not supports_olmo_qk_norm_rope(positions, q, k, q_weight, k_weight, trig, head_dim):
        raise ValueError('OLMo QK norm/RoPE fusion requires equal-width CUDA Q/K and matching norms')
    out_q = torch.empty_like(q, memory_format=torch.contiguous_format)
    out_k = torch.empty_like(k, memory_format=torch.contiguous_format)
    rows, width = q.shape
    if rows:
        from sglang.srt.batch_invariant_ops.batch_invariant_ops import mean_dim
        squares = torch.empty((2 * rows, width), device=q.device, dtype=torch.float32)
        _qk_squares[(triton.cdiv(squares.numel(), 1024),)](q, k, squares,
            rows, width, q.stride(0), k.stride(0), 1024, enable_fp_fusion=False)
        # Batch-invariant mean uses a row-independent fixed 1024-column tree.
        # Increasing only the number of rows does not regroup any reduction.
        variance = mean_dim(squares, -1, True)
        _qk_rms_rope[(triton.cdiv(rows * width, 256),)](
            q, k, q_weight, k_weight, variance, positions, trig, out_q, out_k,
            rows, width // head_dim, head_dim, q.stride(0), k.stride(0),
            float(q_eps), float(k_eps), 256, num_warps=4, enable_fp_fusion=False)
    return out_q, out_k


def install_olmo_qk_norm_rope(attention):
    """Opt-in TP1 serving hook; all unsupported cases use the original forward."""
    flag = os.environ.get('LOOPAHEAD_OLMO_QK_ROPE', '0')
    if flag not in ('0', '1'):
        raise ValueError('OLMo QK/RoPE flag must be 0/1')
    if (flag != '1' or attention.tp_size != 1
            or os.environ.get('LOOPAHEAD_RAVEN_FUSED_RMS', '0') != '1'
            or not attention.rotary_emb.fused):
        return attention
    original = attention.forward

    def forward(positions, hidden_states, forward_batch):
        from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
        norms = (attention.q_norm, attention.k_norm)
        if (not is_batch_invariant_mode_enabled() or not hidden_states.is_cuda
                or attention.q_size != attention.kv_size
                or any(not norm.cast_x_before_out_mul or norm.variance_size_override is not None
                       or norm.override_orig_dtype is not None for norm in norms)):
            return original(positions, hidden_states, forward_batch)
        qkv, _ = attention.qkv_proj(hidden_states)
        q, k, v = qkv.split([attention.q_size, attention.kv_size, attention.kv_size], dim=-1)
        rope = attention.rotary_emb
        if supports_olmo_qk_norm_rope(positions, q, k, norms[0].weight, norms[1].weight,
                                      rope.cos_sin_cache, rope.head_dim):
            q, k = olmo_qk_norm_rope(positions, q, k, norms[0].weight, norms[1].weight,
                rope.cos_sin_cache, rope.head_dim, norms[0].variance_epsilon, norms[1].variance_epsilon)
        else:
            # The projection is already computed; do not compute it twice.
            q, k = attention._apply_qk_norm(q, k)
            q, k = rope(positions, q, k)
        output, _ = attention.o_proj(attention.attn(q, k, v, forward_batch))
        return output

    attention.forward = forward
    return attention

# No-padding row-stable projection probe (2026-09-29)

`LOOPSPEC_STABLE_PROJECTION=1` is an **opt-in numerical experiment** for
Ouro's unquantized BF16/FP16, TP=1, bias-free `o_proj` and `down_proj`.
`LOOPSPEC_STABLE_PROJECTION_KIND=o_proj|down_proj|both` selects the scope
(default `both`). It cannot be combined with `LOOPSPEC_FIXED_PROJECTION_WIDTH`.
Normal DECODE and speculative graphs use the same replacement when enabled;
the ordinary/default serving path is unchanged.

The Triton kernel launches only the active rows, with a fixed output/K tiling
and FP32 reduction per row. It does **not** pad the input or output to a fixed
batch width. On RTX 3090, all shared output rows were bit-identical when the
input was evaluated at widths 1, 2, 3, 6, 10, and 16 for both Ouro projection
shapes. GPU unit tests also cover non-multiple K dimensions. This is a
row-count-invariance property, **not** equivalence to SGLang's cuBLAS target:
the custom reduction can produce different BF16 values from `F.linear` even
at width 1. It therefore cannot be called lossless against the original
model merely because normal and speculative graphs agree with each other.

## Matched layer/KV trace

Ouro-1.4B, GPU 8, 64 forced arithmetic output tokens, `online32block`, q1
tree depth 6, DECODE-style tree attention. Each arm used the same expensive
`LOOPSPEC_Q1_LAYER_TRACE=1`, `LOOPSPEC_Q1_BLOCK_DIAGNOSTICS=1`, and
`LOOPSPEC_Q1_SHAPE_PROBE=1` diagnostics. Four block prefixes were exercised;
none was committed, so these rates are **diagnostic short-test rates**, not a
full block-commit benchmark. The aligned q2-root had identical token,
position, parent hidden, and parent KV payload before both calculations.

| Projection | Width-N vs row-one projection | First q2-root tensor difference | First cross-path stored KV difference | tok/s |
| --- | --- | --- | --- | ---: |
| Original SGLang | `o_proj` up to 0.00098; `down_proj` up to 0.125 in shape probe | layer 0 attention output, 5.96e-8 | none across 24 layers | 93.0 |
| Stable both, K tile 128 | both zero | layer 12 attention output, 1.53e-5 | layer 13 | 40.7 |
| Stable both, K tile 256 | both zero | layer 18 attention output, 2.38e-7 | none across 24 layers | 57.0 |
| Stable `o_proj` only, K tile 256 | `o_proj` zero; `down_proj` remains shape-dependent | layer 7 attention output, 2.98e-8 | layer 13 | 81.5 |
| Stable `down_proj` only, K tile 256 | `down_proj` zero; `o_proj` remains shape-dependent | layer 6 attention output, 0.00391 | layer 7 | 65.6 |

In every arm, normal and block graph KV *writes* agreed with their own traced
K/V tensors. The cross-path KV differences in the table are therefore model
numerics propagated from earlier hidden differences, not a detected KV-store
or slot-mapping error. The original path and tuned two-projection path both
had identical final hidden and stored KV on this q2-root example; the tuned
kernel did not improve that already-exact result. Conversely, changing only
one projection made the internal agreement worse. These observations do not
establish long-output parity, and the kernel remains disabled by default.

Increasing the K tile from 128 to 256 roughly halved the per-projection
microbenchmark latency and improved the diagnostic model run from 40.7 to
about 57–58 tok/s; it still trails the original 93.0 tok/s. The custom kernel
is useful as a shape-dependence oracle, but not yet a viable speed path. The
next correctness target is the first attention-output mismatch under matched
Q/K/V and prefix KV, then a fast reduction algorithm whose single-row result
matches the original target rather than defining a new one.

Subsequent matched-input replay identified different decode KV split counts
(ordinary 2, block 1) as the cause of this first q2-root attention mismatch.
Multi-row projection remains a separate unresolved source of
singleton-versus-tree differences; see
`docs/q1_attention_split_and_native_projection.md`.

Code: `sglang_recurrent/modeling/stable_projection.py`,
`scripts/probe_stable_projection.py`, and
`tests/test_stable_projection.py`.
Raw traces: `results/q1_stable_projection_original_layer_trace_gpu8_20260929/`,
`results/q1_stable_projection_layer_trace_retry_gpu8_20260929/`,
`results/q1_stable_projection_k256_dynamic_layer_trace_gpu8_20260929/`,
`results/q1_stable_projection_o_only_layer_trace_gpu8_20260929/`, and
`results/q1_stable_projection_down_only_layer_trace_gpu8_20260929/`.

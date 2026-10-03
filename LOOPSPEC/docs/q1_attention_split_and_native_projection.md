# First q2-root attention split and native-row projection (2026-09-29)

This note concerns the RTX 3090, Ouro-1.4B, Triton attention, q1 tree/block
path with `--tree-decode-attention`. The result does **not** imply that every
remaining model-output discrepancy has the same cause.

## Matched-input attention replay

The opt-in `LOOPSPEC_Q1_ATTN_REPLAY=1` diagnostic, used together with
`LOOPSPEC_Q1_LAYER_TRACE=1` and `LOOPSPEC_Q1_BLOCK_DIAGNOSTICS=1`, saves the
ordinary graph's actual split count and replays layer-0 decode attention on
both physical KV maps. It uses the recorded Q, the actual prefix-plus-current
KV payload, and fixed split counts. This is a diagnostic GPU synchronization,
not a serving optimization.

On the matched q2 root at prefix 46, token 42, normal width 3 and block width
6 had identical token, position, parent hidden, layer-0 Q/K/V, and every
logical prefix KV payload. Physical KV slots differed, but their contents and
ordering matched. The ordinary graph used **2** KV splits; the block graph
used **1**. Its first attention-output difference was `5.96046448e-8` in one
BF16 element; the final block hidden and stored KV were equal across all 24
layers for this example.

With the exact recorded Q/KV and a *common* split count, the two physical
maps produced bit-identical output: `cross_max_abs=0` for split 1, 2, and 4.
Split 1 exactly reproduced the block graph; split 2 exactly reproduced the
ordinary graph. Thus this particular first attention difference is explained
by different split reductions, not different Q/K/V or a bad physical KV map.
Raw log: `results/q1_attention_replay_gpu8_20260929/online32block/server.log`.

Forcing `--triton-kv-splits 1` made both graphs use one split. The aligned
q2-root trace then reported **no tensor difference over all 24 layers**, and
the attention replay matched both graphs exactly. SGLang's
`--enable-deterministic-inference` also gave one split for this short prefix
and no q2-root difference, but changes more than this single kernel setting;
neither arm is enabled by default. Raw logs:
`results/q1_attention_replay_split1_gpu8_20260929/` and
`results/q1_attention_replay_deterministic_gpu8_20260929/`. These short runs
had expensive tracing enabled; their tok/s are not comparable serving rates.

The immediate correctness rule is **matching per-query split topology** for
the ordinary and speculative paths. Globally pinning one split is a useful
oracle but may squander parallelism on long contexts. A production path would
derive split count from sequence length alone (or pass the ordinary row's
actual count to its matching block row) while keeping the same decode kernel;
that still requires long-context speed and numerical tests.

## Relation to SGLang EAGLE3

Do not conflate ordinary Triton **DECODE split-KV** with the separate
`verify_splitkv_fwd` speculative-verification kernel. The SGLang Triton
backend's normal decode path calls `decode_attention_fwd`, which uses KV
splits. Its EAGLE target verification normally follows the extend/verify
path; the special split-KV verify implementation is gated to gfx95 and a
causal top-k-1 chain in the inspected version, so it is not the RTX 3090 path.
Other attention backends can behave differently, and EAGLE3 does not imply
one universal attention kernel. Upstream code and backend-selection docs:
https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/triton_backend.py
and
https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/attention_backend.mdx.

## Projection candidates versus native one-row cuBLAS

`scripts/probe_native_row_projection.py` compares each algorithm against
concatenated native one-row `F.linear` outputs, using Ouro's projection shapes
and BF16 on GPU 9. Three random seeds tested ordinary GEMM and BMM at widths
1, 2, 6, 16, 32; the CUDA-graph timings below used one seed and width 6.

| Projection, width 6 | Native wide `F.linear` | BMM | FP32 wide then BF16 | Six native single-row calls |
| --- | ---: | ---: | ---: | ---: |
| `o_proj` (2048×2048), changed outputs / 12,288 | 11 | 11 | 2 | **0** |
| `o_proj`, CUDA graph ms | 0.0157 | 0.0530 | 0.0280 | 0.0768 |
| `down_proj` (2048×5632), changed outputs / 12,288 | 4,989 | 3,265 | 3,266 | **0** |
| `down_proj`, CUDA graph ms | 0.0424 | 0.1603 | 0.0780 | 0.2140 |

Broadcast `matmul` behaved like the ordinary wide GEMM. Disabling cuBLAS's
BF16 reduced-precision reduction did **not** restore native one-row parity:
for `down_proj` it changed even a one-row result (490/2048 outputs in this
synthetic probe). The previous custom row-stable Triton kernel was also not
native-one-row equivalent. The only *verified exact* candidate here is N
native one-row calls, but CUDA graph replay still costs about 5× a wide
projection at width 6. No replacement is connected to serving yet.

The remaining fast exact route would require reproducing the cuBLAS one-row
algorithm in a multi-row kernel, or a grouped launch proven to choose the
same arithmetic. A generic FP32 or tensor-core dot is insufficient evidence:
both the multiplication and reduction/rounding path must match `F.linear`
at width 1 over the model's weights and real hidden distributions.

`scripts/probe_native_projection_kernels.py` confirms this is an algorithm
switch, not just tensor layout: on this GPU, native one-row `o_proj` selects
cuBLAS `gemvx`, while six rows select a CUTLASS BF16 WMMA GEMM. One-row
`down_proj` selects an Ampere BF16 GEMM with a 64×64 tile, while six rows
select another Ampere GEMM with a 128×64 tile. The exact next candidate is
therefore a grouped/fused collection of the **same M=1 algorithm**, not
merely another shape-invariant dot product. Its bitwise equivalence and speed
remain unverified; no such path was enabled in the server.

# Generic q1 block-root reuse (experimental, 2026-09-29)

The block-prefix continuation now has a stage-count-independent plan. For a
model with `S` recurrent loops, the q1 tree supplies loop 0; a block verifies
prefix loops `1..S-2` and final loop `S-1`. If the ordinary root lane has
already completed a prefix loop, the opt-in path aliases that lane's root KV
slot in the shadow request, verifies only the child rows for that loop, and
resumes the root hidden state from the ordinary state-bank snapshot before the
first uncomputed loop. The plan is computed from `S` and the lane's next
stage, rather than from hard-coded q2/q3 labels. Staggered four-loop launch
and prepared-ahead metadata are intentionally not mixed with this prototype.

`LOOPSPEC_Q1_BLOCK_ROOT_PREFIX_REUSE=1` enables the prototype. Setting
`LOOPSPEC_Q1_BLOCK_ROOT_REUSE_START_STAGE=N` reuses only the contiguous
already-computed stages starting at zero-based loop `N`, for ablation. A
start stage above 1 mixes ordinary root KV/hidden with block-recomputed root
KV/hidden at earlier stages; it is **not a semantically safe serving mode**.
The runtime rejects it unless
`LOOPSPEC_Q1_BLOCK_ROOT_REUSE_DIAGNOSTIC_MIXED=1` is also set.
`LOOPSPEC_Q1_BLOCK_ROOT_REUSE_ASSERT=1` checks the ordinary/shadow logical
prefix and physical root KV mapping; it synchronizes the GPU and is for
diagnosis only. The default remains the existing block path.

## Matched structural tests

All rows below use Ouro-1.4B weights, one repetitive prompt, greedy decoding,
and GPU 8. The five-loop rows override `total_ut_steps=5` *without retraining*;
they test scheduling and numerical equivalence, not model quality. Speed is
one run per arm and should not be treated as a statistically resolved gain.

| Five-loop configuration | Output-ID match vs matched control | Block calls / accepted tokens | Reused root rows | Cycles | tok/s | Block-prefix GPU time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Default projection, no reuse, 400 tokens | reference | 2 / 10 | 0 | 506 | about 117 | — |
| Default projection, q3-root-only diagnostic, 400 tokens | first mismatch at token 385 | 2 / 10 | 2 | 506 | about 117 | — |
| Fixed projection width 32, no reuse, 400 tokens | reference | 2 / 12 | 0 | 539 | 115.30 | 0.0562 s |
| Fixed projection width 32, q2+q3 reuse, 400 tokens | exact 400/400 | 2 / 12 | 4 | 539 | 115.05 | 0.0565 s |
| Fixed projection width 16, no reuse, 512 tokens | reference | 18 / 132 | 0 | 588 | 115.35 | 0.5068 s |
| Fixed projection width 16, q2+q3 reuse, 512 tokens | exact 512/512 | 18 / 132 | 36 | 588 | 117.08 | 0.5077 s |

The no-padding mismatch also appeared in a q3-only *diagnostic*, but that
run mixed root provenance and cannot isolate q3's numerical kernel.
Fixed-width projections made the full-prefix five-loop traces match, but
this is **not** a proof of bitwise hidden/KV equivalence or
general losslessness. The projection wrapper pads all narrow calls to the
same GEMM row count, so it also cancels most of the expected row-compute
savings. The 1.5% rate difference in the 512-token pair is within likely
single-run noise; the timed block-prefix GPU work did not decrease. Do not
enable generic reuse by default on the strength of these traces.

A six-loop stress test with fixed projection width 16 and an intentionally
loose block gate exercised the generalized continuation 11 times in the
256-token control (37 accepted tokens). Full-prefix reuse also ran, but its
first output-ID mismatch against the reproducible control was at token 237;
the trajectories then had different block counts and cycles. Repeating the
control produced the same IDs for all 256 tokens. A q4-only diagnostic
diverged at token 46, but because it mixes root provenance it cannot identify
q4 as the cause. The six-loop test also overrides `total_ut_steps=6` on
four-loop-trained Ouro weights, so it only probes serving structure.

The actual native LoopSpec arm is a separate reference: tree-only first
diverged from native at token 46, whereas both block paths first diverged
from native at token 94. The block paths agreed with each other until token
237. Therefore root reuse adds a later, distinct output drift, but neither
block path has established full native-target parity on this six-loop test.

Six-loop records:
`results/q1_generic_root_reuse_6loops_fixed16_control_256_gpu8_20260929/`,
`results/q1_generic_root_reuse_6loops_fixed16_control_repeat_256_gpu8_20260929/`,
`results/q1_generic_root_reuse_6loops_fixed16_all_256_gpu8_20260929/`, and
`results/q1_generic_root_reuse_6loops_fixed16_q4only_256_gpu8_20260929/`,
with native and tree-only references in
`results/q1_generic_root_reuse_6loops_fixed16_native_256_gpu8_20260929/` and
`results/q1_generic_root_reuse_6loops_fixed16_treeonly_256_gpu8_20260929/`.

Raw matched runs: `results/q1_generic_root_reuse_5loops_control_diag_gpu8_20260929/`,
`results/q1_generic_root_reuse_5loops_q3only_400_gpu8_20260929/`,
`results/q1_generic_root_reuse_5loops_fixed32_control_400_gpu8_20260929/`,
`results/q1_generic_root_reuse_5loops_fixed32_all_400_gpu8_20260929/`,
`results/q1_generic_root_reuse_5loops_fixed16_control_512_gpu8_20260929/`,
and `results/q1_generic_root_reuse_5loops_fixed16_all_512_gpu8_20260929/`.

The next worthwhile kernel-level experiment is a row-count-independent
projection reduction for `o_proj` and `down_proj` that does not pad work to
16/32 rows, followed by matched per-layer hidden/KV tests. Until then the
saved root rows are mostly a bookkeeping improvement, not an established
latency win.

For models with many loops, CUDA graph startup is a separate scaling concern:
the present capture path uses `2*S-4` block graph variants per block width
when root reuse is enabled (`S-1` full stages plus `S-3` suffix stages).
The six-loop, nine-width stress test captured 72 variants. Prefix stages
share recurrent weights, so reusing one captured graph per width/suffix shape
across stages is a plausible next startup/memory optimization, but requires
explicit replay-order and metadata-isolation tests before enabling it.

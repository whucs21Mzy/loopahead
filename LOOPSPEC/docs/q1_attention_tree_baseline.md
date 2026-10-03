# q1 attention trace and q1-tree baseline (2026-09-24)

Ouro-1.4B, GPU 6, greedy generation, LoopSpec q1/q2 at steps 1/2, ECHO q1
tree with 32 nodes and depth 2. The q1 block continuation was a probe only;
its output was never committed.

## q1 block diagnostic synchronization

Hot-path q1 block diagnostics are disabled by default. Set
`LOOPSPEC_Q1_BLOCK_DIAGNOSTICS=1` to restore input/stage-1 hidden-error
readbacks, KV/attention trace comparison, and the one-time mask-row log.
`LOOPSPEC_Q1_BLOCK_PREFIX_DIAG=1` also enables these diagnostics while
collecting q2-prefix predictions. When both are unset, the reported
`q1_block_input_max_error` and `q1_block_root_stage1_max_error` are not
measured (they remain zero); check `q1_block_diagnostics_enabled` to
distinguish that case. Required final verification and finite-value guards
remain enabled.

## Cross-cycle q1 block stages (experimental)

Set `LOOPSPEC_Q1_BLOCK_STAGGERED=1` with block consume/commit to queue the
q2 suffix and q3 block immediately after the ordinary q2-root and parent-q3
KV graphs. The final block stage is queued in the next pipeline cycle, after
the parent's final-depth KV graph. The old same-cycle path remains the default.
The shadow branch is retained across the boundary and released if its lane is
pruned. `q1_block_early_prefix_calls` confirms that the early path ran;
`q1_block_stage{1,2,3}_gpu_seconds` report each phase separately, excluding
the idle gap between cycles.

GPU 9, Ouro-1.4B, controlled 3 prompts, one round, depth 6, 32 nodes, gate 4,
block minimum 5, diagnostics off. All six paired outputs matched exactly;
both paths used 360/1311 cycles and accepted 108/531 block tokens at
128/512 completion tokens respectively. Aggregate decode throughput was
137.38/148.96 tok/s for the same-cycle path and 136.02/149.45 tok/s for
the staggered path. This is not a demonstrated speedup: the 512-token change
is only +0.3%, while the 128-token change is -1.0%. For 512-token requests,
block work overlapping the *ordinary role-graph window* fell from 0.687 s to
0.081 s, but this window excludes concurrent CPU decision work, so it is not
equivalent to exposed latency. Source records:
`results/q1_block_staggered_ab_old_gpu9_20260926` and
`results/q1_block_staggered_q2q3_early_gpu9_20260926`.

### Ordered optimization probes (2026-09-26)

All probes below are off by default. GPU 9, three controlled prompts, one
round, 128/512 generated tokens, the same 32-node depth-6 gate-4 block-min-5
configuration. All paired completion hashes matched the baseline, but a single
round is not enough to establish small speed differences.

| Probe (easiest first) | 128 tok/s | 512 tok/s | 512 cycles / block calls | Finding |
| --- | ---: | ---: | ---: | --- |
| Baseline same-cycle | 137.38 | 148.96 | 1311 / 91 | Reference |
| Statistical block-ready gate | 135.44 | 148.61 | 1300 / 96 | 21 candidate skips, only 8 fewer tree calls; no speed gain |
| Staggered q2/q3 | 136.02 | 149.45 | 1311 / 91 | No established speed gain |
| Staggered + prepare metadata ahead | 137.09 | 149.69 | 1311 / 91 | Preparation was only ~25 ms for 91 blocks; gain within noise |
| Role-load cap 3 | 150.92 | 160.54 | 1569 / 0 | Faster only by nearly disabling the fusion |
| Role-load cap 4 | 133.85 | 148.61 | 1264 / 109 | Only 3 tree skips; no speed gain |
| Role-load cap 3, keep every second tree | 134.94 | 147.76 | 1445 / 47 | Less target work but too many lost block commits |

The first attempted cheap tree gate inspected whether the retrieved tree had
a path of length at least five. It skipped **zero** launches and perturbed
retrieval timing, so it was removed. A conflict gate for simultaneous q1-tree
and block launches also triggered **zero** times in this controlled workload
and was removed. The statistical block-ready gate remains available only as
`LOOPSPEC_Q1_TREE_BLOCK_READY_GATE=1`; the metadata experiment requires both
`LOOPSPEC_Q1_BLOCK_STAGGERED=1` and
`LOOPSPEC_Q1_BLOCK_PREPARE_AHEAD=1`.

The original staggered `q1_block_overlap_gpu_seconds` compares q2/q3 only
against their launch cycle and is **not** a whole-pipeline overlap metric.
The new `q1_block_two_cycle_overlap_gpu_seconds` includes the next role
cycle; `q1_block_between_cycles_gpu_seconds` measures the gap between them.
For 512-token staggered runs, the corrected two-cycle role overlap was
0.745 of 1.919 block GPU seconds (39%), with just 0.021 seconds in the
inter-cycle gap. The same-cycle reference overlapped 0.687 of 1.893 seconds
(36%). Moving work earlier did not create much extra overlap; the remaining
cost is target-model work and shared-GPU resource competition, which CUDA
event intersections cannot partition into SM versus memory-bandwidth stalls.

Run directories under `results/`: `q1_tree_block_ready_gate_gpu9_20260926`,
`q1_block_prepare_ahead_gpu9_20260926`,
`q1_tree_role_row_limit3_gpu9_20260926`,
`q1_tree_role_row_limit4_gpu9_20260926`,
`q1_tree_role_throttle2_gpu9_20260926`, and
`q1_block_two_cycle_overlap_gpu9_20260926`.

## Aligned q2-root attention trace

With `LOOPSPEC_Q1_ATTN_TRACE=1`, the ordinary q2 per-layer trace is saved in
its own pipeline cycle and compared with the block's q2 trace one cycle later.
Comparing both traces during the block-launch cycle would incorrectly compare
ordinary q3 with block q2.

In `/tmp/loopspec_q1_attn_aligned_core` (64-token arithmetic prompt), the
ordinary and block q2 root have identical recurrent core hidden input,
normalized input to the first attention, and first attention Q. Their KV
prefix indices and layer-0 K/V writes also match. The first nonzero difference
is the layer-0 attention output (max absolute error 0.001953125); the largest
per-layer attention-output error is 0.046875 across 24 layers. Completed
stage-1 hidden differs by up to 0.1640625 over the request. This localizes
the first measured divergence to attention computation: ordinary q2 uses
SGLang DECODE; block q2 uses TARGET_VERIFY/extend. It does not identify the
specific kernel arithmetic responsible. Block commit remains disabled.

## Repeated output baseline

Driver: `scripts/benchmark_q1_tree_memory.py`. Native and q1-tree modes use
separate seeded server processes; each round is a fresh request and ECHO
automaton. Exact matches compare completion-text SHA-256 per prompt and round.

| Workload | Native unique hashes | q1-tree unique hashes | Exact pairs | Native tok/s | q1-tree tok/s |
| --- | --- | --- | ---: | ---: | ---: |
| 3 mixed prompts × 3 rounds × 128 tokens | 1, 3, 2 per prompt | 1, 3, 2 per prompt | 4/9 | 136.85 | 108.53 |
| `arithmetic` × 5 rounds × 256 tokens | 1 | 1 | 5/5 | 165.04 | 98.49 |
| `controlled` (3 short arithmetic prompts) × 3 rounds × 128 tokens | 1 per prompt | 1 per prompt | 9/9 | 158.35 | 96.58 |

Reproduce the two repeatable sentinels from `LOOPSPEC`:

```sh
.venv/bin/python scripts/benchmark_q1_tree_memory.py --gpu 6 --port 32382 --rounds 5 --lengths 256 --modes native online32 --tree-depth 2 --prompt-set arithmetic --output /tmp/loopspec_q1_tree_stability_arithmetic
.venv/bin/python scripts/benchmark_q1_tree_memory.py --gpu 6 --port 32387 --rounds 3 --lengths 128 --modes native online32 --tree-depth 2 --prompt-set controlled --output /tmp/loopspec_q1_tree_controlled
```

For the 256-token arithmetic sentinel, all ten completions have SHA-256
`1aeb85c1b2f136f6f39fdc1bac7269ac0977de478689603b392c41478f2ebdc4`.
Each q1-tree request made 132 tree calls and accepted 242 q1 rows, but both
modes used 264 pipeline cycles. Across the nine controlled 128-token requests,
q1 tree made 562 calls and accepted 1009 rows; pipeline cycles were 1257 vs
1255 native.

The mixed workload is not a stable exact-text oracle: native itself changed
between rounds on two prompts. At 256 tokens the longer word-problem prompt
also varied (2 native hashes, 3 q1-tree hashes, 0/3 paired matches;
`/tmp/loopspec_q1_tree_stability_suite`). Zero-initializing q1-tree private
`indptr` buffers did not remove this variation. These results establish
repeatable regression sentinels, not universal bit-exact losslessness.

## Throughput retest after diagnostic and indptr changes

`/tmp/loopspec_tps_after_attention_fix` used GPU 6, three controlled prompts,
three rounds each, 128 tokens, with attention tracing **disabled**. The modes
ran in separate processes with the same settings.

| Mode | Aggregate decode tok/s | Relative to native | Exact paired text vs native |
| --- | ---: | ---: | ---: |
| Native LoopSpec | 158.67 | 1.00× | 9/9 self-reference |
| q1 tree (`online32`) | 97.14 | 0.61× | 8/9 |
| q1 tree + guarded block probe (`online32block`) | 81.32 | 0.51× | 8/9 |

The q1 tree changed only +0.58% from the earlier controlled baseline's
96.58 tok/s, too small to establish a throughput improvement. Tree and block
probe output match each other in all 9 requests, with 1007 accepted q1 rows
in each mode. Their single native mismatch is the same prompt/round, while
native itself produced two hashes for that prompt. The block probe made 441
prefix launches, committed zero block tokens, and reduced throughput by 16.3%
relative to the q1 tree alone. Only 2.30 of its 6.74 seconds of prefix GPU
work overlapped the ordinary role work according to GPU events. This is a
diagnostic overhead, not a speedup claim.

## Depth-6 apples-to-apples check

The earlier depth-2 throughput comparison should not be compared with the
depth-6 result. A current same-GPU arithmetic run at 32 nodes/depth 6 produced
120.5 and 122.0 tok/s at 256 tokens, and 121.0 and 114.1 tok/s at 512 tokens;
native was about 163 tok/s. Pipeline cycles were 264/264 at 256 tokens and
520/523 at 512 tokens, so the q1 tree itself did not reduce cycle count. This
is consistent with the earlier ~119–121 tok/s result.

At the time of this run, the paired block run could not start at depth 6: CLI
validation required depth 2, the launch path required exactly two accepted
nodes, and block graphs were width 2. The implementation now sizes those
graphs to the configured q1-tree depth and pads shorter accepted paths. This
removes the code-level depth-2 restriction. At the time this paragraph was
written, depth-6 capture had not yet been exercised. The 81 tok/s depth-2 probe
does not measure “depth-6 tree plus block acceptance”. A later depth-6 commit
smoke test is recorded below; broad correctness and performance are still open.

## GPU-6 depth-6 block smoke test (2026-09-24)

Command: `scripts/benchmark_q1_tree_memory.py --gpu 6 --rounds 1 --lengths 64
--modes online32block --tree-depth 6 --prompt-set arithmetic`. CUDA graphs at
width 6 captured successfully for continuation stages 1, 2, and 3. One 64-token
request launched 16 stage-1/2 overlap probes, then ran the final stage in
discard-only mode. The 48 block stage-3 greedy predictions whose corresponding
inputs later reached ordinary final decode matched all 48 ordinary committed
tokens; mismatches: 0. The largest measured stage-1 root hidden difference was
0.09375, so this token-level agreement does not establish tensor/logit parity.
The block committed zero tokens by design. Decode throughput was 71.2 tok/s
for this single short request and is not a fair performance comparison. Full
server log: `/tmp/loopspec_q1_block_depth6_gpu6_20260924/online32block/server.log`.

## Explicit block-commit parity smoke tests (2026-09-24)

The `--echo-q1-block-commit` opt-in uses the full block acceptance/branch-KV
handoff; without it, stage 3 runs only as a discard-only probe. Matched native
and commit-mode runs used the same seed and arithmetic prompt:

| Completion | Native tok/s | Block-commit tok/s | Pipeline cycles | Exact text hash |
| ---: | ---: | ---: | ---: | --- |
| 64 tokens | 149.8 | 68.1 | 72 / 72 | match |
| 256 tokens | 165.8 | 81.9 | 264 / 264 | match |

At 256 tokens the commit run made 56 block calls and committed 168 block tokens
without a runtime fallback. Its largest stage-1 root hidden difference was
0.46875. These are single-prompt smoke checks, not a general correctness
guarantee. Despite matching output hashes, throughput was about half of native
and pipeline cycle count did not decrease. Commit remains opt-in and this path
is not recommended as a speedup yet. Full 64-token and 256-token logs are in
`/tmp/loopspec_q1_block_commit_depth6_gpu6_20260924/online32commit/server.log`
and `/tmp/loopspec_q1_block_commit_depth6_256_gpu6_20260924/online32commit/server.log`.

A three-prompt controlled set at 64 tokens also matched native text hashes on
all 3/3 prompts. Aggregate throughput was 73.0 vs 145.7 tok/s and cycles were
226 vs 226; 36 block calls committed 99 block tokens. The maximum stage-1 root
hidden difference reached 0.5. See
`/tmp/loopspec_q1_block_commit_controlled_gpu6_20260924/online32commit/server.log`.

## Block takeover of matching live lanes (2026-09-25)

The opt-in commit path now parks the block anchor and any live descendant that
matches both the block's token at that completion index and its branch ancestry.
Those lanes are excluded from q1-tree, q2-cache, and ordinary role-graph work
for that cycle. If block verification cannot produce a prefix, the parked lanes
resume at their unchanged stage. Diagnostic/discard-only mode is unchanged.
The generation metrics now include `q1_block_suspended_lanes` so this saved
ordinary work is directly visible.

GPU 6, Ouro-1.4B, 32 tree nodes, depth 6, greedy, three controlled arithmetic
prompts, 64 output tokens each. The first start with default graph capture
failed at decode graph batch size 9 due to CUDA OOM; rerunning both arms with
the same `--cuda-graph-max-bs-decode 8` cap succeeded:

| Mode | Aggregate tok/s | Pipeline cycles | Recurrent rows | Exact outputs vs native |
| --- | ---: | ---: | ---: | ---: |
| Native | 145.1 | 227 | 850 | 3/3 reference |
| q1 tree + block takeover | 80.3 | 228 | 470 | 3/3 |

The three block runs made 36 block calls, accepted 99 block tokens, and
suspended 99 matching live lanes. Thus ordinary recurrent rows fell by 44.7%,
but cycles did not fall and throughput remained about 45% below native. The
block-prefix kernels took 0.52 aggregate GPU seconds, with 0.24 seconds of
event-measured overlap against normal role graphs. q1-tree kernels took 0.45
seconds and had no measured overlap with the role graphs. This confirms that
the lane takeover removes duplicate ordinary work, but does not yet turn the
saved rows into fewer pipeline cycles or a speedup; tree/block GPU work and the
block's synchronization/continuation restart remain material costs. Treat the
3/3 output match as a smoke test, not a general correctness proof.

Run directory: `/tmp/loopspec_q1_block_takeover_gpu6_bs8_20260925`; the
benchmark script accepts `--decode-graph-max-bs` for a matched memory cap.

## Moving q1 work into the role-graph window (2026-09-25)

Event timing showed the q1 tree forward was finishing before ordinary role
graphs were submitted: its `before_role` interval was almost the entire tree
GPU interval. Reordering host planning alone did not fix this. The q1 tree
launch is now split into (1) target tree replay and (2) greedy-path/top-k
selection plus pinned host copies. The second part is queued only after role
graphs are submitted, so both the target replay and selection can use the
otherwise occupied role-graph window. The benchmark summary now exports the
tree `before_role` metric as well as total and overlapped GPU time.

GPU 6, same three controlled arithmetic prompts, 64 output tokens, 32-node
tree/depth 6, matched decode-graph cap 8:

| Mode | Aggregate tok/s | Cycles | Recurrent rows | Tree GPU / overlapped | Block GPU / overlapped | Exact outputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 145.8 | 227 | 837 | — | — | reference |
| q1 tree + block takeover, split selection | 86.4 | 226 | 468 | 0.555 / 0.434 s | 0.527 / 0.268 s | 3/3 |
| q1 tree + block takeover, split q3 continuation too | 85.1 | 227 | 461 | 0.585 / 0.440 s | 0.526 / 0.268 s | 3/3 |

The tree now overlaps about 78% of its event-timed work with ordinary roles,
versus effectively zero before splitting selection. Splitting the block's q3
continuation after role submission did not increase measured block overlap
(0.268 s in both runs) or improve end-to-end throughput; its 86.4 vs 85.1
tok/s difference is within short-run noise. Both variants retain the exact
3/3 output match, but remain around 41% slower than native and do not reduce
pipeline cycles. Thus the tree launch-order bottleneck is improved, while
aggregate speed is still limited by concurrent GPU work and synchronization;
overlap here is event intersection, not proof of beneficial resource sharing.

Runs: `/tmp/loopspec_q1_overlap_splitselect_gpu6_20260925` and
`/tmp/loopspec_q1_overlap_blocksplit_gpu6_20260925`. These are short smoke
tests and do not establish a statistically robust throughput gain.

## Matched overlap isolation and tree-width sweep (2026-09-25)

After verifying GPU 6 was idle, a matched three-round run used the same 3
controlled arithmetic prompts, 64 output tokens, Ouro-1.4B, depth 6, and decode
graph cap 8. The separate width sweep used the same configuration and repeated
all three arms in one server sequence:

| Mode | Aggregate tok/s | Median tok/s | Cycles | Recurrent rows | Tree nodes / accepted | Tree GPU / overlap | Exact hashes vs native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 143.8 | 143.7 | 680 | 2542 | — | — | reference |
| q1 tree, 8 nodes | 113.3 | 123.4 | 680 | 2104 | 1536 / 437 | 1.949 / 1.527 s | 8/9 |
| q1 tree, 16 nodes | 104.6 | 115.9 | 682 | 2109 | 3008 / 438 | 2.393 / 1.486 s | 9/9 |
| q1 tree, 32 nodes | 120.4 | 120.2 | 677 | 2087 | 5760 / 437 | 1.636 / 1.405 s | 9/9 |
| q1 tree + block commit, 32 nodes | 88.2 | 88.7 | 677 | 1405 | 5344 / 392; block accepted 296 | tree 1.626 / 1.293 s; block 1.578 / 0.802 s | 7/9 |

The q1 tree now starts only about 24 ms before the role window in the 32-node
arm; 1.405 of 1.636 tree GPU seconds (86%) intersect ordinary role execution.
That is a substantial overlap improvement, but not a speedup: no arm reduced
pipeline cycles, and 32 nodes still ran 16% below native. The 8/16/32 sweep
also did not show a monotonic relationship between node count, tree GPU time,
and throughput; 32 nodes was fastest in this short run. Keep 32 for now rather
than changing the default based on a smaller, noisy sample.

Block commit reduced recurrent rows further, but was about 27% slower than the
tree-only 32-node arm. Its block work overlapped only 0.802 of 1.578 seconds
(51%), so it is still adding more critical-path/contending work than the saved
ordinary rows are worth. The exact-hash misses (7/9) make this mode unsuitable
to treat as a validated optimization; the hash count is only a smoke-test
signal, not a correctness proof. Tree-only was 9/9 against this run's native
reference, while the 8-node run was 8/9. These results argue to keep block
commit opt-in and focus next on reducing speculative target FLOPs or suppressing
low-value launches, not merely splitting more host submissions.

Run directories: `/tmp/loopspec_q1_overlap_isolation_gpu6_20260925` and
`/tmp/loopspec_q1_tree_width_sweep_gpu6_20260925`.

## Low-yield launch gates (2026-09-25)

Two cheap admission checks now avoid paying for weak speculation. The q1 tree
gate learns an EMA of accepted path length per root-token bin after two
observations; it skips a bin while the mean is below 2, with one periodic probe
every eight skips. Root-token grouping matches ECHO's own token-bin memory;
an initial exact-context key produced zero skips in the controlled workload.
The q1 block gate requires a path of at least `tree_depth - 1` tokens (5 at
depth 6), then uses an EMA of accepted fraction per path length after two
observations. A skipped tree/block returns to the ordinary LoopSpec lane path.
Both are tunable with CLI flags; block commit itself remains opt-in.

GPU 6, Ouro-1.4B, 3 controlled prompts. The short run uses 3 rounds × 64
tokens; the longer run uses 1 round × 256 tokens. Decode graph cap 8 in every
arm. `nogate` disables the corresponding gate for an apples-to-apples check:

| Output length | Mode | Aggregate tok/s | Tree skips / calls | Block short-path skips / launches | Block prefix GPU seconds | Exact hashes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 64 | Native | 146.3 | — | — | — | reference |
| 64 | q1 tree, no yield gate | 119.1 | 0 / 176 | — | — | 8/9 |
| 64 | q1 tree, root-token gate | 122.1 | 24 / 161 | — | — | 9/9 |
| 64 | q1 tree + block, no block gate | 90.6 | 12 / 156 | 0 / 99 | 1.438 s | 9/9 |
| 64 | q1 tree + block gates | 119.3 | 21 / 150 | 102 / 18 | 0.251 s | 9/9 |
| 256 | Native | 162.3 | — | — | — | reference |
| 256 | q1 tree, no yield gate | 133.7 | 0 / 237 | — | — | 2/3 |
| 256 | q1 tree, root-token gate | 138.2 | 46 / 201 | — | — | 3/3 |
| 256 | q1 tree + block, no block gate | 98.5 | 27 / 192 | 0 / 157 | 2.284 s | 3/3 |
| 256 | q1 tree + block gates, min path 4 | 129.9 | 61 / 185 | 94 / 66 | 0.938 s | 3/3 |
| 256 | q1 tree + block gates, min path 5 | 135.0 | 47 / 184 | 112 / 48 | 0.683 s | 2/3 |

The tree gate removed 8–15% of tree graph work and improved throughput by
about 2.5–3.4% in these runs; this is useful but still small and may be within
run variance. The block path-length gate had the larger effect: at 256 tokens
it cut block launches by 58% and block-prefix GPU time by 59%, raising speed
from 98.5 to 129.9 tok/s. A follow-up depth-6 sweep raised the minimum block
path from 4 to 5 tokens: 48 launches instead of the default-4 run's 66, 0.683
seconds of block-prefix GPU work, and 135.0 tok/s versus 129.9. It remains
slightly below the tree-only arm at about 137–138 tok/s, so block commit still
does not earn its default-off status change.

The 64-token and initial 256-token comparison used min path 4; the follow-up
five-token setting is now the depth-6 default. The gated arms mostly matched
native hashes in these short runs, but that is not a
correctness proof; earlier repeated native prompts also showed occasional hash
variation. Keep the probe/smoke-test label and validate token-level parity
before treating block commit as production-safe. Run directories:
`/tmp/loopspec_q1_low_yield_gates_gpu6_20260925`,
`/tmp/loopspec_q1_low_yield_rootgate_gpu6_20260925`,
`/tmp/loopspec_q1_low_yield_gates_256_gpu6_20260925`, and
`/tmp/loopspec_q1_block_min5_gpu6_20260925`.

## Fresh role-overlap and synchronization breakdown (2026-09-25)

GPU 6, Ouro-1.4B, three controlled arithmetic prompts × three rounds, 256
generated tokens per request, depth 6, 32-node q1 tree, matched decode graph
cap 8. The three modes were run in one sequence. Event timing splits q1-tree
GPU time into model replay and path/top-k selection, and partitions tree/block
work into before-role, intersecting-role, and after-role intervals. Host timing
separates decision-read event synchronization from CPU work after the sync.

| Mode | Aggregate tok/s | Pipeline cycles | Recurrent rows | q1 tree GPU / overlap / after-role | Block GPU / overlap / after-role | Decision sync wait | Exact hashes vs native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native LoopSpec | 163.1 | 2,404 | 9,436 | — | — | 12.66 s | reference |
| q1 tree | 138.4 | 2,408 | 7,422 | 5.51 / 4.96 / 0.47 s | — | 13.72 s | 8/9 |
| q1 tree + block commit | 136.2 | 2,085 | 5,579 | 5.25 / 4.58 / 0.59 s | 1.82 / 0.87 / 0.91 s | 11.83 s | 7/9 |

The q1 tree runs 603 target-verify calls over the nine requests: 19,296 graph
rows for 2,024 accepted q1 tokens, or about 9.5 target rows per accepted token.
The tree model replay accounts for 5.41 GPU seconds; greedy path/top-k selection
is only 0.10 seconds. About 90% of tree GPU event time intersects the ordinary
role window, and only 0.55 seconds total lies outside it. This rules out a large
uncovered tree tail as the main slowdown, but event intersection is not free
parallelism: both streams still contend for the same GPU compute and memory
bandwidth.

The decisive structural result is that q1-tree-only has essentially the same
pipeline cycle count as native (2,408 vs 2,404), despite replacing about 2,000
ordinary recurrent rows with cached q1 results. Tokens still traverse the
wavefront one completion index at a time, so tree acceptance reduces some role
work but does not raise the pipeline's committed-token cadence. The 32-wide
target replay adds substantial speculative work without removing cycles.

Block commit does reduce cycles by about 13% versus native and recurrent rows by
41%, but roughly half of its GPU interval ends after ordinary roles (0.91 of
1.82 seconds), with 0.90 seconds of host synchronization wait. Its throughput
is still slightly below tree-only in this run, and the 7/9 exact-output hash
match is not a correctness guarantee. Keep block commit opt-in.

Decision-read synchronization accumulated 12.66–13.72 seconds across the nine
requests, while CPU-side processing after the event sync was only 0.032–0.036
seconds. Thus the read path is a GPU-completion barrier, not a Python automaton
hotspot; the tree's extra GPU work lengthens that barrier and contends with role
graphs. These wait totals are accumulated per-call timings, not additional time
to add on top of decode wall time. Nsight Systems (`nsys`) is not installed in
this environment, so the overlap attribution uses CUDA event intervals rather
than a kernel-level profiler timeline.

Run directory: `/tmp/loopspec_q1_latency_syncsplit_gpu6_20260925`.

## Adaptive target rows and gated depth-6 block commit (2026-09-25)

GPU 6, Ouro-1.4B, three controlled arithmetic prompts × 256 generated tokens,
one round unless noted. The benchmark separates candidate-tree nodes from
actual TARGET_VERIFY graph rows (`q1_tree_nodes` / `q1_tree_target_rows`).
The tree graph executes every captured row, including padding; for the tested
trees these counts were equal.

### Fixed and mixed q1 graph widths

| Mode | Target rows | Block calls | Pipeline cycles | Aggregate tok/s | Exact text matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native | 0 | 0 | 803 | 160.0 | reference |
| Fixed tree width 8 | 2,128 | 0 | 803 | 136.7 | 3/3 |
| Fixed tree width 16 | 3,568 | 0 | 802 | 136.8 | 3/3 |
| Fixed tree width 32 | 6,400 | 0 | 802 | 136.9 | 3/3 |
| Adaptive 8/16/32 | 3,128 | 0 | 801 | 137.2 | 2/3 |
| Adaptive 8/16/32 + block commit | 2,912 | 19 | 750 | 135.8 | 2/3 |

Fixed narrow graphs reduce the number of rows but not cycles or tok/s; their
smaller GEMMs are less GPU-efficient. The adaptive controller cut graph rows
by roughly 53%, but did not improve throughput and was not text-identical in
repeated tests (4/6 for one two-round run; another 2/3 run). Fixed 8/16/32 were
9/9 on one controlled sweep. Isolating adaptive widths into separate CUDA
graph pools did not remove the mismatch and reduced measured throughput, so
the implementation uses one shared graph pool again. Keep
`--echo-q1-tree-adaptive-budget` explicitly experimental; do not use it for an
exact reproduction until the mixed-width discrepancy is understood.

### Low-yield launch gate with fixed width 32

Rather than shrinking the graph shape, keep the efficient 32-row graph and
skip q1-tree launches whose per-root-token mean accepted path is below a
threshold. With depth 6 and block minimum 5, matched sweeps gave:

| q1 tree minimum mean accepted | Target rows | Tree launches | Block calls | Cycles | Aggregate tok/s | Exact text matches |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 (current default) | 5,952 | 186 | 48 | 686 | 104.8 | 3/3 |
| 3 | 5,184–5,280 | 162–165 | 39–42 | 694–702 | 109.5–115.4 | 6/6 across two runs |
| 4 | 4,448 | 139 | 40 | 686–687 | 116.1 | 6/6 across two runs |
| 5 | 3,872 | 121 | 24 | 741 | 57.1 | 2/3 |

Threshold 4 is the best tested compromise: about 25% fewer tree rows than
threshold 2, while block commit still cuts cycles by about 14.5% versus native
(801–802 cycles) and all six outputs matched in two short runs. Aggregate TPS
remained about 16% below native. Threshold 5 suppresses too much useful work;
it loses block opportunities and had a substantial synchronization/timing
regression. Lowering the block minimum from 5 to 4 reduced cycles further to
675 but lowered tok/s and matched only 2/3 outputs, so depth-6 block minimum 5
remains the safe setting to investigate. The best measured command is:

```sh
--echo-q1-tree-nodes 32 --echo-q1-tree-depth 6 \
--echo-q1-tree-min-mean-accepted 4 \
--echo-q1-block-consume --echo-q1-block-min-tokens 5 \
--echo-q1-block-commit
```

The final-stage shadow check matched all 276/276 fixed-width block predictions
and 142/142 adaptive-block shadow predictions in their respective runs; this
is a useful local consistency check, not a proof of whole-generation parity.
The tree-only adaptive mixed-width output mismatch is still unresolved.

Run directories:
`/tmp/loopspec_q1_adaptive_compare_gpu6_20260925`,
`/tmp/loopspec_q1_width_correctness_gpu6_20260925`,
`/tmp/loopspec_q1_shadow_consistency_gpu6_20260925`,
`/tmp/loopspec_q1_gate3_compare_gpu6_20260925`,
`/tmp/loopspec_q1_blockmin4_gpu6_20260925`, and
`/tmp/loopspec_q1_gate5_compare_gpu6_20260925`.

## q2-prefix early-stop row-saving diagnostic (2026-09-26)

GPU 9, Ouro-1.4B, depth-6 q1 tree. `LOOPSPEC_Q1_BLOCK_PREFIX_DIAG=1` captures
q2 logits for the q1 block suffix and compares its accepted prefix with the
block's final-stage accepted prefix. This is diagnostic only: it does not
prune rows or alter committed tokens.

With the normal high-yield gate (tree threshold 4, block minimum 6), 34
controlled-prompt blocks and two mixed-prompt blocks were all fully accepted
at q2 and final. The counterfactual saving was zero. To expose early rejects,
a low-threshold run (tree threshold 2, block minimum 2, block ratio 0) produced
80 blocks over three mixed prompts × 256 tokens:

| Measurement | Result |
| --- | ---: |
| Block widths | 23×2, 42×3, 8×4, 1×5, 6×6 |
| q2 prefix shorter than block | 8 / 80 |
| Final prefix longer than q2 prefix | 0 / 80 |
| Counterfactual q2-guided rows skipped in later two stages | 22 |
| Total later-stage rows in these blocks | 490 |
| Potential saving, later stages only | 4.5% |
| Root q2 mismatch (available from the ordinary pipeline) | 6 / 80 |
| Rows potentially skipped from root-q2 mismatch alone | 18 |

The 22 rows are a ceiling, not measured speedup: discovering the other four
rows requires an additional q2 post-executor/logit calculation for suffix
nodes, which may cost more than the saved recurrent rows. Even root-only
gating saves at most 18 rows (2.7% of the 655 total recurrent rows in these
block executions). In a paired native-vs-block run, output text matched for
only 2/3 mixed prompts. Also, q2-vs-final agreement here is measured against
the block path's final logits, not proof that early stopping preserves the
ordinary target path. Therefore do not enable q2-prefix pruning yet; first
establish block-commit parity and measure the extra logit cost.

Run directories:
`/tmp/loopspec_q2prefix_diag_gpu9_20260926_v2`,
`/tmp/loopspec_q2prefix_diag_gpu9_20260926_mixed`,
`/tmp/loopspec_q2prefix_diag_gpu9_20260926_nogate`, and paired output check
`/tmp/loopspec_q2prefix_diag_gpu9_20260926_paired`.

## q1 tree recurrent-vs-readout profile (2026-09-26)

GPU 9, Ouro-1.4B, three controlled prompts × 256 tokens, one round. The
diagnostic `LOOPSPEC_Q1_TREE_PHASE_PROFILE=1` adds external CUDA-graph timing
events around pre-execution, the recurrent transformer, and post-execution.
Every tree width matched native LoopSpec output on 3/3 prompts. Event markers
slightly perturb execution, so these timings are for phase attribution rather
than a speed claim.

| Tree nodes | Calls | Target rows | Accepted tokens | Recurrent GPU s | Post/readout s | Model total s | Aggregate tok/s | Cycles |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 268 | 2,144 | 665 | 2.081 | 0.084 | 2.194 | 135.8 | 804 |
| 16 | 222 | 3,552 | 663 | 1.901 | 0.064 | 1.990 | 136.8 | 801 |
| 32 | 200 | 6,400 | 674 | 1.720 | 0.055 | 1.795 | 138.6 | 801 |
| Native LoopSpec | — | — | — | — | — | — | 162.7 | 801 |

The recurrent transformer consumes about 95–96% of q1-tree model time; the
readout is only about 3–4%, and path selection is another 0.03–0.08 s. Thus
fusing or shortening the logits head is not the first optimization target.
Shrinking from 32 to 8 nodes cuts target rows by 66%, but also raises tree-call
count from 200 to 268 and does not improve throughput. The 32-row graph is
slightly faster than 8/16 despite doing more total rows, consistent with better
GPU utilization and more accepted tokens per call. All tree widths leave
pipeline cycles essentially unchanged, so the speculative recurrent work is
not repaid by fewer decode cycles.

Next tree-cost experiment should therefore keep the dense 32-row graph and
improve pre-forward admission/coverage: log cheap automaton-tree features and
per-root accepted-per-row yield, then skip whole low-value tree calls. Do not
start with narrower per-call graphs or deeper staged pruning; the former
underfills the GPU and the latter serializes work. The existing root-token
yield gate is the current safe baseline, with only a small measured gain; a
branch-aware usefulness score should be evaluated against it before changing
the tree shape.

Run directory: `/tmp/loopspec_q1_phase_profile_gpu9_20260926`.

## Greedy output-parity diagnosis (2026-09-27)

The mixed-prompt mismatch was not reproduced as a LoopSpec/ECHO wrong-token
commit under deterministic inference. With SGLang defaults, repeated greedy
`native_sglang` requests using identical prompt token IDs diverged at output
token 29 and 16 on two prompts; q1-only LoopSpec repeated identically. A
teacher-forced one-step request on the exact prefix returned the same next token
from native SGLang and LoopSpec. Disabling decode CUDA graphs did not move or
remove the default-mode divergence. This points to batch-variant numeric
behavior in the baseline's low-precision decode path, rather than q2 or ECHO
branch selection; the precise nondeterministic kernel is not yet isolated.

With `--enable-deterministic-inference`, both standard SGLang and LoopSpec were
repeat-stable (6/6 outputs each over two rounds), and all three modes
(`native_sglang`, q1+q2 LoopSpec, `online16commit`) matched token-for-token on
three 128-token mixed prompts. The 128-token fusion run exercised five q1-tree
calls / 15 accepted tree nodes but no block commit because no path reached the
five-token block minimum.

A 512-token repetitive-prompt regression then exercised the actual block path:
the fused mode made 43 block commits, accepted 250 block tokens, promoted 42
bonus successors, and used 319 pipeline cycles versus LoopSpec's 527. Raw
output IDs matched both LoopSpec and standard SGLang for all 512 tokens. The
single-prompt deterministic throughput figures (40.0 tok/s LoopSpec,
47.6 tok/s fusion) are diagnostic only, not a benchmark claim: deterministic
inference switches SGLang to its PyTorch sampling backend.

Run directories: `results/deterministic_repeat_gpu3_20260927/`,
`results/deterministic_fusion_parity_gpu3_20260927/`, and
`results/deterministic_repetitive_512_parity_gpu3_20260927/`. Use
`--deterministic-inference --save-output-ids` for future correctness comparisons;
leave deterministic inference off for throughput measurements unless the
matched reference also uses it. The benchmark now reports exact token-ID
matches separately from decoded-text matches.

## Block-tail stream experiment (2026-09-27)

Two scheduling experiments were tested with the same deterministic 512-token
repetitive prompt, 16-node q1 tree, depth 6, gate 3, block minimum 5, history
chain/span 8, and block-bonus q2/wavefront enabled.

First, enqueueing the current block's q4 tail before the next block's q2/q3
prefix did not shorten the exposed wait. Both orderings made 46 block calls,
accepted all 235 candidate rows, and used 338 pipeline cycles. Tail-first was
45.13 tok/s vs 44.79 tok/s prefix-first; block GPU time was 3.671 vs 3.675 s,
and host wait was 1.089 vs 1.090 s. This difference is noise-sized, so the
default queue order remains unchanged.

Second, `LOOPSPEC_Q1_BLOCK_PARALLEL_TAIL=1` captures independent q4 graphs
(with private input/attention buffers) and queues the current block tail on a
separate CUDA stream, allowing it to overlap the next block's q2/q3 prefix.
The 512-token output IDs were exactly equal to the no-replica run (SHA-256
`622195e4cf84af8e7f9554b6ab098c1ea084ab075327b687161cf8463e8026f2`). The
no-replica and parallel-tail runs both made 46 full block accepts and used 338
cycles; throughput was 45.27 vs 44.93 tok/s, block GPU time 3.676 vs 3.686 s,
and host wait 1.092 vs 1.097 s. A separate 256-token telemetry run confirmed
all 14 launched block tails used the parallel replica. There is no measured
speedup so far; the replica path remains opt-in, not the default. The result
suggests the overlap is GPU-resource-limited or simply too small to reduce
critical-path time at this batch/width, rather than blocked by capture-buffer
aliasing.

Run directories: `results/block_tail_first_512_gpu3_20260927/`,
`results/block_prefix_first_512_control_gpu3_20260927/`,
`results/block_parallel_tail_control_gpu8_20260927/`,
`results/block_parallel_tail_on_gpu8_20260927/`, and
`results/block_parallel_tail_telemetry_gpu8_20260927/`.

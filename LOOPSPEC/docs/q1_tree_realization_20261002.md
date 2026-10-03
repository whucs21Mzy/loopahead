# Improving realized block length and coverage per q1 tree call

## Loss decomposition

The matched five-prompt K8 control recovers the previous counts on GPUs5/9:
90 trees,258 locally q1-verified input nodes,78 surviving roots,193 final
tree-input nodes,115 final nonroot nodes and115 extra grouped commits.
Of90 calls,33 locally accept only the root; final lengths are12 zero,32 one,
31 two–three,14 four–seven,1 at least eight. Ancestor loss is12 calls and
suffix loss13. Therefore short local paths, not just ancestor rejection,
are a principal limit on per-call savings. Long depth14 alone is not evidence
of a long accepted/realized block.

Tree ledger final lengths include the input root; they are not counts of newly
predicted tokens. The nonroot metric removes the root per cohort. Attribution
is full-context matching, not physical-task provenance; overlapping cohorts
could double-count coverage. The independent per-cycle commit ledger provides
actual grouped-token and cycle-saving evidence.

## Changes (all opt-in)

### 1. Fresh q1 path gets first claim on the fixed GPU budget

`LOOPSPEC_Q1_TREE_Q1_PRIORITY=1` requires a spine/chain layout. Previously the
historical tree got first claim on nodes. A long historical branch could fill
the budget even when a context-keyed q1 row chose another token, leaving no
space to build that new chain. The new builder constructs a bounded CPU-only
union (budget + depth), then selects the q1-led spine before shallow fallback
nodes, and prunes before GPU metadata or target execution. It does not delete
the automaton's history and never enlarges the GPU's16-node budget. Full
ancestor closure and depth caps are maintained.

Tests include a full6-node stale history budget: the same q1 predictions
accept1 input in the old tree and5 in the reallocated tree, with6 GPU nodes
in both, one historical alternative retained. This is a controlled CPU
counterexample, not a model-speed claim. New counters record historical nodes
evicted from this draft and q1-priority overrides.

The CPU union can perform more lookups; host construction time is measured
alongside target model time. This changes candidate selection only, not q1
projection, attention, KV writes or final authorization.

### 2. Stable suffix fallback for missing contextual q1 rows

`LOOPSPEC_Q1_TREE_SUFFIX_BACKOFF=2`,
`LOOPSPEC_Q1_TREE_SUFFIX_SUPPORT=2`: exact branch-overlay/committed contexts
retain precedence. Only if neither exact row exists can the memory use a
shorter suffix. Fallback rows are learned **only when the input lane reaches
final commit**, from its q1 top-k, never from q2/final logits or rejected
speculation. Consecutive agreeing q1 top1 rows under different exact contexts
provide support; contradiction resets support and is counted. The newest
top-k row is kept. Both caches are bounded by4096 entries. This is a heuristic
draft proposal and must still pass q1 and final verification.

Default fallback length0 leaves the previous memory behavior unchanged.
History-only or static-memory arms cannot learn fallback logits. Delayed
overlay visibility is not bypassed. Peek lookups do not increment hit/lead
statistics or alter caches.

### 3. Expand coverage only with a predicted minimum q1 chain

`LOOPSPEC_Q1_TREE_LOGIT_ONLY_MIN_PATH=3` or4 admits an otherwise unsupported
historical prefix only if existing q1 rows predict that many input nodes
(root included). It performs CPU cache lookups, no extra model forward or
GPU readback. Warmup, yield, ancestor and parent-survival gates remain active.
It never assumes this chain is verified, promotes speculative rows, or changes
the final target. Short candidates remain on ordinary LoopSpec.

The minimum is a proposal-length screen, not the ultimate acceptance length or
a profitability guarantee. Extra tree calls can still outweigh additional
coverage; measure actual wall time before promoting this gate.

## Verification and experiment

CPU suite424 passed,42 skipped,32 subtests passed with all GPUs hidden.
Tests cover node budgets1/2/4/8/16, causal ancestor closure, fallback conflict
reset, exact/overlay precedence, delayed visibility, non-mutating admission
peeks, minimum-path admission and ancestor-gate rejection.

Directory: `results/q1_realization_gpu59_20261002`.
Frozen source archive SHA256:
`3e2eadfe61d46a86cf57ee59423be9e1c4d84faec523e70017baf51cef4249c3`.
GPU8 is occupied by an unrelated process; it is not used or disturbed.

Each card has fresh same-GPU LoopSpec and previous-best fusion controls.
S32/K8, q2 after16, q1-only updates, tree16/depth14/spine reserve2/gate2,
warmup32, normal EOS, cap384, five mixed/arithmetic prompts, one screening
round. GPU5 isolates priority, suffix-only, and their combination. GPU9
replicates the combination, then isolates coverage minimum3 vs4.
Output IDs, text, finish reasons and complete request metrics are preserved.
Any parity-failing or incomplete arm is ineligible. This is not a full
benchmark, a matched HF timing, or proof of model answer accuracy.

`scripts/summarize_tree_survival.py` checks per-request cohort/histogram
conservation and `commit_group_cycles + extra_tokens == decode_tokens`.
Reports include local/final length histograms, final nonroot inputs/call,
chains of at least3 final inputs/call, attributed coverage, actual grouped
commits, target-row/model-time costs and same-card throughput.

## Completed screening: coverage alone is not enough

All below use official chat, normal EOS, exact output-ID parity against a
fresh same-card K8 LoopSpec control. Five-prompt screening is not a complete
accuracy benchmark or a statistically established speedup. Counts replicated
on GPUs5/9 where replicated arms are present.

| Five-prompt arm (GPU5) | tok/s | trees | final nonroot inputs/call | actual extra grouped tokens | total cycles |
|---|---:|---:|---:|---:|---:|
| LoopSpec K8 | 18.72 | 0 | — | 0 | 1323 |
| Previous-best fusion | 19.12 | 90 | 1.278 | 115 | 1208 |
| q1-priority fixed budget | 19.15 | 90 | 1.278 | 115 | 1208 |
| Priority + suffix2/support2 | 19.11 | 91 | 1.253 | 114 | 1209 |
| Priority + suffix1/support1 | 19.01 | 101 | 1.158 | 117 | 1206 |
| Suffix1 + predicted path≥3 admission | 17.28 | 346 | 0.607 | 210 | 1113 |

Priority overrides occur, but only4 historical nodes were evicted across the
five prompts and final paths did not improve. Suffix2 coverage minimum3/4
adds three actual grouped tokens on GPU9 (118 vs115), with no throughput
gain. Aggressive token-level coverage raises attributed final-input coverage
from17.6% to43.9%, but calls and uncovered verification costs grow faster.
Attribution coverage is not unique physical-task coverage.

Recent branch-local suffix lookup was separately tested on three prompts:
`results/q1_local_feedback_gpu59_20261002`. The same-card previous-best arm
is19.96 tok/s; committed token rows19.86, local token rows19.86. Expanding
local-row coverage gives18.17 tok/s on GPU9 despite fewer cycles. These
heuristics remain off by default; no q2/final-logit update was added.

## Native history matcher: a concrete retrieval loss

`results/q1_history_match_gpu59_20261002` isolates failure-link rebuilding
and bounded-tail matching. Neither improves final nonroot count or throughput
in the five model prompts. Native `touch_prefix()` resets failure links to
root, including during context traversal; rebuilding just before a full
scan is therefore insufficient. Chain retrieval can also pick a longest
border that is a leaf and miss a shorter suffix with a continuation.

The minimal finalized patterns `[1,2,3,4]`, `[2,3,5,6]` reproduce the loss:
after one earlier query, querying root5 under `[1,2,3,5]` can yield only
`[5]`, while a direct exact walk through the known `[2,3]` prefix restores
`[5,6]`. Tests exercise the native compiled automaton, not a Python mock.

### Exact nonleaf prefix anchoring (experimental)

`LOOPSPEC_Q1_TREE_HISTORY_ANCHOR=1` selects
`AnchoredQ1HistoryMemory`. A bounded4096-entry index holds proper prefixes of
the same finalized n-gram/history-span windows inserted into the native trie.
At lookup, the longest known suffix of the actual lane context is walked
exactly from root; the lane's root token is passed to native retrieval.
Leaves are not indexed. A stale index entry after native LRU eviction falls
back to shorter prefixes and finally legacy retrieval. No speculative q1
paths are inserted into this historical index. All proposals still undergo
the same q1 and full target verification; no hidden/KV/context truncation,
extra GPU graph, graph disabling or weaker commit authorization is involved.

Model-free finalized-sequence replay,198 identical eligible queries:

| Matcher | Root-only queries | Candidate nodes | Matching nonroot inputs |
|---|---:|---:|---:|
| Legacy | 63 | 836 | 175 |
| Exact nonleaf prefix anchor | 0 | 886 | 242 |

The38.3% replay increase is **not q1 acceptance, model speed, or cycles
saved**. GPU confirmation is separately preserved under
`results/q1_history_anchor_gpu59_20261002`, with same-card LoopSpec,
previous-best fusion, anchored q1-update and anchored n-gram-only controls.
All tree budgets, target loops, root/ancestor policies and graph settings
are fixed. Arm order is reversed on GPU9. This separates historical matcher
quality from q1-logit contribution instead of assuming the paper story.

Latest CPU suite:432 passed,42 skipped,32 subtests passed with all GPUs hidden.
The anchor run's runtime/source snapshot SHA256 is
`d8ce3790ea633cc48cd7067036e070b4429878471696f38969a2bd12ef88de23`.
The archived document predates these result notes; the source digest in the
run manifest independently guards serving code throughout the experiment.

## Anchor GPU confirmation: completed, no block-length breakthrough

Both workers returned0. Each arm completed five natural-EOS requests and
every fusion output ID exactly matched its same-GPU LoopSpec control.
The table averages tok/s over GPUs5/9; counts are identical on the two cards,
and shown **per card**, not summed.

| Arm | tok/s | trees | q1 input length/call | final input length/call (root included) | final nonroot inputs/call | extra grouped tokens | cycles |
|---|---:|---:|---:|---:|---:|---:|---:|
| LoopSpec K8 | 18.66 | 0 | — | — | — | 0 | 1323 |
| Previous-best fusion | 18.90 | 90 | 2.867 | 2.144 | 1.278 | 115 | 1208 |
| Anchor + q1 updates | 19.04 | 90 | 2.889 | 2.144 | 1.278 | 115 | 1208 |
| Anchor + n-gram only | 18.84 | 99 | 2.475 | 1.909 | 1.061 | 105 | 1218 |

Anchor+q1 is about0.7% faster than the previous-best arm in this single
screening round, but **final length, extra grouped commits and cycles are
unchanged**. This is not evidence that the requested per-call block yield
has improved, nor a statistically established acceleration. The larger
model-free replay recovery largely does not translate into model-verified
paths in the already q1-refilled tree. Root-only local calls fall only33→31.
Attributed final-input coverage remains193/1099=17.56%.

Keeping q1 updates versus anchored n-gram-only raises final nonroot/call
1.061→1.278 (20.5%), grouped extras105→115 (9.5%), and reduces cycles
1218→1208. Throughput gain is only about1.1%. This is modest support for
q1-driven draft quality, **not** the desired n-fold pipeline acceleration.
No additional q2/final top-k rows are involved.

All these arms use the existing ordinary causal multi-token wavefront;
separate private target-block calls are0. Thus this experiment must not be
presented as proof that the expensive private block verification path is
fixed. CUDA Graph and all32 Raven target loops remain enabled.

All new heuristic flags stay default-off. The next quality hypothesis should
focus on why the correct future context lacks a useful q1 continuation row,
and on routing an already q1-verified tail/bonus into the next tree's reliable
root while preserving final causal authorization. Unconditionally issuing
more trees or deepening historical chains has already failed this screen.

Detailed tables: `results/q1_history_anchor_gpu59_20261002/REPORT.md`.
Per-request output text and IDs: each arm's `online16/requests.json` (control:
`native/requests.json`). Across the four exploratory directories there were
42 arm executions /194 requests; these are repeated small-screening cases,
not194 independent benchmark questions.

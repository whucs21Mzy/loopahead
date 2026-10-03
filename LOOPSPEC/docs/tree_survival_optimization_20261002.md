# q1 tree survival and conversion: reproducible opt-in changes

This experiment preserves corrected Raven S32, ordinary K4 wavefront execution,
full final verification, CUDA graphs, position initial states, row-invariant
small GEMM and single-split attention. Official chat and normal EOS, cap384.
These are small prompt screens, not GSM8K accuracy or independent-HF parity.

## Why local acceptance is not the benefit

A tree may locally verify `(r, a, b)`, but an ancestor's final prediction can
choose another token before `r` becomes part of the committed prefix. All three
cached q1 states then die together. Even surviving roots may lose their suffix.
The relevant denominator is every launched tree, including discarded roots.

`TreeSurvivalLedger` compares full completion contexts with the actual ordered
final commits. It distinguishes:

- root selected into committed prefix;
- ancestor lost before root selection;
- suffix rejected after root selection;
- complete: every cached input node has its own final readout committed;
- censored: the request stops while an otherwise unresolved suffix remains.

`final_nodes` includes the root INPUT node, not a new bonus token. It is not
cycles saved. `final_cache_used_nodes` additionally requires a real cached-q1
consumption callback with the same complete context; this is context-based
accounting, not physical task-ID provenance. Overlapping/recomputed cohorts
should not be interpreted as independent net computational savings.

Diagnostics only inspect CPU decisions/contexts. No extra logits, tensor
`.item()`, GPU event or synchronization is added. The ledger is disabled by
default; an explicit ledger-off/on comparison measures its cost.

## Admission, not authorization

`LOOPSPEC_Q1_TREE_ANCESTOR_GATE`:

- `off`: previous behavior;
- `q2_consistent`: do not launch a new tree if any exact logical ancestor edge
  disagrees with that ancestor's already-completed greedy q2 prediction;
- `q2_confirmed`: additionally require at least one agreeing q2-ready edge when
  the schedule has a q2 endpoint. A schedule without q2 falls back to admission
  without that requirement.

Greedy q2 only stores `second_token` when it differs from q1, so its known
prediction is `second_token` if present, otherwise `first_token`. An endpoint
is ready only when `stage > second_stage` (stage means NEXT iteration). Full
context and adjacent index checks are mandatory. Missing already-retired
ancestors are unknown, not rejection. This works with schedule-derived stages,
not a hardcoded loop count. Sampling plus this heuristic is explicitly rejected.

q2 may disagree with final. This rule only declines speculative tree work; it
never prunes an ordinary branch, commits a token, or publishes speculative KV.
The ordinary wavefront and final fallback remain the correctness boundary.

## Separate execution work from semantic tree size

`LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS=4,8,16` captures additional buckets for a fixed
16-node semantic budget. Replay chooses the smallest bucket covering actual
nodes. The maximum budget must be covered. No candidates are truncated to fit.
Tree shape, depth and updates remain identical. If most trees really contain
16 nodes, bucket capture alone cannot save rows; the report exposes this.

`LOOPSPEC_RAVEN_TREE_SHARED_METADATA=1` creates positions and ancestor mask once
per tree, rather than once per `pre/core/post` role. Each role still separately
passes the exact position/KV-prefix check and keeps its own physical slot and
mapping allocations. The immutable shared tensors remain in pending keepalive
until graph consumption. Role graph staging still copies into its own graph
buffers: this eliminates duplicate construction/H2D, not all metadata copies.

## Reproduction and evidence

Run `scripts/benchmark_tree_survival.py --output <new-owned-results-directory>`
with the project venv. It uses only GPUs5,8,9, local models and offline input
manifests; each card first runs a fresh same-GPU LoopSpec control. All outputs,
IDs and metrics are retained. Existing results are never overwritten.

Run `scripts/summarize_tree_survival.py --root <results-directory>` offline.
It checks cohort conservation and publishes a JSON and Markdown report.

Initial CPU regression: 405 passed, 42 skipped, 32 subtests passed, with every
GPU explicitly hidden. Results and final interpretation are recorded under
`results/tree_survival_gpu589_20261002/REPORT.md` and `survival_report.json`.
All new performance paths remain opt-in pending matched measurement.

## Completed results

24 configurations, 120 requests on GPUs5/8/9, five distinct prompts. All 120
requests stopped naturally; all 90 fusion requests exactly matched their fresh
same-GPU LoopSpec input/output IDs. All 85 enabled-ledger requests passed cohort
conservation checks. CPU regression rerun: 405 passed, 42 skipped, 32 subtests.
Both worker batches exited with code0; GPU5/8/9 were released. These one-round
screens are not an independent full benchmark or a statistical speedup claim.

Matched GPU9 screen (S32/K4, fixed semantic budget16, depth14, gate2):

| configuration | tok/s | cycles/request | tree calls | roots selected | final tree input nodes | ordinary+tree core-row proxy |
|---|---:|---:|---:|---:|---:|---:|
| LoopSpec | 19.097 | 447.8 | 0 | - | - | 77,676 |
| old tree + ledger | 17.978 | 433.6 | 185 | 45 | 116 | 93,332 |
| q2-consistent ancestry gate | 18.630 | 433.4 | 102 | 49 | 121 | 87,384 |
| gate + shared metadata | 18.623 | 433.4 | 102 | 49 | 121 | 87,384 |
| gate + shared + width buckets | 18.631 | 433.4 | 102 | 49 | 121 | 86,232 |

Ancestry gate recovers ~3.6% throughput relative to old fusion on GPU9 and
~3.4% on GPU8, but **still does not outperform LoopSpec**. Local accepted path
length grows only 3.103→3.167; true root survival grows 24.3%→48.0%, and final
input nodes/call 0.627→1.186. Total final inputs116→121 is a much smaller gain
than the per-call ratio: most benefit is avoiding useless calls, not additional
cycle reduction (433.6→433.4).

The detailed GPU5 ungated cohort audit shows90 trees with already-contradictory
q2 ancestors, **zero** surviving roots/final inputs. Among91 q2-corroborated,
noncontradictory trees,43 roots survive and112 input nodes finish final. Four
trees without known q2 evidence contribute two roots/four final inputs. These
conditional observations support admission in this sample, not treating q2 as
final truth. The remaining losses require improved root placement/ancestry
reliability; blindly preserving rejected ancestors would be incorrect.

Shared metadata eliminates five of six constructions per tree. GPU9 gated
host launch time0.258s→0.203s over five requests, but tok/s18.630→18.623: too
small to establish a throughput gain. Width buckets16→13.176 mean padded rows
also leave throughput essentially unchanged. Both are opt-in, no new default.

Separate same-GPU semantic-budget comparisons (all gated+shared):

| GPU | fixed16 control tok/s | alternative | alternative tok/s | cycles/request | calls | mean graph rows | cumulative tree model event seconds |
|---|---:|---|---:|---:|---:|---:|---:|
| 5 | 18.643 | 4 nodes/depth4 | 18.457 | 436.0 | 121 | 4.000 | 5.297 vs control4.585 |
| 8 | 18.422 | 8 nodes/depth6 | 18.311 | 433.8 | 110 | 8.000 | 4.852 vs control4.617 |
| 9 | 18.628 | adaptive8–16/depth14 | 18.476 | 433.6 | 108 | 8.519 | 4.753 vs control4.586 |

Narrower trees run more often. Per-call model event time remains roughly44–45ms
across these screens; fewer rows do not mean proportional elapsed-time saving,
and cumulative tree time rises. These event windows include concurrent GPU
execution/contention, not isolated kernel profiling. They do not by themselves
identify which projection/attention/launch operation dominates. This explains
why choosing budget from row counts or local acceptance alone is insufficient.

Recommended retained prototype: `LOOPSPEC_Q1_TREE_ANCESTOR_GATE=q2_consistent`
with previous fixed16 tree settings. Ledger, bucket widths, and shared staging
remain separate toggles. More restrictive `q2_confirmed` drops two additional
calls but does not show a clear speed benefit and slightly worsens cycles.

Next structural experiment should select roots closer to a corroborated
frontier (for example a q2-born corrected lane), while verifying its complete
context and per-role KV. It should keep q1 verification, full final checking,
and ordinary wavefront overlap. Merely shrinking trees again is not supported
by the current measurements. q2-born root admission is **not implemented here**.

Frozen source archive (no weights/env/results):
`results/tree_survival_gpu589_20261002/source_snapshot.tar.gz`, SHA256
`e9bc1325bc5919330d081b4618418d1fbfc9e59aadd0cc86f13fc87ad949469a`.
The runtime manifest fingerprints all serving Python files. Accounting is
tested here on ordinary final commits with block commits disabled; this is not
an exhaustive physical-provenance ledger for every experimental private/block
publication path.

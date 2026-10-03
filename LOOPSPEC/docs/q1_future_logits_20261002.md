# Future-context q1 readouts and tail bonus continuation

> Correction after the later cache audit: the original GPU runs below used
> mismatched context coordinates when pruning future rows (full prompt versus
> retained lane context). Their timing/output measurements remain historical
> observations, but zero future-cache hits do **not** establish that all useful
> computed rows were absent. The immediate `bonus_present/missing` check is a
> separate observation at tree staging time. The pruning and cached-root
> publication fixes and fresh validation are recorded in
> `q1_cache_repair_20261002.md`.

## Two different readouts must not be confused

For a q1-verified chain `[r,a,b]` and bonus `c`, the graph computed q1
readouts at full contexts `P+r`, `P+r+a`, `P+r+a+b`. The last readout predicts
`c`; it is **not** the readout at `P+r+a+b+c`. To know the token after `c`,
the model must have processed the bonus input under that latter full context.
The accepted path's top-k alone cannot supply unseen future logits.

Before this change, tree selection read back top-k only for accepted nodes,
and contextual rows became visible through lane overlays one birth at a time.
Unselected but computed tree nodes lost their readouts. A longer useful
computed suffix therefore could not be queried before its lane was born.

## Implemented low-risk first step

`LOOPSPEC_Q1_TREE_FUTURE_LOGITS=off|accepted|all` (default off):

- `accepted`: immediately stage every accepted node's existing top-k with its
  full input context. No extra GPU operation/readback.
- `all`: replace accepted-row top-k/readback with top-k over real tree rows
  only, then select accepted rows on the CPU. Do not copy vocab logits, padded
  rows, hidden states or unselected KV. This reuses the existing completion
  event and adds no model forward or graph replay.
- A256-row bounded request-local speculative index serves exact full-context
  lookups, before the existing bounded-context overlay/global cache lookup.
  Rows remain provisional. Their original branch can be rejected without
  teaching authoritative n-grams or promoting unselected q1 history.
- Every final commit drops incompatible or consumed full contexts. Identical
  token/ngram suffixes under a different full prefix never match this index.
  Lookups respect the configured overlay visibility delay; admission peeks
  neither record hits nor mutate LRU order.
- `LOOPSPEC_Q1_TREE_FUTURE_MIN_PATH=3` may admit a history-unsupported root
  only if **exact** already-computed future q1 rows predict at least three
  inputs. Warmup, ancestor, parent and yield gates are still enforced. It
  neither asserts final acceptance nor introduces a separate model task.

The tree GPU budget remains16. S32/K8, depth14, reserve2, gate2, ordinary
causal wavefront, root reliability and final authorization remain unchanged.
All algorithms continue using the same SGLang CUDA Graph paths. This does
not claim that every bonus necessarily has a computed future row.

## Diagnostic distinctions

The `q1_tree_coverage_future_*` counters expose:

- accepted/offpath rows staged and actually used;
- exact root row available/missing, predicted chain≥3, and future-only admissions;
- bonus input's own row present/missing after a tree result;
- delayed lookups, rejection pruning and capacity eviction.

Bonus presence checks the complete accepted path **plus bonus input**; it
does not check whether the tail's row predicts the bonus. If the graph stopped
because that bonus child was missing, retaining all existing rows will still
report bonus missing. That is a genuine computation gap, not a cache timing
bug. These counters are separate from actual final grouped commits/cycles.

## Verification / experiment

439 CPU tests passed,42 skipped,32 subtests passed, with all GPUs hidden.
Tests include a clipped path with an already-computed bonus child, absent
bonus-row handling, different-full-prefix rejection, delayed visibility,
nonmutating peeks, cache capacity and final rejection pruning. A controlled
CPU example rebuilds `[5,6,7]` from existing future rows before lane birth;
this is not an inference throughput or acceptance claim.

Fresh same-GPU controls and accepted/all/all+minimum3 arms run on GPUs5/9.
GPU8 was occupied by another process and left untouched; GPU6 is not used.
Five official-chat mixed/arithmetic prompts, normal EOS, cap384, one round
per arm per card. Compare actual output IDs and final nonroot nodes/call,
coverage, grouped extras, total cycles and wall-time throughput. This is a
small mechanism screen, not a complete model-accuracy benchmark.

Directory: `results/q1_future_logits_gpu59_20261002`.
Source archive SHA256:
`9b13d68893d8fad79d6232765f518ad4ceacd7da2e16de272d34a2c4cad34972`.
The runtime digest in its manifest prevents mixed serving-code versions.

## Cache-only GPU result: no conversion gain

Both workers completed50 request executions (five prompts, five arms, two
cards), all natural EOS and exact IDs against same-card controls. Every
fusion arm has90 trees,258 local q1 inputs,193 final tree inputs,115 grouped
extras and1208 cycles per card. The previous-best arm averages19.079 tok/s;
accepted early rows19.040, all rows19.019, all+minimum3 admission19.059.
These differences do not demonstrate acceleration.

Per-card accepted staging records258 rows. All-node staging additionally
records824 offpath rows, but both exact future lookup hits and bonus own-row
presence are **zero**. All90 tree calls end at a genuinely unseen bonus
input, not merely a readout that was saved too late. Future-only admission
adds no calls because the required exact rows are missing. This rejects the
cache-movement-only hypothesis for these prompts, without turning unrelated
prefixes' logits into purportedly exact future rows.

## Real bonus-input q1 computation (separate experimental prototype)

`LOOPSPEC_Q1_TREE_BONUS_PROBE=1` requires Raven parallel q1 and captured
singleton graphs (`LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS=1,16`). After a main tree
accepts at least2 nodes, it computes **one actual bonus input** at the same q1
depth. The main tree's cached hidden/injected states are saved first. The
selected pre/core0..K-1/post KV is already owned and installed; role cursors
temporarily expose the complete selected prefix for the singleton replay,
then restore their logical root lengths. The new bonus slots and hidden
state extend the cached path and are batch-born with it on the ordinary
causal wavefront. Full final verification still determines all commits.

Only one extra input per main tree is computed, subject to reserved lane
capacity and output limit. Root-only trees do not trigger it. There is no
reset of q2/final stages, no guessed grandchild hidden/KV, and no private full
target-block verification. CPU tests check cursor ownership and restoration
for K=1/4/8/16, including launch failure. Latest CPU suite448 passed,42 skipped,
32 subtests passed with GPUs hidden.

**This is separately scheduled work, not free cache reuse:** one extra q1 graph pass,
pre/core/post KV allocations, top-k readback and host completion per probe.
`q1_tree_coverage_bonus_probe_calls/rows/model_seconds/total_seconds` separately
records it. The cached bonus skips its otherwise ordinary stage-zero q1 pass;
the unique input's q1 arithmetic is moved earlier, not executed twice. This
may still increase unbatched GPU traffic, launches and uncovered latency.
Logical main-tree call count remains a cohort count, not total
model forward count. Target rows include the additional singleton row and
accepted paths/ledgers include the bonus input only after it was computed.
Compare final yield, cycles and actual tok/s, not longer local paths alone.

Directory: `results/q1_bonus_probe_gpu59_20261002`.
Three official-chat prompts, normal EOS, cap384 on GPUs5/9. Controls capture
the same1/16 graphs so narrower root-only execution cannot masquerade as a
bonus-probe benefit. Archive SHA256:
`7dfff98cd389224fc45d4e6817c8c1d91101fdfd9f66f3fdd22692f4aef5bcd3`.
Both new mechanisms remain default-off pending correctness and performance
confirmation; the prototype is Raven-only, whereas future draft-row indexing
is model-free.

## Bonus prototype GPU result: real yield/cycle gains, throughput regression

All18 requests completed with natural EOS and exact output IDs on both cards.
Three prompts,604 total decoded tokens per arm per card. Below TPS is the
mean of GPUs5/9; all counts are identical across cards and shown per card.

| Arm | tok/s | main trees + bonus passes | cached q1 input length/main call | final nonroot inputs/main call | final coverage (attributed) | grouped extras | cycles |
|---|---:|---:|---:|---:|---:|---:|---:|
| LoopSpec K8 | 19.26 | 0 | — | — | — | 0 | 706 |
| Matched1/16 capture control | 19.84 | 54+0 | 3.056 | 1.407 | 20.70% | 76 | 630 |
| Real bonus q1 extension, minimum2 | 19.37 | 53+33 | 3.604 | 1.717 | 22.68% | 91 | 615 |

The actual computed bonus states form a causal cached extension: final
nonroot yield/main call improves22.0%, grouped extras19.7%, cycles fall2.38%,
and maximum commit group increases8→9. This proves that a real bonus-input
readout can extend the ordinary grouped wavefront and reduce actual cycles,
unlike moving already-computed logits between caches. It does not eliminate
the next, again unseen bonus input or generate an arbitrarily long chain.

However the33 additional singleton passes consume1.441/1.446 GPU-model
seconds on GPUs5/9 (about43.7ms each). Saving15 baseline cycles is roughly
0.72s using the baseline mean cycle duration, less than the probe cost. The
ordinary+tree core-row proxy also rises29120→29528. TPS therefore falls
about2.37% versus the matched capture control. It is not a speed optimization
and is not enabled by default.

Main-call yield is deliberately labeled: total q1 model passes rise54→86.
Per actual q1 forward, final nonroot attribution is76/54=1.407 in control,
91/86=1.058 in the probe. Claiming improved per-forward tree efficiency from
the longer logical cohort would be misleading. Bonus top-k is genuine and
may promote only upon that input's eventual final commit, never merely upon
scout completion. Separate full target-block calls remain0.

Next performance work should overlap or batch the bonus input's q1 work with
ordinary role execution, and account for the opportunity cost of replacing
the next ordinary tree root. Repeated standalone singleton probes would
increase the current uncovered critical path; more caching cannot remove
the model dependency. Keep this prototype as a correctness/causality baseline
and use `REPORT.md` plus the separately costed probe counters for later A/Bs.

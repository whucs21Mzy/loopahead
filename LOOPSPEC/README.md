# LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers

[Paper](https://arxiv.org/pdf/2609.17184) | [Project Page](https://langq1225.github.io/loopspec/) | [Getting Started](#getting-started) | [Reproducing Benchmarks](#reproducing-benchmarks) | [Inference](#inference)

Accelerate Ouro and Raven inference using the model's own intermediate predictions. LoopSpec drafts upcoming tokens while verifying earlier ones, reusing work across recurrent steps.

- **Use existing checkpoints.** No training or separate draft model required.
- **Keep the target model's behavior.** Supports lossless greedy decoding and sampling.
- **Run through SGLang.** Includes an inference server, a streaming demo, and benchmark scripts.

LoopSpec achieves **up to 6.83× decoding speedup**. See the [paper](https://arxiv.org/pdf/2609.17184) for results and the method.

https://github.com/user-attachments/assets/596fa1bf-07aa-479a-8362-51b1c3d79958

## Getting Started

For this ECHO–LoopSpec fork, use the private repository and follow
[cross-server reproduction](docs/cross_server_reproduction.md). It covers
the pinned environment, separate model downloads, GPU selection, long-output
screening and full output-ID/ownership audits; do not copy an existing `.venv`.

Requires **Linux x86-64, Python 3.11, `uv`, and an NVIDIA GPU** with a compatible CUDA environment. Dependencies are pinned in [pyproject.toml](pyproject.toml) and `uv.lock`.

```bash
git clone https://github.com/kaist-flexml-lab/loopspec.git
cd loopspec
uv sync --locked --no-dev
```

Download the model checkpoints used in the benchmarks:

```bash
uv run --locked --no-dev download.py
```

## Reproducing Benchmarks

The benchmark runner compares baseline and LoopSpec through `lm-evaluation-harness`. It uses **Docker Compose and the NVIDIA Container Toolkit** to build and launch the inference and evaluation containers. The [Dockerfile](Dockerfile) provides the CUDA 13.3 environment.

Choose an experiment, download its models, and update its `gpus` list for your machine (for example, `gpus: [0]`). Remove models or tasks from the YAML to run a smaller comparison.

| Experiment | Tasks |
| --- | --- |
| [Math](experiments/110-speed-math.yaml) | GSM8K, MATH-500 |
| [Thinking models](experiments/111-speed-math-chat.yaml) | GSM8K, MATH-500, AIME 2024/2025; greedy and sampling |
| [Code generation](experiments/112-speed-coding.yaml) | HumanEval+, MBPP+ |
| [General reasoning](experiments/113-speed-general.yaml) | BBH |

Create the shared cache volume once, then launch an experiment:

```bash
docker volume create pipelined-model-cache
uv run --locked --no-dev python benchmark.py run experiments/110-speed-math.yaml
```

Each job saves evaluation outputs, generation traces, and server logs under `results/<model>/<task>/<configuration>/`. Summarize completed runs with:

```bash
uv run --locked --no-dev python benchmark.py report results
```

For comparable latency measurements, keep `max_running_requests: 1` and `num_concurrent: 1`. Baseline accuracy runs are provided separately for [base models](experiments/100-accuracy-base.yaml) and [thinking models](experiments/101-accuracy-thinking.yaml). Prompting and token budgets are configured in [experiments/tasks.yaml](experiments/tasks.yaml).

## Inference

### Raven fusion: ordinary fallback continuation

Compatible greedy Raven **ordinary causal q1-tree** runs now default to
`LOOPSPEC_RAVEN_ORDINARY_REPAIR=top2_critical`, `SPAN=2` and
`LOOPSPEC_RAVEN_ORDINARY_REPAIR_LEAVES=4`. Actual own-context q1 top-2
prewarms bounded alternative inputs in the existing ordinary CUDA batches;
q2/final selection retains their hidden/KV and progress. Ordered final
verification remains mandatory. Plain LoopSpec, Ouro, sampling and private
block paths do not implicitly enable this policy. Set the flag to `off` for
a matched ablation; explicitly enabling it on an unsupported path fails.

The selective default uses `LOOPSPEC_RAVEN_ORDINARY_REPAIR_MIN_GAIN=0.025`
when q2 is present, or `0.10` with no q2. These measured defaults can all be
overridden explicitly. A one-row budget automatically defaults to `SPAN=1`.
Explicit `REPAIR=top2` retains the old `SPAN=1`, four-row policy. Its experimental
`SPAN=2` reserves part of the same dormant-row budget for a narrow successor
from each alternative's **actual q1 readout**, not an automaton guess. It is
not a proven speedup or a bypass of parent final verification. Compare
different second proposal depths with
`scripts/benchmark_ordinary_fallback.py --q2-depth 0|16|24`; every job retains
fresh same-card controls, normal EOS, full output IDs and row/core counters.

The default `LOOPSPEC_RAVEN_ORDINARY_REPAIR=top2_critical` with `SPAN=2`
shares the same four dormant rows dynamically, without reserving tail slots.
It uses existing q1/q2 readouts and ordered FINAL statistics to estimate
full-path survival, checks existing exact-context successors, and requires
at least one predicted `K`-cycle lead. Deferred candidates may be reconsidered
after real ancestor progress; no stage or KV state is guessed. The risk
estimates are smoothed scheduling heuristics, not calibrated probabilities.
`LOOPSPEC_RAVEN_ORDINARY_REPAIR_MIN_GAIN` is the minimum expected saved
logical cycles, not a GPU-time guarantee. The scope remains greedy Raven
causal q1 trees only. Compare explicit legacy and selective policies using
`scripts/benchmark_ordinary_prewarm.py --q2-depth 0|16|24`.

The experimental `REPAIR=block_critical` competes correction heads and real
readout continuations in the same four-row budget. `REPAIR_RANK=2|3` limits
own-context q1 alternatives; `REPAIR_LOSS_WEIGHT=0|1` optionally prioritizes
positions whose correction would discard more already-advanced q1 suffix
rows. These names have the `LOOPSPEC_RAVEN_ORDINARY_` prefix. Loss is a row-
iteration scheduling proxy, not GPU latency. Every input still executes its
ordinary roles and ordered FINAL; matching token, absolute index, full prefix
and role KV remain mandatory. No independent verifier or larger attention
tree is introduced. `scripts/benchmark_ordinary_block_repair.py` isolates
loss weighting, rank-3 coverage and narrow span-3. Rejection metrics record
discarded work and selected-continuation wait; waits can overlap and must not
be added as GPU time. The experimental policy is not enabled by default.

With q2 enabled, `LOOPSPEC_RAVEN_ORDINARY_REPAIR_CONTINUATION=keep|cached`
can test exact-context continuation of selected repairs. The measured
S32/K8/q2=24 critical `SPAN>=2` configuration defaults to `keep`; other
schedules (including q2=16), explicit legacy policies and one-row budgets
retain `off`. Explicit environment overrides always win.
`keep` restores saved q1/q2 readouts after all ordinary-batch results are
available, including already-finished FINAL descendants, without replaying
or resetting them. `cached` also fills existing verified q1 suffixes into
ordinary remaining loops, sharing `ORDINARY_CAUSAL_BIRTHS=6` across roots.
Only uncomputed, non-in-flight exact children can receive cached hidden/KV;
advanced rows are preserved. Ordered FINAL and existing per-role KV checks
remain authoritative. Compare q2=16/24 and off/keep/cached with
`scripts/benchmark_repair_wavefront.py --q2-depth 16|24`, which retains fresh
same-card controls, normal EOS, actual output text and full-ID checks.

`LOOPSPEC_RAVEN_ORDINARY_REPAIR_EARLY_SUCCESSORS=spare|tails` is a separate
q2-on, `top2_critical`, `SPAN>=2` policy. S32/K8/q2=24 defaults to `spare`;
all other schedules retain `off`. `spare`
parks q2-unselected dormant subtrees without discarding hidden/KV or FINAL
fallback, then counts only unparked repairs against the four-row compute
budget. `tails` additionally gives admissible actual-own-q1 continuations
priority over new correction roots. All still require the existing risk and
predicted cycle-lead gate; q2=2K generally leaves no pre-hit tail window.
Parked input storage is separately bounded to twice the active budget (eight
states with four active rows), so this is a compute-versus-storage tradeoff,
not a same-memory experiment. Same-stage descendants cannot consume a parked
producer's unwritten KV. New tails execute ordinary pre/core/post roles in
existing batches, never independent forwards. Compare both ablations with
`scripts/benchmark_early_repair_successors.py --q2-depth 16|24`.

Selective computed-node reuse is an independent, default-off q2=16
experiment: `LOOPSPEC_RAVEN_Q1_SIBLING_REUSE=1`, `SIBLING_SCOPE=repair`,
`SIBLING_CAPACITY=4`, `SIBLING_PER_TREE=1|2` (all flags share the
`LOOPSPEC_RAVEN_Q1_` prefix). It retains only already-computed top-2
correction heads of the selected q1 path. Exact cold ordinary repair inputs
may consume their real q1 hidden, own readout and independently-owned role
KV at birth, then enter normal remaining K graphs. Admission still shares
four dormant rows and requires the existing critical gain/lead gate. A true
tail can be born from that saved own-context readout; nothing skips FINAL.
Cache storage is separate from the active repair budget, and transfer costs
must be included in measured throughput. This does not enlarge the tree or
launch another verifier.
Optional `LOOPSPEC_RAVEN_Q1_SIBLING_CAUSAL=1` permits a checked computed
correction to share its parent's equal-stage ordinary batch. Their exact
full-context causal fork is resolved by the existing role mapping graph;
uncomputed top-2 guesses, lagging/parked ancestors and ordered FINAL remain
guarded. `scripts/benchmark_selective_q1_repair.py` isolates retained-node
reuse, causal promotion and optional `EARLY_SUCCESSORS=spare` storage.
These q2=16 switches remain experimental and default off: the October 4
normal-EOS three-prompt screening reduced 539 to 536 cycles, but the highest
single-run throughput was only 24.08 tok/s and was not a stable >25 tok/s
result. Actual output IDs matched the fresh controls. Local detailed records
and generated text are in `results/raven_q16_computed_20261004_review/`.

First-rejection diagnostics are opt-in via
`LOOPSPEC_RAVEN_Q1_REPAIR_COVERAGE=1` and optionally
`LOOPSPEC_RAVEN_Q1_REPAIR_COVERAGE_RECORDS=1`. The CPU ledger follows each
tree's selected q1 path to its first **ordered canonical FINAL** disagreement,
including the tail bonus. It distinguishes actual q1 top-2 coverage, a
computed tree child, retained state and the selected successor's progress.
Coherent full-prefix checks exclude rejected ancestors; cohort counts can
overlap, whereas canonical rejection and selected-wait counts are separate.
`PipelineLane.index` identifies the predicted completion's index, not the
offset of that lane's input token. This instrumentation adds no model work,
readback or synchronization, but timing confirmation should disable it.

Experimental `LOOPSPEC_RAVEN_Q1_SIBLING_LAYOUT=chain` with
`SIBLING_SCOPE=repair` and `SIBLING_PER_TREE=2` retains the earliest computed
top-2 correction and its **already-computed actual-own-q1 greedy tail**
before a disconnected second head. Both share the existing four-state
retention cap; no guessed tail acquires hidden/KV. Each state transfers only
after the existing full-context and all-role prefix checks, then runs normal
remaining loops and FINAL. Default layout remains `heads`.
`scripts/benchmark_first_rejection_repair.py --diagnostic` isolates heads,
connected state retention and continuation-biased allocation under the same
eight-node tree budget. Without `--diagnostic` it measures actual throughput.
The first three-prompt screen found 25 cohort first rejections, six already
computed correct children and five retained/used corrections. Twelve actual
top-2 corrections were absent from their tree; 17 rejections were tail bonus
disagreements. Ordinary progress was not entirely lost: 23/25 selected
successors were nonzero-stage. Connected retention added one FINAL-used tail
but did not reduce the 536 cycles; continuation-biased tree allocation used
541 cycles. These switches remain default-off, not a demonstrated speedup.
The uninstrumented, reverse-order two-round confirmation measured 19.59
tok/s for same-kernel native LoopSpec, 23.83 for the prior selective control
and 23.62 for connected retention. Both fusion configurations used 536
cycles and 4,288 actual core batches per three-prompt round; connected
retention was 0.88% slower, not a stable improvement. All 33 valid screening
and confirmation requests matched complete output IDs and normal EOS.
Full IDs, first-rejection records and model text are preserved under
`results/raven_q16_first_repair_20261004_review/`.

Boundary repair is a separate, default-off Raven experiment.
`LOOPSPEC_RAVEN_ORDINARY_REPAIR_BOUNDARY=frontier|aligned|both` uses exact
q1 tree root/tail identities, not an oracle for the future first rejection.
`aligned` avoids parking an already-computed correction at owner q2 when
its real completion receipt has kept pace. It requires critical top-2
repair, early parking and retained continuation. Ranked token IDs alone
cannot qualify: successful full-context, all-role hidden/KV transfer is
mandatory. The child and its existing descendants still run normal roles;
only ordered FINAL can authorize their outputs. Same-batch GPU completion
receipts avoid comparing a newly updated parent to a not-yet-updated Python
child. Active repairs remain four, resident parked states eight, sibling
snapshots four; these are compute and storage caps, not equal total memory
to unmodified LoopSpec.

Optional `LOOPSPEC_RAVEN_REPAIR_BOUNDARY_Q2_SUPPORT=2|4` retains only heads
also supported by the owner's actual q2 candidates. It implicitly enables
`LOOPSPEC_RAVEN_REPAIR_Q2_READBACK=1`. Readback-only q2 supplies scheduling
evidence, **not automaton or q1 overlay updates**, and introduces no model
forward. A separate readback-only control measures its reduction/transfer
cost. The October 4 three-prompt diagnostic kept 47 heads with support-2
(versus 59 unfiltered), used one, and pruned 46. That actual correction
reached FINAL at selection rather than stage 16. However, one added grouped
FINAL was offset by one added empty cycle: all retained 536 cycles. The
uninstrumented same-card two-round comparison measured 23.41 tok/s for the
prior selective control, 23.25 for readback only, and 23.38/23.32 for support
2/4. These are not speedups over the prior control and are not defaults.
All 99 requests across the boundary allocation, frontier, alignment and q2
support screens/confirmations matched full reference IDs and normal EOS.
Archived source hashes, work counters, rejection records and generated text
are available in `results/raven_boundary_repair_20261004_review/`.

`LOOPSPEC_Q1_TREE_RESERVE_POLICY=boundary` is another independent opt-in
allocation: keep the protected spine, then place one missing top-2 head per
parent, root first and then an exact-context or deepest remaining boundary.
It neither knows future FINAL nor adds a model query. The initial screen
increased 536 to 544 cycles, so it was not selected. Diagnostics additionally
distinguish a fresh verified top-2 token from the candidate row actually
available before tree construction; ten of the twelve missing corrections
were absent from that prebuild row. This is not proof that every unqueried
automaton entry was empty.

Experimental `LOOPSPEC_RAVEN_REPAIR_BOUNDARY_TAIL=spare|first|chain` offers a
bounded own-q1 successor of an aligned, physically computed head before
FINAL. It relaxes only the heuristic risk prior, never a dependency or
predicted K-cycle-lead gate, and shares the existing row/span caps. `first`
changes admission priority; `spare` keeps gain ordering. It is off by
default, with no claimed speed benefit. `chain` additionally requires
`LOOPSPEC_RAVEN_ORDINARY_REPAIR_SPAN>=3` without increasing the four-row
compute cap. For actual own-q1 descendants of a physically retained aligned
head, it corrects the assumption that a matching q2 on a **dormant** owner
already activated the continuation: dormant owners suppress ordinary child
birth. A normal owner, existing matching child, cold/parked state or missing
role dependency retains its original gate. Each new input starts at zero
unless a separately checked computed state is available. Run
`scripts/benchmark_boundary_tail.py --diagnostic` to inspect the selected
head's actual own q1/q2 and exact-prefix successor stages; omit the switch
for timing. The matched controls and full generated text are retained.
`scripts/benchmark_boundary_chain.py` separately controls a plain span-3
increase and corrected dormant-q2 tail admission. Do not interpret a larger
span or a local FINAL stage as net saved cycles without the work counters.
On the same 343-token code request, aligned support-2 moved the selected
repair from stage 16 to FINAL and its own-q1 successor from 8 to 24, but the
next exact input remained at stage zero. The chain-3 prototype advanced that
next input to stage 16; overall cycles nevertheless increased 311 to 313
because grouped extra FINAL fell by one and empty cycles increased by one.
This is a demonstrated local progress improvement, not a throughput win.
Combining existing connected q1 retention with alignment retained the same
four snapshot states; span-2/3 both used 312 cycles, not an improvement over
311. These rejected settings stay opt-in. Complete output IDs matched in
both screens. First-rejection records also include the chosen head's actual
own-q1 prediction and the tree's computed children under that head, to
separate missing tail coverage from a failed state transfer.
The final computed-child audit found all three FINAL-used cached heads on
that request lacked their actual own-q1 continuation in the tree. For the
correction at completion index 331, the reused head predicted token 44 but
the tree's only child below it was token 295. Connected retention therefore
could not reuse that correct tail: this was missing computed coverage, not
merely a dropped matching cache consumer. The combined audit validated all
118 normal-EOS requests, frozen source archives and state/KV ownership
closures. CPU-masked full regression: 2,251 passed, 302 skipped. The experiments
remain off by default; GPU 3 was released after the screens.

Experimental `LOOPSPEC_Q1_TREE_COMPUTED_ANCHOR=repair` re-expands the live,
q2/FINAL-selected repair wavefront from its **own complete-context q1** row.
The already-computed input keeps its state and current stage; its native
bonus becomes a fresh successor-tree root. Top-k tie order does not select
that edge. Complete context, index, absolute position, state identity and
every materialized q1 role cursor are rechecked at consumption. Checked
sibling promotions now publish their own input row, never fabricated logits
for the uncomputed bonus. All successors still finish ordinary remaining
loops and ordered FINAL. The 343-token normal-EOS code screen matched full
native IDs: 54 anchored calls produced 79 q1 inputs, with 63 eventual FINAL
inputs (17 nonroots). It retained 311 cycles / 2,488 actual core batches,
identical to the prior control: this is not a net speedup. A separate cached
birth control likewise retained 311 cycles. Diagnostics and full outputs
are in `results/raven_repair_anchor_20261004_review/`.

`LOOPSPEC_Q1_TREE_COMPUTED_ANCHOR=repair_early` additionally allows an
already-admitted cold native-bonus tail of a physically computed dormant
head. Both input identity receipts, the head's causal q1 provenance, existing
span/active-row bounds and unparked status are required; no new dormant
admission is invented. A tree verified from this input can hand its real
selected q1 suffix to restored exact-input children. Progressed children are
never replaced, and missing roles or a different token/context fail closed.
Cached continuation shares the ordinary six-row birth budget. There is no
new target verifier, forced q1-only acceptance or enlarged eight-node tree.
The earlier GPU screen applies only to selected mode before this additional
handoff change. Early mode and the new handoff have CPU regression coverage,
but their GPU correctness/performance remain unverified: all authorized
non-6 cards were occupied when the short test was attempted. Both modes are
opt-in; no new default or speed claim. Run
`scripts/benchmark_repair_q1_anchor.py --diagnostic` for ID/coverage/work
screening, and omit `--diagnostic` for a separate timing confirmation.

Start a LoopSpec server on GPU 0:

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked --no-dev python -m sglang_recurrent.server \
  --model models/Ouro-1.4B \
  --host 127.0.0.1 \
  --port 30000 \
  --loopspec --first 1 --second 2
```

Once the server is ready, generate text from another terminal:

```bash
curl http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "text": "The capital of France is",
    "sampling_params": {"temperature": 0, "max_new_tokens": 128}
  }'
```

Set `"temperature": 1.0` and `"top_p": 0.7` in `sampling_params` to use sampling.

### ECHO-style early-bonus retrieval (prototype)

This repository also includes a greedy-only ECHO integration for looped
transformers. At each q1 readout it records the top-k early bonus logits in a
per-request n-gram automaton. The optional chain mode retrieves one continuation
from verified prompt/output history, extends it through early bonus logits,
and carries its unused suffix on the q1 child lane. A chain token is proposed
only when it belongs to q1 top-k and is within the configured logit gap of q1
top-1. q2 remains the native deeper proposal, and the final LoopSpec readout
remains authoritative. Chain mode does not use tree attention or create extra
SGLang lanes. It is separate from sampling, whose proposal distributions
require exact correction.

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked --no-dev python -m sglang_recurrent.server \
  --model models/Ouro-1.4B --loopspec --first 1 --second 2 \
  --echo-ngram 4 --echo-max-breadth 8
```

Add `--echo-chain-depth 4 --echo-chain-logit-gap 1.0` for the single-chain
experiment. Omitting these flags retains the earlier single-token fusion.
For history-chain ablations, `--echo-history-min-support 2` plus
`--echo-history-min-agreement 0.75` requires at least two verified occurrences
of the proposed next token and 75% agreement among all observed successors of
that n-gram. The history chain now ranks next tokens by verified frequency,
breaking ties by recency; q1 bonus-logit extensions remain unchanged. Both
history options default to the permissive values 1 and 0.0.
`--echo-history-logit-gap` and `--echo-bonus-logit-gap` may override the common
gap independently. If history fails the support/agreement filter, retrieval
starts from the cached q1 bonus transition for the same context.
`--echo-chain-branches 2` enables the experimental two-child q1 mode: native
q1 and a distinct ECHO chain head advance as separate batched lanes. They
share one endpoint readback per pipeline cycle, but not attention/KV work.
This mode currently supports at most two q1 children, only for greedy decode.
`run_echo_chain_compare.sh` runs a 20-question GSM8K smoke comparison with
fixed seed and isolated JIT cache; its limited accuracy score is diagnostic,
not a full benchmark.

For new chain runs, each request's server-side `generation_metrics` JSON line
also records `echo_chain_{offered,selected,verified,accepted}_{history,bonus}`.
`history` means the proposed token came from a verified n-gram continuation;
`bonus` means it came from cached q1 top-1 logits. The unsuffixed counters are
totals. `echo_chain_{selected,verified,accepted}_override` counts only chain
tokens different from native q1 argmax. `offered`/`selected` include speculative
lanes that may be pruned; use `accepted / verified` (not `accepted / selected`)
to measure acceptance among proposals that reached final verification. These
diagnostics do not change draft selection and appear only in newly produced logs.
For actual overrides, `echo_chain_override_{selected,verified,accepted,native_would_accept}_{history,bonus}`
breaks the same outcomes down by source. On verified overrides,
`accepted - native_would_accept` is the net change in q1 hits attributable to
the replacement (the native choice is evaluated against the same final token).
In two-child mode, `echo_multi_alternates_{offered,verified,accepted}` and their
`_history`/`_bonus` variants count the additional ECHO child. `pre_rows`,
`recurrent_rows`, and `post_rows` report total pipeline work.

### Bounded native q1 tails (Raven diagnostic)

`LOOPSPEC_Q1_TREE_NATIVE_TAIL_STEPS=1|2` reserves part of the configured
captured-row ceiling for real singleton q1 continuations. With an eight-row
ceiling and captures `1,4,8`, the main tree uses four rows; the additional
inputs use the preceding completed input's **native prediction**, never
top-k tie order or logits borrowed from a different context. Each new input
actually completes its own q1 under the entire owned prefix. Main and tail
hidden/injected/KV states then join the ordinary causal wavefront at K;
existing parents keep their progress and all remaining loops and ordered
FINAL checks are still required. This does not authorize q1-only commits.

This optional prototype currently requires Raven parallel q1, ordinary causal
batching, greedy decoding, width-one capture, `BONUS_OVERLAP=1`,
`BONUS_CORE_GROUP=1`, `BONUS_NODES=1`, `BONUS_MIN_CANDIDATE_PATH=1`, and
`BONUS_CROSS_CYCLE=0` (all names after the first are prefixed
`LOOPSPEC_Q1_TREE_`). It is incompatible with private staircases, target
blocks, tail bridges and ordinary coalesced/patch/two-cycle experiments.
The prefix and progress receipts are parameterized by S/K, but this is not
an Ouro runtime implementation. The default is **off**.

The matched runner fixes the existing eight-row ceiling and capture arenas,
includes both four- and eight-row no-rollout controls and a fresh equally
kernel-optimized LoopSpec control, and charges **every** actual q1 forward:

```bash
.venv/bin/python scripts/benchmark_raven_native_tail.py \
  --root results/raven_native_tail_new --gpu 8 --cap 384 --ids 2,3,6 \
  --rounds 2 --timing-only --require-idle-before-arm
```

Use `q1_tree_coverage_native_wavefront_{births,first_remaining_aligned,final_used,pruned_or_stopped,pending}`
to audit actual consumption and progress, and `q1_total_forward_passes` to
count real model passes. Do not equate the mandatory root of a singleton
forward with a successfully guessed token, or omit its target computation.

The 2026-10-03 same-card GPU9 two-round screen (official chat, normal EOS,
position-indexed diagnostic initializer) found 23.47 tok/s and 1,136 cycles
for the existing eight-row tree, versus 19.14 tok/s and 1,062 cycles for two
native tail inputs. Actual core batches increased from 9,088 to 11,152.
All output IDs matched the fresh LoopSpec reference, and all 324 consumed
native inputs joined their parents at K without a progress rollback. More
continuous submission did **not** offset the extra uncovered q1 work;
leave this prototype off for speed. This screen is not an HF accuracy claim.
See `results/raven_native_tail_gpu9_20261003_v1/native_tail_summary.json`
and `model_outputs.txt` in the same directory for costs and concrete output.

### CPU-only q1 source-context witnesses (experimental)

`LOOPSPEC_Q1_TREE_CONTEXT_WITNESS=shadow|context|mix|repair` retains multiple
already-read q1 rows together with their complete source contexts. Ordinary,
selected-tree, cached and existing bonus readouts share the publisher; this
option does **not** enable a bonus forward or extra device top-k readback.
The default is `off`. It requires greedy q1 trees and existing ordinary q1
updates (`LOOPSPEC_ECHO_UPDATE_LEVELS=q1`).

Exact full-context rows keep priority. For an uncomputed input, the optional
fallback considers only source contexts that are real ancestors of the
queried branch, with matching retained origin and available cycle. It ranks
these by suffix span, recent token/bigram overlap and recency. `context`
uses the best source's row; `mix` reserves alternatives for equally specific
source rows' native top-1 predictions. `repair` preserves the old first two
candidates and uses at most one later slot for a previously absent native
prediction. An ancestor's logits remain
**approximate proposals**, never the new input's own logits or a hidden/KV
receipt. All accepted inputs still complete the ordinary remaining loops
and ordered FINAL checks. No S/K-specific stage shortcut is introduced.

`shadow` returns the existing proposal unchanged. It freezes all candidate
variants before verification and assesses them only if that full input's
real q1 result is subsequently read. These counters are conditional on
reaching verification, not a complete or independent accuracy benchmark.
Memory is bounded to 512 source rows / 24 per last token and 1,024 pending
assessment receipts. Final rejection prunes incompatible branches but keeps
consumed, compatible ancestor rows for later retrieval. Subsequent pruning
checks only the newly committed prefix delta, not every old ancestor's full
context; multi-token commits still validate the complete new segment.

The matched runner fixes the eight-node/depth-six best preset, graph arenas,
gate, warmup and kernel switches and includes a fresh LoopSpec reference:

```bash
.venv/bin/python scripts/benchmark_raven_context_witness.py \
  --root results/raven_context_witness_new --gpu 8 --cap 384 --ids 2,3,6 \
  --rounds 2 --timing-only --require-idle-before-arm
```

`context_witness_summary.json` includes candidate counters, actual core work,
continuous FINAL reuse and shadow/control execution parity. Full model
answers are retained in `model_outputs.txt`. Do not treat more retrieved
candidates or high conditional q1 agreement as demonstrated acceleration.

Initial same-card GPU9 screen (2026-10-03, three chat/EOS prompts, two rounds):
the control ran at 23.42 tok/s, 1,136 cycles and 276 extra continuous FINAL
inputs; `context` gave 22.87 tok/s, 1,144 cycles and 268 extra inputs;
`mix` gave 22.92 tok/s, 1,136 cycles and 276 extra inputs. All output IDs
matched the fresh LoopSpec reference. The matched one-round GPU8 shadow
diagnostic covered 214/364 later-computed native q1 labels versus 208/364 for the unchanged baseline,
but this small retrieval improvement did not yield more physical FINAL
reuse. These initial variants are not a new speed default. Source-frozen
results and actual answers are under
`results/raven_context_witness_gpu9_20261003_v1/` (timing) and the equivalent
`gpu8` directory (diagnostic). The conservative `repair` variant is a
separate follow-up, not part of that first screen.

The follow-up (`results/raven_context_witness_gpu9_20261003_v2/`) extends
the check to eight prompts, two rounds, normal EOS and a 384-token cap.
The fixed eight-node control achieved 22.04 tok/s, 3,068 cycles and 612
extra continuous FINAL inputs; conservative `repair` achieved 21.87 tok/s,
3,074 cycles and 606 extra inputs. Extra FINAL inputs per tree were
0.654 versus 0.652. Both had 610 no-commit cycles. All 48 output sequences
matched their same-prompt/round LoopSpec reference, with no capped requests
or independent bonus/target-block forwards. The original control remains
the performance choice; witness modes remain **off by default**.

Full-context future-input lookup hits were zero in this extended check:
retaining complete *source* identity did not make old ancestor logits the
uncomputed future input's own logits. The diagnostic top-3 coverage gain
did not turn into more physical FINAL reuse. Source archives, per-request
metrics and model answers are retained with the results. These runs use the
position-indexed diagnostic initial-state seed and are not an HF accuracy
benchmark; several arithmetic answers are wrong in the baseline as well.

### Attribute candidates to the first miss on the final surviving path

`LOOPSPEC_Q1_TREE_FRONTIER_LEDGER=1` is an **off-by-default diagnostic** for
`LOOPSPEC_Q1_TREE_CONTEXT_WITNESS=shadow`. It freezes baseline/context/mix/repair
CPU proposal trees before GPU verification, using the identical history,
node/depth budget and allocator parameters. Baseline replay must reproduce
the actual tree. Counterfactual lookups do not update memory, LRU order,
candidate receipts or lookup counters, and do not launch model work. The
initial diagnostic supports greedy main trees without independent bonus,
native-tail or bridge rollouts; no model-specific S/K shortcut is used.

The selected path's first missing q1 child is settled against ordered FINAL
commits using the root's full retained context and absolute input index.
Dead ancestors, an earlier FINAL rejection, a wrong tail bonus, exhausted
depth/budget, EOS and length limits are not credited as repair opportunities.
Even a matching bonus must subsequently be consumed as an input and reach
FINAL. An alternative qualifies only if it preserves all known preceding
q1 edges, allocates the missing token without widening the captured graph,
and that input's q1 row was not already available at launch. Cached FINAL
inputs that its allocation would remove are reported separately as risks.
Cache-use attribution checks the actual supplying tree's branch/index pair
as well as the full input prefix; a same-prefix cohort is not automatically
credited with another tree's physical state reuse.
Unique input positions are deduplicated; opportunities are **not measured
token/cycle savings**, and unseen continuations after the first miss are not
assigned oracle labels.

```bash
.venv/bin/python scripts/benchmark_raven_q1_frontier.py \
  --root results/raven_q1_frontier_new --gpu 8 --cap 384 --ids 2,3,6 \
  --rounds 2 --require-idle-before-arm
```

The runner compares the fixed eight-node/depth-six control, candidate-row
shadowing, and full frontier attribution against a fresh LoopSpec reference.
It checks exact output IDs, cycles and actual model work across shadow arms.
`frontier_summary.json` contains aggregate funnels and parity;
`frontier_cohorts.json` retains frozen trees, candidate ranks/sources, first
miss positions and FINAL outcomes; `model_outputs.txt` contains actual answers.
`--timing-only` disables detailed records but keeps frontier accounting, so
the frontier arm still measures **diagnostic overhead**, not deployment speed.

The 2026-10-04 matched screen (eight prompts, three arms, cap 384, normal EOS)
completed on GPU0/1 after an unrelated job occupied GPU8/9 during a retry.
All 24 output sequences matched the fresh same-card reference; shadow/control
cycles and model work were identical. Of 468 trees, 374 stopped at a missing
q1 candidate. FINAL attribution removed 70 dead-ancestor, 15 earlier-prefix
rejection, 44 wrong-bonus and 3 termination-censored cases, leaving 242 live
frontiers. Of these, 211 were within the first two edges after the root.
At unchanged budgets, context/mix/repair proposed respectively 11/18/9
eligible first-miss inputs, while risking displacement of 23/22/4 existing
cached FINAL inputs. These quantities are not measured net saved cycles.
All nine conservative-repair opportunities were immediately after the root.
The default proposal policy is unchanged; stronger shallow candidate
selection must also protect useful existing continuations. See
`results/raven_q1_frontier_20261004_review/report.json` and `examples.json`
for the source-verified audit, caveats and concrete token-level examples.

### Fixed-budget root graft (experimental)

`LOOPSPEC_Q1_TREE_ROOT_GRAFT=cover|repair|novel` is off by default. It requires
`LOOPSPEC_Q1_TREE_CONTEXT_WITNESS=shadow` and greedy online main trees without
independent bonus/tail/bridge rollouts or frontier replay. First build the
unchanged baseline tree. Then add at most one missing root child, paying for
it by removing the deepest terminal leaf at edge depth >= 3. All existing
depth-one/two edges and internal nodes remain; BFS indices, ancestry masks,
positions and leaf paths are rebuilt. The actual node count and captured
width do not grow, but one deep path may shorten by one input.

`cover` uses only the old root top-k; `repair` can use a compatible ancestor's
already-read native q1 top-1 in a lower-ranked slot. This historical evidence
is an approximate proposal for the new context, **not** that context's own
logits or permission to commit. Exact full-context baseline rows are left
alone. `novel` additionally requires the first missing repair candidate to
be absent from the entire old root row; otherwise keep the baseline tree
intact. It does not skip over a higher-ranked missing old candidate to hunt
for novelty. This separates genuinely new q1 evidence from indiscriminate
old top-k expansion. Ordinary remaining recurrences, joint K core/POST, KV checks and
ordered FINAL commits are unchanged. No extra model forward is introduced.
`LOOPSPEC_Q1_TREE_ROOT_GRAFT_MIN_DEPTH` defaults to 3 (edges, root at zero)
and cannot be lowered below 3.

```bash
.venv/bin/python scripts/benchmark_raven_root_graft.py \
  --root results/raven_root_graft_new --gpu 8 --cap 384 --ids 0,1,2,3 \
  --rounds 2 --heldout --timing-only --require-idle-before-arm \
  --arms tree8_control,witness_shadow,root_cover,root_repair,root_novel
```

The matched Raven S32/K8 experiment keeps the eight-node/depth-six budget,
gate and wavefront settings fixed. It includes a fresh same-card LoopSpec
reference; `--heldout` uses four new prompts independent of the earlier
eight-prompt frontier ledger. Compare shadow/control for memory overhead,
cover/shadow for allocation, and repair/cover for candidate evidence. All
outputs and token IDs are saved. Graft counters distinguish proposals,
q1 selections and physically reused inputs that reach FINAL. Diagnostic
records also identify removed leaves subsequently needed by the surviving
path. These gains/risks alone are not saved cycles: compare total cycles,
actual core batches, and timing-only throughput before enabling the policy.

The first 2026-10-04 root-graft screen completed 80 requests on GPU0/1, all
with exact same-card LoopSpec output IDs and normal EOS. Eight development
prompts gave 1534/1536/1532 cycles for control/cover/repair; four new prompts
(two rounds) gave 1576/1572/1570. Timing-only repair was 23.03 tok/s versus
23.13 for the fixed-tree control: the small cycle reduction did **not** prove
a throughput improvement. Development repair records separated 94 novel
q1 grafts (10 added cached FINAL inputs, one needed donor removed) from 300
old-candidate grafts (five added inputs, nine needed donors removed).
These are cohort-level gains/risks, not net cycle savings. They motivated the
more conservative `novel` gate, selected from development evidence. The
four new prompts are reused in follow-up screening, not a new untouched
test set. Source archives, full answers and the audit are retained under
`results/raven_root_graft_gpu{0,1}_20261004_v1` and
`results/raven_root_graft_20261004_review/report.json`.

The conservative follow-up completed another 48 exact-ID, natural-EOS
requests. On the eight development prompts, `novel` used 91 grafts, realized
nine added cached FINAL inputs and displaced one needed donor; unique extra
FINAL inputs rose 306 -> 312 and cycles fell 1534 -> 1528. Mean q1 acceptance
(including root) rose 1.887 -> 1.901. On the four other prompts (two rounds),
112 grafts realized six added cached FINAL inputs and requested no removed
leaf; unique extra FINAL inputs rose 306 -> 310, cycles fell 1576 -> 1572,
and mean q1 acceptance rose 1.824 -> 1.845. Yet timing-only throughput was
22.86 vs 23.26 tok/s for the unchanged tree. Tree calls increased 500 -> 504
and captured tree rows 3964 -> 3996 in that set. Better local candidates did
not establish an overall speedup; keep the policy experimental/off. Actual
core batches fell 12608 -> 12576, but fewer batches do not guarantee less
row work or lower latency. The row-iteration proxy in reports mixes unpadded
ordinary rows and captured tree rows; it is not physical padded-kernel FLOPs.
See `results/raven_root_novel_20261004_review/report.json` and the full
answers in `results/raven_root_novel_gpu{0,1}_20261004_v1/model_outputs.txt`.

### Raven pipeline-depth controls

`scripts/benchmark_raven_pipeline_depth.py` keeps corrected Huginn/Raven's
total recurrence count at **S=32** and sweeps `--first K` over 1/2/4/8/16:
these mean 32/16/8/4/2 pipeline levels, not different target-model depths.
The second readout stays at absolute recurrence 16 for K1/2/4/8. K16 is a
separate q1-only + FINAL boundary case; it does not have a distinct q2.
Changing K changes the q1 readout's depth as well as the pipeline depth, so
this is a schedule ablation, not an isolated causal effect of level count.

Each invocation includes three fresh, same-card arms: native LoopSpec
scheduling; the same scheduling with shared RMS/adapter and K-step graph
optimizations; and the current causal-wavefront/tree fusion with those
shared optimizations. The fusion keeps eight nodes, depth six, gate two,
warmup 32 and q1 top-k automaton updates. Witness/root grafts, independent
bonus forwards, private target blocks and diagnostic synchronizations are
off. K1 disables only K-step graph grouping (ordinary grouping requires
K>=2), keeping ordinary and regular joint core/POST graphs. Its native
lane bound is 168, so fusion capacity is never the old invalid fixed 64:
the wrapper uses `max(64, native_lane_bound)` for every schedule.

```bash
.venv/bin/python scripts/benchmark_raven_pipeline_depth.py \
  --root results/raven_pipeline_depth_new_K8 --gpu 8 --first 8 \
  --cap 384 --ids 0,1,2,3,4,5,6,7 --rounds 2 --require-idle-before-arm
```

Use an idle GPU other than 6. Official chat, normal EOS, BF16, single-split
attention, position-indexed state seed 0, and memory fraction 0.60 are
shared across the arms. The driver archives source and prompt manifests,
rejects source drift, checks exact output IDs by `(round, prompt_id)` and
request-aligned metrics, and saves `model_outputs.txt/json` and
`pipeline_depth_summary.json`. Failed arms have no speedup ratio and are
excluded from timing conclusions. Acceptance includes the input root;
cohort survival/conversion and committed-input q1/FINAL agreement are not
unconditional q1 accuracy. For every completed request, the audit checks:

`pipeline_cycles = decode_FINAL_tokens - extra_grouped_commits + no_commit_cycles`

The 2026-10-04 review, CSV and all complete model answers are under
`results/raven_pipeline_depth_20261004_review/`. K4/K8 additionally receive
cross-card confirmations on GPU2/3 with reversed arm order. Source archives
are independently verified: serving and shared harness code are identical;
only the benchmark wrapper changed to guard K1 grouping and failed-arm
reporting. These are eight-prompt, two-round schedule screens, not a full
accuracy or long-context benchmark. Output identity does not establish
independent HF reference accuracy.

The complete screen contains 336 exact-ID, natural-EOS requests (five
depths plus two cross-card confirmations, three arms, eight prompts, two
rounds). Rates are total decode tokens / total decode seconds; cycles below
are totals for 16 requests, excluding prefill's first completion token.
Primary same-card results:

| Levels (K) | Original tok/s | Shared-kernel tok/s | Fusion tok/s | Fusion/shared | Cycles: original -> fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 (1) | 5.499 | 5.615 | 5.232 | 0.932x | 33152 -> 33204 |
| 16 (2) | 12.684 | 12.982 | 11.869 | 0.914x | 13894 -> 13876 |
| 8 (4) | 19.166 | 19.554 | 19.230 | 0.983x | 6204 -> 5786 |
| 4 (8) | 18.091 | 18.546 | 21.245 | 1.146x | 3680 -> 3068 |
| 2 (16, q1-only) | 11.652 | 11.898 | 14.414 | 1.211x | 3194 -> 2554 |

Primary GPUs are 0/1/2/3/7 respectively; do not infer a hardware-controlled
global K optimum from absolute cross-GPU rates. K4/K8 were also each run on
both GPU2 and GPU3: K4 fusion/shared ratios were 0.983/0.985; K8 ratios were
1.148/1.146. Native/shared-kernel LoopSpec was faster at K4 on both cards,
while fusion was faster at K8. Against the faster of those two optimized
native settings, fusion K8 gains **1.108-1.121x overall**, 1.147-1.162x on
arithmetic and 1.059-1.069x on mixed. Comparing only identical K would
overstate the advantage over a tuned baseline.

The root-context survival fractions at K1/2/4/8/16 were
9.1/18.6/43.8/81.6/96.3%. Mean local q1 acceptance (including root) was
3.322/2.501/2.123/1.887/1.780, but extra grouped FINAL commits per tree were
only 0.042/0.126/0.372/0.654/0.742. K1's 44 extra grouped commits were offset
by 96 added no-commit cycles; K2's 144 were offset by 126. K4/8/16 added no
no-commit cycles, so their extra grouped commits equalled the saved cycles.
Thus high local acceptance at very early q1 does not demonstrate useful
target-path drafts. K4 saves 6.7% of cycles without a throughput gain; K8
saves 16.6% and decreases actual core batches from 29440 to 24544, with
98.3% of tree calls sharing their core work with ordinary rows. The row-work
proxy still increases and is not physical padded FLOPs. K16 has the largest
relative speedup, not the fastest absolute fusion: its deeper q1 and the
absence of a distinct q2 change the cost/quality tradeoff.

### ECHO q1 block verification (experimental)

For the graph-preserving prototype, use `--echo-ngram 4
--echo-q1-graph-prefetch` with `--loopspec --first 1 --second 2`. ECHO
nominates a one-token lookahead at q1. The existing pre/core/post decode CUDA
graphs evaluate it; only a q1 match seeds the next early chain token. The lane
then continues through LoopSpec's q2/final pipeline. Native q1 argmax is never
overridden, and a prefetched child waits until its parent's KV at the next
recurrence depth is ready. Graph capacity includes one extra lookahead lane.
`generation_metrics` records `q1_graph_prefetch_attempts` and
`q1_graph_prefetch_matches`.

This is **not yet a lossless or faster implementation**. On a 20-prompt GSM8K
smoke test (Ouro-1.4B, greedy, 3-shot, GPU 7), the q1-hit-gated prototype
matched the native LoopSpec token sequence on 16/20 prompts. At one divergent
final readout, the two highest BF16 logits changed from 18.875/18.75 to a
18.75/18.75 tie under the changed batch schedule. The gated version ran at
97.7 decode tok/s versus 137.6 for native LoopSpec on the same GPU and 20
prompts (0.71x throughput); its pipeline cycles rose from 2687 to 3616.
The prototype retains graph and pipeline structurally, but its extra q1 graph
replay has not shown a speedup and bitwise greedy parity is not established.
See `results/echo_q1_graph_gated_gsm8k20_gpu7_20260923/speed_summary.json`.

The older `--echo-q1-block-size` path below remains only as an eager ablation;
it disables decode graphs and does not preserve LoopSpec's overlap.

`--echo-q1-tree-nodes 4 --echo-q1-tree-depth 3` enables an experimental Ouro,
greedy, K=1 q1 tree path. A new q1 child enters the normal LoopSpec wavefront
in its birth cycle. Its ECHO `TARGET_VERIFY` tree runs on a private CUDA stream,
with separate graph inputs, Triton attention scratch, and graph memory pool,
while the other lanes' q2/final role graphs are queued on the main stream.
After target verification, a Triton selector follows the longest greedy ECHO
path on the GPU. The host receives only a pinned-memory compact record
`[accepted_length, accepted_node_indices..., next_token]` plus the accepted
nodes' small top-k lists needed by ECHO's CPU automaton; it no longer reads
all tree-node argmaxes or full logits. Only after both streams have submitted
their work is this record read back. Accepted successor q1 states and KV are
cached and released in their ordinary later birth cycles; no descendant is
advanced to q2 early.
The tree is used only when a verified history n-gram has a continuation;
otherwise q1 uses its ordinary role graph. The implementation does not silently
fall back to eager execution.
For a separate experimental attention path, set
`LOOPSPEC_TREE_DECODE_ATTENTION=1`. It packs each tree/block node's prefix and
ancestor KV into its own list and runs SGLang's ordinary split-KV DECODE
kernel without removing CUDA graphs or pipeline overlap. This is not yet a
lossless production default; see `docs/q1_decode_tree_attention.md` for
matched output and throughput checks.
`--echo-q1-tree-min-history-support N` further requires the current verified
`ngram-1` suffix to have occurred at least N times in the prompt or final
committed output. Speculative q1 branches do not increase this count. The
default is 1 (the original behavior); this is a launch filter, not a change
to token selection. `generation_metrics.q1_tree_skipped_low_support` counts
the launches it suppresses.

Speculative launches are now yield-gated. By default, after two observations
for an ECHO root-token bin, q1-tree launches are suppressed while the EMA of
accepted path length is below 2; one probe is still allowed after every eight
skips so online memory changes can reopen the bin. Set
`--echo-q1-tree-min-mean-accepted 1` to disable that gate. For the separate
q1-block probe, the default minimum path is `tree-depth - 1` (5 tokens at depth
6), and after two observations of a path length its block is suppressed if
the EMA accepted fraction is below 0.75. Override these with
`--echo-q1-block-min-tokens` and
`--echo-q1-block-min-acceptance-ratio`. A gated launch simply stays on the
ordinary lossless LoopSpec path; it does not change token selection.

The q1 tree uses two-tier online memory. Its history trie stores verified
n-grams; q1 top-k rows are now keyed by the trailing context n-gram rather than
just the last token, avoiding cross-context overwrite. Rows from q1-accepted
tree descendants remain in a bounded lane-local overlay so only that surviving
branch can use them before final verification. Final commits promote rows into
the request cache and insert verified n-grams; pruned branches never promote.
History paths keep priority and contextual q1 rows fill remaining unique-node
slots. `generation_metrics` reports staged/promoted rows, contextual refill
nodes, committed-cache/branch-overlay hits, and candidate-versus-accepted node
counts split by history/cache/overlay source. For controlled ablations,
`--echo-q1-tree-static-memory` freezes prompt-seeded history and disables row
promotion, while `--echo-q1-tree-history-only` learns verified n-grams without
top-k rows.

A same-GPU-7, three-prompt, two-round 256/512-token ablation with Ouro-1.4B,
depth 6 and 16 tree nodes found that support threshold 3 improved 512-token
aggregate decode throughput from 134.0 to 141.6 tok/s by reducing q1 tree
calls from 502 to 240 and tree GPU time from 4.72 to 2.29 seconds. Native
LoopSpec was still faster at 149.5 tok/s. Threshold 5 reached 142.9 tok/s
mostly by suppressing the tree, so threshold 3 is the more useful exploratory
setting; neither threshold is a validated default for broader tasks. See
`results/q1_automaton_history_support_{1,3,5}_gpu7_20260926/summary.json`
and `results/q1_automaton_history_native_gpu7_20260926/summary.json`.
At threshold 3, the 512-token 8/16/32-node sweep measured 137.9/141.6/135.3
tok/s respectively; 16 nodes remained the best tested budget. With 16 nodes
and explicit block commit, 512-token cycles fell from 3436 to 3122, but
throughput stayed at 141.1 tok/s because 104 block calls added 2.22 seconds
of measured block-prefix GPU work, only 0.81 seconds of which overlapped the
two-cycle role-graph window. This block-commit path remains experimental and
has no broad output-equivalence guarantee. See
`results/q1_automaton_history_support3_budget_gpu7_20260926/summary.json`
and `results/q1_automaton_history_support3_block_gpu7_20260926/summary.json`.

`--echo-q1-block-bonus-prefetch` is an additional opt-in on top of
`--echo-q1-block-commit`. While the block's final check runs, it sends the
tree's predicted bonus token through an independent q1 lane using the full
verified-tree q1 KV prefix. Only a fully accepted block whose final bonus
matches that token promotes the lane and its q1 successor; all other cases
discard it and use the ordinary continuation. The previous frontier's
deferred KV cleanup retains this new lane until that decision is made.
`generation_metrics` reports attempts, full accepts, token matches, and
promotions. On GPU 7, three matched 512-token greedy prompts produced the
same text as block commit without bonus prefetch, with 54 promotions, 1530
versus 1572 cycles, and 141.8 versus 135.3 aggregate decode tok/s. This is
a narrow experimental comparison, not a general speedup or correctness claim.

For the four-stage greedy Ouro schedule, add both
`--echo-q1-block-bonus-q2-overlap` and
`--echo-q1-block-bonus-wavefront` to carry a staggered continuation across a
full block commit: the bonus lane reaches q2, its q1 child reaches q1, and
their q1/q2 alternatives remain separate branches until final selection.
The bonus q2 and child q1 use one mixed-stage decode batch while the block's
final check runs on its private stream. A rejected block drops both lanes.
The flags are experimental and require the bonus-prefetch/commit flags;
sampling and attention-bearing pre/post roles are not supported by this path.
On the same three GPU-7 512-token prompts, text matched the earlier block
baseline; cycles fell from 1530 to 1505 relative to bonus-q1-only, while
aggregate decode throughput changed from 141.8 to 142.8 tok/s. See
`results/q1_block_bonus_wavefront_batch_fixed_gpu7_20260926/summary.json`.

Further GPU-6 checks show why this is not yet a reliable speedup. On three
512-token prompts, a fresh native LoopSpec run reached 144.8 tok/s, while the
16-node, depth-6 wavefront reached 143.0 tok/s despite reducing cycles from
1743 to 1494. Its 54 bonus q2/child batches spent 0.425 s on GPU, only 0.024 s of
which overlapped the block final stage. An experimental one-cycle-earlier bonus
lane was removed: it diverged near the start of a prompt and did not improve
the stable repetitive prompt (3.05 s versus 3.00 s). Lowering the block path
minimum from five to four, or shrinking the tree from 16 to eight nodes,
also changed that stable prompt's output at character 48, so neither is a
validated fast configuration. Separate native-only runs themselves diverged
on the other two long prompts, so those text hashes cannot establish exact
parity without a more deterministic reference. See the
`results/q1_block_bonus_wavefront_nativecheck_gpu6_20260926/`,
`results/q1_block_native_repeat_gpu6_20260926/`,
`results/q1_block_bonus_wavefront_min4_gpu6_20260926/`, and
`results/q1_block_bonus_wavefront_width8_gpu6_20260926/` directories.

An attempt to defer bonus q2 and its child q1 into the next ordinary mixed
stage batch removed the separate continuation's 0.425 s GPU work, but did not
improve throughput: 141.4 tok/s and 1528 cycles versus 143.0 tok/s and 1494
cycles for the separate batch. Its repetitive prompt changed at character 48.
A q2-only control matched that prompt but fell to 131.3 tok/s and 1602 cycles,
showing that dropping the child wavefront loses too much overlap. These
main-batch variants were removed pending a way to preserve the child lane's
state and pipeline timing exactly. Results are in
`results/q1_block_bonus_mainwavefront_q1rebase_gpu6_20260927/` and
`results/q1_block_bonus_mainwavefront_q2only_gpu6_20260927/`.

An opt-in `--echo-q1-block-bonus-tree-cache` experiment extends the ECHO q1
verification by two accepted nodes: the block-end bonus and its q1 child. The
bonus q2 row joins the ordinary role batch, and the child's KV cursor is now
materialized only after the bonus is actually promoted (allocating it earlier
allowed branch retention to reclaim it). This removed the separate continuation
read wait on the repetitive arithmetic prompt (about 364 ms to 22 ms), but did
not improve end-to-end throughput: the matched 512-token arithmetic run was
121.6 tok/s with the cache versus 176.7 tok/s without it, while tree calls rose
from 55 to 102 and pipeline cycles from 275 to 321. A matched three-prompt
512-token run completed without a cursor crash but matched native output on
0/3 prompts and reached 141.4 versus 151.0 aggregate tok/s (1448 versus 1667
cycles). That mixed run included a small next-tree suppression experiment that
was subsequently removed because it did not reduce tree calls. A final repeat
could not start: GPU 6 had only 4.26 GiB available and the benchmark's
`--mem-fraction-static=0.55` was below SGLang's reported minimum of 0.645.
Treat the mixed result as indicative, not a final-state measurement. Keep this
flag off: reducing the continuation wait is outweighed by extra tree work and
cycle overhead, and exact output parity is not established.
Logs and summaries are under
`results/q1_block_bonus_treecache_gpu6_20260927_r9/`,
`results/q1_block_bonus_treecache_ablation_gpu6_20260927/`, and
`results/q1_block_bonus_treecache_adaptive_mixed_gpu6_20260927/`.

The experimental automaton-content ablation separates the launch gate's
4-token n-gram from its verified history pattern length. Set
`LOOPSPEC_ECHO_Q1_HISTORY_SPAN=8` and
`LOOPSPEC_ECHO_Q1_HISTORY_CHAIN=1` before starting the server to insert both
4-token and 8-token final-verified windows and retrieve frequent history
chains. The longer windows are inserted at final commit only; q1-accepted
branch-local logits remain provisional until then. With support threshold 3,
16 nodes, depth 6 and root-token mean-accept threshold 3, the mixed-prompt
512-token short test increased accepted tokens per tree call from 4.00 to
4.59 while reducing calls from 240 to 210 and tree GPU time from 2.29 to
2.01 seconds. Throughput changed from 141.6 to 142.5 tok/s, a small gain
that needs broader validation. Explicit block commit under the new setting
fell to 137.9 tok/s despite more accepted block tokens; do not enable it for
speed. Rebuilding ECHO failure links every 64 final commits did not improve
acceptance or throughput in this ablation; that experimental switch was not
retained. Doubling the
frequency weight of final-committed long patterns also left the tree structure
unchanged, so it was not retained either. See
`results/q1_automaton_span8_chain_mean3_gpu7_20260926/summary.json` and
`results/q1_automaton_span8_chain_mean3_block_gpu7_20260926/summary.json`.

For 3072-token outputs, the online automaton can accumulate longer useful
chains. With 16 q1 tree nodes and the same span-8 history, raising the q1
chain/block depth from 6 to 10 improved the mixed-prompt throughput and cut
pipeline cycles. In a fresh 20-question GSM8K long-generation comparison,
depth-10 fusion reached 155.4 tok/s versus native LoopSpec's 125.9 tok/s;
18/20 questions were faster. These forced 3K continuations are throughput
tests, not answer-accuracy tests, and only 6/20 raw output sequences matched
native LoopSpec. Keep block commit experimental. The settings, crossover
checks, slower cases, and output-parity diagnosis are in
[docs/q1_long_context_depth_sweep.md](docs/q1_long_context_depth_sweep.md).

On 20 cached GSM8K test questions used as single-question prompts (one
512-token run each, **not** the few-shot accuracy benchmark), native LoopSpec
ran at 143.3 tok/s, the 4-token support-3 tree at 134.4 tok/s, and the
8-token-history chain at 135.3 tok/s. Accepted tokens per tree call rose from
4.23 to 4.65, but tree calls also rose from 731 to 809. Two independently
started native servers produced identical text on all 20 prompts; a server
with the tree configured but zero tree launches also matched native 20/20.
The old and new tree paths matched native text on only 6/20 and 7/20 prompts,
respectively. Thus actual q1-tree execution, not just graph capture or the
server configuration, is implicated in output divergence. These tree paths
remain experimental and must not be described as lossless. See
`results/q1_automaton_gsm8k20_baseline_gpu7_20260926/summary.json`,
`results/q1_automaton_gsm8k20_span8_chain_gpu7_20260926/summary.json`, and
`results/q1_automaton_gsm8k20_tree_disabled_gpu7_20260926/summary.json`.

`--echo-q2-tree-prefetch` is a separate, default-off greedy Ouro experiment.
When q1 accepts multiple nodes, it runs one q2 `TARGET_VERIFY` graph on that
same selected path, caches q2 hidden/KV and logits, and substitutes them at
the descendants' ordinary q2 cycles. It does not add q2 branches or change
final commit timing. On a three-run 512-token arithmetic prompt, it reused
444 q2 rows/request but reduced throughput from 103.2 to 80.4 tok/s; pipeline
cycles stayed at 521. See `results/q2_tree_compare_20260924.md`.

`--echo-q1-block-consume` currently runs a guarded block-overlap probe, not a
faster decoder. Its fixed block graph width follows `--echo-q1-tree-depth`
(for example, width 6 at depth 6); shorter accepted paths are padded. Once a
q1 child reaches the cycle before its parent's final readout, its accepted
path runs through q2/q3 on a private stream and shadow KV branch while the
normal LoopSpec wavefront uses the main stream. An uninitialized private `kv_indptr[0]` previously made its
KV prefix indices zero; the private buffers are now zero-initialized and the
prefix indices match the ordinary path. The root hidden still differs; the
block uses TARGET_VERIFY while the ordinary path uses DECODE (up to 0.453
in a 128-token mixed-prompt probe). A temporary commit trial did not establish
exact output equivalence, so commit is now an explicit opt-in via
`--echo-q1-block-commit`; without it, the original pipeline alone commits
tokens. On GPU 6, a 64-token arithmetic smoke run
successfully captured width-6 graphs for stages 1/2/3; 16 discard-only stage-3
probes produced 48/48 greedy-token matches against the ordinary pipeline.
This is a short token-parity check, not full-logit equality or broad correctness,
and does not enable commit by default. A matched 256-token run with explicit
commit produced identical text hashes to native, but throughput was 81.9 vs
165.8 tok/s and both modes used 264 pipeline cycles; this opens the path for
experiments, not a speedup claim. `q1_block_prefix_calls`, `q1_block_overlap_gpu_seconds`,
`q1_block_root_stage1_max_error`, and `q1_block_root_stage1_nonfinite` measure
the probe. With the commit gate closed, the stage-3 block graph now runs in a
discard-only mode; `q1_block_stage3_compared`,
`q1_block_stage3_token_matches`, and `q1_block_stage3_token_mismatches` compare
its predicted tokens against the ordinary pipeline when the same input token
reaches final. This checks greedy token parity, not full-logit equality.
The aligned q2 per-layer attention trace and repeated q1-tree correctness
baseline are in `docs/q1_attention_tree_baseline.md`. Start with depth 2 to
confirm graph capture, then try depth 6; block commit remains deliberately
disabled until the block output matches ordinary DECODE on the same prompts.

On one Ouro-1.4B, GPU-6, 32-token greedy sanity prompt, the dual-stream version
made 9 tree calls (5 accepted more than the root), reused 16 q1 rows, and ran
at 105.8 decode tok/s over 43 cycles. CUDA-event timing placed 69.2 of the
tree's 71.6 GPU milliseconds inside the concurrent role-graph time windows;
this establishes stream-timeline overlap, not necessarily simultaneous kernel
occupancy. A second 64-token math prompt ran at 99.0 tok/s over 97 cycles.
Native LoopSpec on the same code, prompts, and GPU ran at 128.1 and 118.3
tok/s respectively. Both sample outputs matched native exactly, but broad
correctness and throughput results have **not** been established. An earlier
eager eight-node run diverged by one token, so this remains experimental, not
a lossless release. With the GPU selector, one 32-token prompt matched native
on 20 consecutive repeat requests at about 100--107 decode tok/s, but an
earlier first request on a fresh server differed by one token; a second fresh
server did not reproduce that first-request mismatch. This is not evidence of
bitwise correctness or a net speedup. Keep the flag off for normal benchmarking;
`generation_metrics` reports calls, skipped lookups, cached q1 rows, accepted
lengths, CPU tree submit/join time, and CUDA-event tree/overlap windows.

`--echo-q1-block-size 4` selects a separate greedy-only, single-chain path.
The last final-readout token anchors the chain; verified-history and q1-bonus
n-grams supply up to three following drafts. SGLang causal `EXTEND` evaluates
the whole draft at q1, then the accepted q1 prefix reuses its hidden states
through the remaining recurrent iterations. The final readout verifies that
prefix again and commits only its own matching prefix. Rejected tail KV is
freed before the next block. This path has no tree attention and currently
does not overlap adjacent blocks, so it is a correctness/acceptance prototype,
not an established speedup. It cannot be combined with `--echo-chain-depth`
or sampling. Omit the flag to retain the original LoopSpec pipeline.

```bash
CUDA_VISIBLE_DEVICES=7 .venv/bin/python -m sglang_recurrent.server \
  --model models/Ouro-1.4B --loopspec --first 1 --second 2 \
  --echo-ngram 4 --echo-max-breadth 8 --echo-q1-block-size 4
```

Server `generation_metrics` records `q1_block_calls`, draft/accepted token
counts at q1 and final, rejection counts, and draft source counts. The block
path uses eager `EXTEND`; it does not capture unused decode CUDA graphs. On
installations where TileLang aborts during optional JIT KV-store setup, set
`LOOPSPEC_DISABLE_JIT_KVCACHE=1` to use SGLang's standard KV-store fallback.

### Compare decoding modes

Use the same launch command with the following decoding flags:

| Mode | Flags | Experiment config key |
| --- | --- | --- |
| Autoregressive baseline | Omit all LoopSpec flags | `baseline` |
| LoopSpec, one proposal (Ouro) | `--loopspec --first 1` | `"1"` |
| LoopSpec, two proposals (Ouro) | `--loopspec --first 1 --second 2` | `"1:2"` |
| LoopSpec, two proposals (Raven) | `--loopspec --first 2 --second 8` | `"2:8"` |

First proposal depth must divide the model's total recurrent depth, and a second proposal depth requires to be a multiple of the first proposal depth.

### Interactive demo

The terminal demo streams generated text and reports decoding speed. In [demo/config.yaml](demo/config.yaml), set `active.model` to a downloaded model, `active.config` to a config key above, and `server.gpu` to your GPU index. Then run:

```bash
bash demo/run.sh
```

Enter prompts interactively and use `/quit` to stop. See [demo/README.md](demo/README.md) for one-shot usage and other options.

## Supported Models

Use the original checkpoints below. Local model directories should use the checkpoint name, for example `models/Ouro-1.4B`.

| Model | Checkpoint |
| --- | --- |
| Ouro-1.4B | `ByteDance/Ouro-1.4B` |
| Ouro-2.6B | `ByteDance/Ouro-2.6B` |
| Ouro-1.4B-Thinking | `ByteDance/Ouro-1.4B-Thinking` |
| Ouro-2.6B-Thinking | `ByteDance/Ouro-2.6B-Thinking` |
| Raven-Llama-3.2 | `smcleish/Recurrent-Llama-3.2-train-recurrence-32` |
| Raven-OLMo-2-0425 | `smcleish/Recurrent-OLMo-2-0425-train-recurrence-32` |
| Raven-TinyLlama-3T | `smcleish/Recurrent-TinyLlama-3T-train-recurrence-32` |

To download all seven models:

```bash
uv run --locked --no-dev python download.py
```

## Citation

If you use LoopSpec in your research, please cite:

```bibtex
@misc{cho2026loopspec,
      title={LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers}, 
      author={SangLyul Cho and Langqing Cui and Sehoon Kim and Dongsu Han and Insu Han},
      year={2026},
      eprint={2609.17184},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2609.17184}, 
}
```

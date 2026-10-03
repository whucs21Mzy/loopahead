# LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers

[Paper](https://arxiv.org/pdf/2609.17184) | [Project Page](https://langq1225.github.io/loopspec/) | [Getting Started](#getting-started) | [Reproducing Benchmarks](#reproducing-benchmarks) | [Inference](#inference)

Accelerate Ouro and Raven inference using the model's own intermediate predictions. LoopSpec drafts upcoming tokens while verifying earlier ones, reusing work across recurrent steps.

- **Use existing checkpoints.** No training or separate draft model required.
- **Keep the target model's behavior.** Supports lossless greedy decoding and sampling.
- **Run through SGLang.** Includes an inference server, a streaming demo, and benchmark scripts.

LoopSpec achieves **up to 6.83× decoding speedup**. See the [paper](https://arxiv.org/pdf/2609.17184) for results and the method.

https://github.com/user-attachments/assets/596fa1bf-07aa-479a-8362-51b1c3d79958

## Getting Started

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

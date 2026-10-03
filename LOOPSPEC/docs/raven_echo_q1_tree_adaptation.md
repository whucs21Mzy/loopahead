# Raven support for the ECHO q1 draft tree

Status: an opt-in staged reference path is implemented and has CPU regression
coverage plus a multi-node Huginn-0125 GPU run. It remains a serialized
correctness path, not a fused tree fast path.

## What already generalizes

ECHO's automaton lookup, tree refill, node-budget selection, and tree metadata
(`EchoQ1Tree`) are model-independent. The incompatibility is in target execution
and committing the selected path, not in generating candidate token paths.

## Why the current verifier cannot be enabled for Raven

The existing q1 tree CUDA graph is an Ouro-shaped `pre -> one recurrent pass ->
post` graph. Its target attention/KV is attached to one core timeline, and its
result retains one hidden tensor. This matches Ouro's attention-free pre/post
and q1 at recurrent stage 0.

Raven changes all of those assumptions:

- `pre` has causal attention and creates both `hidden` and `injected` state.
- Each recurrent iteration has its own causal KV timeline; q1 can be after more
  than one iteration (`--first` controls that count).
- The q1 `post` role has causal attention and its own endpoint timeline.
- `PreExecutor` samples a fresh initial hidden state. A tree replay that samples
  a different root state from the ordinary pipeline can produce different q1
  logits, even when token IDs and positions match.
- Ouro's cached nodes carry hidden state and core KV; Raven continuation also
  needs the matching injected state and all role KV.

The Raven path now walks only the greedy route through the model-independent
tree. Each visited node uses ordinary SGLang single-token role graphs, and the
accepted state keeps both hidden and injected rows. Selected pre/core/post KV
slots are transferred to the saved root timeline identity and then
materialized on the corresponding child lanes. Sibling nodes are not
target-evaluated in this reference implementation. Startup logs identify this
mode explicitly so it cannot be mistaken for a captured, parallel tree graph.

This staged path is intentionally serialized and will be much slower than the
Ouro fused tree graph. Its purpose is to establish a Raven correctness baseline
before any batched or fused tree attention implementation.

## Validation

On 2026-09-29, a short Huginn-0125 Raven request ran in BF16 on GPU 8 with
LoopSpec `--first 2 --second 8`, ECHO `ngram=2`, 8 requested tree nodes, and
depth 3. The request generated all 12 requested tokens, and logs confirmed the
Raven staged-reference marker. Its tree metrics were 10 calls, 10 visited
nodes, and 10 accepted nodes: every call was root-only, with no multi-node
acceptance or context-logit refill. This proves that the Raven root path can
run end-to-end, but does **not** exercise GPU descendant-KV promotion or prove
output parity against non-tree Raven. The staged path also reported no GPU
overlap, as expected from its serial ordinary-stream implementation.

A subsequent 16-node, depth-6 run exposed a real multi-node failure: deferred
branch retention released the staged tree's temporary descendants before
`finish_q1_tree()` transferred their KV. The length check then saw newly
forked, empty replacement cursors. The executor now retains those descendants
until the transfer completes, with a CPU regression test for their lifetime.

After that fix, BF16 Huginn-0125 generated all 512 requested tokens for three
mixed prompts on GPU 8 and one arithmetic prompt on GPU 9. All four outputs
matched the saved native SGLang and LoopSpec token IDs exactly. The mixed run
accepted 1,471 tree nodes across 248 calls (5.93 per call); arithmetic accepted
477 across 82 calls (5.82 per call). Throughput was 34.40 and 35.29 tok/s,
respectively, below the same-card LoopSpec baselines of 60.22 and 61.27 tok/s.
The pipeline cycle counts matched LoopSpec exactly because this Raven reference
path does not implement block submission. Full logs and per-request IDs are
listed in `docs/huginn0125_raven_echo_mixed_arithmetic_20260929.md`.

## Remaining validation

1. Compare per-node q1 logits, hidden, injected state, and role KV against
   ordinary Raven DECODE using the same token path. Raven's stochastic initial
   state draws make exact replay depend on RNG call ordering. The four exact
   512-token output matches support end-to-end behavior but do not replace
   direct tensor comparison.
2. Only after that baseline is stable, batch/capture the pre, recurrent-stage,
   and post role work. Each attention-bearing role/stage needs an independent
   causal mapping and KV slots. Measure throughput separately; the current
   serialized reference path is not expected to accelerate Raven.

## Verification status

CPU checks cover the greedy-child walk, Raven path compaction, branch width,
temporary-branch retention, and promotion of selected pre/core/post KV slots.
GPU multi-node continuation and four 512-token output-ID matches have been
verified; direct hidden/injected/KV tensor parity and an accelerated Raven
tree graph remain open.

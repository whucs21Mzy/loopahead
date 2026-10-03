# Raven official-chat / normal-EOS audit, GPU 8, 2026-10-02

## Scope and validity

This is a **three-question smoke test**, not GSM8K accuracy or a full benchmark.
The official chat template receives system/user messages and is encoded with
`add_special_tokens=False` (no double BOS). Greedy generation respects both
official EOS IDs, 65505 and 65508. Output cap 256 is not a forced output length.
Each serving configuration runs two rounds on GPU 8 only.

Serving settings: corrected Huginn-0125 architecture, BF16, S32, K4, q2 at
depth 16, position-seeded initialization (seed 0), deterministic inference,
small-row invariant GEMM, fused native RoPE and one KV split. "Native SGLang"
means SGLang with this repository's Raven adapter, not unmodified upstream.

Independent HF loads the checkpoint's released model/config and
HuginnDynamicCache directly; no serving math imports or SDPA/GEMM replacements.
Only Transformers 5 tied-weight metadata is adapted. Released GPU-RNG and
position-seeded initializers are separate diagnostics, not matched speed arms.

**Correction:** initial HF audits used `topk(...).indices[0]`, not HF's greedy
argmax tie rule. HF comparisons in `raven_official_chat_gpu8_20261002`,
`raven_official_chat256_warm32_gpu8_20261002`, and
`raven_official_chat_shop_s64_gpu8_20261002` are NOT strict greedy-equivalence
evidence. Originals are preserved. The authoritative reference is
`raven_official_chat_argmax_gpu8_20261002` using `torch.argmax`.
The older S64 diagnostic is not evidence of strict S64 greedy behavior.

## Quality and exact output

| Question | Correct answer | Serving | Genuine HF S32 |
|---|---|---|---|
| 17 × 23 | 391 | Correct, 19 tokens, EOS | Correct, identical IDs, EOS |
| Pencil shop | 49 per bag, 0 remain | Wrong: 51, 9; 206 tokens, EOS | Wrong: 47, 14; capped at 256 |
| 42 + 58 | 100 | Correct, 19 tokens, EOS | Correct, identical IDs, EOS |

Shop first divergence: zero-based step 38, output token 39. Both HF initializer
policies assign logits 19.0 to IDs 7038 and 848. HF argmax selects 848, serving
selected 7038. Later trajectories diverge. This is a real strict-output
discrepancy at a numerical tie; it neither establishes a new structural error
nor proves that all subsequent numerical differences are harmless. Agreement
between the two HF initializer policies here is not a general RNG equivalence.

All serving variants below match native serving output IDs, including EOS.
No duplicate nonempty lines occur. Shop is wrong in independent HF too;
removing forced repetition does not fix arithmetic. The local official README
states the model was not finetuned/post-trained, not a quality guarantee.

Raw text, input/output IDs, finish reasons and HF top-two margins are saved.
`quality_audit.json` re-scores preserved serving output with the explicit-units
final-answer parser; it changes neither output nor timings. Intermediate
correct numbers do not make a wrong final answer correct.

## Normal-EOS speed

Tok/s is total decode tokens / total decode time; excludes prefill and the
first token. Cycles are the mean per request, not per token.

| Serving mode | tok/s | Mean cycles |
|---|---:|---:|
| Native SGLang adapter | 6.32 | n/a |
| Native LoopSpec | 19.35 | 161.00 |
| Immediate tree, previous updates | 17.65 | 157.67 |
| Tree after root position 32, previous updates | 18.15 | 158.67 |

Fusion is **not faster than LoopSpec** on these short natural responses.
Earlier repetitive forced-length 86/120 tok/s is not useful-answer throughput.

## Ordinary-q1 learning fix

Ordinary q1 did not populate `lane.q1_topk`; only verified tree nodes did.
Gating tree launches thus removed most early-logit learning. New opt-in flag:

```
LOOPSPEC_ECHO_ORDINARY_Q1_TOPK=1
```

Ordinary q1 now optionally samples top-four IDs into the existing compact
decision readback, carries exact-context rows in a branch-local overlay, and
promotes them to shared memory only on final commit. No extra model forward
or CPU synchronization; final-layer top-k stays off. Argmax remains independent
of top-k even on ties. This is greedy-only and not hardcoded to S32.
Warmup checks **root completion position**, not actually committed count.

Fresh two-round sequential ablation:

| Configuration | tok/s | Mean cycles |
|---|---:|---:|
| Warmup 32, ordinary-q1 learning off | 18.19 | 158.67 |
| Warmup 32, ordinary-q1 learning on | 18.21 | 158.00 |
| Warmup 0, ordinary-q1 learning on | 17.70 | 157.33 |

Shop counts are identical across the two rounds:

| Warmup-32 variant | Tree calls | Accepted nodes | Mean acceptance | Promoted rows | Overlay hits | Cycles |
|---|---:|---:|---:|---:|---:|---:|
| Update off | 35 | 78 | 2.23 | 15 | 3 | 405 |
| Update on | 33 | 97 | 2.94 | 205 | 130 | 403 |

Enabled computes 765 ordinary q1 speculative rows, but only 205 committed
rows are promoted. Tree acceptance includes the anchored root, NOT tokens
committed early. Acceptance improves 31.9%, yet saves two cycles. The 0.12%
aggregate speed difference is not convincing evidence. Keep flag off by
default; evaluate longer non-repetitive real tasks next.

Metric bookkeeping: `q1_tree_topk_staged` remains tree-path-only;
`ordinary_q1_topk_rows` is ordinary-only; new `q1_topk_all_staged` sums both.
The first enabled warmup-32 process preceded that bookkeeping fix: its old
derived `q1_tree_topk_unpromoted` is not valid. Raw records are preserved;
use separate staged/promoted counters above instead.

## Outputs and reproduction

```
.venv/bin/python scripts/run_raven_chat_comparison.py \
  --output results/NEW_CHAT_RUN --max-new-tokens 256 --fusion-warmups 32
.venv/bin/python scripts/run_raven_chat_early_q1.py \
  --reference results/raven_official_chat256_warm32_gpu8_20261002 \
  --output results/NEW_EARLY_Q1_RUN --rounds 2
```

Use fresh paths; commands run GPU 8 sequentially. Existing evidence:

- `results/raven_official_chat256_warm32_gpu8_20261002/quality_audit.json`
- `results/raven_official_chat256_warm32_gpu8_20261002/sglang/native_sglang/requests.json`
- `results/raven_official_chat_argmax_gpu8_20261002/requests.json`
- `results/raven_official_chat_argmax_gpu8_20261002/serving_comparison.json`
- `results/raven_official_chat_earlyq1_gpu8_20261002/comparison.json`

Next: isolate same-prefix final logits at the first numerical tie, then assess
useful multi-step reuse on larger normal-EOS task samples. Do not add expensive
target blocks or force repetitive lengths to manufacture a speedup.

Final CPU regression: 380 passed, 42 skipped, 32 subtests passed. GPU-dependent
unit tests were skipped here; GPU 8 generation/parity results are reported above.
Script compilation and `git diff --check` passed.

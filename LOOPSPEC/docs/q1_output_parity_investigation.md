# q1 tree output-parity investigation (2026-09-27)

The depth-10 ECHO/LoopSpec fusion is faster on long generations, but its raw
greedy output IDs do not always match native LoopSpec. This note separates a
verified numerical-path mismatch from a possible speculative-commit bug. It
does **not** claim that all long-run mismatches have the same cause.

## Controlled first divergence

Ouro-1.4B, RTX 3090 GPUs 8/9, BF16 weights, greedy temperature 0, 512 forced
output tokens, and SGLang `--enable-deterministic-inference` were used for the
two first `mixed` prompts. Native LoopSpec and standard SGLang matched all 256
tokens on both prompts.

| Prompt | Native vs q1 tree only | Native vs q1 tree + block | Native final top two at first tree mismatch | Tree-only final top two |
| --- | ---: | ---: | --- | --- |
| Arithmetic | token 165 | exact for 512 | 690: 20.75; 2677: 20.625 | 2677: 20.75; 690: 20.625 |
| Technical note | token 245 | token 245 | 4481: 23.125; 1044: 22.875 | 4481: 23.0; 1044: 23.0 |

The arithmetic and technical-note inputs to final verification at these
positions were identical across native and tree-only paths. The final logits
were different by only one or two BF16 quantization steps, enough to reverse
argmax (or produce a tie). The technical-note tree-only final still had q1's
token 4481; its actual final argmax was 1044, so the first mismatch was not an
unverified q1 proposal being committed. The technical-note mismatch survives
with *all block commits disabled*. The first arithmetic tree-only mismatch is
also present without a block commit, although the separate block-enabled run
happened to match native for 512 tokens.

The earlier aligned q2-root trace in `docs/q1_attention_tree_baseline.md`
already found the first nonzero hidden difference at the attention output:
ordinary DECODE and tree/block TARGET_VERIFY use different attention kernels.
The current final-logit trace is consistent with that mechanism, but does not
prove that every mismatch in a longer run is numerical rather than a branch
or KV bookkeeping error.

## Broader GSM8K isolation

On the first 20 GSM8K questions, each with 512 forced output tokens and the
same normal BF16 backend, native versus tree-only matched 7/20 complete ID
sequences; native versus tree-plus-block matched 6/20; tree-only versus
tree-plus-block matched 15/20. Of the 14 native/block mismatches, 12 first
diverged at exactly the same token index in the tree-only arm. On question 2,
the tree-only arm first diverged at token 164 but the block arm did not diverge
until token 281. Question 3 is the important opposite case: native and
tree-only matched all 512 tokens, while the block arm first diverged at token
451 after three block calls and 16 accepted block tokens. Question numbers in
this paragraph are zero-based dataset indices.

The targeted replay resolved this case. The three full block commits started
at output indices 399, 415, and 462; the first differing token at 451 was
**not** emitted by a block commit. It came from an ordinary final lane with
input token 1726. Native q4 scored token 21004 at 24.0 and token 446 at
23.875; the tree-only arm scored them 23.875 and 23.75; the block arm scored
both 24.0, so greedy argmax selected the lower-ID token 446. Disabling bonus
prefetch/q2 overlap/wavefront did not move this first difference: it remained
at 451 with the same 24.0/24.0 tie. This points to a *later numerical state
difference after earlier committed blocks*, not direct acceptance of an
unverified block token. It does not establish bitwise KV parity with ordinary
DECODE. The q4 top-two gaps on the earlier full blocks were large (at least
7.75 on the block at 399 and 9.125 on the block at 415); a guard based only
on the block's immediate q4 confidence would not have detected this later
divergence.

The runner now accepts `--prompt-ids 3` for this exact question, and
`LOOPSPEC_TRACE_BLOCK_COMMITS=1` logs each committed block's input index,
width, accepted prefix, next token, final predictions, and q4 top-two logits
per block row. These traces are disabled by default.

## Matched ablations

| Change applied to both native and fused modes | Tree-only first mismatch, arithmetic / technical | Block first mismatch, arithmetic / technical | Conclusion |
| --- | --- | --- | --- |
| Baseline BF16 deterministic | 165 / 245 | none / 245 | Reproduced. |
| FP32 LM head | 140 / none in 512 | 140 / none in 512 | Moves the near-tie; does not establish parity. |
| Triton decode KV splits = 1 | 165 / 245 | none / 245 | Decode split count alone is not the cause. |
| FP16 model, normal (non-deterministic) backend | none / 241 | none / 241 | Better for arithmetic, still diverges on the technical note; changes target precision. |

Full FP32 model execution with SGLang's deterministic attention failed on the
RTX 3090 at server startup: Triton needed 131072 bytes of shared memory for
the unified attention kernel, above the device's 101376-byte limit. FP16 with
SGLang deterministic inference also failed during its persistent matmul
capture (106496 bytes needed). Neither is a validated parity remedy here.

An experimental near-tie rule (choose the smallest token ID within 0.5 of
the maximum) was also tried on both modes. It changed the target model's
greedy semantics and moved the tree-only first mismatches earlier, to tokens
154 and 193. The code was removed; production decoding is unchanged.

`LOOPSPEC_TRACE_FINAL_LOGITS=165,245` now enables an opt-in trace of final
top-four IDs and scores at selected output positions. The benchmark runner
also supports `--fp32-lm-head`, `--model-dtype`, and `--triton-kv-splits` for
matched numerical ablations, and its summary now reports the first differing
output ID for each request when a native arm and `--save-output-ids` are used.
No trace runs or extra synchronization are enabled by default.

## One-token TARGET_VERIFY alignment probe (2026-09-27)

`LOOPSPEC_SINGLETON_VERIFY_ATTENTION=1` is a **diagnostic**, off by default.
It captures the ordinary attention-bearing recurrent role using a private
Triton TARGET_VERIFY backend with one query per lane. The staged
`SEQUENCE_LENGTH` still drives KV-slot allocation and records `prefix + 1`;
the attention backend instead reads `POSITION`, which is `prefix`, and adds
the current query/KV once. Its all-one custom mask permits the singleton to
attend the full prefix and itself, like the tree/block verifier. The private
indptr, mask, and KV-index buffers avoid mixing DECODE and TARGET_VERIFY graph
metadata. Prefill, tree construction, block commit, and the pipeline schedule
are unchanged.

This controlled experiment **does not restore the original DECODE target**.
On the 512-token BF16/non-deterministic runs below, output IDs were compared
against each run's singleton-verify native arm:

| Prompt | Tree-only first mismatch | Tree+block first mismatch |
| --- | ---: | ---: |
| Arithmetic | none | 165 |
| Technical note | 143 | 143 |
| GSM8K question 3 | 494 | none |

Aggregate decode rates across the two mixed prompts were 127.2/120.4/123.6
tok/s (native/tree/block); GSM8K question 3 was 131.8/125.0/126.4 tok/s.
Full records are in
`results/q1_singleton_verify_mixed_20260927/` and
`results/q1_singleton_verify_gsm3_20260927/`. Relative to the *original*
ordinary DECODE run, singleton-verify native first differed at GSM8K token
451. Thus agreement of a fused arm with singleton-verify native cannot be
interpreted as parity with standard LoopSpec. The remaining tree-only
differences, despite sharing the extend kernel family, show that kernel
selection is not the only numerical variable (query width, reduction layout,
BF16 projection shapes, and subsequent KV writes remain candidates).

With `--enable-deterministic-inference` **and** singleton verification, all
three 512-token prompts matched their singleton native arm in both tree-only
and tree+block modes. The block arm actually committed 22 tokens across five
calls on the two mixed prompts and 16 tokens across three calls on GSM8K
question 3. Rates were only 34.1/33.3/33.2 tok/s for mixed and
35.7/35.1/34.9 tok/s for GSM8K (native/tree/block). This is a useful
same-kernel-family *internal parity oracle*, not a production speed path or
proof of bitwise KV equivalence. Records:
`results/q1_singleton_verify_deterministic_mixed_20260927/` and
`results/q1_singleton_verify_deterministic_gsm3_20260927/`.
The original pipeline remains active: GSM8K question 3 needed 571 native
cycles versus 564 block-commit cycles, despite the latter's slower wall time.

An additional arithmetic 256-token diagnostic with
`LOOPSPEC_Q1_BLOCK_DIAGNOSTICS=1` made 20 block calls and accepted 174 block
tokens. The ordinary q2 root and block q2 root had measured maximum hidden
error 0.0; the root KV mapping referenced the **same physical slot** on both
paths (`ordinary_slot=block_slot=mapping_slot=331` on the first diagnosed
call). This checks the reused root, not every suffix KV tensor. Record:
`results/q1_singleton_verify_deterministic_kvdiag_20260927/`.

For standard LoopSpec output parity at useful speed, the next implementation
must align the **tree/block** calculation with ordinary DECODE, not switch the
ordinary target to TARGET_VERIFY. One viable direction is to write each
node's projected K/V first, compact its prefix-plus-ancestor KV indices on
GPU, then run the split-KV decode attention kernel for all tree nodes as
independent queries. That also requires validating per-node output and KV
against the ordinary graph before enabling block commits. The current
singleton diagnostic intentionally does not attempt this larger kernel change.

Raw results: `results/q1_output_parity_isolation_20260927/`,
`results/q1_output_logit_trace_20260927/`,
`results/q1_output_fp32_head_20260927/`,
`results/q1_output_kvsplit1_20260927/`,
`results/q1_output_fp16_model_20260927/`,
`results/q1_output_fp16_nondeterministic_20260927/`, and
`results/q1_output_tie_margin05_20260927/`, plus the broader
`results/q1_output_gsm8k20_512_isolation_20260927/` and targeted
`results/q1_output_gsm8k_prompt3_block_trace_20260927/`,
`results/q1_output_gsm8k_prompt3_no_bonus_20260927/`, and
`results/q1_output_gsm8k_prompt3_native_tree_trace_20260927/`.

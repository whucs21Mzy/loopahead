# Q1 automaton update ablation (2026-09-29)

## Question

Separate three sources of q1 draft improvement while keeping the q1 tree graph,
node budget, depth, launch gate, and block verifier fixed:

1. Verified, committed n-gram history only.
2. History plus q1 top-k rows promoted only after final commitment.
3. History plus committed q1 rows and provisional q1 rows carried on the
   selected branch (the current fusion behavior).

The comparison does not claim exact output equivalence to native LoopSpec;
the current fusion has a documented numerical drift risk.

## Implemented arms

The benchmark runner accepts these three modes:

| Mode | Automaton update | Tree / pipeline |
| --- | --- | --- |
| `online16commitngram` | Commit n-grams only; no q1 top-k promotion | 16 nodes, same q1 tree and block-commit path |
| `online16commitlogits` | Commit n-grams and committed q1 top-k; ignore branch-local q1 rows | Same |
| `online16commit` | Current behavior: committed q1 top-k plus selected-branch provisional rows | Same |

`--echo-q1-tree-committed-logits-only` disables only branch-local lookup and
promotion. `--echo-q1-tree-history-only` supplies the n-gram-only arm. The
default keeps the current behavior. Each request starts with a fresh automaton.
The metrics record both update-mode flags and source-wise candidate/accepted
node counts.

## Suggested first run

Use a single prompt and two paired rounds as a smoke-scale quality/throughput
comparison, then expand to all mixed prompts and 3K tokens if the arms launch
correctly:

```bash
LOOPSPEC_Q1_TREE_REBALANCE16=1 \
LOOPSPEC_Q1_BLOCK_STAGGERED=1 \
LOOPSPEC_Q1_BLOCK_CAUSAL_GRAPH=1 \
.venv/bin/python scripts/benchmark_q1_tree_memory.py \
  --gpu 8 --port 32361 --rounds 2 --lengths 512 \
  --modes online16commitngram online16commitlogits online16commit \
  --tree-depth 10 --breadth 4 --min-history-support 3 \
  --min-mean-accepted 3 --block-min-tokens 5 \
  --history-span 8 --history-chain \
  --block-bonus-prefetch --block-bonus-q2-overlap --block-bonus-wavefront \
  --prompt-set mixed --prompt-limit 1 --save-output-ids \
  --output results/automaton_update_ablation_pilot_gpu8_20260929
```

For the long run, change `--lengths 512 --prompt-limit 1` to
`--lengths 3072 --prompt-set mixed` and use a fresh output directory. Run all
three modes sequentially on the same GPU to avoid cross-card throughput bias.

## Readout

Compare q1 accepted tokens per tree and accepted nodes by source as draft
quality measures. Compare block accepted tokens, pipeline cycles, target rows,
and decode tok/s to determine whether better q1 drafts reach the full pipeline.
Also retain output IDs and first mismatch positions. Source labels describe
where a selected node entered the tree; they are not a causal attribution by
themselves. The causal estimate is the paired difference between these three
arms under identical prompts and fixed settings.

## 2026-09-29 pilot results

The same three mixed prompts were run for 512 generated tokens, one round per
mode, sequentially on GPUs 8 and 9. Those two cards produced the same output
IDs for each mode, and nearly identical aggregate throughput:

| Update mode | Aggregate tok/s, GPU 8 / 9 | Mean across 8/9 | Pipeline cycles | q1 tree accepted | Block accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Committed n-grams only | 147.06 / 145.82 | 146.44 | 1510 | 338 | 259 |
| Plus committed q1 top-k | 150.84 / 149.90 | 150.37 | 1435 | 573 | 369 |
| Plus branch-local q1 top-k | 150.63 / 150.79 | 150.71 | 1439 | 578 | 364 |

For this short sample, committed q1 logits increased q1 accepted nodes by
about 70%, block-accepted tokens by about 42%, and reduced pipeline cycles by
about 5%. Aggregate throughput rose about 2.7%. The branch-local cache added
about five q1 accepted nodes over committed-only, but did not increase block
acceptance or reduce cycles; its aggregate throughput difference was about
0.2%, too small to treat as a gain. The median per-request rate was slightly
lower for both logits arms, because almost all of the throughput gain came
from the repetitive prompt: about 174 tok/s with history only versus 214
tok/s with logits. The math prompt was slower with logits, while the technical
prompt was close to flat.

GPU 6 was also tested, including a two-round single-prompt pilot and a
three-prompt pass. The three-prompt aggregate was 139.06, 171.77, and 149.11
tok/s for the three modes, respectively. Its generated IDs and per-prompt
rates differed from GPUs 8/9, so its aggregate is recorded separately in
`results/automaton_update_ablation_pilot_gpu6_20260929/` and
`results/automaton_update_ablation_pilot_gpu6_mixed_20260929/`; it is not
pooled into the table above. This is consistent with the known numerical
path sensitivity, and means the current short run is evidence for a draft
quality effect, not a stable general throughput claim. In the GPU 8/9 runs,
the n-gram-only and logits-updated outputs first differed at token 165 on the
math prompt; the other two prompts matched.

The focused q1 tree unit suite passes (20 tests), Python compilation passes,
and the three benchmark modes ran to completion. Full per-arm summaries,
token IDs, and logs are under `results/automaton_update_ablation_pilot_gpu{6,8,9}*`.

## 3K-token paired follow-up (2026-09-29)

To test whether the automaton's accumulated state matters at longer horizons,
two prompts were selected from the mixed set: prompt 0 (math) and prompt 2
(repetitive structure). Each produced 3,072 tokens in each arm, once on GPU 8
and once on GPU 9. Arms were sequential on each GPU; tree budget, depth,
history support/span, block gate, causal verifier, and bonus-wavefront options
were unchanged. This gives two device replications per prompt and 6,144
generated tokens per arm per device, but only one decode round per prompt; it
is a focused follow-up, not a multi-seed benchmark.

| Update mode | Mean aggregate tok/s (8/9) | Median request tok/s | Cycles | q1 tree calls / target rows | q1 accepted nodes | Block calls / accepted tokens | q1 tree model GPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Committed n-grams only | 127.22 | 128.14 | 4,612 | 683 / 10,928 | 2,848 | 462 / 2,342 | 8.75 |
| Plus committed q1 top-k | 194.56 | 195.64 | 2,559 | 502 / 8,032 | 4,469 | 438 / 4,184 | 6.19 |
| Plus branch-local q1 top-k | 194.85 | 195.99 | 2,534 | 501 / 8,016 | 4,459 | 444 / 4,215 | 6.17 |

Relative to n-gram-only, committed q1 logits raised aggregate throughput by
52.9%, reduced pipeline cycles by 44.5%, and raised accepted q1 nodes by 56.9%.
The per-tree yield nearly doubled: 4.17 accepted nodes/tree became 8.90. At
the same time, q1 target rows fell 26.5% (10,928 to 8,032), and measured q1
tree model time fell about 29%. This is the central positive result: the
additional logits-derived candidates were useful enough to both increase
accepted draft depth and avoid many low-yield target tree evaluations.

The block stage also converted that quality into longer commits: accepted
block tokens per block call rose from 5.07 to 9.55 (+88%), while block calls
fell slightly (462 to 438). Total block-accepted tokens rose 78.6%. Mean
measured block-prefix GPU time changed only from 13.48 s to 12.84 s despite
that much higher accepted-token count. The cycle reduction did not translate
one-for-one into throughput: 6,144 generated tokens correspond to 1.33 vs
2.40 tokens/cycle, but the implied average time per cycle also rose from about
10.5 ms to 12.3 ms. Thus the better automaton substantially reduces the number
of pipeline rounds, while larger candidate/cache handling still makes each
remaining round about 18% more expensive. The remaining systems opportunity
is to preserve the cycle reduction while trimming per-cycle tree/cache cost.

Per-prompt results show this was not only the repetitive prompt carrying the
aggregate:

| Prompt | Update mode | Mean tok/s (8/9) | Cycles | q1 calls / accepted nodes | Block calls / accepted tokens |
| --- | --- | ---: | ---: | ---: | ---: |
| Math (0) | N-gram only | 117.3 | 3,003 | 315 / 1,007 | 94 / 501 |
| Math (0) | Committed q1 top-k | 181.1 | 1,482 | 267 / 2,224 | 205 / 1,946 |
| Math (0) | Branch-local top-k | 181.1 | 1,457 | 266 / 2,214 | 211 / 1,977 |
| Repetitive (2) | N-gram only | 139.9 | 1,609 | 368 / 1,841 | 368 / 1,841 |
| Repetitive (2) | Committed q1 top-k | 210.2 | 1,077 | 235 / 2,245 | 233 / 2,238 |
| Repetitive (2) | Branch-local top-k | 210.9 | 1,077 | 235 / 2,245 | 233 / 2,238 |

The math prompt gained about 54% in throughput and cut cycles by about 51%;
the repetitive prompt gained about 50% and cut cycles by about 33%. For the
math prompt, blocks became eligible much more often (94 to about 205 calls),
then delivered almost four times as many accepted block tokens. For the
repetitive prompt, the existing block path was already used on nearly every
tree call; logits mostly lengthened each accepted block, with block-call count
falling from 368 to 233.

### What branch-local updates added

The branch-local arm recorded 977 overlay hits and 639 accepted overlay nodes
across the two prompts. However, compared with committed-logits-only, accepted
context-cache nodes fell from 2,745 to 2,113 while overlay nodes contributed
639; the combined accepted-node total was actually 4,459 vs 4,469. Tree calls
and target rows were effectively unchanged (501/8,016 vs 502/8,032), and
throughput differed by only +0.15% on average. This indicates the overlay
mostly replaced nodes that the committed context cache would already have
supplied; it did not yet demonstrate a distinct quality or speed benefit.
Prompt-level throughput was essentially flat: on math the full arm was within
measurement noise of committed-only, and on the repetitive prompt it was only
about 0.3% faster.

### Output and repeatability caveat

For each arm, GPU 8 and GPU 9 produced identical output IDs on both prompts.
The two logits-enabled arms also produced identical IDs to each other. On the
math prompt, n-gram-only first diverged from both logits arms at generated
token 165; on the repetitive prompt, all three arms matched exactly. The
benchmark's native-equivalence fields remain unset, so this experiment does
not establish equivalence to native LoopSpec or rule out the known numerical
drift. The per-arm speed and acceptance comparisons are repeatable across the
two cards, but the math output divergence needs a separate parity check before
making an exactness claim.

Full results and logs are under:

- `results/automaton_update_ablation_3k_pair_gpu8_20260929/`
- `results/automaton_update_ablation_3k_pair_gpu9_20260929/`

The observed split suggests the next experiment should keep these three
arms, add multiple rounds or more prompts, and instrument update age: compare
candidate acceptance by token-position window (early/middle/late in each 3K
decode). This would test the specific hypothesis that branch-local updates
help only before equivalent committed cache entries become available, while
also measuring whether their per-cycle overhead is worthwhile.

## Branch-local update timing sweep (2026-09-29)

The previous `overlay hit` counter did not distinguish an overlay row that
arrived before a global row from one that merely shadowed an already-available
row. To isolate visibility timing, overlay entries now carry an availability
cycle. `online16commit` makes a branch-local q1-tree row visible to the next
tree launch (0-cycle delay); `online16commitdelayN` delays only that row's
lookup eligibility by N LoopSpec pipeline cycles. The q1 top-k content,
global final-commit behavior, tree shape, block gate, and pipeline are
unchanged. Counters distinguish no-global-row, same-row, different-row, and
too-young-overlay lookups; a later matching global commit records the observed
cycle lead. Tests cover delay gating and lead accounting.

### Results

Each arm again generated the same two 3K prompts, one round each. GPU 8 ran
delays 0/1/2; GPU 9 ran 0/4/8 and then 0/16/32. Throughput is one paired
sample per prompt per arm; cycle and acceptance counters were stable across
the two prompts and cards.

| Overlay visibility delay | Device/run | Aggregate tok/s | Cycles | q1 accepted nodes | Block accepted tokens | Delayed lookups skipped |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | GPU 8 | 192.58 | 2,534 | 4,459 | 4,215 | 0 |
| 1 | GPU 8 | 194.88 | 2,534 | 4,459 | 4,215 | 0 |
| 2 | GPU 8 | 194.92 | 2,534 | 4,459 | 4,215 | 0 |
| 0 | GPU 9, run A | 197.11 | 2,534 | 4,459 | 4,215 | 0 |
| 4 | GPU 9, run A | 196.10 | 2,534 | 4,457 | 4,215 | 1 |
| 8 | GPU 9, run A | 197.03 | 2,534 | 4,457 | 4,215 | 10 |
| 0 | GPU 9, run B | 197.29 | 2,534 | 4,459 | 4,215 | 0 |
| 16 | GPU 9, run B | 195.20 | 2,533 | 4,458 | 4,216 | 73 |
| 32 | GPU 9, run B | 194.76 | 2,535 | 4,464 | 4,213 | 205 |

The 0–2 cycle arms are behaviorally identical: not one overlay lookup was
blocked, and tree/block/cycle counters match exactly. A 4-cycle delay blocked
one lookup; 8 cycles blocked ten. Even at 32 cycles, where 205 matching
attempts were deferred, accepted q1 nodes varied by only five from immediate,
block-accepted tokens by two, and pipeline cycles by one. The measured
throughput spread is about 1.3%; with one round per prompt it is not evidence
of a reliable speed effect. All delay arms emitted identical output token IDs
for both prompts.

The immediate arm's 977 overlay hits further clarify what “early” means in
this implementation: 432 found the same row already in the global cache, 544
found a different row under the same bounded n-gram key, and only one lookup
had no global row at that time. That one did not later resolve to a matching
global commit. Thus the branch overlay mostly provides a branch-specific row
for a key that already exists globally, rather than making an otherwise
unavailable q1 row available sooner. Longer delays changed candidate-source
counts, but not the committed token sequence or useful block depth in this
test. `different row` is a key collision/row difference observation; it does
not by itself prove which row is more accurate.

### Interpretation and next hypothesis

For these two prompts, the major throughput gain is the q1-logit/context
memory being available in the q1 tree, not the sub-cycle timing of branch
overlay visibility. The current evidence does not support “earlier branch
update reduces pipeline cycles.” A narrower hypothesis remains: branch-local
rows may matter on contexts where the bounded n-gram key aliases a different
global row, but the changed draft sources did not alter block acceptance here.
The next quality-focused test should stratify those differing-row hits by
whether the overlay candidate becomes a q1-accepted child, forms a block path,
and survives final commit. It should also include more prompts and rounds;
these timing runs are focused diagnostics, not a broad throughput benchmark.

The code exposes `online16commitdelay1`, `online16commitdelay2`,
`online16commitdelay4`, `online16commitdelay8`, `online16commitdelay16`, and
`online16commitdelay32` in `scripts/benchmark_q1_tree_memory.py`. Results are
under `results/automaton_update_timing_3k_gpu8_20260929/`,
`results/automaton_update_timing_late_delays_gpu9_20260929/`, and
`results/automaton_update_timing_very_late_gpu9_20260929/`.

## Final-endpoint logit source ablation (2026-09-29)

The previous arms used q1 top-k rows only. The new mode
`online16commitlogitsfinal` adds the top-k IDs from the final endpoint after all
four Ouro iterations, while keeping `online16commitlogits` as the q1-only
control. Both modes disable branch-local overlays and promote rows only when a
token is finally committed, so this isolates logit source rather than update
timing. No extra model forward is launched. This is not a dense-vocabulary
logit cache: the final endpoint exports at most four token IDs, and the existing
merge reserves q1's first two IDs, inserts final top-1, then fills remaining
unique slots from q1/final candidates.

The matched run held the 16-node tree, depth 10, history support 3/span 8,
history-chain retrieval, min-mean-accepted 3, block min length 5, and staggered
causal block verification fixed. Prompts 0 and 2 each generated 3,072 tokens.
We ran one round plus a two-round repeat on each of GPUs 8 and 9: 12 matched
requests per arm overall, with saved output IDs.

| Committed cache source | Weighted decode tok/s | Cycles / pair | q1 accepted / pair | Block accepted / pair | Tree calls / pair | Top-k rows promoted / pair | Final top-k changed / pair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| q1 top-k only | 194.90 | 2,559 | 4,469 | 4,184 | 502 | 4,383 | 0 |
| q1 plus final-endpoint top-k | 194.44 | 2,519 | 4,532 | 4,224 | 493 | 6,142 | 1,722 |

Adding final top-k reduced cycles by 1.56%, increased q1-tree acceptance by
1.41%, increased block-accepted tokens by 0.96%, and reduced tree calls/target
rows by 1.79%. The cache also had 4,463 context hits per pair instead of 4,161.
Those structural changes were identical on GPUs 8 and 9 and across all three
rounds. However, combined weighted throughput was 0.24% lower, and median
request wall time was effectively flat (15.97s vs 15.95s). Thus this run
supports a small draft/cycle-quality effect, **not an end-to-end speedup**;
the cycle reduction did not translate into lower wall time here.

Across the 36,852 decode tokens counted by the throughput metrics, final rows
were promoted for every measured decode token. Of 10,332 changed row promotions
relative to the q1-only source, 10,290 were final-only backfills where no q1
row existed; only 42 changed an already-present q1 row. This suggests the
present final-logit arm mostly expands cache coverage rather than materially
correcting q1's existing top-k. All 12 paired requests emitted identical token
IDs between the arms and across the two GPUs. That is a parity observation for
these prompts/configuration, not a general proof of identical q1 and final
logits.

Raw summaries and request IDs:

- `results/automaton_final_logits_ablation_3k_20260929_gpu8/` and
  `results/automaton_final_logits_ablation_3k_20260929_gpu9/` (first round)
- `results/automaton_final_logits_ablation_3k_rep2_20260929_gpu8/` and
  `results/automaton_final_logits_ablation_3k_rep2_20260929_gpu9/` (two-round repeat)

Next, to test whether final logits can improve candidate quality rather than
only cache coverage, vary the q1/final slot allocation (for example, reserve
more than one final candidate) and report acceptance separately for contexts
with an existing q1 row versus final-only backfills. Keep promotion at final
commit in that test so update timing stays fixed.

# Q1 tree-structure sweep (2026-09-29)

## Scope and fixed settings

This sweep tunes the q1 draft tree and block commit geometry after narrowing
the automaton update to committed q1 top-k rows. It does not enable final-q
top-k updates or branch-local overlays: every run uses
`online16commitlogits` (`committed_logits_only=true`, overlay counters zero).

The target is Ouro-1.4B on GPUs 8 and 9. Each request produces exactly 3,072
tokens with EOS ignored, using mixed-set prompts 0 (math) and 2 (repetitive).
The common settings are a 16-node rebalanced tree, breadth 4, history support
3, history span 8 with chain matching, and the staged causal q1 block verifier
with bonus prefetch, q2 overlap, and wavefront continuation. Depth, the
`min_mean_accepted` tree gate, and `block_min_tokens` are the swept values.

The measured throughput is a short fixed-prompt decode metric, not a full
GSM8K quality benchmark. The repeated confirmation runs have two rounds per
prompt and GPU; initial screens have one. Pipeline cycles are reported per
request below to account for the different round counts.

## Coarse sweeps

| Variable | Values and mean aggregate tok/s (GPU 8/9) | Cycle / acceptance observation |
| --- | --- | --- |
| Tree depth, gate 3 / block min 5 | 6: 148.0; 8: 169.2; 10: 194.4; 12: 203.3; 14: 206.3; 15: 203.7; 16: 203.7 | 14 was the screen leader at 2,448 cycles; depths 13–15 were then refined. |
| Gate, depth 14 / block min 5 | 1: 204.7; 2: 207.7; 3: 205.9; 4: 159.5; 5: 159.4; 6: 156.9 | Gates 2–3 were close (2,450 / 2,448 cycles). Gates 4–6 sharply reduced useful q1/block acceptance and increased cycles to 4,105–4,178. |
| Minimum block length, depth 14 / gate 2 | 3: 164.1; 5: 207.0; 6: 211.1 (one-round screen); 7: 209.2; 8: 156.9 (one run); 9: 172.3 | 5–7 were the useful region. 3, 8, and 9 showed output-ID divergence from the reference at prompt 0, token index 165; do not treat their speed as valid wins. |

The coarse screens suggest the useful depth region is around 13–15, not a
sharp optimum at exactly 14. For minimum block length, the large regressions at
3 and 8/9 also show that changing the admission cutoff can expose a correctness
problem, not merely tune speed.

## Paired confirmation at depth 14

The following candidates were run for two rounds on each GPU (four 3K
requests per GPU). All output IDs exactly matched the depth-14 / gate-2 /
block-5 reference on prompts 0 and 2.

| Depth / gate / min block | Aggregate tok/s, GPU 8 / 9 (mean) | Cycles / request | Block accepted / calls (per request) |
| --- | ---: | ---: | ---: |
| 14 / 2 / 5 | 205.63 / 207.53 (**206.58**) | 1,225.0 | 2,119 / 199.5 |
| 14 / 2 / 6 | 210.07 / 211.73 (**210.90**) | 1,228.5 | 2,101.5 / 187.0 |
| 14 / 2 / 7 | 209.09 / 212.81 (**210.95**) | 1,254.5 | 2,065.5 / 178.5 |
| 14 / 3 / 5 | 205.69 / 209.14 (**207.42**) | 1,224.0 | 2,120 / 199.5 |
| 14 / 3 / 6 | 208.69 / 212.77 (**210.73**) | 1,226.0 | 2,102 / 186.5 |

Block length 6 raises aggregate throughput by about 2% versus length 5 while
adding only 3–4 cycles per request. Length 7 has essentially the same TPS as 6,
but costs about 26 more cycles per request and commits fewer total tokens.
Length 6 is therefore the better balanced candidate: it captures the TPS gain
without the larger cycle increase at 7. The acceptance-per-block-call ratio
also rises from about 10.6 tokens at length 5 to 11.2 at length 6 and 11.6 at
length 7, while the number of usable block calls falls.

Gates 2 and 3 remain a near-tie at block length 6: gate 2 was about 0.2 tok/s
faster in this paired confirmation, while gate 3 used about 2.5 fewer cycles
per request. That difference is too small to call a stable winner. Keep gate
2 as the working setting and gate 3 as a comparison point.

## Depth × block-length-6 interaction

With gate 2 and block length 6, one paired round on GPUs 8/9 produced:

| Depth | Mean tok/s | Cycles / request | Output IDs vs. reference |
| ---: | ---: | ---: | --- |
| 13 | 211.06 | 1,226.5 | Exact match |
| 14 | 210.90 (two-round confirmation) | 1,228.5 | Exact match |
| 15 | 211.14 | 1,226.5 | Exact match |

These results form a flat 13–15 plateau; the 0.2 tok/s spread is not evidence
for a real depth winner. Depth 14 remains a reasonable center point for the
next experiment because it performs consistently in both the original depth
sweep and the block-length-6 interaction.

## Correctness boundary and interpretation

Token arrays were compared directly against the depth-14 / gate-2 / block-5
run, not against native LoopSpec. The tested candidates around depth 13–15,
gates 2–3, and block lengths 5–7 produced identical IDs for both 3K prompts.
The gate-4/5/6 and block-length-3/8/9 screens diverged on prompt 0 at generated
token index 165; the differing configurations were deterministic across GPUs
8 and 9. They are excluded from speed selection until the first divergence is
explained. Matching the fusion baseline is not a proof of native-model parity.

The useful conclusion is not “deeper trees always help.” At a fixed 16-node
budget, depth 13–15 delivers similar q1 quality and cycle count. The more
visible tuning effect is block admission: moving the minimum from 5 to 6
reduces low-yield block attempts while preserving output IDs and improves TPS;
raising it to 7 reduces calls further but adds cycles. Current working
candidate: **depth 14, gate 2, minimum block length 6**; retain
**depth 14, gate 3, minimum block length 6** as a near-tie.

## Raw results

All runs retain `summary.json`, per-request output IDs, progress, server logs,
and the resolved run config under `LOOPSPEC/results/`:

- `q1_topk_structure_depth_sweep_20260929_gpu{8,9}_d*`
- `q1_topk_structure_depth_refine_20260929_gpu{8,9}_d13`
- `q1_topk_structure_depth_sweep_20260929_gpu{8,9}_d15`
- `q1_topk_structure_gate_sweep_20260929_gpu{8,9}_d14_g*`
- `q1_topk_structure_blockmin_sweep_20260929_gpu{8,9}_d14_g2_b*`
- `q1_topk_structure_blockmin_refine_20260929_gpu8_d14_g2_b{6,8}`
- `q1_topk_structure_refine_20260929_gpu{8,9}_d14g{2,3}b{5,7}`
- `q1_topk_structure_blockmin_confirm_20260929_gpu{8,9}_d14_g2_b6`
- `q1_topk_structure_interaction_20260929_gpu{8,9}_d{13,15}g2b6`
- `q1_topk_structure_interaction_20260929_gpu{8,9}_d14g3b6`
- `q1_topk_structure_confirm_20260929_gpu{8,9}_d14g3b6`


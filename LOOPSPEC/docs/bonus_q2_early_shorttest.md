# Early block-bonus q2 experiment (2026-09-28)

The opt-in `LOOPSPEC_Q1_BONUS_Q2_EARLY=1` path queues the block-end bonus
lane's q2 recurrent graph after ordinary q1's GPU decision copy is staged,
but before its CPU readback. The bonus successor's q1 still waits for the
ordinary q1 token ID. The flag requires block-bonus q2 overlap, no cached
tail tree, and no staggered early wavefront; the default remains off.

Paired short test: GPU 7, Ouro-1.4B, `online16commit`, depth 10, breadth 4,
history support 3, gate 3, block minimum 5, history span 8, chain retrieval,
bonus q2 overlap and wavefront, non-staggered block path. One arithmetic
prompt, 768 output tokens, two repeats, greedy, same seed and GPU. Both early
runs reproduced every baseline output token in both repeats and used 614
pipeline cycles, 120 block calls, and 118 bonus q2 advances.

| Path | Aggregate tok/s | Bonus continuation GPU time | Overlap with final block stage | Bonus continuation read wait |
| --- | ---: | ---: | ---: | ---: |
| Baseline (batched q2 + child q1) | 215.8 | 0.920 s | 0.064 s | 0.859 s |
| Early q2 recurrent, later post/child q1 | 210.8 | 1.604 s | 0.454 s | 1.483 s |
| Early q2 recurrent **and** post | 206.8 | 1.604 s | 0.467 s | 1.462 s |

The second early variant was reverted: moving the post graph did not help.
The retained first variant improves overlap by about 0.39 s across the two
requests, but separating q2 from child q1 increases continuation GPU time by
about 0.68 s. That is consistent with the 2.3% throughput loss; it is not a
demonstrated speedup. This is a small single-prompt test, not a full benchmark.

Raw records:

- `results/bonus_q2_early_control_gpu7_20260928/`
- `results/bonus_q2_early_treatment_gpu7_20260928/`
- `results/bonus_q2_early_post_gpu7_20260928/` (reverted variant)

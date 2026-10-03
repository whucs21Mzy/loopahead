# Dedicated causal graph for q1 block verification (2026-09-28)

`LOOPSPEC_Q1_BLOCK_CAUSAL_GRAPH=1` captures exact-width q1 block-stage
`TARGET_VERIFY` graphs with SGLang's built-in causal attention instead of a
custom tree mask. The q1 draft tree still uses its original mask; only a
selected, single-chain block uses this path. The block prefix remains the
already-committed parent KV, and each query sees that prefix plus earlier
chain nodes. The suffix graph reusing q1's root hidden/KV also gets a causal
graph at its exact suffix width. This avoids building and uploading a
`width × (prefix + width)` mask for every block stage. It does not change
pipeline scheduling, acceptance rules, or the number of verification rows.

The flag is off by default. It rejects `LOOPSPEC_TREE_DECODE_ATTENTION=1` and
`LOOPSPEC_Q1_BLOCK_FULL_SEQ_LEN=1`; those modes use different KV semantics.

Paired GPU 7 results, Ouro-1.4B greedy, `online16commit`, depth 10, breadth
4, history support 3, gate 3, block minimum 5, history span 8, chain
retrieval, bonus q2/wavefront enabled. Each pair used the same prompt(s),
output length, seed, and GPU in sequential runs.

| Test | Original tok/s | Causal tok/s | Original block GPU | Causal block GPU | Output IDs |
| --- | ---: | ---: | ---: | ---: | --- |
| Non-staggered, arithmetic, 768 × 2 | 215.8 | 220.5 | 2.901 s | 2.844 s | 2/2 exact |
| Staggered, three mixed prompts, 1024 × 1 | 164.7 | 168.7 | 3.643 s | 3.576 s | 3/3 exact |
| Staggered, arithmetic, 3072 × 1 | 200.1 | 202.1 | 7.300 s | 7.175 s | 1/1 exact |

In all pairs, pipeline cycles, block-call counts, and accepted-node counts
were identical. The block GPU time fell about 1.7–2.0%; whole-request gains
were about 1–2.4%. These small samples show a promising but modest benefit,
not a statistically established speedup. Exact token equality here is not a
general proof of numerical identity on every prompt.

An additional experiment replaced SGLang's generic TARGET_VERIFY metadata
updater with a minimal KV-prefix-only updater. It gave 222.4 tok/s in the
non-staggered 768 × 2 run but only 200.7 tok/s on staggered 3K, compared with
202.1 tok/s for the simpler causal graph. Since its block GPU time was not
consistently lower, that extra change was reverted.

Raw records are in `results/block_causal_*_gpu7_20260928/` and
`results/block_causal_fastmeta_3k_gpu7_20260928/` (reverted variant).

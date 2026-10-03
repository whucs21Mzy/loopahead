# LoopSpec vs. ECHO–LoopSpec throughput, depth 14 / gate 2 / block 6

## Protocol

Ouro-1.4B, GPUs 8 and 9, greedy decoding (`temperature=0`), random seed 0,
EOS ignored, exactly 3,072 output tokens per request, two rounds per prompt and
GPU. Each mode ran in a separate server process. The mode order was crossed
between GPUs to reduce warm-up/order bias. `native` is the original LoopSpec
pipeline; `online16commitlogits` is the fused ECHO–LoopSpec pipeline.

The fused arm used a 16-node rebalanced q1 tree, depth 14, mean-acceptance
gate 2, block minimum 6, breadth 4, history support 3, history span 8 with
chain matching, and the same causal block verification, bonus prefetch, q2
overlap, and wavefront settings as the recent fusion experiments. It updates
the automaton with committed q1 top-k only. Native LoopSpec does not use these
ECHO-specific tree/block settings.

## Results

Aggregate throughput is averaged across the two GPU runs. Cycle counts are
mean pipeline cycles per request. All requests generated the full 3,072 tokens.

| Prompt set | Native LoopSpec tok/s (GPU 8 / 9) | Fused tok/s (GPU 8 / 9) | Mean speedup | Native cycles/request | Fused cycles/request | Output IDs |
|---|---:|---:|---:|---:|---:|---|
| mixed (3 prompts) | 127.0 / 131.0 | 191.3 / 195.7 | **1.50× (+50.0%)** | 3,226.3 | 1,422.0 | 2/3 prompt types differ |
| arithmetic (1 prompt) | 135.3 / 136.4 | 248.6 / 252.9 | **1.85× (+84.6%)** | 3,080.0 | 883.0 | Exact in both rounds |

In the fused mixed run, q1 accepted about 2,177.7 tokens/request and block
commit accepted 1,906 tokens/request across about 176.7 block calls/request
(roughly 10.79 accepted tokens per call). In arithmetic, q1 accepted about
2,411 tokens/request and block commit accepted 2,398 across 201 calls/request
(11.93 tokens/call).

## Output-parity caveat

Arithmetic output IDs match exactly between native and fused in both rounds on
both GPUs. Mixed prompt ID 2 (the repetitive pattern) also matches. However,
mixed prompt ID 0 first diverges at generated token 165, and prompt ID 1 at
token 141; the same first-divergence positions recur in both rounds on both
GPUs. All runs are greedy, so this is not sampling randomness. Therefore the
mixed throughput comparison is a speed comparison of the configured paths,
not yet a correctness-equivalent comparison. Do not interpret its 1.50× as a
validated lossless speedup until the known output divergence is resolved.

The initial combined-mode attempt applied the fusion-only tree-rebalance
environment variable to native LoopSpec and caused native startup to fail.
Those partial directories are excluded here. All reported values come from
the subsequent clean, single-mode runs listed below.

## Raw results

- Mixed native: `results/loopspec_vs_fusion_d14g2b6_20260929_gpu{8,9}_mixed_native/`
- Mixed fusion: `results/loopspec_vs_fusion_d14g2b6_20260929_gpu8_mixed_fusion/` and
  `results/loopspec_vs_fusion_d14g2b6_20260929_gpu9_mixed_fusion_retry/`
- Arithmetic native/fusion: `results/loopspec_vs_fusion_d14g2b6_20260929_gpu{8,9}_arithmetic_{native,fusion}/`

Each directory contains the resolved config, per-request output IDs, summary,
progress, and server log. The experiment processes exited after completion;
GPUs 8 and 9 are free.

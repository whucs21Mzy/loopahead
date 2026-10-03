# Fixed 16-node q1 tree budget reorder (2026-09-28)

`LOOPSPEC_Q1_TREE_REBALANCE16=1` changes only the q1 tree's node allocation.
It requires a fixed 16-node graph (not adaptive widths) and is off by default.
The selected-history automaton may claim at most the number of q1 nodes the
current generation can verify (normally depth 10). Contextual q1-logit
refill then follows rank-1 children to that same depth, reserving four of
the 16 slots for alternatives. The remaining nodes are filled using the
existing breadth-first, rank-split policy. Existing history nodes are never
evicted. All q1 tree nodes still use the same 16-row SGLang verification
graph, and final block acceptance is unchanged.

This addresses the old breadth-first refill's tendency to consume all free
slots on shallow siblings before the likely continuation reaches block-commit
depth. The allocation depends on available verified-history and contextual
logit rows: a missing rank-1 continuation stops the spine pass, and unused
slots are not invented.

Paired GPU 7 runs used Ouro-1.4B, greedy seed 0, `online16commit`, depth 10,
breadth 4, minimum history support 3, tree gate 3, block minimum 5,
history span 8, chain retrieval, staggered block stages, causal block graphs,
and bonus q2/child wavefront. Each A/B pair ran sequentially on the same GPU.

| Workload | Old tok/s | Reordered tok/s | Old cycles | Reordered cycles | Exact output IDs |
| --- | ---: | ---: | ---: | ---: | --- |
| Mixed, 3 prompts × 1024 | 167.8 | 171.9 | 2208 | 2137 | 3/3 |
| Arithmetic, 2 rounds × 3072 | 202.5 | 217.2 | 2150 | 1998 | 2/2 |
| Mixed, 3 prompts × 3072 | 169.7 | 178.5 | 4619 | 4437 | 3/3 |
| GSM8K first 4 questions × 1024 | 155.3 | 157.5 | 3478 | 3433 | 4/4 |

For the mixed 3K run, tree launches fell from 847 to 798, block calls from
652 to 619, and accepted block nodes rose from 5502 to 5653. The arithmetic
3K pair likewise went from 510 to 472 tree calls and from 4512 to 4626
accepted block nodes. Thus the throughput improvement tracks fewer pipeline
cycles and more useful work per block, not a faster 16-row tree graph.

The gains are workload-dependent. On mixed 3K prompt 1, cycles barely moved
(1906 to 1903); on GSM8K question 1, wall time increased from 8.42 to
8.57 seconds. These are short, single-GPU samples, not a statistical claim
for all prompts. A/B output equality does not establish equivalence against
native LoopSpec or rule out numeric drift shared by both fusion arms.

Raw records are in `results/tree_rebalance16_*_gpu7_20260928/`. Run configs,
per-request token IDs, and metrics are saved in each directory. Keep the
flag off for workloads not yet validated.

# Long-context q1 chain depth sweep (2026-09-27)

The earlier depth-6 setting was chosen from short probes. In a 3072-token
generation, the online ECHO memory has time to learn longer continuations. A
16-node q1 tree can verify more than six accepted tokens, so capping the
selected chain at six leaves useful q1 work unused.

## Matched setup

All decode-speed comparisons here use Ouro-1.4B, greedy temperature 0,
`ignore_eos=true`, seed 0, the three `mixed` prompts, 3072 output tokens,
SGLang CUDA graphs, and one request at a time on RTX 3090 GPUs 8 and 9.
The fusion settings are 16 tree nodes unless noted, breadth 4, minimum
verified-history support 3, q1 mean-accept gate 3, block minimum 5,
verified-history span 8 with chain retrieval, and the block bonus q2/child
wavefront. Adaptive block width and staggered block launch are disabled.
Every candidate is checked by the final q4 block stage before block commit.

| Comparison | Arm A | Arm B | Observation |
| --- | ---: | ---: | --- |
| Depth 6 vs 8, one round | 135.8 tok/s; 5413 cycles | 155.5 tok/s; 4890 cycles | 8 is faster; default-mode output IDs match 2/3 prompts. |
| Depth 6 vs 8, deterministic, cards swapped, two rounds | 43.0 tok/s; 11198 cycles | 46.6 tok/s; 10238 cycles | Output IDs match 6/6; deterministic sampling is substantially slower than the normal backend. |
| Depth 8 vs 10, one round | 157.1 tok/s; 4890 cycles | 161.6 tok/s; 4585 cycles | Output IDs match 3/3; the gain is smaller than from 6 to 8. |
| Depth 10 vs 12, cards swapped in a second run | 161.6/166.3 tok/s; 4585 cycles | 161.5/167.7 tok/s; 4694 cycles | 12 has no stable throughput gain and uses more cycles. Output IDs match in both 3-prompt runs. |
| Depth 10, 16 vs 32 tree nodes | 164.6 tok/s; 4585 cycles | 161.8 tok/s; 4326 cycles | The wider tree raises tree GPU time from 10.7 to 14.8 seconds despite fewer cycles. |
| Depth 10, history span 8 vs 10 | 166.8 tok/s; 4585 cycles | 162.9 tok/s; 4792 cycles | A longer inserted history pattern does not improve this workload. |

The depth-10 block path fully accepted 646 of 653 blocks in one normal-mode
round. Across the one-round depth-6 and depth-10 probes on the same prompts,
q1 tree launches fell from 1036 to 837 and block launches from 820 to 653.
Even though the accepted block was longer, cumulative block GPU time fell
from 26.8 to 21.4 seconds. The lower number of tree and block launches is
consistent with the speed gain. Depth 12 does not extend enough paths to
repay its wider graphs in this test.

## Comparison with native LoopSpec and output limits

In a fresh two-round normal-mode comparison, depth-10 fusion reached 169.5
aggregate decode tok/s and 9170 pipeline cycles; native q1/q2 LoopSpec
reached 127.9 tok/s and 19358 cycles. That is a 32.6% throughput increase
for these six 3K requests. The outputs matched native for the repetitive
prompt in both rounds (2/6 requests overall), so this speed result must not
be described as lossless equivalence.

Swapping the cards in a separate one-round comparison still favored fusion:
depth-10 fusion on GPU 8 reached 166.3 tok/s and 4585 cycles, versus native
LoopSpec on GPU 9 at 130.3 tok/s and 9679 cycles (+27.6% throughput).
Output IDs matched on only the repetitive prompt (1/3). Thus the measured
speedup is not explained by the original fusion-on-GPU-9 card placement.

A separate one-round standard-SGLang reference on GPU 9 reached 47.7 tok/s
on the same three prompts; the depth-10 fusion's one-round wall rate on GPU 9
was 168.3 tok/s. This approximately 3.5x comparison is across separate
server runs, and their first two output sequences differ.

On the first 20 cached GSM8K test questions, each used as a single-question
prompt with 3072 generated tokens and ignored EOS, the fusion reached 155.4
tok/s versus native LoopSpec's 125.9 tok/s (+23.5%). Pipeline cycles fell
from 64824 to 37730, and fusion was faster on 18/20 questions. Raw output IDs
matched native on 6/20 questions. This run measures long-generation speed,
not GSM8K answer accuracy; the forced 3K continuation often extends well past
the answer.

The weaker questions have short q1 chains. For example, question 1 launched
191 trees but accepted only 2.85 nodes per tree on average; 32 trees yielded
a five-node chain and only 25 blocks were committed. An experimental
per-request low-yield tree gate was tested on the first eight questions.
It cut tree calls from 1955 to 1667 but also cut block calls from 1240 to
1116 and raised pipeline cycles from 17339 to 18092. Its aggregate rate
changed from 141.6 to 145.0 tok/s while switching from GPU 8 to the
typically faster GPU 9; output IDs matched the gate-off arm on only 4/8
questions. There is no demonstrated benefit after accounting for the card
difference, so this gate was removed from the code.

Under deterministic inference, a three-prompt native/fusion comparison matched
2/3 output ID sequences. The technical-note prompt first diverged at output
token 245. Depth 6, 8, and 10 fusion runs all generated the same token there;
the divergence is not new to depth 10. On a teacher-forced request containing
the exact native prefix through token 244, both native and fusion predicted
token 1044, while native continuous decoding had emitted token 4481. This
shows a path-dependent numeric difference between continuous decode and a
fresh prefill on that prefix. It does not establish broad output equivalence
for speculative block commit.
The controlled tree-only/block ablations and final-logit margins are recorded
in `docs/q1_output_parity_investigation.md`.

Use the existing long-generation runner with the measured candidate settings:

```bash
FUSION_TREE_DEPTH=10 FUSION_BLOCK_STAGGERED=0 \
  scripts/run_longgen_3k_compare.sh 8 34088 depth10_3k \
  'native online16commit native_sglang' 'mixed'
```

The script still defaults to the earlier depth-6 staggered configuration
when these environment variables are unset. It records the selected settings
in `run_info.txt` and now saves output token IDs for exact comparisons.

Raw results are under `results/q1_depth8_20260927/`,
`results/q1_depth8_deterministic_crossover_20260927/`,
`results/q1_depth10_20260927/`, `results/q1_depth12_20260927/`,
`results/q1_depth12_crossover_20260927/`,
`results/q1_depth10_treewidth_20260927/`,
`results/q1_depth10_history_span_20260927/`,
`results/q1_depth10_native_parity_20260927/`,
`results/q1_depth10_teacherforce_245_20260927/`,
`results/q1_depth10_native_speed_20260927/`,
`results/q1_depth10_native_speed_crossover_20260927/`,
`results/q1_depth10_sglang_reference_20260927/`,
`results/q1_depth10_gsm8k20_3k_20260927/`, and
`results/q1_request_gate_ab_20260927/`.

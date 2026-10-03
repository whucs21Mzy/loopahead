# Depth-10 fusion GSM8K accuracy check (2026-09-27)

The speed result discussed in `q1_long_context_depth_sweep.md` used greedy,
`ignore_eos=true` and 3072 forced output tokens. It was not an accuracy test.
The earlier 20-question GSM8K run also used that long-output protocol, so its
6/20 exact-token agreement cannot be interpreted as a GSM8K score.

## Accuracy protocol

- Ouro-1.4B; lm-eval `gsm8k_cot` task, 3-shot, test split of 1319 questions.
  The local YAML inherits the installed upstream task definition and points
  only the dataset source to the already-cached Arrow files.
- Greedy temperature 0, seed 0, maximum 512 new tokens, normal EOS handling,
  one request at a time. The model and prompt are identical across arms.
- Native arm: `--loopspec --first 1 --second 2`.
- Fusion arm: the recorded depth-10 configuration: q1 tree 16 nodes, breadth
  4, minimum verified-history support 3, mean-accept gate 3, minimum block 5,
  history span 8 with chain retrieval, and bonus-prefetch/q2-overlap/wavefront.
  Staggered block launch and the later experimental tree-DECODE attention path
  are off. Fused on GPU 8, native LoopSpec on GPU 9.

| Metric | Native LoopSpec | Depth-10 fusion |
| --- | ---: | ---: |
| GSM8K flexible-extract exact match | 1035/1319 = 78.47% | 1027/1319 = 77.86% |
| GSM8K strict-match exact match | 813/1319 = 61.64% | 808/1319 = 61.26% |

For the primary flexible-extract metric, both arms were correct on 1019
questions and both wrong on 276. Native alone was correct on 16; fusion alone
was correct on 8. The paired two-sided exact McNemar/binomial p-value is 0.152,
so this run alone does not establish a robust accuracy difference.

The output token IDs matched exactly on 1096/1319 questions (83.1%). The
flexible-extract answers matched on 1260/1319 (95.5%). This is a different
generation protocol from the earlier 3K-token throughput benchmark and should
not be conflated with its 6/20 exact-output figure.

The results are under
`results/gsm8k_depth10_accuracy_full1319_native_gpu9/` and
`results/gsm8k_depth10_accuracy_full1319_fusion_gpu8/`, including lm-eval
results, per-question samples, and generated token traces. The runner is
`scripts/run_gsm8k_depth10_accuracy.sh`; its local task is
`evaluations/tasks/gsm8k_cot_local.yaml`. The code is the current dirty
worktree with the historical recorded settings; it is not a byte-for-byte
checkout of a historical commit.

A separate ordinary-SGLang run on GPU 7 was launched as a reference and was
still running when these two main-arm results were recorded. Its partial
result must not be treated as a full-test accuracy score.

## Throughput during this accuracy run

The lm-eval request phase ran from 23:35:40 to 23:55:27 for native LoopSpec
(19m47s), and from 23:35:43 to 23:57:23 for fusion (21m40s). Each arm produced
about 143K tokens: 143,225 native and 142,916 fused. End-to-end rates were
therefore about 120.7 and 109.9 tokens/s, respectively; fusion was 8.9% slower
in this short-answer accuracy workload.

Summed server decode metrics show 141,913 tokens / 1,032.4 decode seconds for
native versus 141,604 / 1,123.0 seconds for fusion (137.5 vs 126.1 tok/s).
Fusion used 1.6% fewer pipeline cycles (163,659 vs 166,270), but its q1 tree
ran 9,537 times and added 96.6 GPU seconds; q1 blocks ran 526 times and added
4.3 seconds. With answers averaging only about 108 generated tokens, this tree
work was not amortized enough to offset the small cycle reduction. This differs
from the 3072-token forced-continuation speed test, which gave the online tree
much longer to accumulate reusable history.

# Q1 tree: target-logit draft refill experiment (2026-09-26)

Reference: [SGLang RACER PR #39211](https://github.com/sgl-project/sglang/pull/39211).
Its useful idea here is to keep history-retrieved nodes and fill remaining
unique draft slots with logits produced by an already-running target pass.
The local ECHO C++ automaton already implements history-first, unique-node
TokenBin refill; this experiment changes the logits supplied to that bin,
not the 32-node verifier or LoopSpec's wavefront scheduling.

`--echo-q1-tree-target-logits` is opt-in. It packs the final endpoint's top-k
IDs with the ordinary greedy decision readback. For each committed token, the
candidate row keeps q1's first two IDs, tries one final-endpoint ID, then
fills remaining unique slots from q1 and final logits. No new model forward
is launched; top-k selection and ID readback are additional work. Speculative
lanes are never promoted before final commitment. Tree verification and the
ordinary final endpoint remain authoritative.

Matched GPU9/Ouro-1.4B, fixed 32-node depth-6 tree, gate 4, three controlled
prompts, one round, greedy generation (`ignore_eos=True`):

| Mode | Length | Aggregate tok/s | Tree calls | Mean q1 tree accept | Pipeline cycles | Block accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| q1 tree | 1024 | 141.59 | 508 | 4.17 | 3105 | 0 |
| + target logits | 1024 | 140.88 | 484 | 4.32 | 3105 | 0 |
| q1 tree + block commit | 512 | 149.30 | 237 | 3.96 | 1311 | 531 |
| + target logits | 512 | 146.95 | 234 | 4.13 | 1271 | 622 |

Each target-logit arm matched its respective baseline's generated text on all
six paired prompts/lengths. These are short controlled tests, not a GSM8K
accuracy result or proof of parity with native LoopSpec.

The richer candidates reduce tree launches and, with block commit, reduce
pipeline cycles. They do **not** improve end-to-end throughput at this setting:
the extra block launches raise uncovered block-GPU work. Keep the flag
experimental and disabled by default. The earlier bounded-history-replay
prototype was removed after a matched 256/1024-token test showed no speed
benefit and lower q1 acceptance.

Raw results:

- `results/q1_tree_target_logits_20260926_gpu9/`
- `results/q1_tree_target_logits_block_20260926_gpu9/online32commitgate4/`
- `results/q1_tree_target_logits_block_retry_20260926_gpu9/`

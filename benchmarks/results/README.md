# Paper results

Decode results from Table 1 of
[Meet the Future Halfway: Foresight-Guided Speculative Decoding for Looped Transformers](https://openreview.net/forum?id=kwTFlHbCax).
All methods use SGLang on RTX 3090, temperature 0, normal EOS and task stops,
with generation/context limits of 1,024/2,048 tokens.

- [main.csv](main.csv): six models, five tasks and six methods, with speedup,
  acceptance length, repeat count and recurrent schedule.
- [model_means.csv](model_means.csv): equal-weight means over the five tasks.

`speedup` is relative to native SGLang AR. `gamma` follows the paper's
acceptance metric: stage-normalized commitment `(S/K) * decode_tokens /
pipeline_cycles` for pipeline methods, and accepted tokens per verification
step for SSSD, NGRAM and RACER. `K` is empty for these three baselines.
`repeats` records the number of throughput runs in each main-table cell.

LoopSpec uses its best tuned configuration. The evaluation script preserves
LoopAhead's measured configuration through
[paper_overrides.json](../paper_overrides.json).

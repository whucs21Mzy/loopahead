# Longer-output quality review, 2026-10-02

This is a read-only review of saved outputs, separate from throughput eligibility.
No serving source or generation parameter was changed during this review. The
name `long_clean` denotes an attempted cleaner prompt suite, **not** a quality
certification. Earlier degraded outputs remain available and are not discarded.

## Follow-up pilot

Both pilots used the official Raven chat template, normal model EOS, cap 768,
and fresh same-card original/K-optimized LoopSpec controls. The two controls
produced identical output IDs on all four prompts. This establishes agreement
between these serving paths, not correctness against an independent HF model.

| Prompt | Tokens | Finish | Repeated 4-grams | Repeated 8-grams | Manual review |
|---|---:|---|---:|---:|---|
| eggs_and_bakery | 199 | EOS | 8.67% | 0.00% | Non-repetitive, but first answer wrong |
| savings_and_bus_groups | 237 | EOS | 2.56% | 0.00% | Non-repetitive, both answers wrong |
| dedup_and_counts | 768 | cap | 41.57% | 30.49% | Repetitive explanation; both functions wrong |
| cache_plain_explanation | 768 | cap | 62.35% | 53.75% | Repeated pseudo-example; incorrect cache semantics |

Repeated n-gram fraction is `1 - unique_n_grams / all_n_grams`, over output token
IDs including overlaps. Repetition within ordinary code or reasoning is not
automatically degeneration; the manual descriptions above come from reading
the complete texts. None of these four outputs has an exact repeated suffix
with a period of 1-16 tokens. This negative result does not mean they are free
of loops: changed ordinals and long repeated sentences evade that narrow test.

### Arithmetic findings

`eggs_and_bakery` incorrectly states `16 - 3 - 4 = 11`, yielding 22 dollars
instead of 18. The separate bakery result, 12 rolls, is correct. The model emits
two separate final-answer lines instead of the requested single integer pair.

`savings_and_bus_groups` reaches `80 - 35 = 45` but then treats 45 as an expense
and concludes 35 remains. The correct answer is 45. For the second problem it
forgets that **four** buses each contain 12 students, using 12 + 8 rather than
48 + 8, then rounding 2.5 down to 2. The correct result is 7 people per group.

These texts terminate naturally and do not show sustained repetition, so they
can be explicitly labeled **non-repetitive, wrong-answer decode workloads**.
They do not support reasoning accuracy, useful long-answer throughput, or
claims that the serving implementation matches the independent model.

### Mixed-task findings

`dedup_and_counts` generates:

```python
return [x for x in lst if x not in seen and seen.add(x)]
```

`set.add` returns `None`, so no item passes this condition and the function
returns an empty list, rather than the expected `['red', 'blue', 'green']`.
The counting function uses `{x: seen.add(x) for x in lst}`, which produces
`None` values rather than counts 2, 2, 1. Explanations repeat earlier prose,
misdescribe both algorithms, and the answer is capped before finishing.

`cache_plain_explanation` initially describes hits and misses reasonably, but
then says eviction removes copies from the underlying library. It fails to
follow A, B, A, C and instead repeatedly describes requesting A, missing A,
and fetching A from the shelves, through the fifteenth time. It never reaches
the required LRU result, eviction of B. This is a degenerate capped answer,
despite the prompt asking for at most 300 words and three or four paragraphs.

Both mixed tasks should remain **diagnostic degeneration stress cases**, not
members of the main natural-long-text speedup set. Repeated spans especially
favor retrieval-based drafting, so their speedups cannot be generalized to
useful output.

## Boundary for performance claims

It is legitimate to use exactly matching saved token streams to measure graph
launch counts, pipeline cycles, final/non-root commits, and decode time for
that specific stream. Report the stream quality and stop condition alongside
these measurements. Do not equate output-ID agreement with answer correctness.

For this follow-up:

- Arithmetic can support a narrow mechanism/throughput comparison of
  non-repetitive, natural-EOS outputs, with wrong-answer status disclosed.
- Mixed can support only repetition-stress diagnostics; exclude it from the
  headline useful-long-output throughput claim.
- Original versus K-only timings (arithmetic 19.238 versus 19.260 tok/s;
  mixed 19.837 versus 19.875 tok/s) are single-round screens. These differences
  are too small to establish a speedup, and neither is a fusion comparison.
- Before claiming correct long-generation acceleration, first establish an
  independent-reference correctness check on these prompts and obtain useful
  non-repetitive completions. Choosing easier prompts cannot substitute for
  that check. Keep all failed quality screens visible.

## Saved evidence

Arithmetic output and metadata:

- `results/joint_core_long_clean_pilot_gpu8_20261002_v1/gpu8_raven_joint_core_long_clean/screen/loopspec/native/requests.json`
- `results/joint_core_long_clean_pilot_gpu8_20261002_v1/summary.json`

Mixed output and metadata:

- `results/joint_core_long_clean_pilot_gpu7_20261002_v1/gpu7_raven_joint_core_long_clean/screen/loopspec/native/requests.json`
- `results/joint_core_long_clean_pilot_gpu7_20261002_v1/summary.json`

The corresponding `loopspec_k/native/requests.json` files preserve the matching
K-optimized outputs. Each result root also retains its prompt manifest and
frozen source archive.

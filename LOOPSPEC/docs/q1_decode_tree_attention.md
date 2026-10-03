# ECHO tree/block verification through ordinary DECODE attention

The opt-in `LOOPSPEC_TREE_DECODE_ATTENTION=1` path keeps LoopSpec's ordinary
pipeline graph, q1 tree graph, and block continuation graphs. It changes how
the tree and block attention queries read KV; it does not serialize their model
forward passes or remove the graph/pipeline overlap.

For a width-`N` tree, every node still projects and writes its own K/V. A
graph-captured Triton kernel then packs `prefix KV + that node's ancestors
(including itself)` into one DECODE KV list per node. SGLang's existing
split-KV DECODE attention kernel processes those `N` independent query rows.
The same mechanism is used by q1, the optional q2 path, and the q2/q3/final
block stages. The ordinary role graph is unchanged. No sibling KV is visible
to a tree node. The packed index kernel is tested on branching and padding
rows; its attention output is bitwise equal to running the same DECODE kernel
separately for each query in a synthetic BF16 test.

This is experimental and disabled by default. It currently requires
page-size-one KV and no sliding-window attention. The old TARGET_VERIFY
implementation remains the default. `scripts/benchmark_q1_tree_memory.py`
accepts `--tree-decode-attention` to run matched native/fused comparisons.

## GPU findings (Ouro-1.4B, 2026-09-27)

- Arithmetic, 256 tokens: native 164.0 tok/s, tree+block 181.7 tok/s;
  264 versus 147 pipeline cycles; 20 block commits, 174 accepted block
  tokens; output IDs match exactly.
- Mixed arithmetic/technical, 512 tokens, default dynamic KV splits:
  aggregate native 142.3, tree-only 136.9, tree+block 132.2 tok/s.
  Tree-only first differs at technical token 141; block first differs at
  arithmetic token 206 and technical token 141. A DECODE attention kernel
  alone therefore does not guarantee original BF16 output parity.
- GSM8K question 3, 512 tokens: block committed 16 tokens in 3 calls,
  required 565 versus native 572 cycles, and matched all output IDs. Its
  throughput was 143.3 versus native 148.5 tok/s.
- With one fixed KV split on both arms, the mixed block run reached
  143.7 versus native 137.3 tok/s and 962 versus 1175 cycles. Arithmetic
  matched; technical still first differed at token 237.
- With deterministic inference, the q1 tree matched native on both mixed
  prompts and GSM8K question 3 for 512 output tokens. However native
  throughput fell to roughly 34–37 tok/s, so this is not an acceptable
  performance solution.
- Increasing deterministic DECODE's split tile to 4096 did not help: rates
  remained about 32–34 tok/s and the mixed prompts diverged again (tree
  first mismatches 60/10, block 60/41). Fixed split scheduling alone is
  not a general bitwise-parity guarantee.
- Optional q2 tree smoke: 36 q2 tree calls at 128 output tokens and exact
  output match, but 108.9 versus native 161.3 tok/s.
- Adaptive 8/16/32-node q1 graph capture passed at 128 tokens with exact
  arithmetic output; throughput was 135.1 versus native 159.8 tok/s and
  the pipeline still used 136 cycles in both arms.
- After removing custom-mask allocation/upload from DECODE tree/block replay,
  the 256-token arithmetic block smoke again matched exactly and reached
  184.3 versus native 162.9 tok/s (147 versus 264 cycles). One run is not
  enough to attribute the small throughput difference to mask removal.

The broader check used the first 10 GSM8K test questions, each forced to
512 output tokens, split across GPUs 8 and 9. The *same* native output IDs
were obtained as the earlier TARGET_VERIFY isolation, so this is a stable
paired comparison for these prompts:

| Path | Exact ID matches / 10 | Aggregate tok/s | Total cycles |
| --- | ---: | ---: | ---: |
| Native LoopSpec | 10 | 141.3 | 5921 |
| Per-node DECODE q1 tree | 2 | 133.8 | 6070 |
| Per-node DECODE tree + block | 3 | 139.6 | 5451 |

The block arm made 130 calls and accepted 1033 block tokens. Its first
different output indices by question 0–9 were: none, 73, 182, none, 103,
387, none, 397, 127, 111. The older TARGET_VERIFY block arm also matched
3/10 of these same questions, so this change has **not** demonstrated a
general output-parity improvement. Neither has the 7.9% cycle reduction
turned into a throughput gain over native on this sample. The path remains
opt-in. Full records: `results/q1_decode_tree_gsm10_part0_20260927/` and
`results/q1_decode_tree_gsm10_part1_20260927/`.

The remaining mismatches likely involve batch-dependent split scheduling or
other BF16 matrix/reduction paths feeding later KV. They are not evidence of
incorrect ancestor index packing. Before treating this path as lossless,
compare layerwise Q/K/V and hidden tensors against an ordinary DECODE replay
with identical inputs, and validate a larger prompt set. Do not enable this
path as a production default based on the short matched cases alone.

Raw results: `results/q1_decode_tree_smoke_20260927/`,
`results/q1_decode_tree_mixed_20260927/`,
`results/q1_decode_tree_gsm3_20260927/`,
`results/q1_decode_block_smoke_20260927/`,
`results/q1_decode_block_mixed_20260927/`,
`results/q1_decode_block_gsm3_20260927/`,
`results/q1_decode_block_split1_mixed_20260927/`,
`results/q1_decode_tree_deterministic_mixed_20260927/`,
`results/q1_decode_tree_deterministic_gsm3_20260927/`, and
`results/q1_decode_tree_det_tile4096_mixed_20260927/`,
`results/q1_decode_tree_adaptive32_smoke_20260927/`,
`results/q1_decode_block_nomask_smoke_20260927/`, and
`results/q2_decode_tree_smoke_20260927/`.

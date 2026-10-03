# q1 per-layer DECODE alignment trace

The expensive, opt-in diagnostic `LOOPSPEC_Q1_LAYER_TRACE=1` records for each
recurrent block:

- block input and normalized attention input;
- packed QKV projection before RoPE, then Q/K/V as received by
  `RadixAttention` after RoPE;
- attention output and the block's output hidden state;
- the actual K/V payloads in the selected physical KV slots.

For the DECODE-tree path, capture also builds a width-one reference graph. On
the first q1 tree in a request, it replays each real node separately with the
same absolute position, the same request prefix, and exactly that node's
ancestor KV slots. The trace reports the first layer and tensor where batched
tree DECODE diverges from singleton DECODE, plus actual cache-write errors.
This diagnostic intentionally synchronizes and performs one extra model replay
per tree node; it is for localization, not throughput measurement.

To pair the existing block q2-root reference with its block replay and enable
the full q1-node comparison, set both:

```sh
LOOPSPEC_Q1_LAYER_TRACE=1 \
LOOPSPEC_Q1_BLOCK_DIAGNOSTICS=1 \
.venv/bin/python scripts/benchmark_q1_tree_memory.py \
  --gpu 9 --port 32394 --rounds 1 --lengths 64 \
  --modes online32block --tree-depth 6 --block-min-tokens 5 \
  --prompt-set arithmetic --prompt-limit 1 --tree-decode-attention \
  --output /tmp/loopspec_q1_layer_trace
```

Before comparing q2-root layers, the diagnostic logs and asserts that both
paths use the same logical root token and position, recurrent-state bank row,
bit-identical parent hidden state, and identical parent KV payloads. The normal
reference is captured at the same recurrent stage as block stage 2; an earlier
stage can have the same token/position but a different hidden/KV parent. The
normal-path token, position, state slot, and parent hidden are snapshotted
before its graph runs. Both the expected source map and the effective child
map after SGLang's lazy prefix copy are logged. Physical KV slot IDs may differ
between ordinary and shadow request rows; in that case, cached K/V payloads
are compared at each logical prefix position. On any input mismatch the server
reports both sides and stops before emitting misleading layerwise Q/K/V
differences. If inputs match, it logs the first differing layer, tensor,
element, and scalar values, along with the ordinary/block graph batch widths.
Output KV slots are logged separately and are expected to differ because each
speculative path owns its write slots.

Tracing is only enabled in the server processes launched by the benchmark and
does not change the default path. Use a fresh output directory. `nvidia-smi`
must be available before running this diagnostic; without a CUDA device, only
syntax and CPU hook-shape checks can be performed.

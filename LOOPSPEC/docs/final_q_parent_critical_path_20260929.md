# Parent final-q critical path follow-up (2026-09-29)

The original parent-inclusive replacement removes the ordinary wavefront's
final-loop parent row and computes it once as row 0 of the causal block graph.
This reduces nominal duplicate target rows, but the parent's final decision
cannot be read until **all rows of that graph** finish. The saved row may just
become a cross-stream wait at the same pipeline frontier.

Two opt-in experiments isolate that dependency; neither changes the default:

- `LOOPSPEC_Q1_BLOCK_FINAL_PARENT_SPLIT=1` computes the parent using a private
  one-row graph and then verifies the child chain after its KV is ready.
  `LOOPSPEC_Q1_BLOCK_FINAL_PARENT_SPLIT_SERIAL=1` keeps both graphs on the
  block stream; otherwise the parent graph uses another stream and can overlap
  q3. Parent logits can reach the ordinary decision before the child graph
  finishes. This requires the existing `FINAL_PARENT_INCLUSIVE=1`,
  `FINAL_PARENT_REPLACE=1`, and guarded commit switches.
- `LOOPSPEC_Q1_BLOCK_PARENT_ASYNC_READBACK=1` retains the efficient joint
  graph, but gives the parent a separate greedy readback/event. Ordinary q1/q2
  decisions no longer wait on the block graph merely to form a combined
  `torch.stack`. It also requires parent replacement and greedy decoding.

GPU 8, Ouro-1.4B, one repetitive 512-token prompt, 16-node tree, depth 10,
block minimum 5, causal block graph, staggered stages, bonus wavefront. All
four paths produced identical 512 output IDs, 278 cycles, and 35 completely
accepted blocks:

| Parent final-q route | tok/s | q4 block GPU | separate parent q4 GPU | block host wait | decision read wait |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary parent + child graph | 199.9 | 224.5 ms | in ordinary graph | 211.2 ms | 1076.3 ms |
| Joint parent+child replacement | 202.5 | 228.1 ms | none | 0.1 ms | 1558.0 ms |
| Split parent, parallel stream | 189.0 | 226.9 ms | not logged in that run | 219.1 ms | 1329.3 ms |
| Split parent, serial stream | 190.4 | 221.5 ms | 203.8 ms | 205.8 ms | 1531.4 ms |
| Joint graph, independent readback | 200.6 | joint graph | none | 0.1 ms | 1543.7 ms |

The split parent was ready about 222 ms before all child blocks finished in
the serial run, but it added an entire one-row q4 graph; the extra work
outweighed earlier parent availability. Independent readback only moved the
wait: its parent-readback wait was 220 ms in total, and throughput did not
improve. Differences of about 1% between ordinary, joint, and independent
readback are single-run noise. The experiment does **not** justify enabling
either new switch by default.

The matched GPU 8 mixed three-prompt × 3072-token follow-up compared only
ordinary parent processing with the joint replacement (the two strongest
512-token routes). All three pairs of 3072 output IDs matched exactly, with
619 block calls in each arm. Accepted block tokens were 5653 versus 5652,
so identical output does not imply identical internal acceptance decisions:

| Final-q route | aggregate tok/s | cycles | block host wait | decision read host |
| --- | ---: | ---: | ---: | ---: |
| Ordinary parent + child graph | 178.43 | 4437 | 7.09 s | 19.96 s |
| Joint parent+child replacement | 177.15 | 4438 | 0.004 s | 32.22 s |

Per-prompt rates were 181.94/153.75/207.76 tok/s (ordinary) and
178.91/153.79/206.49 tok/s (joint); only the second prompt used one extra
pipeline cycle in the joint run. Moving the wait from block commitment to the
ordinary decision boundary did not increase throughput. The near-equal
aggregate rates do not establish a robust advantage for either route; this
experiment argues against prioritizing another parent-row-only optimization.

The next worthwhile target is a dependency that can actually remove a graph
launch or a pipeline cycle, such as validated q3/q4 suffix-state reuse, rather
than merely moving one row between already-launching graphs. That reuse still
requires exact token, position, parent hidden, and KV mapping equality.

`q1_block_stage3_gpu_seconds` excludes the separate parent graph in split
mode; compare it alongside `q1_block_final_parent_gpu_seconds`. The optional
per-block ledger writes `split_parent_final_gpu_ms` and
`split_parent_ready_before_block_ms` separately so prior block-stage sums
retain their original meaning.

All output-ID parity here is **between fusion variants**, not with native
SGLang. The previously observed native-output drift remains an independent
correctness caveat, and none of these opt-in paths should be used to claim
lossless decoding.

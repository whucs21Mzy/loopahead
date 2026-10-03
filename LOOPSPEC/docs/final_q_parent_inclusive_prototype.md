# Parent-inclusive final-q block prototype

The ordinary block path waits for the parent lane to write KV at the last
recurrent loop, then launches a separate causal block graph. This opt-in
prototype puts the parent token before the accepted q1 chain in one causal
last-loop graph. It reads the parent's *input hidden* rather than its newly
written last-loop KV, so it can be queued before the ordinary parent graph.

`LOOPSPEC_Q1_BLOCK_FINAL_PARENT_INCLUSIVE=1` enables the shadow graph. With
four loops and `LOOPSPEC_Q1_BLOCK_STAGGERED=1`, setting
`LOOPSPEC_Q1_BLOCK_FINAL_PARENT_PRELAUNCH=1` queues it at the end of the
preceding wavefront, after the parent's penultimate-loop hidden is available.
The graph can replace the parent's ordinary final-loop row when
`LOOPSPEC_Q1_BLOCK_FINAL_PARENT_REPLACE=1` is also set. The executor removes
that row from the ordinary recurrent and post batches, returns its logits from
the joint graph, and records the parent's new KV slot under its normal cursor.
This replacement currently requires greedy decoding and an attention-free post
role. The default path is unchanged.

For the four-loop Ouro prototype, enable all three switches together:

```sh
LOOPSPEC_Q1_BLOCK_FINAL_PARENT_INCLUSIVE=1 \
LOOPSPEC_Q1_BLOCK_FINAL_PARENT_REPLACE=1 \
LOOPSPEC_Q1_BLOCK_FINAL_PARENT_PRELAUNCH=1
```

Stage placement uses `Q1BlockStagePlan.for_loops(stages)`: prefix stages are
`1..stages-2`, and the final graph is `stages-1`. For more than four loops,
the fallback queues every middle block graph in order on the private stream.
The special two-cycle prelaunch and q2 bonus overlap remain four-loop-only;
larger-loop models have not been run on GPU yet. The reported
`q1_block_stage2_gpu_seconds` aggregates all middle stages for this fallback.

Block commit remains guarded while the replacement path is experimental.
Enabling it requires the deliberately explicit
`LOOPSPEC_Q1_BLOCK_FINAL_PARENT_UNSAFE_COMMIT=1`; do not use that setting for
accuracy claims until parity is re-established. A 256-token committed probe
of the earlier shadow implementation diverged from ordinary block output at
token 165. The later replacement path has passed same-fusion 512-token ID
checks, but a mixed 3K run matched native SGLang in only 1/6 cases; that
broader numerical drift remains unresolved. See
`docs/final_q_parent_critical_path_20260929.md` for the subsequent parent
split/independent-readback experiments.

Ouro-1.4B, GPU 7, one 512-token repetitive prompt, 42 shadow blocks:

| Final-q path | Final predictions vs ordinary | Output IDs vs baseline | Cycles | tok/s |
| --- | ---: | --- | ---: | ---: |
| Ordinary block graph | 379/379 | reference | 522 | 122.53 |
| Parent-inclusive, current wavefront | 379/379 | identical | 522 | 123.45 |
| Parent-inclusive, previous-wavefront prelaunch | 379/379 | identical | 522 | 122.81 |

The small throughput differences are single-run noise, not demonstrated
speedups. The prelaunch increased measured block/ordinary GPU overlap from
about 65 ms to 115 ms across the request, but it did not reduce cycle count or
materially improve end-to-end throughput. Those runs measured the shadow
version, which still executed the parent's ordinary final-loop row. The
replacement option removes that duplicate row, but needs a fresh output/KV and
throughput evaluation before use.

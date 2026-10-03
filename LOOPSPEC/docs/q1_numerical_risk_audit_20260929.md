# q1 tree/block numerical-risk audit (2026-09-29)

Scope: Ouro-1.4B (4 loops), RTX 3090, BF16, greedy decoding, 32-node q1
tree, depth 6, decode-style tree attention, two `mixed` prompts, 512 forced
tokens each, no EOS stop. This is a targeted audit, not a proof of parity for
all prompts, lengths, loop counts, or GPU schedules.

## Structural verification

The block verifier runs every remaining Ouro loop and computes a final-logit
argmax at each proposed position. It anchors the already emitted root;
subsequent draft token `i` is accepted only if it equals final prediction
`i-1`. The first rejected suffix is discarded and the final readout supplies
the correction token. Non-finite final logits trigger a fallback. The GPU
tree selector also validates accepted path length and node indices against
the CPU ECHO tree metadata before installing accepted KV slots.

The opt-in shadow verifier made 36 block-prefix probes across the two prompts.
It compared 207 final predictions against the ordinary pipeline when their
input tokens later reached final: **207 matches, 0 mismatches**. This checks
the final decisions on the compared shadow rows, not all hidden/KV values.
The tested commit mode made 28 block calls, accepted 165 block tokens, all 28
blocks fully accepted, with zero runtime fallbacks (the final-logit finite
guard did not trigger). Its commit trace shows each accepted chain matching the prior
row's final prediction. A matched-gate pure-tree run (`min_mean_accepted=3`)
produced exactly the same 512 output IDs as the commit run on both prompts.

## Numerical equivalence to native LoopSpec

| Arm | Exact 512-token outputs vs native | First different token (prompt 0 / 1) |
| --- | ---: | --- |
| Native LoopSpec | 2/2 | — |
| q1 tree only, gate 2 | 0/2 | 165 / 130 |
| q1 tree + block commit, gate 3 | 0/2 | 165 / 130 |
| q1 tree only, gate 3 | same output as commit, 2/2 paired | same as commit |

The first actual block commits in the commit arm were at output indices 349
and 181 respectively, **after** both first native/fused mismatches. The two
first mismatches therefore cannot have been caused by committing an
unverified block token. A separate shadow block arm (gate 2) exactly matched
the gate-2 tree-only output on both prompts, without any block commit.

With `--triton-kv-splits 1` applied to both native and tree-only modes, one
prompt matched all 512 tokens; the other still diverged at token 67. This
confirms that removing the measured split-count difference is **not** a
general exact-parity remedy. It also changes the native reference's numerical
algorithm, so its match rate must not be directly compared with the default
reference as if the target were unchanged.

Earlier matched-context final-logit traces in
`docs/q1_output_parity_investigation.md` found BF16 near-ties at first
native/tree divergences; in those cases the candidate token came from the
final readout, not from an unchecked q1 draft. The recent attention replay in
`docs/q1_attention_split_and_native_projection.md` isolated one layer-0
attention difference to a 2-versus-1 KV split while matching Q/K/V and KV
payload. Other numerical differences, including shape-dependent projections,
remain. A one-ULP logit change near a tie can flip greedy argmax, after which
the entire later context can differ. The size of one hidden/attention error
does not bound the length or semantic effect of that output divergence.

## Decision

No wrong-index KV mapping, non-finite accepted block, or unchecked draft
commit was observed in these targeted checks. However, **strict output
equivalence to ordinary LoopSpec is not satisfied in these paired runs**.
This implementation can be accepted provisionally only as an *approximate
numerical variant* for exploratory benchmarking; it must not be described as
lossless or used as an exact-output reference. The first-divergence evidence
supports a numerical-path explanation, but these tests cannot rule out every
latent structural error, especially at longer contexts or different loop
counts.

Artifacts:

- `results/q1_numerical_risk_mixed512_gpu8_20260929/` — native, gate-2 tree,
  and gate-3 block commit, saved output IDs and commit trace.
- `results/q1_numerical_risk_shadow512_gpu9_20260929/` — gate-2 shadow block
  predictions versus ordinary pipeline.
- `results/q1_numerical_risk_split1_mixed512_gpu9_20260929/` — fixed-one-split
  matched native/tree control.
- `results/q1_numerical_risk_treegate3_mixed512_gpu9_20260929/` — gate-matched
  pure-tree control.

Model-free `unittest` run: 33 tests passed, one CUDA test skipped in the
restricted test shell. GPU benchmark and attention-replay runs completed
separately on the actual devices.

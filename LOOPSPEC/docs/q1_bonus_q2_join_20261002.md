# Bonus q1 state joins the existing ordinary wavefront

## Implementation

`LOOPSPEC_Q1_TREE_BONUS_JOIN_Q2=off|ready|wait`, default `off`, requires the
cross-cycle bonus lifecycle. This is the next ordinary K-step interval after
q1, not a hard-coded Raven/Ouro stage number. If q2's readout is deeper than
2K, the same mechanism still advances the next K cores normally.

At the beginning of `continue_pipelined`'s cycle, BEFORE causal-ready filtering:

1. Match the outstanding bonus to an uncomputed stage-zero descendant using
   token, absolute index, complete context and original ancestry.
2. Check whether its prospective stage K is causally runnable with the actual
   live ancestors. Reserve room for the bounded accepted suffix and child;
   do not wait if dependencies or capacity already rule out the join.
3. `ready` queries the completion event without waiting; if incomplete, leave
   the established late-consumption fallback untouched. `wait` explicitly
   waits for this dependency as an alignment ablation, with a separate timer.
4. Finish q1 using the existing per-role ownership checks, install its KV and
   cached states, and inherit its provisional q1 top-k overlay.
5. Use the existing cached-suffix birth planner to promote accepted inputs to
   stage K and create their ordinary child. Re-run normal root selection and
   causal-ready filtering. No output token is committed by this hook.
6. The ordinary forward advances parent and bonus together. There is NO
   additional q2 forward or private target verifier. Subsequent q2/final
   rejection and causal commit still use the original pipeline rules.

The pinned owner/leased private q1 graph arena remains protected until
consumption or safe discard. A completed bonus snapshot is copied into the
ordinary state bank before another q1 tree can reuse the private buffers.
Default behavior is unchanged when the new option is `off`.

## Verification and measurement

- 114 related tests passed, one existing opt-in CUDA test skipped.
- Pure admission tests cover K=1/2/4/8/16, incomplete/mismatched ancestors,
  conflicting cache roots and capacity limits, without mutating live lanes.
- Pipeline simulations cover (S,K)=(8,1),(16,2),(32,8),(64,16), including
  final rejection. They assert parent, bonus and its cached successor appear
  in the SAME normal forward at stage K, and committed IDs remain correct.
- `bonus_q2_join_ordinary_rows` counts joined bonus ROOTS actually observed
  in the ordinary active batch (not all accepted suffix nodes).
- `bonus_q2_join_inputs` counts all published q1 inputs. It is not final
  acceptance, not cycles saved, and not a claim of extra model work saved.
- Waiting and early-publication CPU time are measured separately. Event-span
  overlap is not proof of simultaneous SM occupancy or equal wall-time gain.

Matched six-arm screens use GPU5 (cap192, reversed candidate order) and GPU9
(cap384, normal order), three prompts (IDs2/3/6), one round, official exact
chat templates, normal EOS, deterministic greedy, S32/K8, nodes16/depth14,
gate2, q1-only updates, and identical fusion graph capture widths1/4/16.
The cap192 code answer reaches the cap; do not call that screen all-natural
EOS or average the two caps into one matched throughput number.

Artifacts, including source archives/hashes and complete outputs:

- `results/q1_bonus_q2_join_gpu5_20261002_v1`
- `results/q1_bonus_q2_join_gpu9_20261002_v1`

Run with `scripts/benchmark_q1_bonus_cross_cycle.py --join-q2`. All arms use
a fresh same-card LoopSpec reference. New normalized q1 work metrics avoid
counting deferred bonus passes/model-event time twice.

## Results: GPU9, cap384, all requests stop naturally

All arms generate the same IDs (604 decode tokens total, excluding prefill's
first output per request). These are three-prompt screens, not a full task
accuracy benchmark or a statistically established throughput improvement.

| Arm | tok/s | Total cycles | Extra grouped commits | Ordinary core graph launches |
|---|---:|---:|---:|---:|
| LoopSpec | 19.2363 | 706 | 0 | not instrumented here |
| Tree only | 19.9114 | 630 | 76 | 5032 |
| Same-cycle bonus | 19.4219 | 615 | 91 | 4912 |
| Cross-cycle, late consumption | 19.3165 | 632 | 74 | 5056 |
| Cross-cycle, ready-only join | 19.3975 | 630 | 76 | 5040 |
| Cross-cycle, dependency-wait join | 19.5763 | 615 | 91 | 4920 |

No dedicated q2 graph is added. Compared with late consumption, wait-join
removes17 cycles and136 ordinary core launches (=17*K). A cycle containing
only cached/private-tree work can have no ordinary core launches, so ordinary
launch counts need not equal K*cycles in every arm.

| Join-specific measurement | ready | wait |
|---|---:|---:|
| Candidate checks | 28 | 29 |
| Deferred because event incomplete | 26 | 0 |
| Dependency/capacity holds | 0 | 0 |
| Joined roots, aligned with parent | 2 | 29 |
| Joined roots observed in ordinary batch | 2 | 29 |
| Published accepted q1 inputs | 5 | 40 |
| Finish dependency wait | 0.008 ms | 1091.4 ms |
| Join preparation including finish | 2.6 ms | 1127.4 ms |

The wait-join arm launches31 bonus tasks:29 consumed and2 safely discarded.
Ready-only launches29:28 consumed (2 early,26 late) and1 discarded.

Versus late cross-cycle consumption, wait-join gains1.35% tok/s in this screen.
Versus same-cycle joining it gains0.80%; q1 forward passes drop82→78, total
target rows859→795 and total q1 model-event duration5.383→5.089s. Those four
fewer passes are main-tree calls (51→47); bonus passes remain31. The new child
and cache publication timing changes subsequent tree admission, so this is
not an isolated kernel-speed gain.

Wait-join is still1.68% slower than tree-only. It restores the aligned grouped
commits but waits for the bonus to finish before queuing the ordinary batch.
Ready-only avoids that cost but only2/28 opportunities are ready at this
deadline. The remaining bottleneck is producing usable bonus q1 state early
enough, not a missing ordinary q2 batch-join mechanism.

## Results: GPU5, cap192

Same prompt IDs and fresh same-card reference; arithmetic answers stop
naturally, while the code answer reaches192 in all arms.

| Arm | tok/s | Total cycles |
|---|---:|---:|
| LoopSpec | 19.3211 | 531 |
| Tree only | 19.4315 | 486 |
| Same-cycle bonus | 19.0907 | 476 |
| Cross-cycle, late consumption | 18.9981 | 487 |
| Cross-cycle, ready-only join | 19.1831 | 485 |
| Cross-cycle, dependency-wait join | 19.2076 | 476 |

Ready-join handles2/20 opportunities without waiting;18 fall back. Wait-join
handles21/21 and publishes29 q1 inputs, with767.4ms dependency wait. Ordinary
core launches487*8=3896 fall to476*8=3808, with no extra q2 batch. All IDs match.

## Outcome and next boundary

The requested structural path is implemented and tested, including generic
S/K scheduling and rejection. Across both cards,36 requests complete and all
30 fusion requests match their same-card reference. The source hash remains
unchanged throughout both screens; archived sources match tested code.
Lifecycle, normalized q1-work and joined-root/batch-observation counters are
checked for conservation.

Keep both new policies opt-in: neither outperforms tree-only here. The next
experiment should move bonus production/transfer earlier (or keep its data
dependencies on GPU until the first actual consumer) while preserving the
ordinary-batch join. Do not recover lead by adding a separate serial q2 pass,
and do not present wait-join as fully hidden computation.

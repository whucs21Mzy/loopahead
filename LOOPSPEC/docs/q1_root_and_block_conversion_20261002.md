# q1 roots, ancestor reliability, and multi-token pipeline conversion

## Intended mechanism and safety boundary

The goal is q1 early/bonus logits → a reliable automaton tree → multiple q1
states reused as one causal wavefront cohort → ordered full-target commits in
fewer pipeline cycles. It is not to replace q1 verification with q2, or to
authorize final output using a heuristic 90% agreement rate. Ordinary final
predictions and role-specific KV readiness remain authoritative.

Root survival, q1 prediction accuracy given a valid input prefix, tail-bonus
accuracy, final-input cache reuse, and extra tokens committed per cycle have
different denominators. A tree root rejected because an ancestor changed is
not evidence that its q1 conditional distribution was inaccurate.

## Implementation

- `LOOPSPEC_Q1_TREE_ROOT_POLICY=birth` preserves the original launch schedule.
- `q1_frontier` chooses only real, uncomputed q1-born roots after final pruning.
- `reliable` also considers real q2/final children as root-placement hints;
  their tree is still verified only through q1 and the automaton uses q1 only.
- `committed` is a control: wait until the root's entire input prefix is known.
- Already-computed hidden/KV, pending trees and prefetched q1 rows are never
  reset to stage0. One pending tree is selected, with explicit live-row reserve.
- Canonical committed input prefix is checked before using ancestor evidence.
  A logical ancestry edge entirely within that prefix may have been collapsed
  by block bonus reparenting; older q2 disagreement does not undo a final choice.
- New CPU-only counters record actual root origins, q1→final and bonus→final
  comparisons on valid prefixes, and per-cycle ordered commit group sizes.
  They add no GPU tensor readback, synchronization or extra model forward.

All changes are opt-in; original graph/pipeline paths remain available. Tests
cover pruning order, no rewinding, full-context mismatches, sampling exclusion,
committed collapsed ancestry, and conditional final-prediction accounting.
Revision 2 CPU suite: 412 passed, 42 skipped, 32 subtests passed (GPU tests not counted).

## Initial screening, revision 1

Raw directory: `results/q1_root_frontier_gpu589_20261002`.
Official chat template, normal EOS, cap384, five prompts, one round, GPU9.
Raven S=32, K=8 (q1 after 8 loops), q2 after 16, fixed 16-node depth14 spine,
gate2, history support1, q1-only logit updates, causal ordinary width64.
Each row uses the same-GPU K8 LoopSpec control. All 5 outputs stop naturally
and fusion output IDs exactly match the control. No independent HF parity or
full benchmark accuracy claim is implied.

| arm | decode tok/s | total cycles | tree calls | mean local path (root included) | selected roots | extra grouped tokens |
|---|---:|---:|---:|---:|---:|---:|
| LoopSpec K8 | 18.639 | 1323 | 0 | — | — | 0 |
| q1-born gated | 19.039 | 1209 | 87 | 2.920 | 76 | 114 |
| late q1-only frontier | 19.050 | 1209 | 87 | 2.920 | 76 | 114 |
| reliable frontier + q1 updates | 19.064 | 1208 | 90 | 2.867 | 78 | 115 |
| reliable frontier, n-gram only | 18.798 | 1219 | 98 | 2.439 | 83 | 104 |
| committed roots only | 18.571 | 1323 | 2 | 1.000 | 2 | 0 |

The reliable arm's 90 roots comprise 86 q1, 2 q2, 2 final origins. Conditional
q1→final accuracy is 172/193=89.12%; tail bonus is 57/65=87.69%. Ordinary
committed q1 predictions match 950/1099=86.44%. These are not universal Raven
rates: corrected K4 previously measured 776/1099=70.61% on these same prompts.

The 115-cycle decrease exactly matches the 115 extra tokens committed in
multi-token cycles; 46 cycles commit multiple tokens. Ordinary q1 agreement
is unchanged. This is evidence of batching previously computed target states,
not changing final authorization. The new root policy itself adds little here:
the q1-only frontier matches the original gated schedule's tree counts and
cycles, while reliable adds four non-q1-origin roots. Do not attribute the
whole improvement to root ranking.

Enabling early q1 updates improves this screen by 1.41% vs n-gram only, with
11 fewer cycles and a longer local path using fewer tree calls. The complete
fusion improves 2.28% over same-schedule LoopSpec, **not n-fold**. Only 193
valid tree input rows out of 1099 decode tokens were covered; target execution
and additional tree work remain substantial. Larger repeated confirmation is
needed before treating these timing differences as robust.

### What "block" actually ran

Independent private block verifier calls were **zero** in these Raven arms,
including the short arm named `forced_private_block`. Its short comparison
(two EOS prompts, cap192) was 19.209→19.977 tok/s, total cycles308→265, and43
extra grouped tokens, but this must NOT be attributed to an unused private
TARGET_VERIFY path. Cached q1 suffix states join the existing **ordinary
causal multi-token wavefront**, run later core/final stages together, and
commit in dependency order. This is a shared-computation block pipeline,
different from launching a separate target block graph.

### Quality limits

The shopping prompt is answered incorrectly by the baseline and all exact-ID
fusion arms. Two arithmetic answers are not parsed by the simple answer
checker. Normal EOS and ID parity establish matched serving comparisons,
not good answer accuracy. Old wrong-architecture/repetitive forced-length
Raven 120 tok/s measurements are not a correctness baseline.

## Revision 2 confirmation and known Ouro issue

Directory: `results/q1_root_confirmation_gpu59_20261002`; manifest contains
the serving-source SHA256. Frozen source archive SHA256:
`cadcb13bfd37d0cfbc685d39940838382307239e5d778a5b746336a6efb77c9d`.

GPU8 is occupied by an unrelated process; no processes were killed or memory
limits raised. GPU5 runs Ouro ancestry regression plus Raven K4 recovery;
GPU9 runs fresh K8 control, q1-update fusion and n-gram-only fusion on all
eight prompts for two rounds. Raw requests, token IDs and per-request
counters are retained. Offline `scripts/summarize_tree_survival.py` checks
`grouped_commit_cycles + extra_committed_tokens == decode_tokens` per request.

The first committed-boundary fix was insufficient for Ouro: new selectors
still encountered a discontinuous physical ancestry edge while an independent
block bonus wavefront was alive. Default birth/private block completed two
EOS prompts with exact control IDs (135.933→125.409 tok/s, mean cycles
144→123.5), but the new root selectors failed. Their failed arms are excluded;
they are not stable defaults or speedup evidence. The next fix must distinguish
unresolved block bonus ancestry from an eligible adjacent logical root, without
weakening role KV or final-prefix checks. Exception-only diagnostic timings
are not performance results.

### Completed revision 2 confirmation

All 8 prompts, 2 rounds, cap384, official exact chat, natural EOS in all 16
requests per arm. Same GPU9/K8 control; all fusion output IDs are identical.
These 3070 decode tokens are the total across requests, not a forced 3k output.

| arm | tok/s | total cycles | trees | mean local path | valid-input q1→final | extra grouped tokens |
|---|---:|---:|---:|---:|---:|---:|
| LoopSpec K8 | 18.692 | 3680 | 0 | — | — | 0 |
| reliable roots, n-gram only | 18.861 | 3382 | 292 | 2.336 | 496/552 (89.86%) | 298 |
| reliable roots, early q1 updates | 19.061 | 3350 | 270 | 2.696 | 512/570 (89.82%) | 330 |

Early q1 updates improve throughput by 1.06% over n-gram only, with32 fewer
cycles. Both maintain almost the same conditional q1/final agreement. The
changing quantity is automaton→q1 path quality: longer verified local paths
using fewer calls, and more extra grouped commits. Against native K8 LoopSpec,
throughput improves1.97% and cycles decrease8.97%;330 fewer cycles equals330
extra grouped tokens. Root survival is240/270=88.89%, tail bonus182/206=88.35%.
Private block calls remain zero: this is ordinary causal wavefront reuse.

The tree arm executes118128 ordinary recurrent rows vs120512 in the control,
but also4320 tree graph rows through q1 depth8. A crude core-row proxy therefore
increases120512→152688 (+26.7%); this is not FLOPs or a GPU-time measurement.
Tree model events total21.57 seconds, not necessarily uncovered critical-path
time. Tree launch host time is0.72 seconds. Only570 valid tree-input rows are
reused out of3070 decode tokens. These measurements explain why saving cycles
alone has not established n-fold wall-time acceleration.

The recovered GPU5 K4 screen is worse: LoopSpec19.101 tok/s/447.8 cycles per
request; gated birth18.669/433.4; reliable roots18.555/432.0. All exact IDs and
natural EOS. Root survival56/110=50.91%. Root ranking alone is not a speedup
and adding eligible roots without enough useful computation can lose time.

### Revision 3: unresolved private bonus admission

Exception-only diagnosis captured committed position16, candidate root24,
its bonus ancestor23 physically parented to the block root17. This is a
legitimate unresolved block jump, not an immediate ordinary-token edge.
The admission helper now recognizes it only when the explicit bonus marker,
positive index jump and entire parent context prefix all match. The root
selector returns ineligible, **without** changing/pruning that wavefront's
hidden, KV or stage. After final commits reach the bonus, the same descendant
can become eligible under the canonical committed-prefix check. Other context
or index mismatches and cyclic ancestry still raise errors.

Frozen revision3: `results/q1_root_bonus_fix_gpu59_20261002/source_snapshot.tar.gz`,
SHA256 `0e99cb056721934f176fd6f0dff347ed2ac6582ea3a6b8fe1d8c1b544841b13d`.
Its fresh two-EOS-prompt same-GPU Ouro/Raven regression records remain separate
from the complete revision2 timing ablation. No diagnostic instrumentation is
enabled in this regression.

Regression complete, both workers exit0; all5 arms (controls included) stop
naturally on both prompts and all fusion output IDs match same-GPU controls.

| model/arm | tok/s | total cycles | independent block calls | extra grouped tokens |
|---|---:|---:|---:|---:|
| Ouro LoopSpec | 137.595 | 288 | 0 | 0 |
| Ouro late q1-only roots | 126.366 | 247 | 13 | 56 |
| Ouro reliable roots | 129.037 | 242 | 13 | 60 |
| Raven K8 LoopSpec | 19.160 | 308 | 0 | 0 |
| Raven K8 reliable roots | 19.828 | 265 | 0 | 43 |

Ouro's reliable arm adds one q2-origin and one final-origin root while keeping
29 tree calls; relative to q1-only it saves5 more cycles and accepts4 more
block tokens. Both still lose throughput to LoopSpec despite fewer cycles.
Unlike Raven's ordinary-causal grouped commits, Ouro actually ran13 separate
block verifications. This short regression establishes that the crash is
fixed for these cases, not universal numerical parity: the earlier five-prompt
Ouro birth/private-block screen had output-ID differences from LoopSpec.
Full CPU suite after revision3:414 passed,42 skipped,32 subtests passed.

## Next discriminating experiments

1. Eight-prompt q1/n-gram confirmation completed; expand/rotate repetitions
   before claiming a robust timing effect. Keep K4 and K8 controls separate.
2. The two-prompt unresolved-bonus regression passed on Ouro and Raven. Expand
   it before promoting root policies; preserve known broader Ouro numerical
   parity limitations rather than treating this bounded pass as proof.
3. Increase reliable q1-bonus-root coverage without resetting in-flight lanes;
   measure launch→valid final inputs→extra grouped tokens, not just local length.
4. Only then merge/stage later K-step ordinary causal batches and shrink actual
   graph widths. Require lower uncovered target work or wall time in addition
   to fewer cycles. A private block graph should run only when it saves work
   not already present in the ordinary multi-token wavefront.

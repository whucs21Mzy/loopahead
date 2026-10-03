# Bonus q1 K-step batching and early launch

This experiment keeps corrected Raven S32/K8, tree16/depth14/reserve2,
gate2/minimum probe length2, q1-only automaton updates, full target commits,
official chat and normal EOS. It optimizes the real bonus-input q1 computation,
not the tail logits that merely predict that input.

## Three distinct changes

- `LOOPSPEC_Q1_TREE_BONUS_CORE_GROUP=1`: capture K consecutive core
  applications in one private CUDA graph. Every core stage retains its own
  request mapping, prefix and physical KV slots. Pre/post remain separate.
  K=1 needs no extra group graph. The graph processes one causal bonus input;
  **this is batching K stages, not falsely treating K sequential tokens as
  independently known inputs or batching multiple unrelated bonus tokens**.
- `LOOPSPEC_Q1_TREE_BONUS_OVERLAP=1`: reserve all K+2 role slots in one shared
  allocator operation before normal graphs are queued, with an explicit ready
  event. After normal graphs are submitted, consume the main tree, compact its
  selected role prefixes and snapshot its hidden/injected state on the private
  q1 stream. Launch bonus using the pre-reserved locations without touching the
  ordinary stream's non-atomic allocation cursor. Queue bonus selection now,
  but finish/commit KV ownership only after normal decision handling.
- Keep logical root cursor lengths unchanged while the bonus is in flight.
  The finish phase checks they have not advanced before temporarily exposing
  the extended prefix to commit the task's ownership. Ordinary cached births
  then borrow the new bonus slots/state. No q2/final cursors advance privately,
  rejected branches teach no authoritative n-grams, and only final validation
  authorizes output tokens.

All new options default off. `LOOPSPEC_Q1_TREE_BONUS_CAPTURE_CORE_GROUP=1`
captures the same extra graph for inactive controls to isolate execution from
capture shape/pool effects. The overlap arm holds a snapshot because a
width-one main tree can alias singleton pre/post replay buffers. The ordinary
and private graphs have independent mutable attention scratch/input/output;
shared model weights and physical KV pool use disjoint reserved slots.

This does **not** guarantee that bonus overlaps the normal wavefront: it is
causally behind the main tree, which may finish after normal work. Preparation
still waits for the main tree's compact selection on the host. Event-span
intersection measures the realized overlap, not concurrent SM utilization.
Only wall-time throughput establishes actual acceleration.

## Checks and matched screen

CPU suite:456 passed,42 skipped,32 subtests passed, all GPUs hidden. Added tests
cover K1/4/8/16 batched slot reservation, cursor/ownership restoration on
success/failure, changed-cursor rejection, early buffer snapshotting, skipped
probe reservation release, and launch/finish separation.

Results directory: `results/q1_bonus_overlap_gpu59_20261002`. GPUs5/9 are used;
GPU8 was occupied by another task and untouched. Each card gets a fresh
LoopSpecK8 control, then matched-capture tree-only, original serial bonus,
K-group serial bonus, K-group early-launch bonus. Candidate order is reversed
on card9. Three prompts (IDs2/3 arithmetic and6 code mixed), cap384, one round
per arm/card. This is a mechanism screen, not a full benchmark or a new HF
reference run. Compare output IDs to same-card target controls, grouped extras,
cycles, actual q1 passes, core launches, GPU model time, overlap/uncovered span,
finish wait and early preparation host time. Full request texts are retained.

Source and digest are frozen in the result manifest and `source.tar.gz`.
## Completed singleton K-graph result

Both workers completed30 requests, all normal EOS and exact output IDs versus
same-card LoopSpec controls. Per-card counts are identical; tok/s below is the
mean of cards5/9 (one round,604 decoded tokens per arm/card).

| Arm | tok/s | total cycles | bonus passes | bonus core launches |
|---|---:|---:|---:|---:|
| LoopSpecK8 |19.284|706|0|0|
| Matched-capture tree only |19.917|630|0|0|
| Original serial bonus |19.383|615|33|264|
| K-group serial bonus |19.392|615|33|33|
| K-group early-launch bonus |19.369|615|33|33|

All bonus variants preserve91 grouped extra tokens and maximum commit group9,
versus76 and8 without bonus. K-group removes231 core graph launches/card but
does not reduce the actual K8 model arithmetic: bonus model time remains
about1.44s/card (~43.7ms/pass). The early-launch arm records **zero** event-span
overlap and ~1.448s uncovered bonus span/card. On card9 the main tree itself
overlaps3.984s of its4.274s execution span, with0.116s beyond ordinary role
windows in aggregate. Thus the dependent bonus starts after that window, not
alongside it. Mandatory main-selection waiting is still2.57s host time/card,
separate from the bonus finish wait of1.36s. These times overlap other work
and must not simply be added to wall time.

This is not a throughput improvement: merging launches and removing allocator
serialization cannot create a window after a main tree that already occupies
almost the entire ordinary role window. The options remain experimental/off.

## Actual bonus token-row batching follow-up

`LOOPSPEC_Q1_TREE_BONUS_NODES=4` optionally retrieves a small continuation
tree rooted at the **actual** main-tree tail prediction. It uses only the
existing automaton and contextual q1 rows as proposals, under the complete
bonus input context. There are no fabricated bonus logits or guessed hidden
states. At most4 inputs are causally verified together at q1 depth, clipped to
the root's remaining reserved lane capacity and output cap. Main tree budget
stays16; all extra verification rows/costs are explicitly counted.

Capture widths1/4/16 and bonus K-group graphs1/4 are matched between controls
(`LOOPSPEC_Q1_TREE_BONUS_CAPTURE_NODES=4`). A root-only continuation uses
width1, not padded width4. Pre-reservation is a single operation for40 role
slots at K8; unused rows are released before replay, and rejected/offpath rows
are released by normal selected-path finish. Only verified accepted input
hidden/KV is appended to the ordinary cached cohort; final authorization is
unchanged. This is batching proposal inputs within one causal bonus task, not
pooling unrelated requests or arbitrarily computing unknown next inputs.

Follow-up directory: `results/q1_bonus_batch4_gpu59_20261002`; same prompts,
fresh target reference per card, matched-capture tree-only, bonus singleton
and adaptive4. CPU suite now463 passed,42 skipped,32 subtests passed, with
GPUs hidden. Added checks include width4 reservation trimming and exact
full-context proposal construction bounded to remaining lane capacity.

## Completed adaptive4 result

Both workers exited0. All24 requests stop naturally; every fusion output ID
matches its fresh same-card LoopSpec control. Mean tok/s over cards5/9, counts
per card (604 decoded tokens, one round):

| Arm | tok/s | cycles | main + bonus q1 passes | bonus accepted inputs | maximum final group |
|---|---:|---:|---:|---:|---:|
| LoopSpecK8 |19.264|706|0|0|1|
| Matched1/4/16 capture, tree only |19.926|630|54+0|0|8|
| K-group singleton early launch |19.358|615|53+33|33|9|
| K-group adaptive4 early launch |19.487|615|51+31|42|11|

Adaptive4 has9 multi-row passes out of31:22 singleton inputs plus20 accepted
inputs across those9 passes. It verifies58 actual candidate/graph rows and
accepts42 inputs, or1.355 inputs/pass, versus1.0 for singleton. It does **not**
compute or accept4 inputs on every pass. Total graph rows (main+bonus) fall
866→859 and total q1 passes86→82. The final nonroot tree-input attribution
remains91, grouped extras91 and cycles615; the longer q1 groups reorganize
where work is done, rather than increase total final conversion here.

Bonus model event time averages1.443→1.357s/card (~6% lower), uncovered bonus
span1.447→1.361s. Main+bonus model event sums5.630→5.376s (~4.5% lower), not
a claim about FLOPs or exclusive kernel duration: these spans include staging
and resource contention. The ordinary+tree core-row proxy stays29528 in both
bonus arms. Actual overlap is **zero in both cards**, including adaptive4.

Wall-time throughput rises~0.67% versus the matched singleton, but is still
~2.20% below tree only. One round per card is not enough to establish such a
small speed difference statistically. No new option becomes the default or
replaces the previous tree-only best configuration.

Source archive SHA256s:

- K-graph/early launch: `fc576732a5f5d0e40f6feb5f65774ced297eb601837bbbe605d570ac7b881c83`.
- Adaptive4: `db179c69119da6f55231c97f8027815ee2a34672d70836cba18e2725b572babc`.

After the frozen runs, raw pre-reservation counters were corrected to count
physical per-role slots, not role records. The adaptive4 archive's old raw
counter mixes these units; `summarize_tree_survival.py` normalizes directly
from launches × cap × (K+2) and actual replay widths. Correct totals are2040
pre-reserved/1460 unused-before-replay slots per card, versus530/200 singleton.
This accounting-only correction does not change graphs, math or scheduling;
raw experiment outputs and archives remain untouched.

## Remaining critical-path problem

The main tree and ordinary wavefront overlap, but bonus is causally behind
the main tree's chosen tail and entire selected role KV prefix. Moving its
launch ahead of CPU normal-decision readback cannot hide GPU work if the
ordinary role window is already over. Completion is still consumed in the
same forward cycle to append the bonus state before cached cohort births.

A genuine overlap experiment must carry the bonus task **across ordinary
cycles**, protect its root mapping/slot ownership and graph outputs until
first use, and let an independent next ordinary wavefront run before waiting.
It must check whether the bonus arrives at the same intended stage lead: a
late bonus that loses one K-step batch merely shifts waiting to the next lane.
Another possible route is merging multiple useful bonus inputs into a native
wide ordinary batch at ready role boundaries, with exact stage/full-prefix
metadata. Neither is implemented by the same-cycle early-launch prototype;
its name/config flag denotes scheduling intent, not proven overlap.

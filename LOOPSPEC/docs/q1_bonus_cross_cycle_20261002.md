# Raven q1 bonus: cross-cycle lifecycle prototype

## Scope and invariant

Opt-in `LOOPSPEC_Q1_TREE_BONUS_CROSS_CYCLE=1`, together with bonus probe,
early launch and the ordinary causal wavefront. Defaults remain unchanged.
This is an ordinary-wavefront experiment, not independent target-block
verification. Full final predictions still authorize all output tokens.

Previously, main-tree selection launched the bonus and joined it in the same
`forward`. The new path publishes the main accepted q1 states without that
join. A task pins the original owner's role KV and leases the private q1 graph
arena. No other q1 tree can overwrite its input/output/scratch buffers while
it is outstanding. The ordinary graph arena remains usable.

On the next cycle, only a stage-zero, uncomputed descendant with matching
token, absolute index and complete context can consume the task. Other lanes
run in the ordinary batch first; bonus consumption occurs afterward. The
existing per-role logical-cursor checks remain active. Selected physical KV
is attached to the pinned owner and then mapped onto the actual descendant.
The normal pipeline, not the task, creates the next child and authorizes
final commits. A bonus probe does not recursively launch another probe.

If rejection/EOS removes the matching consumer, drain the task before
allocator reuse. Do not publish a lane state or automaton update from a
discarded result. Main-path snapshots have a separate readiness event, so
publishing them waits for their copies but not for the subsequent bonus GPU
work. Only one deferred task is permitted at a time.

## Tests and reproducibility

- 97 related tests passed; one existing test skipped.
- Unit coverage: exact identity, ancestry, already-advanced lanes, ambiguous
  consumers, graph-arena exclusion, drain-before-release, no recursive bonus,
  and main-path publication without joining the bonus.
- Existing role-prefix tests cover K=1/4/8/16, including failure restoration.
- GPU driver: `scripts/benchmark_q1_bonus_cross_cycle.py`.
- GPU 5: `results/q1_bonus_cross_cycle_gpu5_20261002_v1`, cap192, candidate
  order cross-cycle / same-cycle / tree. Two arithmetic prompts and one code
  prompt. Normal EOS; the code prompt reaches the cap in every arm.
- GPU 9: `results/q1_bonus_cross_cycle_gpu9_20261002_v1`, cap384, reverse
  candidate order. Results are reported separately; do not average different
  output caps into a purported matched speedup.
- Each directory preserves its source archive/hash, manifests, commands,
  full text, token IDs, timings and counters. No model download or proxy is
  needed. Each arm uses a fresh same-card LoopSpec reference and matched graph
  captures (1/4/16 rows for fusion arms).

## GPU 5 screen (3 requests, cap192)

| Arm | Decode tok/s | Total cycles | IDs vs LoopSpec |
|---|---:|---:|---|
| LoopSpec | 19.3171 | 531 | reference |
| Main tree only | 19.4920 | 486 | exact |
| Same-cycle bonus, up to4 nodes | 19.1057 | 476 | exact |
| Cross-cycle bonus, up to4 nodes | 19.1708 | 487 | exact |

| Bonus metric, summed over 3 requests | Same-cycle | Cross-cycle |
|---|---:|---:|
| Bonus passes | 22 | 20 |
| Accepted bonus inputs | 30 | 25 |
| Bonus model event duration | 959.7 ms | 1470.8 ms |
| Intersection with ordinary GPU event window | 0 ms | 1332.9 ms |
| Bonus event span outside that window | 963.0 ms | 142.5 ms |
| Host wait at bonus finish | 845.6 ms | 1.2 ms |
| Main selection / early-prepare host time | 1683.3 ms | 1531.8 ms |

All 20 deferred tasks were consumed one cycle after launch. None was
discarded in this small sample. Rejection cleanup is unit tested but this
screen does not establish its frequency or GPU cost.

The lifecycle genuinely crosses a cycle boundary and reduces the explicit
bonus join. It does NOT yet improve throughput over the tree-only control.
Cross-cycle versus same-cycle is only +0.34%, with one sample per prompt;
do not claim a statistically established speedup.

## GPU 9 screen (3 requests, cap384, all normal EOS)

These are matched same-card measurements, separately from the cap192 screen.
Each arm decodes 604 tokens in total, excluding the first prefill token of
each request. All nine fusion outputs have exact IDs versus the fresh target.

| Arm | Decode tok/s | Total cycles | Extra grouped commits |
|---|---:|---:|---:|
| LoopSpec | 19.2234 | 706 | 0 |
| Main tree only | 19.9323 | 630 | 76 |
| Same-cycle bonus, up to4 nodes | 19.4485 | 615 | 91 |
| Cross-cycle bonus, up to4 nodes | 19.3376 | 632 | 74 |

| Bonus metric, summed over 3 requests | Same-cycle | Cross-cycle |
|---|---:|---:|
| Bonus passes | 31 | 29 |
| Accepted and published bonus inputs | 42 | 36 |
| Bonus model event duration | 1359.0 ms | 2121.8 ms |
| Intersection with ordinary GPU event window | 0 ms | 1900.0 ms |
| Bonus event span outside that window | 1363.0 ms | 228.0 ms |
| Host wait at bonus finish, including discard | 1232.6 ms | 42.8 ms |
| Main selection / early-prepare host time | 2537.7 ms | 2195.9 ms |

29 tasks launched; 28 consumed after one cycle and one safely discarded. The
GPU screen therefore exercises both consumption and cancellation. Compared
with same-cycle bonus, uncovered event span drops 83.3%, but cycles increase
17 and throughput falls 0.57%. Compared with tree-only, throughput falls 2.98%.
The two small screens do not establish a throughput benefit. Leave disabled.

## Why the gain is not yet a throughput gain

With same-cycle joining, main path and bonus enter stage8 together. With
deferred consumption, the main path reaches stage16 while the bonus is only
installed at stage8. This can split a previously aligned final-commit group.
The sample uses 11 more cycles than same-cycle joining. The model event time
also rises, but work shapes and counts changed, so this is not an isolated
measurement of SM contention.

CUDA event-window intersection is not a profiler measurement of simultaneous
SM occupancy, and is not automatically hidden wall time. Host preparation and
GPU event durations overlap; they must not be added as disjoint costs.

The next useful experiment is preserving bonus stage lead while reusing the
ordinary wide batch, without blindly inserting an extra serial q2 graph.
Success must improve both the actual final-commit ledger and end-to-end
decode time, not only eliminate the explicit CPU wait.

## Counter caveat for this prototype's archived runs

The archived v1 cross-cycle arm counts a consumed deferred bonus as its own
`q1_tree_calls` and survival cohort. Same-cycle appends it to the main cohort.
Thus cross-cycle total q1 passes are `q1_tree_calls`, whereas same-cycle total
passes are `q1_tree_calls + bonus_probe_calls`. Cross-cycle q1 GPU model time
also already includes consumed bonus time. Do not add that time twice or
compare average cohort lengths without correcting this denominator. Final
output IDs, total cycles, decode throughput and the dedicated bonus event
counters have the same meaning across arms.

After those archived screens, a telemetry-only addition exposes consistent
`q1_tree_main_calls`, `q1_total_forward_passes`, `q1_total_target_rows`,
`q1_main_model_event_seconds` and `q1_total_model_event_seconds` for new runs.
These include discarded physical work without double counting consumed
bonus passes. Unsupported private target-block/two-cycle combinations are
also explicitly rejected. Neither change alters this supported ordinary
wavefront's model computation or scheduling.

Final-code validation directory:
`results/q1_bonus_cross_cycle_gpu5_20261002_final_validation`. This reuses the
GPU9 reference for ID validation only, not a fresh same-card timing control.
All three outputs stop naturally and match the reference IDs exactly; total
cycles remain 632. Lifecycle conservation checks pass. The service initially
filtered the new normalized metric names; its export allowlist was then
fixed and unit tested. Reconstructing totals from the preserved primitive
counters gives 45 main-tree calls, 74 total q1 passes and 773 target rows,
including the discarded four-row bonus. Raw artifacts are not rewritten.
Across the two matched screens and this validation there are 27 model
requests (24 matched-screen requests and 3 validation requests); all finish.

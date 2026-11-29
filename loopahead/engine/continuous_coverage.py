"""CPU-only, unique FINAL coverage of physically reused q1 tree states.

PipelineLane.index names the OUTPUT prediction: lane 1 processes completion
token 0 and predicts token 1. Prefill's token 0 is not a decode FINAL event, so
the default denominator starts at 1 and excludes prefill. Coverage means the
committed lane actually consumed a cached q1 state, NOT that a speculative
tree merely contained its input. It does not prove GPU savings or prediction
agreement. Root inputs count as physical reuse; optional root metadata keeps
them separate from the genuinely additional tree inputs.

confirmed_* is a stricter, separate output-token metric: physical cache reuse
AND an available lane.first_token equal to the FINAL prediction. A corrected
q1 prediction or unavailable q1 prediction breaks the confirmed run without
breaking physical coverage. Both ratios exclude prefill from the denominator.

No per-cohort sum can double-count an output position. The ledger streams run
and cycle summaries, retaining only the previous committed context and cache
ownership for uncommitted positions. retain() may additionally prune dead
branches, but callers must include held/pending-final lanes. Context tuples
are referenced, not copied into a historical per-token log.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class _CacheUse:
    context: tuple[int, ...]
    token: int
    cohort: object = None
    is_root: bool | None = None


class ContinuousCoverageLedger:
    """Call cache_used only when a q1 cache is physically consumed.

    committed/observe_final must see every decode FINAL in canonical order.
    Unknown provenance remains unknown, rather than guessing that a cached
    row was non-root. metrics(total_cycles) can include the trailing cycles
    after the last commit; close(total_cycles) also releases pending ownership.
    All cycle numbers are one-based ordinary pipeline-cycle counters.
    """

    def __init__(self, *, start_index=1):
        if start_index < 0:
            raise ValueError("start_index must be nonnegative")
        self.start_index = self._next_index = start_index
        self._pending = {}
        self._expected_context = None
        self._last_cycle = self._cycle_size = self._cycle_covered = 0
        self._covered_run = self._gap_run = self._confirmed_run = 0
        self._last_covered_cohort = None
        self._last_covered_cycle = None
        self._previous_covered = False
        self._closed = False
        self._total_cycles = None
        self.counts = dict.fromkeys((
            "committed_positions", "covered_positions", "uncovered_positions",
            "covered_root_positions", "covered_nonroot_positions", "covered_unknown_positions",
            "covered_runs", "covered_runs_ge2", "covered_runs_ge3", "max_covered_run",
            "covered_run_tokens_ge2", "covered_run_tokens_ge3",
            "covered_q1_compared", "covered_q1_matched", "covered_q1_mismatched", "covered_q1_unknown",
            "confirmed_positions", "unconfirmed_positions", "confirmed_runs",
            "confirmed_runs_ge2", "confirmed_runs_ge3", "max_confirmed_run",
            "confirmed_run_tokens_ge2", "confirmed_run_tokens_ge3",
            "uncovered_runs", "max_uncovered_run", "internal_gaps", "internal_gap_tokens",
            "adjacent_covered_pairs", "adjacent_covered_same_cycle_pairs",
            "adjacent_covered_cross_cycle_pairs", "adjacent_covered_cycle_distance",
            "adjacent_cohort_transitions", "gapped_cohort_transitions",
            "commit_cycles", "covered_commit_cycles", "grouped_commit_cycles",
            "grouped_commit_tokens", "grouped_extra_tokens", "grouped_covered_tokens",
            "max_commit_group", "max_no_commit_gap", "cache_used_events",
            "cache_used_unique_lanes", "cache_used_duplicate_events", "cache_used_uncommitted_pruned",
        ), 0)

    @staticmethod
    def _identity(lane):
        context = tuple(lane.context)
        if not context or context[-1] != lane.token:
            raise RuntimeError("continuous coverage lane input/context mismatch")
        return (lane.index, lane.branch), context

    def cache_used(self, lane, *, cohort=None, is_root=None):
        if self._closed:
            raise RuntimeError("continuous coverage ledger is closed")
        key, context = self._identity(lane)
        if lane.index < self._next_index:
            raise RuntimeError("continuous coverage cache used after its FINAL position")
        old = self._pending.get(key)
        if old is not None:
            if old.context != context or old.token != lane.token:
                raise RuntimeError("continuous coverage cached lane identity changed")
            if ((cohort is not None and old.cohort is not None and cohort != old.cohort)
                    or (is_root is not None and old.is_root is not None and is_root != old.is_root)):
                raise RuntimeError("continuous coverage cache provenance changed")
            cohort = old.cohort if cohort is None else cohort
            is_root = old.is_root if is_root is None else is_root
            self.counts["cache_used_duplicate_events"] += 1
        else:
            self.counts["cache_used_unique_lanes"] += 1
        self.counts["cache_used_events"] += 1
        self._pending[key] = _CacheUse(context, lane.token, cohort, is_root)

    def retain(self, lanes):
        """Optional prune: lanes must include all held and pending FINAL rows."""
        branches = {getattr(lane, "branch", lane) for lane in lanes}
        dead = [key for key in self._pending if key[1] not in branches]
        for key in dead:
            del self._pending[key]
        self.counts["cache_used_uncommitted_pruned"] += len(dead)

    def committed(self, lane, token, cycle):
        if self._closed:
            raise RuntimeError("continuous coverage ledger is closed")
        key, context = self._identity(lane)
        if lane.index != self._next_index:
            raise RuntimeError("continuous coverage FINAL positions must be consecutive")
        if self._expected_context is not None and context != self._expected_context:
            raise RuntimeError("continuous coverage FINAL full context mismatch")
        if cycle < 1 or cycle < self._last_cycle:
            raise RuntimeError("continuous coverage FINAL cycles must be monotone and positive")
        cached = self._pending.get(key)
        if cached is not None and (cached.context != context or cached.token != lane.token):
            raise RuntimeError("continuous coverage FINAL cached input/context mismatch")
        covered = cached is not None
        c = self.counts
        c["committed_positions"] += 1
        c["covered_positions" if covered else "uncovered_positions"] += 1

        # A physically reused hidden/KV row remains useful when q1's argmax is
        # corrected later. Do not conflate that reuse with draft-output hits.
        q1_prediction = getattr(lane, "first_token", None)
        confirmed = covered and q1_prediction is not None and q1_prediction == token
        if covered:
            if q1_prediction is None:
                c["covered_q1_unknown"] += 1
            else:
                c["covered_q1_compared"] += 1
                c["covered_q1_matched" if confirmed else "covered_q1_mismatched"] += 1
        c["confirmed_positions" if confirmed else "unconfirmed_positions"] += 1
        if confirmed:
            c["confirmed_runs"] += self._confirmed_run == 0
            self._confirmed_run += 1
            c["max_confirmed_run"] = max(c["max_confirmed_run"], self._confirmed_run)
            for threshold in (2, 3):
                if self._confirmed_run == threshold:
                    c[f"confirmed_runs_ge{threshold}"] += 1
                    c[f"confirmed_run_tokens_ge{threshold}"] += threshold
                elif self._confirmed_run > threshold:
                    c[f"confirmed_run_tokens_ge{threshold}"] += 1
        else:
            self._confirmed_run = 0

        if cycle != self._last_cycle:
            c["max_no_commit_gap"] = max(c["max_no_commit_gap"], cycle - self._last_cycle - 1)
            c["commit_cycles"] += 1
            self._cycle_size = self._cycle_covered = 0
        if covered and self._cycle_covered == 0:
            c["covered_commit_cycles"] += 1
        self._cycle_size += 1
        self._cycle_covered += covered
        if self._cycle_size == 2:
            c["grouped_commit_cycles"] += 1
            c["grouped_commit_tokens"] += 2
            c["grouped_covered_tokens"] += self._cycle_covered
        elif self._cycle_size > 2:
            c["grouped_commit_tokens"] += 1
            c["grouped_covered_tokens"] += covered
        c["grouped_extra_tokens"] += self._cycle_size > 1
        c["max_commit_group"] = max(c["max_commit_group"], self._cycle_size)

        if covered:
            kind = "unknown" if cached.is_root is None else "root" if cached.is_root else "nonroot"
            c["covered_" + kind + "_positions"] += 1
            changed = (self._last_covered_cohort is not None and cached.cohort is not None
                       and self._last_covered_cohort != cached.cohort)
            if self._previous_covered:
                c["adjacent_covered_pairs"] += 1
                c["adjacent_covered_same_cycle_pairs" if cycle == self._last_cycle
                  else "adjacent_covered_cross_cycle_pairs"] += 1
                c["adjacent_covered_cycle_distance"] += cycle - self._last_cycle
                c["adjacent_cohort_transitions"] += changed
            else:
                c["covered_runs"] += 1
                if self._last_covered_cycle is not None:
                    c["internal_gaps"] += 1
                    c["internal_gap_tokens"] += self._gap_run
                    c["gapped_cohort_transitions"] += changed
            self._covered_run += 1
            self._gap_run = 0
            c["max_covered_run"] = max(c["max_covered_run"], self._covered_run)
            for threshold in (2, 3):
                if self._covered_run == threshold:
                    c[f"covered_runs_ge{threshold}"] += 1
                    c[f"covered_run_tokens_ge{threshold}"] += threshold
                elif self._covered_run > threshold:
                    c[f"covered_run_tokens_ge{threshold}"] += 1
            self._last_covered_cohort, self._last_covered_cycle = cached.cohort, cycle
        else:
            if self._gap_run == 0:
                c["uncovered_runs"] += 1
            self._gap_run += 1
            self._covered_run = 0
            c["max_uncovered_run"] = max(c["max_uncovered_run"], self._gap_run)

        self._previous_covered = covered
        self._last_cycle = cycle
        self._next_index += 1
        self._expected_context = context + (int(token),)
        # Drop every sibling at this settled position, not just the winner.
        for pending_key in [item for item in self._pending if item[0] <= lane.index]:
            del self._pending[pending_key]

    observe_final = committed

    def stats(self, total_cycles=None):
        horizon = self._total_cycles if total_cycles is None else total_cycles
        horizon = self._last_cycle if horizon is None else horizon
        if horizon < self._last_cycle:
            raise ValueError("total_cycles precedes the last FINAL")
        result = dict(self.counts)
        result.update(start_index=self.start_index, observed_cycles=horizon,
                      no_commit_cycles=horizon - result["commit_cycles"],
                      pending_cache_lanes=len(self._pending))
        result["max_no_commit_gap"] = max(result["max_no_commit_gap"], horizon - self._last_cycle)
        denominator = result["committed_positions"]
        for name, numerator in (("coverage_ratio", "covered_positions"),
                                ("coverage_ge2_ratio", "covered_run_tokens_ge2"),
                                ("coverage_ge3_ratio", "covered_run_tokens_ge3"),
                                ("confirmed_ratio", "confirmed_positions"),
                                ("confirmed_ge2_ratio", "confirmed_run_tokens_ge2"),
                                ("confirmed_ge3_ratio", "confirmed_run_tokens_ge3"),
                                ("grouped_commit_ratio", "grouped_commit_tokens")):
            result[name] = result[numerator] / denominator if denominator else 0.0
        compared = result["covered_q1_compared"]
        result["covered_q1_agreement_ratio"] = result["covered_q1_matched"] / compared if compared else 0.0
        return result

    def metrics(self, total_cycles=None):
        return {"q1_tree_continuous_" + name: value for name, value in self.stats(total_cycles).items()}

    def close(self, total_cycles=None):
        self.stats(total_cycles)  # Validate before changing lifecycle state.
        if total_cycles is not None:
            self._total_cycles = total_cycles
        elif self._total_cycles is None:
            self._total_cycles = self._last_cycle
        self._pending.clear()
        self._closed = True

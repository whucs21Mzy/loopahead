"""Translate LOOPAHEAD automaton trees into SGLang target-verify metadata.

This module is deliberately model-free.  A TARGET_VERIFY forward and the
subsequent KV/state handoff must be performed by the serving runtime; creating
the metadata alone does not enable tree decoding.
"""

from __future__ import annotations

from collections import Counter, OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Hashable, Protocol, Sequence

import torch

from .q1_evidence import Q1TopKEvidence, proposal_result


def parse_ngram_history_flag(value: str) -> bool:
    """Only historical token proposals, not contextual q1-logit indexing."""
    if value not in ('0', '1'):
        raise ValueError('q1 n-gram history switch must be 0 or 1')
    return value == '1'


class CandidateMemory:
    """Contextual q1-logit memory with branch-local speculative overlays.

    Verified n-grams live in the LOOPAHEAD trie; an optional longer history span
    adds deeper paths without changing the short-context launch-support count.
    Logit rows are kept separately,
    keyed by the last ``ngram`` tokens instead of a token ID alone. q1 rows can
    travel in a selected pipeline lane's overlay before final verification;
    only ``commit`` promotes rows into the request-global cache and inserts
    authoritative history.
    """

    def __init__(
        self, automaton, prompt_and_first: Sequence[int], ngram: int,
        *, online_updates: bool = True, promote_topk: bool = True,
        allow_branch_overlay: bool = True, history_span: int | None = None,
        branch_overlay_delay_cycles: int = 0,
        suffix_backoff: int = 0, suffix_min_support: int = 2,
        suffix_local: bool = False, suffix_longest: bool = False, suffix_mix: bool = False,
        suffix_cross_tier: bool = False,
        future_logits_mode: str = 'off',
        track_context_origins: bool = False,
        computed_logits_mode: str = 'off',
        context_witness_mode: str = 'off',
        history_enabled: bool = True,
        q1_update_timing: str = 'early',
        track_update_timing: bool = False,
    ):
        from .q1_update_timing import Q1UpdateTimingLedger, parse_q1_update_timing
        self.q1_update_timing = parse_q1_update_timing(q1_update_timing)
        # A timing treatment must not remove the original full-prefix commit
        # validation just because provisional caches are no longer allocated.
        self._validate_retained_context_on_commit = (
            online_updates and promote_topk and allow_branch_overlay
            and any(mode != 'off' for mode in (
                computed_logits_mode, future_logits_mode, context_witness_mode)))
        # Readouts/graphs/lane progress remain unchanged. These switches act
        # on proposal publication, across ALL early q1-cache channels.
        promote_topk = promote_topk and self.q1_update_timing != 'history_only'
        allow_branch_overlay = allow_branch_overlay and self.q1_update_timing == 'early'
        self.update_timing_ledger = Q1UpdateTimingLedger() if track_update_timing else None
        if not isinstance(history_enabled, bool):
            raise ValueError('q1 historical n-gram enablement must be boolean')
        if ngram < 2:
            raise ValueError("q1 tree n-gram must be at least 2")
        if history_span is not None and history_span < ngram:
            raise ValueError("q1 tree history span must be at least n-gram")
        if branch_overlay_delay_cycles < 0:
            raise ValueError("branch overlay delay must be nonnegative")
        if suffix_backoff < 0 or suffix_backoff >= ngram or suffix_min_support < 1:
            raise ValueError('invalid q1 suffix-backoff length/support')
        self.automaton = automaton
        self.ngram = ngram
        self.history_span = ngram if history_span is None else history_span
        self.history_enabled = history_enabled
        self.history_seed_patterns = 0
        self.history_commit_patterns = 0
        self.history_retrieval_calls = 0
        self.history_disabled_root_fallbacks = 0
        self.online_updates = online_updates
        self.promote_topk = promote_topk
        self.allow_branch_overlay = allow_branch_overlay
        if future_logits_mode not in {'off', 'accepted', 'all'}:
            raise ValueError('future q1 logits must be off, accepted, or all')
        self.future_logits = None
        if computed_logits_mode not in {'off', 'ordinary', 'available'}:
            raise ValueError('computed q1 logits must be off, ordinary, or available')
        self.computed_logits_mode = computed_logits_mode
        self.computed_logits = None
        from .q1_context_witness import Q1ContextWitness
        if context_witness_mode not in Q1ContextWitness.MODES:
            raise ValueError('unknown q1 context witness mode')
        self.context_witness = (Q1ContextWitness(context_witness_mode)
            if context_witness_mode != 'off' and online_updates and promote_topk
            and allow_branch_overlay else None)
        if computed_logits_mode != 'off' and online_updates and promote_topk and allow_branch_overlay:
            from .q1_computed import ComputedQ1Logits
            self.computed_logits = ComputedQ1Logits()
        if future_logits_mode != 'off' and online_updates and promote_topk and allow_branch_overlay:
            from .q1_future import FutureQ1Logits
            self.future_logits = FutureQ1Logits()
        self.branch_overlay_delay_cycles = branch_overlay_delay_cycles
        self.suffix_backoff = suffix_backoff
        self.suffix_min_support = suffix_min_support
        self.suffix_local = suffix_local
        self.suffix_longest = suffix_longest
        if suffix_mix and not suffix_longest:
            raise ValueError('q1 suffix mixture requires longest-suffix indexing')
        self.suffix_mix = suffix_mix
        if suffix_cross_tier and (not suffix_backoff or not suffix_longest):
            raise ValueError('cross-tier suffix selection requires longest-suffix indexing')
        self.suffix_cross_tier = suffix_cross_tier
        self.suffix_cross_tier_committed_wins = 0
        self.suffix_cross_tier_local_wins = 0
        self.suffix_cross_tier_blocked = 0
        self.suffix_mixed_hits = 0
        self.suffix_longest_hits = 0
        self.suffix_match_tokens = 0
        self._suffix_rows = OrderedDict()
        self.suffix_backoff_hits = 0
        self.suffix_backoff_conflicts = 0
        self.suffix_local_hits = 0
        self.history_rebuilds = 0
        self.history_scanned_tokens = 0
        self.history_tail_saved_tokens = 0
        self.history_anchor_hits = 0
        self.history_anchor_misses = 0
        self.history_anchor_prefix_tokens = 0
        self.max_context_rows = 4096
        self.committed_tokens = list(prompt_and_first)
        # Future keys use a request's complete *retained* lane context, which
        # may omit the early prompt. Bind that origin on the first commit;
        # subsequent commits must retain every generated token, not slide an
        # n-gram window. The authoritative history still stores the full prompt.
        self._future_context_offset: int | None = None
        self.verified_contexts: set[tuple[int, ...]] = set()
        self.verified_context_support: Counter[tuple[int, ...]] = Counter()
        self._topk_by_context: OrderedDict[tuple[int, ...], tuple[int, ...]] = OrderedDict()
        self._topk_context_origins = {} if track_context_origins else None
        self.staged_topk_rows = 0
        self.promoted_topk_rows = 0
        self.context_cache_hits = 0
        self.branch_overlay_hits = 0
        self.branch_overlay_delayed_skips = 0
        self.branch_overlay_no_committed_row_hits = 0
        self.branch_overlay_redundant_hits = 0
        self.branch_overlay_conflicting_hits = 0
        self.branch_overlay_early_commit_hits = 0
        self.branch_overlay_early_commit_lead_cycles = 0
        self._precommit_overlay_lookups: dict[
            tuple[int, ...], list[tuple[tuple[int, ...], int]]
        ] = {}
        seed_starts = range(len(self.committed_tokens) - ngram + 1) if history_enabled else ()
        for start in seed_starts:
            window = self.committed_tokens[start : start + ngram]
            automaton.insert(window)
            self.history_seed_patterns += 1
            prefix = tuple(window[:-1])
            self.verified_contexts.add(prefix)
            self.verified_context_support[prefix] += 1
        if history_enabled and self.history_span > ngram:
            for start in range(len(self.committed_tokens) - self.history_span + 1):
                automaton.insert(self.committed_tokens[start : start + self.history_span])
                self.history_seed_patterns += 1
        automaton.build()

    def stage_path(
        self, tokens: Sequence[int], topk: Sequence[Sequence[int]]
    ) -> tuple[tuple[int, ...], ...]:
        """Return branch-local rows; do not teach the shared automaton yet."""
        if len(tokens) != len(topk):
            raise ValueError("q1 tokens and top-k rows must align")
        rows = tuple(tuple(map(int, row)) for row in topk)
        self.staged_topk_rows += len(rows)
        return rows

    def context_key(self, context: Sequence[int]) -> tuple[int, ...]:
        """Return the bounded context key for the input token's q1 row."""
        return tuple(map(int, context[-self.ngram :]))

    def history_support(self, context: Sequence[int]) -> int:
        """Count verified continuations for the current n-gram prefix."""
        if not self.history_enabled:
            return 0
        key = tuple(map(int, context[-(self.ngram - 1) :]))
        return self.verified_context_support[key]

    def prepare_history_match(self, context, *, rebuild_links=False, tail_match=False):
        """Prepare retrieval without altering the model's full input context.

        The native automaton's touch_prefix clears failure links, and online
        insert does not rebuild them. Optional rebuilding restores suffix
        borders. Stored patterns are at most history_span long, so at most
        history_span-1 preceding tokens can match before the queried root.
        This cutoff is NOT used for q1 logits, attention, position or KV.
        """
        if not self.history_enabled:
            return
        if rebuild_links:
            self.automaton.build()
            self.history_rebuilds += 1
        self.automaton.reset_to_root()
        preceding = context[:-1]
        if tail_match:
            preceding = preceding[-(self.history_span - 1):]
        self.history_scanned_tokens += len(preceding)
        self.history_tail_saved_tokens += len(context) - 1 - len(preceding)
        self.automaton.trans_tokens(preceding)

    def retrieve_history(self, context, budget, is_chain, *, rebuild_links=False, tail_match=False):
        if not self.history_enabled:
            if not context or budget < 1:
                raise ValueError('history-free draft needs a root and positive node budget')
            self.history_disabled_root_fallbacks += 1
            root = int(context[-1])
            # The already-known input root is mandatory, not a historical
            # proposal. Existing q1-logit refill owns every descendant. Keep
            # the legacy root source label: tree validation/counters include
            # the input root in "history" even when no history was retrieved.
            return _DraftBufferData([root], [0], [[root]], [[1]], [[0]], ['history'])
        self.history_retrieval_calls += 1
        self.prepare_history_match(context, rebuild_links=rebuild_links, tail_match=tail_match)
        return self.automaton.retrieve(context[-1], budget, is_chain)

    @property
    def context_cache_size(self) -> int:
        return len(self._topk_by_context)

    def lookup_topk(
        self, context, branch_overlay=(), *, current_cycle=None,
        record_lookup=True, _evidence=False,
    ):
        witness = self.context_witness if self.q1_update_timing == 'early' else None
        if witness is None:
            result = self._lookup_topk_base(context, branch_overlay, current_cycle=current_cycle,
                record_lookup=record_lookup, _evidence=_evidence)
        else:
            baseline = self._lookup_topk_base(context, branch_overlay, current_cycle=current_cycle,
                record_lookup=record_lookup, _evidence=True)
            chosen = witness.choose(context, baseline, cycle=current_cycle, record=record_lookup)
            result = chosen if _evidence else (chosen.row, chosen.source)
        if record_lookup and self.update_timing_ledger is not None:
            row, source = (result.row, result.source) if _evidence else result
            started = perf_counter()
            self.update_timing_ledger.lookup(context, row, source, cycle=current_cycle,
                committed_row=self._topk_by_context.get(self.context_key(context)))
            self.update_timing_ledger.host_seconds += perf_counter() - started
        return result

    def _lookup_topk_base(
        self,
        context: Sequence[int],
        branch_overlay: Sequence[tuple] = (),
        *, current_cycle: int | None = None,
        record_lookup: bool = True,
        _evidence: bool = False,
    ) -> tuple[tuple[int, ...] | None, str | None]:
        """Prefer exact future inputs, then current-branch contextual rows."""
        if self.q1_update_timing == 'history_only':
            return proposal_result(None, None, evidence=_evidence)
        if self.computed_logits is not None and self.q1_update_timing == 'early':
            computed = self.computed_logits.lookup(context, cycle=current_cycle, record=record_lookup)
            if computed is not None:
                return proposal_result(computed, 'computed', evidence=_evidence,
                    matched_tokens=len(context), scope='full_context')
        if self.future_logits is not None and self.q1_update_timing == 'early':
            future = self.future_logits.lookup(context, cycle=current_cycle, record=record_lookup)
            if future is not None:
                return proposal_result(future, 'future', evidence=_evidence,
                    matched_tokens=len(context), scope='full_context')
        key = self.context_key(context)
        def contextual(row, source, origin=None):
            exact = _evidence and origin is not None and origin == tuple(context)
            return proposal_result(row, source, evidence=_evidence,
                matched_tokens=len(context) if exact else len(key),
                scope='full_context' if exact else 'context_key')
        if self.allow_branch_overlay:
            for entry in reversed(branch_overlay):
                if len(entry) == 2:
                    overlay_key, row = entry
                    available_cycle = 0
                elif len(entry) == 3:
                    overlay_key, row, available_cycle = entry
                else:
                    raise ValueError("q1 branch overlay entries must have 2 or 3 fields")
                if overlay_key == key and row:
                    if current_cycle is not None and current_cycle < available_cycle:
                        if record_lookup:
                            self.branch_overlay_delayed_skips += 1
                        continue
                    if not record_lookup:
                        return contextual(row, "overlay", getattr(entry, 'context', None))
                    self.branch_overlay_hits += 1
                    committed = self._topk_by_context.get(key)
                    if committed is None:
                        self.branch_overlay_no_committed_row_hits += 1
                        if current_cycle is not None:
                            self._precommit_overlay_lookups.setdefault(key, []).append(
                                (tuple(row), current_cycle)
                            )
                    elif committed == tuple(row):
                        self.branch_overlay_redundant_hits += 1
                    else:
                        self.branch_overlay_conflicting_hits += 1
                    return contextual(row, "overlay", getattr(entry, 'context', None))
        row = self._topk_by_context.get(key)
        if row is None:
            if self.suffix_backoff and len(key) >= self.suffix_backoff:
                if self.suffix_cross_tier:
                    return self._lookup_cross_tier_suffix(
                        key, branch_overlay, current_cycle, record_lookup, evidence=_evidence)
                if (self.suffix_local and self.allow_branch_overlay
                        and self.promote_topk and self.online_updates):
                    # Draft-only alias of a recent q1 row on THIS branch.
                    # Longest available suffix first; newest breaks ties.
                    # It is not a hidden/KV reuse or a final-token decision.
                    best_row, best_length = None, self.suffix_backoff - 1
                    for entry in reversed(branch_overlay):
                        overlay_key, candidate = entry[:2]
                        available = entry[2] if len(entry) == 3 else 0
                        if not candidate or (current_cycle is not None and current_cycle < available):
                            continue
                        common = 0
                        for left, right in zip(reversed(key), reversed(overlay_key)):
                            if left != right:
                                break
                            common += 1
                        if common > best_length:
                            best_row, best_length = candidate, common
                    if best_row is not None:
                        if record_lookup:
                            self.suffix_local_hits += 1
                        return proposal_result(best_row, 'overlay_backoff', evidence=_evidence,
                            matched_tokens=best_length, scope='suffix')
                lengths = (range(min(len(key), self.ngram - 1), self.suffix_backoff - 1, -1)
                           if self.suffix_longest else (self.suffix_backoff,))
                for length in lengths:
                    fallback = self._suffix_rows.get(key[-length:])
                    if fallback is None:
                        continue
                    # Do not evade a longer, conflicting/under-supported key
                    # by dropping to a less specific suffix. This is still
                    # draft-only evidence, never full-context hidden/KV reuse.
                    if fallback[1] < self.suffix_min_support:
                        break
                    if record_lookup:
                        self.suffix_backoff_hits += 1
                        self.suffix_longest_hits += length > self.suffix_backoff
                        self.suffix_match_tokens += length
                    candidate = fallback[0]
                    if self.suffix_mix and length > self.suffix_backoff:
                        # Preserve the best-context top1; reserve draft-only
                        # alternatives for other supported contexts' top1s,
                        # instead of filling all siblings from one stale row.
                        alternatives = []
                        for shorter in range(length - 1, self.suffix_backoff - 1, -1):
                            other = self._suffix_rows.get(key[-shorter:])
                            if other is not None and other[1] >= self.suffix_min_support:
                                alternatives.append(other[0][0])
                        candidate = tuple(dict.fromkeys((candidate[0], *alternatives, *candidate[1:])))[:len(candidate)]
                        if record_lookup:
                            self.suffix_mixed_hits += candidate != fallback[0]
                    return proposal_result(candidate, 'backoff', evidence=_evidence,
                        matched_tokens=length, scope='suffix')
            return proposal_result(None, None, evidence=_evidence)
        origin = (self._topk_context_origins.get(key)
                  if _evidence and self._topk_context_origins is not None else None)
        if not record_lookup:
            return contextual(row, 'committed', origin)
        self._topk_by_context.move_to_end(key)
        self.context_cache_hits += 1
        return contextual(row, "committed", origin)

    def lookup_topk_evidence(self, context, branch_overlay=(), *,
                             current_cycle=None, record_lookup=True):
        """Same lookup/counters, with the actual matched span; no second query."""
        return self.lookup_topk(context, branch_overlay, current_cycle=current_cycle,
                                record_lookup=record_lookup, _evidence=True)

    def _lookup_cross_tier_suffix(self, key, overlay, cycle, record, *, evidence=False):
        """Longest context across tiers; early q1 wins equal-length ties.

        A recent one-token alias must not eclipse a longer committed match.
        These are still draft-only rows: no full-context state/KV transfer,
        no publication to the trie and no FINAL authorization. An unresolved
        longer committed key blocks weaker aliases just as in native backoff.
        Exact future/overlay/committed rows were handled by lookup_topk first.
        """
        local_row, local_length = None, self.suffix_backoff - 1
        if (self.suffix_local and self.allow_branch_overlay
                and self.promote_topk and self.online_updates):
            for entry in reversed(overlay):
                context, candidate = entry[:2]
                available = entry[2] if len(entry) == 3 else 0
                if not candidate or (cycle is not None and cycle < available):
                    continue
                common = 0
                for left, right in zip(reversed(key), reversed(context)):
                    if left != right:
                        break
                    common += 1
                # Scan newest first: equal specificity preserves the fresh row.
                if common > local_length:
                    local_row, local_length = candidate, common
        committed_row, committed_length, blocked_length = None, 0, 0
        for length in range(min(len(key), self.ngram - 1), self.suffix_backoff - 1, -1):
            fallback = self._suffix_rows.get(key[-length:])
            if fallback is None:
                continue
            if fallback[1] < self.suffix_min_support:
                blocked_length = length
            else:
                committed_row, committed_length = fallback[0], length
            break
        if blocked_length and local_length < blocked_length:
            if record:
                self.suffix_cross_tier_blocked += 1
            return proposal_result(None, None, evidence=evidence)
        if local_row is not None and local_length >= committed_length:
            if record:
                self.suffix_local_hits += 1
                self.suffix_cross_tier_local_wins += 1
            return proposal_result(local_row, 'overlay_backoff', evidence=evidence,
                matched_tokens=local_length, scope='suffix')
        if committed_row is not None:
            candidate = committed_row
            if self.suffix_mix and committed_length > self.suffix_backoff:
                alternatives = []
                for length in range(committed_length - 1, self.suffix_backoff - 1, -1):
                    other = self._suffix_rows.get(key[-length:])
                    if other is not None and other[1] >= self.suffix_min_support:
                        alternatives.append(other[0][0])
                candidate = tuple(dict.fromkeys((candidate[0], *alternatives, *candidate[1:])))[:len(candidate)]
            if record:
                self.suffix_backoff_hits += 1
                self.suffix_longest_hits += committed_length > self.suffix_backoff
                self.suffix_match_tokens += committed_length
                self.suffix_mixed_hits += candidate != committed_row
                self.suffix_cross_tier_committed_wins += local_row is not None
            return proposal_result(candidate, 'backoff', evidence=evidence,
                matched_tokens=committed_length, scope='suffix')
        return proposal_result(None, None, evidence=evidence)

    def commit(
        self, context: Sequence[int], q1_topk: Sequence[int], next_token: int,
        *, cycle: int | None = None,
    ) -> None:
        """Promote one final-committed q1 row, then insert its new n-gram."""
        if (self._validate_retained_context_on_commit
                or self.future_logits is not None or self.computed_logits is not None
                or self.context_witness is not None):
            retained = tuple(map(int, context))
            offset = len(self.committed_tokens) - len(retained)
            if (not retained or offset < 0
                    or retained != tuple(self.committed_tokens[offset:])):
                raise ValueError('future commit must extend the exact committed context suffix')
            if self._future_context_offset is not None and offset != self._future_context_offset:
                raise ValueError('future committed context origin changed within a request')
            # Validate before mutating either authoritative history or drafts.
            self._future_context_offset = offset
            if self.future_logits is not None:
                self.future_logits.prune(retained + (int(next_token),))
            if self.computed_logits is not None:
                self.computed_logits.prune(retained + (int(next_token),))
            if self.context_witness is not None:
                self.context_witness.prune(retained + (int(next_token),))
        self.committed_tokens.append(next_token)
        if self.update_timing_ledger is not None:
            started = perf_counter()
            self.update_timing_ledger.commit(context, q1_topk, next_token, cycle=cycle,
                promoted=self.online_updates and self.promote_topk and bool(q1_topk))
            self.update_timing_ledger.host_seconds += perf_counter() - started
        if not self.online_updates:
            return
        if q1_topk and self.promote_topk:
            key = self.context_key(context)
            row = tuple(dict.fromkeys(int(token) for token in q1_topk if int(token) >= 0))
            if row:
                self._topk_by_context[key] = row
                if self._topk_context_origins is not None:
                    self._topk_context_origins[key] = tuple(context)
                self._topk_by_context.move_to_end(key)
                if cycle is not None:
                    for overlay_row, lookup_cycle in self._precommit_overlay_lookups.pop(
                        key, ()
                    ):
                        if overlay_row == row and cycle >= lookup_cycle:
                            self.branch_overlay_early_commit_hits += 1
                            self.branch_overlay_early_commit_lead_cycles += (
                                cycle - lookup_cycle
                            )
                while len(self._topk_by_context) > self.max_context_rows:
                    evicted_key, _ = self._topk_by_context.popitem(last=False)
                    if self._topk_context_origins is not None:
                        self._topk_context_origins.pop(evicted_key, None)
                if self.suffix_backoff and len(key) >= self.suffix_backoff:
                    lengths = (range(self.suffix_backoff, min(len(key), self.ngram - 1) + 1)
                               if self.suffix_longest else (self.suffix_backoff,))
                    for length in lengths:
                        suffix = key[-length:]
                        previous = self._suffix_rows.get(suffix)
                        support = 1
                        if previous is not None:
                            if previous[0][0] == row[0]:
                                # Distinct bounded contexts, not repeated
                                # writes. Contradictory q1 top1 resets support.
                                support = previous[1] + (previous[2] != key)
                            else:
                                self.suffix_backoff_conflicts += 1
                        self._suffix_rows[suffix] = (row, support, key)
                        self._suffix_rows.move_to_end(suffix)
                    while len(self._suffix_rows) > self.max_context_rows:
                        self._suffix_rows.popitem(last=False)
            self.promoted_topk_rows += 1
        if self.history_enabled and len(self.committed_tokens) >= self.ngram:
            window = self.committed_tokens[-self.ngram :]
            self.automaton.insert(window)
            self.history_commit_patterns += 1
            prefix = tuple(window[:-1])
            self.verified_contexts.add(prefix)
            self.verified_context_support[prefix] += 1
        if (self.history_enabled and self.history_span > self.ngram
                and len(self.committed_tokens) >= self.history_span):
            self.automaton.insert(self.committed_tokens[-self.history_span :])
            self.history_commit_patterns += 1


@dataclass(slots=True)
class _MutableDraftNode:
    token: int
    depth: int
    children: dict[int, "_MutableDraftNode"]
    source: str = "history"
    cached_q1_rank: int | None = None
    rank_source: str | None = None
    draft_topk: tuple[int, ...] = ()
    draft_topk_source: str | None = None


@dataclass(frozen=True, slots=True)
class ContextualRefillStats:
    added_nodes: int
    cache_hits: int
    overlay_hits: int
    spine_added_nodes: int = 0
    initial_nodes: int = 0
    main_spine_nodes: int = 0
    non_spine_nodes: int = 0
    branching_points: int = 0
    leaf_nodes: int = 0
    max_depth: int = 0
    history_evicted_nodes: int = 0
    priority_overrides: int = 0
    repair_statistics: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True, slots=True)
class _DraftBufferData:
    tree_candidates: list[int]
    position_ids: list[int]
    candidates: list[list[int]]
    attn_mask: list[list[int]]
    retrieve_indices: list[list[int]]
    node_sources: list[str]
    node_cached_q1_ranks: tuple[int | None, ...] = ()
    node_rank_sources: tuple[str | None, ...] = ()
    node_draft_topk: tuple[tuple[int, ...], ...] = ()
    node_draft_topk_sources: tuple[str | None, ...] = ()


def refill_tree_with_context_logits(
    buffer: DraftBuffer,
    *,
    root_token: int,
    context: Sequence[int],
    memory: CandidateMemory,
    branch_overlay: Sequence[tuple],
    current_cycle: int | None = None,
    max_nodes: int,
    breadth: int,
    spine_first: bool = False,
    max_depth: int | None = None,
    spine_reserve_nodes: int | None = None,
    strict_chain: bool = False,
    collect_shape_stats: bool = False,
    collect_rank_stats: bool = False,
    q1_priority: bool = False,
    reserve_policy: str = 'breadth',
    shallow_repair_depth: int = 2,
    repair_span: int = 3,
    repair_min_tail: int = 2,
    root_weak_tail: str = 'all',
) -> tuple[DraftBuffer, ContextualRefillStats]:
    """Fill unused history-tree slots from context-keyed q1 top-k rows.

    The history trie keeps first claim on its nodes. Logit expansion reuses
    existing prefixes, follows LOOPAHEAD's rank-based breadth split, and stops at
    the same unique-node budget. Tree construction remains CPU metadata work;
    TARGET_VERIFY graph shape and the LoopAhead pipeline are unchanged.
    """
    if (max_nodes < 1 or breadth < 1 or (max_depth is not None and max_depth < 1)
            or (spine_reserve_nodes is not None and spine_reserve_nodes < 0)):
        raise ValueError("tree node budget and logits breadth must be positive")
    if spine_first and max_depth is None:
        raise ValueError("spine-first refill requires a verifiable depth cap")
    if q1_priority and not spine_first:
        raise ValueError("q1-priority refill requires a bounded spine layout")
    if strict_chain and (not spine_first or breadth != 1 or spine_reserve_nodes != 0):
        raise ValueError("strict chain requires a bounded width-one layout with no side reserve")
    if reserve_policy not in {'breadth', 'spread', 'continuation', 'shallow', 'context_repair', 'root_cover', 'boundary'}:
        raise ValueError('unknown q1 reserve allocation policy')
    if shallow_repair_depth < 1:
        raise ValueError('shallow repair depth must be positive')
    if reserve_policy != 'breadth' and not q1_priority:
        raise ValueError('reserve allocation requires a protected q1 spine')
    if reserve_policy == 'context_repair' and (breadth > 3 or repair_span < 1
            or not 0 <= repair_min_tail < repair_span):
        raise ValueError('context repair needs breadth <=3 and a bounded continuation gate')
    if reserve_policy == 'root_cover' and (breadth > 3 or root_weak_tail not in {'all', 'context'}):
        raise ValueError('root coverage needs breadth <=3 and a valid weak-tail policy')
    output_budget = max_nodes
    # CPU-only union scratch. Do not let a stale, already-budgeted history
    # chain prevent building the fresh q1 spine. Prune BEFORE GPU metadata or
    # graph launch; the target graph's unique-node budget never increases.
    if q1_priority:
        max_nodes += int(max_depth)

    sentinel = _MutableDraftNode(-1, -1, {})
    history_tails = {}
    repair_statistics = {}
    history_clipped = False
    for path in buffer.candidates:
        values = tuple(map(int, path))
        if not values or values[0] != int(root_token):
            continue
        if max_depth is not None and len(values) > max_depth:
            values = values[:max_depth]
            history_clipped = True
        parent = sentinel
        for offset, token in enumerate(values):
            child = parent.children.get(token)
            if child is None:
                child = _MutableDraftNode(token, parent.depth + 1, {})
                parent.children[token] = child
            parent = child
            if reserve_policy in {'context_repair', 'root_cover'}:
                history_tails[id(child)] = max(history_tails.get(id(child), 0), len(values) - offset)
    if root_token not in sentinel.children:
        sentinel.children[root_token] = _MutableDraftNode(root_token, 0, {})

    def node_count() -> int:
        count = 0
        pending = list(sentinel.children.values())
        while pending:
            current = pending.pop()
            count += 1
            pending.extend(current.children.values())
        return count

    before = node_count()
    current_nodes = before
    root = sentinel.children[root_token]
    root_context = tuple(map(int, context))
    work = deque([(root, root_context, breadth, 0)])
    scheduled = {id(root)}
    committed_hits = 0
    overlay_hits = 0
    spine_added = 0
    priority_path = [root]
    priority_overrides = 0
    repair_history_fallbacks = 0
    row_cache: dict[tuple[int, ...], tuple[tuple[int, ...] | None, str | None]] = {}
    evidence_cache = {}

    def lookup(parent_context: tuple[int, ...]):
        nonlocal committed_hits, overlay_hits
        if spine_first and parent_context in row_cache:
            return row_cache[parent_context]
        if reserve_policy == 'root_cover' and callable(getattr(memory, 'lookup_topk_evidence', None)):
            evidence = memory.lookup_topk_evidence(parent_context, branch_overlay,
                                                  current_cycle=current_cycle)
            evidence_cache[parent_context] = evidence
            row, source = evidence.row, evidence.source
        elif current_cycle is None:
            row, source = memory.lookup_topk(parent_context, branch_overlay)
        else:
            row, source = memory.lookup_topk(
                parent_context, branch_overlay, current_cycle=current_cycle
            )
        if row is not None:
            if source in {"overlay", "overlay_backoff", "future", "computed", "witness"}:
                overlay_hits += 1
            else:
                committed_hits += 1
        if spine_first:
            row_cache[parent_context] = row, source
        return row, source

    def lookup_evidence(parent_context):
        row, source = lookup(parent_context)
        if parent_context not in evidence_cache:
            # Third-party/legacy memories have no span/origin metadata. Do
            # NOT label their overlay as complete context or their backoff as
            # a supported multi-token suffix. Never issue a second lookup.
            scope = ('suffix' if source in {'backoff', 'overlay_backoff', 'witness'} else
                     'context_key' if row else 'none')
            evidence_cache[parent_context] = Q1TopKEvidence(
                tuple(row) if row else None, source, 0, scope)
        return evidence_cache[parent_context]

    def annotate_ranks(parent, row, source):
        # Diagnostic metadata only: no lookup beyond rows already used by
        # the builder. 0 means outside this cached top-k; None means unknown.
        # A suffix-backoff rank is NOT an exact-context verifier logits rank.
        if collect_rank_stats and row is not None:
            # Snapshot BEFORE stage_path/commit can promote this verifier's
            # fresh readout. A post-verification lookup would make every
            # greedy bonus appear rank 1 and hide proposal coverage losses.
            parent.draft_topk = tuple(map(int, row))
            parent.draft_topk_source = source
            ranks = {int(token): rank for rank, token in reversed(list(enumerate(row, 1)))}
            for child in parent.children.values():
                child.cached_q1_rank = ranks.get(child.token, 0)
                child.rank_source = source

    def choose_history(parent):
        if not parent.children:
            return None
        return max(parent.children.values(), key=lambda child: history_tails.get(id(child), 0))

    def shape_stats(total_nodes: int) -> dict[str, int]:
        if not collect_shape_stats:
            return {}
        all_nodes: list[_MutableDraftNode] = []
        pending_nodes = list(sentinel.children.values())
        while pending_nodes:
            current = pending_nodes.pop()
            all_nodes.append(current)
            pending_nodes.extend(current.children.values())

        main_spine = {id(root)}
        current, current_context = root, root_context
        while current.depth + 1 < int(max_depth or max_nodes):
            row, _source = row_cache.get(current_context, (None, None))
            if row:
                child = current.children.get(int(row[0]))
            elif len(current.children) == 1:
                child = next(iter(current.children.values()))
            else:
                child = None
            if child is None:
                break
            main_spine.add(id(child))
            current = child
            current_context += (child.token,)

        if strict_chain or reserve_policy in {'context_repair', 'root_cover'}:
            # A history-backed main path remains the main path even when
            # missing logits plus an admitted repair make it non-unique.
            main_spine = {id(node) for node in priority_path} if strict_chain else {
                id(node) for node in priority_path if id(node) in selected}

        return {
            "initial_nodes": before,
            "main_spine_nodes": len(main_spine),
            "non_spine_nodes": max(0, total_nodes - len(main_spine)),
            "branching_points": sum(len(node.children) > 1 for node in all_nodes),
            "leaf_nodes": sum(not node.children for node in all_nodes),
            "max_depth": max((node.depth + 1 for node in all_nodes), default=0),
        }

    if strict_chain:
        # Width one limits fresh logits, but does not remove conflicting
        # history edges. Select exactly one continuation at each depth before
        # serialization; never fill spare budget with a second history path.
        parent, parent_context = root, root_context
        while len(priority_path) < min(output_budget, int(max_depth)):
            row, source = lookup(parent_context)
            history_child = next(iter(parent.children.values()), None)
            if row and (q1_priority or history_child is None):
                token = int(row[0])
                if token < 0:
                    break
                if history_child is not None and history_child.token != token:
                    priority_overrides += 1
            elif history_child is not None:
                token = history_child.token
            else:
                break
            child = parent.children.get(token)
            if child is None:
                child = _MutableDraftNode(token, parent.depth + 1, {},
                    'branch_overlay' if source in {'overlay', 'overlay_backoff', 'future', 'computed', 'witness'}
                    else 'context_cache')
                spine_added += 1
            parent.children = {token: child}
            annotate_ranks(parent, row, source)
            priority_path.append(child)
            parent, parent_context = child, parent_context + (token,)
        parent.children = {}
        current_nodes = len(priority_path)
        evicted = max(0, before - sum(node.source == 'history' for node in priority_path))
        history_clipped = True  # Always serialize the selected path.

    if not strict_chain and spine_first and reserve_policy != 'root_cover':
        # A fixed-width tree earns its cost only if its likely path can reach
        # the block-commit depth. By default, keep four slots for alternatives;
        # the reserve is configurable for controlled shape ablations.
        reserve = (
            min(4, max_nodes // 4)
            if spine_reserve_nodes is None
            else min(spine_reserve_nodes, max_nodes - 1)
        )
        spine_limit = max(before, max_nodes - reserve)
        parent, parent_context = root, root_context
        while parent.depth + 1 < max_depth:
            row, source = lookup(parent_context)
            if row:
                child_token = int(row[0])
                if child_token < 0:
                    break
                if q1_priority and parent.children and next(iter(parent.children)) != child_token:
                    priority_overrides += 1
            elif len(parent.children) == 1:
                child_token = next(iter(parent.children))
            elif reserve_policy == 'context_repair' and parent.children:
                # Only follow an existing history edge. Preserve its longest
                # known continuation when q1 evidence is absent, without
                # inventing tokens or transferring any cached hidden/KV.
                child_token = choose_history(parent).token
                repair_history_fallbacks += 1
            else:
                break
            child = parent.children.get(child_token)
            if child is None:
                if current_nodes >= spine_limit:
                    break
                child = _MutableDraftNode(
                    child_token, parent.depth + 1, {},
                    "branch_overlay" if source in {"overlay", "overlay_backoff", "future", "computed", "witness"} else "context_cache",
                )
                parent.children[child_token] = child
                current_nodes += 1
                spine_added += 1
            annotate_ranks(parent, row, source)
            parent = child
            parent_context += (child_token,)
            priority_path.append(child)

    while not strict_chain and work and reserve_policy not in {'context_repair', 'root_cover'}:
        parent, parent_context, parent_breadth, depth = work.popleft()
        if reserve_policy == 'shallow':
            parent_breadth = breadth if parent.depth < shallow_repair_depth else 1
        row, source = (
            (None, None)
            if max_depth is not None and parent.depth + 1 >= max_depth
            else lookup(parent_context)
        )
        if row is not None:
            next_breadth = parent_breadth if depth == 0 else parent_breadth >> 1
            for child_token in row[:parent_breadth]:
                child_breadth = max(1, next_breadth)
                next_breadth >>= 1
                child_token = int(child_token)
                child = parent.children.get(child_token)
                if child is None:
                    if current_nodes >= max_nodes:
                        continue
                    child = _MutableDraftNode(
                        child_token,
                        parent.depth + 1,
                        {},
                        "branch_overlay" if source in {"overlay", "overlay_backoff", "future", "computed", "witness"} else "context_cache",
                    )
                    parent.children[child_token] = child
                    current_nodes += 1
                if id(child) not in scheduled:
                    scheduled.add(id(child))
                    work.append((
                        child,
                        parent_context + (child_token,),
                        child_breadth,
                        depth + 1,
                    ))

        annotate_ranks(parent, row, source)

        # Historical children are already budgeted and may have their own
        # contextual q1 rows even when the root context has no cached row.
        historical_children = list(parent.children.values())
        if reserve_policy == 'shallow' and parent.depth >= shallow_repair_depth:
            # Deep history forks are not candidates in this layout. Do not
            # walk their contexts simply to discard them during final pruning.
            historical_children = ([parent.children[int(row[0])]] if row
                and int(row[0]) in parent.children else historical_children[:1] if not row else [])
        for child in historical_children:
            if id(child) not in scheduled:
                scheduled.add(id(child))
                work.append((
                    child,
                    parent_context + (child.token,),
                    max(1, parent_breadth >> 1),
                    depth + 1,
                ))

    if not strict_chain:
        evicted = 0
    if q1_priority and not strict_chain:
        reserve = (min(4, output_budget // 4) if spine_reserve_nodes is None
                   else min(spine_reserve_nodes, output_budget - 1))
        selected = {id(node) for node in priority_path[:max(1, output_budget - reserve)]}
        if reserve_policy == 'root_cover':
            from .context_repair import allocate_root_coverage
            # Mandatory input root, then all requested root siblings, then
            # continuations. No protected tail can displace root top-3.
            selected = {id(root)}
            plans, repair_statistics = allocate_root_coverage(root, root_context,
                lookup_evidence, choose_history, budget=output_budget,
                max_depth=int(max_depth), breadth=breadth, weak_tail=root_weak_tail)
            for plan in plans:
                parent = root
                path = [root]
                for step in plan.steps:
                    child = parent.children.get(step.token)
                    if child is None:
                        child = _MutableDraftNode(step.token, parent.depth + 1, {},
                            'branch_overlay' if step.source in {'overlay', 'overlay_backoff', 'future', 'computed', 'witness'}
                            else 'context_cache')
                        parent.children[step.token] = child
                    annotate_ranks(parent, step.row, step.source)
                    selected.add(id(child))
                    parent = child
                    path.append(child)
                if plan is plans[0]:
                    priority_path = path
            for evidence in evidence_cache.values():
                key = 'root_cover_lookup_' + evidence.kind
                repair_statistics[key] = repair_statistics.get(key, 0) + 1
            repair_statistics['root_cover_lookups'] = len(evidence_cache)
        elif reserve_policy == 'context_repair':
            from .context_repair import allocate_context_repairs
            spine = []
            ctx = root_context
            for index, node in enumerate(priority_path):
                if id(node) not in selected:
                    break
                if index:
                    ctx += (node.token,)
                spine.append((node, ctx))
            plans, repair_statistics = allocate_context_repairs(spine, selected,
                lookup, choose_history, budget=output_budget, max_depth=int(max_depth),
                breadth=breadth, shallow_depth=shallow_repair_depth,
                span=repair_span, min_tail=repair_min_tail)
            for plan in plans:
                parent = plan.parent
                for step in plan.steps:
                    child = parent.children.get(step.token)
                    if child is None:
                        child = _MutableDraftNode(step.token, parent.depth + 1, {},
                            'branch_overlay' if step.source in {'overlay', 'overlay_backoff', 'future', 'computed', 'witness'}
                            else 'context_cache')
                        parent.children[step.token] = child
                    annotate_ranks(parent, step.row, step.source)
                    selected.add(id(child))
                    parent = child
            repair_statistics.update(repair_lookups=len(row_cache),
                repair_spine_history_fallbacks=repair_history_fallbacks)
        elif reserve_policy == 'boundary':
            # One missing top-2 head per protected prefix, rather than two
            # ranks at the same root or a guessed off-spine continuation.
            # Protect the SAME spine/depth/width. Fresh exact-context rows
            # win the second slot; otherwise cover the last expandable edge.
            candidates = []
            ctx = root_context
            for index, parent in enumerate(priority_path):
                if id(parent) not in selected:
                    break
                if index:
                    ctx += (parent.token,)
                if parent.depth + 1 >= int(max_depth):
                    continue
                row, source = lookup(ctx)
                ranked = tuple(dict.fromkeys(int(t) for t in (row or ())[:2] if int(t) >= 0))
                for rank, token in enumerate(ranked, 1):
                    child = parent.children.get(token)
                    if child is not None and id(child) in selected:
                        continue
                    score = (parent is not root, source not in ('computed', 'future'),
                             -parent.depth, rank)
                    candidates.append((score, parent, token, row, source))
                    break
            for _, parent, token, row, source in sorted(candidates, key=lambda c: c[0]):
                if len(selected) >= output_budget:
                    break
                child = parent.children.get(token)
                if child is None:
                    child = _MutableDraftNode(token, parent.depth + 1, {},
                        'branch_overlay' if source in {'overlay', 'overlay_backoff', 'future', 'computed', 'witness'}
                        else 'context_cache')
                    parent.children[token] = child
                selected.add(id(child))
                annotate_ranks(parent, row, source)
                key = 'boundary_root_heads' if parent is root else 'boundary_frontier_heads'
                repair_statistics[key] = repair_statistics.get(key, 0) + 1
                key = 'boundary_exact_heads' if source in ('computed', 'future') else 'boundary_cached_heads'
                repair_statistics[key] = repair_statistics.get(key, 0) + 1
        elif reserve_policy != 'breadth':
            # Keep exactly the same protected spine. Allocate the remaining
            # slots from the ancestor-closed frontier, not shallow BFS order.
            # Lookup is causal and CPU-only; these drafts still need REAL q1
            # verification before they can become reusable recurrent states.
            protected = set(selected)
            contexts = {}
            ctx = root_context
            for index, node in enumerate(priority_path):
                if id(node) not in protected:
                    break
                if index:
                    ctx += (node.token,)
                contexts[id(node)] = (node, ctx)
            frontier = []
            serial = 0
            rank_products = {node_id: 1 for node_id in protected}

            def offer(parent, parent_context):
                nonlocal serial
                if parent.depth + 1 >= int(max_depth):
                    return
                row, source = lookup(parent_context)
                limit = (breadth if parent.depth < shallow_repair_depth else 1) if reserve_policy == 'shallow' else breadth
                ranked = list(dict.fromkeys(int(t) for t in (row or ())[:limit] if int(t) >= 0))
                ranked.extend(t for t in parent.children if t not in ranked)
                if reserve_policy == 'shallow':
                    ranked = ranked[:limit]
                for rank, token in enumerate(ranked):
                    child = parent.children.get(token)
                    if child is not None and id(child) in selected:
                        continue
                    off_spine = id(parent) not in protected
                    if reserve_policy == 'shallow':
                        # Expand only layers 1/2; defer later top-1 tails until
                        # shallow repair coverage is allocated. Products keep
                        # a backup's likely continuation ahead of a low-rank
                        # nested fork. No probabilities or hidden/KV aliases.
                        product = rank_products[id(parent)] * (rank + 1)
                        score = (int(parent.depth + 1 > shallow_repair_depth),
                                 product, parent.depth, serial)
                    elif reserve_policy == 'spread':
                        # First backup at several main-spine positions before
                        # allocating deeper backups or backup continuations.
                        score = (int(off_spine), rank, parent.depth, serial)
                    else:
                        # After a backup root, reserve its best continuation
                        # before opening a second independent backup root.
                        score = (0 if off_spine and rank == 0 else 1,
                                 rank, parent.depth, serial)
                    frontier.append((score, parent, parent_context, token, source, rank + 1))
                    serial += 1

            for node, ctx in tuple(contexts.values()):
                offer(node, ctx)
            while frontier and len(selected) < output_budget:
                best = min(range(len(frontier)), key=lambda i: frontier[i][0])
                _, parent, ctx, token, source, proposal_rank = frontier.pop(best)
                child = parent.children.get(token)
                if child is None:
                    child = _MutableDraftNode(token, parent.depth + 1, {},
                        'branch_overlay' if source in {'overlay', 'overlay_backoff', 'future', 'computed', 'witness'} else 'context_cache')
                    parent.children[token] = child
                cached_row, cached_source = row_cache.get(ctx, (None, None))
                annotate_ranks(parent, cached_row, cached_source)
                selected.add(id(child))
                rank_products[id(child)] = rank_products.get(id(parent), 1) * proposal_rank
                offer(child, ctx + (token,))
        queue = deque([(root, root_context)])
        visited = []
        while queue:
            parent, parent_context = queue.popleft()
            visited.append(parent)
            row, _ = row_cache.get(parent_context, (None, None))
            if reserve_policy in {'context_repair', 'root_cover'}:
                cached_row, cached_source = row_cache.get(parent_context, (None, None))
                annotate_ranks(parent, cached_row, cached_source)
            ordered = list(parent.children.values())
            if row:
                rank = {int(token): position for position, token in reversed(list(enumerate(row)))}
                ordered.sort(key=lambda node: rank.get(node.token, len(rank)))
            for child in ordered:
                if reserve_policy == 'breadth' and id(child) not in selected and len(selected) < output_budget:
                    selected.add(id(child))
                if id(child) in selected:
                    queue.append((child, parent_context + (child.token,)))
            parent.children = {child.token: child for child in ordered if id(child) in selected}
        current_nodes = len(visited)
        evicted = max(0, before - sum(node.source == 'history' for node in visited))
        spine_added = sum(node.source != 'history' for node in priority_path if id(node) in selected)
    shape = shape_stats(current_nodes)
    if current_nodes == before and not history_clipped and not q1_priority:
        result = buffer
        if collect_rank_stats:
            # Keep ORIGINAL serialization/tie-breaking when refill was a
            # no-op. Reflattening could reorder equally long history paths.
            original_nodes = {}
            for indices, values in zip(buffer.retrieve_indices, buffer.candidates, strict=True):
                parent = sentinel
                for index, token in zip(indices, values, strict=True):
                    parent = parent.children[int(token)]
                    original_nodes[int(index)] = parent
            ranked_nodes = [original_nodes[index] for index in range(len(buffer.tree_candidates))]
            result = _DraftBufferData(buffer.tree_candidates, buffer.position_ids,
                buffer.candidates, buffer.attn_mask, buffer.retrieve_indices,
                list(getattr(buffer, 'node_sources', ['history'] * len(ranked_nodes))),
                tuple(node.cached_q1_rank for node in ranked_nodes),
                tuple(node.rank_source for node in ranked_nodes),
                tuple(node.draft_topk for node in ranked_nodes),
                tuple(node.draft_topk_source for node in ranked_nodes))
        return result, ContextualRefillStats(
            added_nodes=0,
            cache_hits=committed_hits,
            overlay_hits=overlay_hits,
            spine_added_nodes=spine_added,
            **shape,
        )

    # Flatten breadth-first, retaining the history candidates' insertion order.
    nodes: list[_MutableDraftNode] = []
    parents: list[int] = []
    queue = deque((child, -1) for child in sentinel.children.values())
    while queue:
        node, parent_index = queue.popleft()
        index = len(nodes)
        nodes.append(node)
        parents.append(parent_index)
        queue.extend((child, index) for child in node.children.values())

    masks: list[list[int]] = []
    for index, parent_index in enumerate(parents):
        row = [0] * len(nodes)
        if parent_index >= 0:
            row[:] = masks[parent_index]
        row[index] = 1
        masks.append(row)

    paths: list[list[int]] = []
    candidates: list[list[int]] = []
    for index, node in enumerate(nodes):
        if node.children:
            continue
        path_indices = [index]
        parent_index = parents[index]
        while parent_index >= 0:
            path_indices.append(parent_index)
            parent_index = parents[parent_index]
        path_indices.reverse()
        paths.append(path_indices)
        candidates.append([nodes[node_index].token for node_index in path_indices])

    result = _DraftBufferData(
        tree_candidates=[node.token for node in nodes],
        position_ids=[node.depth for node in nodes],
        candidates=candidates,
        attn_mask=masks,
        retrieve_indices=paths,
        node_sources=[node.source for node in nodes],
        node_cached_q1_ranks=tuple(node.cached_q1_rank for node in nodes) if collect_rank_stats else (),
        node_rank_sources=tuple(node.rank_source for node in nodes) if collect_rank_stats else (),
        node_draft_topk=tuple(node.draft_topk for node in nodes) if collect_rank_stats else (),
        node_draft_topk_sources=tuple(node.draft_topk_source for node in nodes) if collect_rank_stats else (),
    )
    return result, ContextualRefillStats(
        added_nodes=(sum(node.source != 'history' for node in nodes) if q1_priority or strict_chain
                     else max(0, current_nodes - before)),
        cache_hits=committed_hits,
        overlay_hits=overlay_hits,
        spine_added_nodes=spine_added,
        history_evicted_nodes=evicted,
        priority_overrides=priority_overrides,
        repair_statistics=tuple(repair_statistics.items()),
        **shape,
    )


@dataclass(slots=True)
class _YieldStats:
    observations: int
    mean: float
    skipped_since_probe: int = 0


class LowYieldGate:
    """Suppress repeatedly low-value speculative work, with periodic probes.

    A key identifies a context (for q1 trees) or a proposed block length. The
    gate warms up for a small number of observations, then suppresses launches
    whose observed mean yield is below the configured threshold. One launch in
    ``probe_interval`` is still allowed while suppressed so online changes can
    reopen a previously unproductive context.
    """

    def __init__(
        self,
        minimum_mean_yield: float,
        *,
        min_observations: int = 2,
        probe_interval: int = 8,
        max_keys: int = 4096,
    ) -> None:
        if minimum_mean_yield < 0 or min_observations < 1:
            raise ValueError("yield threshold must be nonnegative and warmup positive")
        if probe_interval < 1 or max_keys < 1:
            raise ValueError("probe interval and key capacity must be positive")
        self.minimum_mean_yield = float(minimum_mean_yield)
        self.min_observations = min_observations
        self.probe_interval = probe_interval
        self.max_keys = max_keys
        self._stats: OrderedDict[Hashable, _YieldStats] = OrderedDict()
        self.skipped = 0
        self.probes = 0

    def should_launch(self, key: Hashable) -> bool:
        stats = self._stats.get(key)
        if stats is None or stats.observations < self.min_observations:
            return True
        self._stats.move_to_end(key)
        if stats.mean >= self.minimum_mean_yield:
            return True
        stats.skipped_since_probe += 1
        if stats.skipped_since_probe >= self.probe_interval:
            stats.skipped_since_probe = 0
            self.probes += 1
            return True
        self.skipped += 1
        return False

    def observe(self, key: Hashable, yield_value: float) -> None:
        stats = self._stats.get(key)
        if stats is None:
            self._stats[key] = _YieldStats(1, float(yield_value))
        else:
            # Recent behavior matters more than stale outcomes after the LOOPAHEAD
            # memory has learned new continuations.
            stats.mean = 0.5 * stats.mean + 0.5 * float(yield_value)
            stats.observations += 1
            self._stats.move_to_end(key)
        while len(self._stats) > self.max_keys:
            self._stats.popitem(last=False)

    def mean_yield(self, key: Hashable, default: float = 1.0) -> float:
        """Return the current yield estimate without changing probe state."""
        stats = self._stats.get(key)
        return float(default) if stats is None else float(stats.mean)


@dataclass(slots=True)
class _BlockWidthStats:
    observations: int
    mean_accepted_drafts: float


class AdaptiveQ1BlockWidth:
    """Conservatively narrow repeatedly rejected block tails.

    This is only a work-budget heuristic: the selected prefix is still checked
    by the final LoopAhead endpoint, and its correction token remains
    authoritative. A periodic full-width probe lets online automaton updates
    recover after a block has been narrowed.
    """

    def __init__(self, *, min_observations: int = 4, probe_interval: int = 8) -> None:
        if min_observations < 1 or probe_interval < 1:
            raise ValueError("block-width warmup and probe interval must be positive")
        self.min_observations = min_observations
        self.probe_interval = probe_interval
        self._stats: dict[int, _BlockWidthStats] = {}
        self._narrowed_calls: dict[int, int] = {}
        self.probes = 0

    def choose(self, width: int, min_width: int) -> int:
        """Return the full width or trim exactly one low-yield tail node."""
        if width < 1 or min_width < 1:
            raise ValueError("invalid q1 block width bounds")
        min_width = min(width, min_width)
        stats = self._stats.get(width)
        if (
            width <= min_width
            or stats is None
            or stats.observations < self.min_observations
            or stats.mean_accepted_drafts > width - 1.5
        ):
            self._narrowed_calls.pop(width, None)
            return width

        calls = self._narrowed_calls.get(width, 0) + 1
        if calls >= self.probe_interval:
            self._narrowed_calls[width] = 0
            self.probes += 1
            return width
        self._narrowed_calls[width] = calls
        return max(min_width, width - 1)

    def observe(self, width: int, accepted_count: int) -> None:
        """Learn accepted draft nodes, excluding the root and correction token."""
        if width < 1 or not 1 <= accepted_count <= width:
            raise ValueError("invalid q1 block acceptance observation")
        accepted_drafts = float(min(width - 1, accepted_count - 1))
        stats = self._stats.get(width)
        if stats is None:
            self._stats[width] = _BlockWidthStats(1, accepted_drafts)
        else:
            stats.mean_accepted_drafts = (
                0.5 * stats.mean_accepted_drafts + 0.5 * accepted_drafts
            )
            stats.observations += 1


@dataclass(slots=True)
class _TreeBudgetStats:
    budget: int
    observations: int = 0
    mean_accepted: float = 0.0
    weak_observations: int = 0
    calls_since_probe: int = 0
    next_probe_budget: int = 0


class AdaptiveQ1TreeBudget:
    """Use narrower LOOPAHEAD trees by default; widen only for productive roots.

    Width growth requires repeatedly useful accepted paths. Low-width roots get
    occasional wider probes so newly learned automaton entries can recover
    without paying the maximum target-verify cost on every call.
    """

    def __init__(
        self,
        max_nodes: int,
        *,
        min_nodes: int = 8,
        promote_at: int = 3,
        demote_below: int = 2,
        promote_observations: int = 2,
        probe_interval: int = 8,
        max_keys: int = 4096,
    ) -> None:
        if max_nodes < 2 or min_nodes < 2 or promote_at < 1 or demote_below < 0:
            raise ValueError("invalid adaptive q1 tree budget thresholds")
        if promote_observations < 1 or probe_interval < 1 or max_keys < 1:
            raise ValueError("adaptive q1 tree budget limits must be positive")
        self.widths = self._make_widths(min_nodes, max_nodes)
        self.max_nodes = max_nodes
        self.promote_at = promote_at
        self.demote_below = demote_below
        self.promote_observations = promote_observations
        self.probe_interval = probe_interval
        self.max_keys = max_keys
        self._stats: OrderedDict[Hashable, _TreeBudgetStats] = OrderedDict()
        self.probes = 0
        self.promotions = 0
        self.demotions = 0

    @staticmethod
    def _make_widths(min_nodes: int, max_nodes: int) -> tuple[int, ...]:
        width = min(min_nodes, max_nodes)
        widths = [width]
        while widths[-1] < max_nodes:
            next_width = min(max_nodes, widths[-1] * 2)
            if next_width == widths[-1]:
                break
            widths.append(next_width)
        return tuple(widths)

    def budget(self, key: Hashable) -> int:
        stats = self._stats.get(key)
        if stats is None:
            stats = _TreeBudgetStats(
                self.widths[0], next_probe_budget=self._next_width(self.widths[0])
            )
            self._stats[key] = stats
        else:
            self._stats.move_to_end(key)
        stats.calls_since_probe += 1
        if (
            stats.budget < self.max_nodes
            and stats.calls_since_probe >= self.probe_interval
        ):
            stats.calls_since_probe = 0
            self.probes += 1
            if stats.next_probe_budget <= stats.budget:
                stats.next_probe_budget = self._next_width(stats.budget)
            return stats.next_probe_budget
        return stats.budget

    def observe(self, key: Hashable, requested_budget: int, accepted: int) -> None:
        stats = self._stats.get(key)
        if stats is None:
            stats = _TreeBudgetStats(
                self.widths[0], next_probe_budget=self._next_width(self.widths[0])
            )
            self._stats[key] = stats
        else:
            self._stats.move_to_end(key)
        if requested_budget > stats.budget:
            # A wider probe earns its extra FLOPs only when it finds at least
            # one more accepted token than the current tier's moving average.
            # If it does not, keep probing the next wider tier occasionally;
            # otherwise an 8->16 miss could prevent a useful 32-node probe.
            if accepted >= max(2, stats.mean_accepted + 1):
                stats.budget = requested_budget
                stats.observations = 0
                stats.mean_accepted = 0.0
                stats.weak_observations = 0
                stats.next_probe_budget = self._next_width(requested_budget)
                self.promotions += 1
            else:
                next_probe = self._next_width(requested_budget)
                stats.next_probe_budget = (
                    next_probe
                    if next_probe > requested_budget
                    else self._next_width(stats.budget)
                )
            while len(self._stats) > self.max_keys:
                self._stats.popitem(last=False)
            return
        stats.observations += 1
        stats.mean_accepted = (
            float(accepted) if stats.observations == 1
            else 0.5 * stats.mean_accepted + 0.5 * float(accepted)
        )
        if stats.mean_accepted <= self.demote_below:
            stats.weak_observations += 1
        else:
            stats.weak_observations = 0
        if stats.observations >= self.promote_observations and stats.mean_accepted >= self.promote_at:
            next_budget = self._next_width(stats.budget)
            if next_budget > stats.budget:
                stats.budget = next_budget
                stats.observations = 0
                stats.mean_accepted = 0.0
                stats.weak_observations = 0
                stats.next_probe_budget = self._next_width(next_budget)
                self.promotions += 1
        elif stats.weak_observations >= self.promote_observations:
            previous = self._previous_width(stats.budget)
            if previous < stats.budget:
                stats.budget = previous
                stats.observations = 0
                stats.mean_accepted = 0.0
                stats.weak_observations = 0
                stats.next_probe_budget = self._next_width(previous)
                self.demotions += 1
        while len(self._stats) > self.max_keys:
            self._stats.popitem(last=False)

    def _next_width(self, current: int) -> int:
        return next((width for width in self.widths if width > current), current)

    def _previous_width(self, current: int) -> int:
        return next((width for width in reversed(self.widths) if width < current), current)


def has_verified_q1_continuation(
    context: Sequence[int], verified_contexts: set[tuple[int, ...]], ngram: int
) -> bool:
    """Whether a verified n-gram can extend this q1 prefix."""
    if ngram < 2:
        raise ValueError("ngram must be at least 2")
    return tuple(context[-(ngram - 1) :]) in verified_contexts


def merge_q1_target_topk(
    q1_topk: Sequence[int], target_topk: Sequence[int], breadth: int
) -> tuple[int, ...]:
    """Keep q1's likely chain, then fill distinct slots from target logits.

    The target distribution comes from an already-run final endpoint, not a
    new model call. Reserving the first two q1 choices protects the q1 tree's
    acceptance path while one target choice adds a different future cue.
    """
    if breadth < 1:
        raise ValueError("breadth must be positive")
    candidates = (*q1_topk[:2], *target_topk[:1], *q1_topk[2:], *target_topk[1:])
    merged: list[int] = []
    for value in candidates:
        token = int(value)
        if token >= 0 and token not in merged:
            merged.append(token)
        if len(merged) == breadth:
            break
    return tuple(merged)


def merge_q1_deeper_topk(q1_topk: Sequence[int], deeper_topk: Sequence[int], breadth: int,
                        *, policy: str = "augment") -> tuple[int, ...]:
    """Protect the q1 head, reserve one genuinely distinct deeper candidate.

    Unlike the older final-top1 cue, q2 agreement on argmax must not discard
    every deeper top-k alternative. This affects only draft budget allocation.
    """
    if breadth < 1:
        raise ValueError("breadth must be positive")
    if policy == "augment":
        protected = tuple(q1_topk[:2])
        distinct = next((int(x) for x in deeper_topk if int(x) >= 0 and int(x) not in protected), None)
        candidates = (*protected, *((distinct,) if distinct is not None else ()), *q1_topk[2:], *deeper_topk)
    elif policy == "interleave":
        candidates = tuple(value for i in range(max(len(q1_topk), len(deeper_topk)))
                           for row in (q1_topk, deeper_topk) if i < len(row)
                           for value in (row[i],))
    else:
        raise ValueError("deeper top-k policy must be augment or interleave")
    result = []
    for value in candidates:
        token = int(value)
        if token >= 0 and token not in result:
            result.append(token)
        if len(result) == breadth:
            break
    return tuple(result)


def uncommitted_prefix_gap(prediction_index: int, committed_length: int, prompt_length: int) -> int:
    """Unresolved input tokens, excluding prompt and known prefill completion.

    A lane at index i consumes c[i-1]. With C committed completion tokens its
    input prefix has max(0, i-C) unknown tokens, independently of S and K.
    """
    if prediction_index < 0 or prompt_length < 0 or committed_length < prompt_length:
        raise ValueError("invalid committed prefix lengths")
    return max(0, prediction_index - (committed_length - prompt_length))


def deliver_overlay_to_descendants(source, lanes, branch_parents) -> int:
    """Deliver one late row only along true ancestry AND matching full prefix.

    Metadata only: never move hidden/KV, authorize tokens, or publish shared
    automaton history. An equal-context sibling is deliberately excluded.
    """
    if not source.q1_tree_logit_overlay:
        return 0
    entry = source.q1_tree_logit_overlay[-1]
    delivered = 0
    for lane in lanes:
        if (lane is source or lane.index <= source.index
                or lane.context[:len(source.context)] != source.context
                or len(lane.context)-len(source.context) != lane.index-source.index):
            continue
        branch, seen = lane.parent_branch, set()
        while branch is not None and branch != source.branch and branch not in seen:
            seen.add(branch)
            branch = branch_parents.get(branch)
        if branch != source.branch or entry in lane.q1_tree_logit_overlay:
            continue
        lane.q1_tree_logit_overlay = (lane.q1_tree_logit_overlay + (entry,))[-64:]
        delivered += 1
    return delivered


def load_automaton():
    """Load the bundled continuation automaton."""
    from loopahead._automaton import Automaton
    return Automaton


class DraftBuffer(Protocol):
    tree_candidates: list[int]
    position_ids: list[int]
    candidates: list[list[int]]
    attn_mask: list[list[int]]
    retrieve_indices: list[list[int]]
    node_sources: list[str]


@dataclass(frozen=True)
class AcceptedTreePath:
    """q1-accepted path, including the anchored root and its next prediction."""

    tokens: tuple[int, ...]
    node_indices: tuple[int, ...]
    next_token: int
    path_index: int
    node_sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class DraftTree:
    """A shared-prefix tree in LOOPAHEAD's breadth-first node order."""

    tokens: tuple[int, ...]
    depths: tuple[int, ...]
    ancestor_mask: tuple[tuple[bool, ...], ...]
    paths: tuple[tuple[int, ...], ...]
    sources: tuple[str, ...] = ()
    cached_q1_ranks: tuple[int | None, ...] = ()
    rank_sources: tuple[str | None, ...] = ()
    draft_topk: tuple[tuple[int, ...], ...] = ()
    draft_topk_sources: tuple[str | None, ...] = ()
    # Proposal sibling ordinals survive row compaction. These are builder
    # positions, not exact verifier-logits ranks; the root ordinal is zero.
    builder_sibling_orders: tuple[int, ...] = ()
    # Optional independent repair inputs at the ROOT'S absolute position.
    # These are not children of node 0 and never belong to its greedy paths.
    # Only Ouro's explicitly gated root-repair experiment constructs them.
    repair_roots: tuple[int, ...] = ()

    @classmethod
    def from_chain(cls, tokens: Sequence[int]) -> "DraftTree":
        """Reuse q1's selected ancestry as a single q2 verification path."""
        values = tuple(map(int, tokens))
        if not values:
            raise ValueError("q2 verification chain cannot be empty")
        return cls(
            values,
            tuple(range(len(values))),
            tuple(
                tuple(column <= row for column in range(len(values)))
                for row in range(len(values))
            ),
            (tuple(range(len(values))),),
            ("history",) * len(values),
        )

    @classmethod
    def from_buffer(cls, buffer: DraftBuffer, root_token: int) -> "DraftTree":
        """Validate LOOPAHEAD's retrieve() result without inventing causal edges."""
        tokens = tuple(map(int, buffer.tree_candidates))
        depths = tuple(map(int, buffer.position_ids))
        mask = tuple(tuple(bool(value) for value in row) for row in buffer.attn_mask)
        paths = tuple(tuple(map(int, row)) for row in buffer.retrieve_indices)
        candidates = tuple(tuple(map(int, row)) for row in buffer.candidates)
        count = len(tokens)
        sources = tuple(getattr(buffer, "node_sources", ("history",) * count))
        cached_ranks = tuple(getattr(buffer, "node_cached_q1_ranks", ()))
        rank_sources = tuple(getattr(buffer, "node_rank_sources", ()))
        draft_topk = tuple(tuple(map(int, row)) for row in getattr(buffer, 'node_draft_topk', ()))
        draft_sources = tuple(getattr(buffer, 'node_draft_topk_sources', ()))
        if not count or tokens[0] != root_token or len(depths) != count:
            raise ValueError("LOOPAHEAD tree must start with the requested root token")
        if len(sources) != count:
            raise ValueError("LOOPAHEAD tree node sources do not align with tokens")
        if cached_ranks and (len(cached_ranks) != count or any(
                rank is not None and (not isinstance(rank, int) or rank < 0) for rank in cached_ranks)):
            raise ValueError("LOOPAHEAD tree cached q1 ranks do not align with tokens")
        if rank_sources and len(rank_sources) != count:
            raise ValueError("LOOPAHEAD tree rank sources do not align with tokens")
        if ((draft_topk and len(draft_topk) != count)
                or (draft_sources and len(draft_sources) != count)):
            raise ValueError('LOOPAHEAD tree draft top-k snapshots do not align with tokens')
        allowed_sources = {"history", "context_cache", "branch_overlay"}
        if any(source not in allowed_sources for source in sources):
            raise ValueError("LOOPAHEAD tree contains an unknown draft source")
        if depths[0] != 0 or len(mask) != count or any(len(row) != count for row in mask):
            raise ValueError("LOOPAHEAD tree has invalid depth or attention-mask shape")
        if not paths or len(paths) != len(candidates):
            raise ValueError("LOOPAHEAD tree has no aligned retrieval paths")
        for index, row in enumerate(mask):
            if not row[0] or not row[index] or any(row[index + 1 :]):
                raise ValueError("tree node must see the root, itself, and no future node")
            if sum(row) != depths[index] + 1:
                raise ValueError("tree node's mask disagrees with its depth")
        for path, candidate in zip(paths, candidates, strict=True):
            if not path or path[0] != 0 or len(path) != len(candidate):
                raise ValueError("LOOPAHEAD retrieval path is not aligned with candidates")
            for depth, node in enumerate(path):
                if node < 0 or node >= count or depths[node] != depth:
                    raise ValueError("LOOPAHEAD retrieval path contains an invalid node")
                if tokens[node] != candidate[depth]:
                    raise ValueError("LOOPAHEAD retrieval path disagrees with tree tokens")
                if any(not mask[node][parent] for parent in path[:depth]):
                    raise ValueError("LOOPAHEAD retrieval path crosses a sibling branch")
        return cls(tokens, depths, mask, paths, sources, cached_ranks, rank_sources, draft_topk, draft_sources)

    @property
    def node_count(self) -> int:
        return len(self.tokens)

    def absolute_positions(self, prefix_length: int, *, width: int | None = None) -> torch.Tensor:
        """Positions for target verify; padding occupies unused graph rows."""
        if prefix_length < 0:
            raise ValueError("prefix length must be nonnegative")
        width = self.node_count if width is None else width
        if width < self.node_count:
            raise ValueError("graph width cannot truncate an LOOPAHEAD tree")
        return torch.tensor(
            [prefix_length + depth for depth in self.depths]
            + [prefix_length] * (width - self.node_count),
            dtype=torch.int64,
        )

    def padded_tokens(self, width: int, pad_token_id: int) -> torch.Tensor:
        """Fixed-width token vector for a captured target-verify graph."""
        if width < self.node_count:
            raise ValueError("graph width cannot truncate an LOOPAHEAD tree")
        return torch.tensor(
            [*self.tokens, *([pad_token_id] * (width - self.node_count))],
            dtype=torch.int64,
        )

    def decode_ancestors(self, width: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Pack each node's causal ancestors for split-KV DECODE attention.

        Rows are in absolute token order, including the node itself. Padding
        rows attend only themselves. The second tensor is the exclusive sum
        of row lengths, so a graph can compact variable-length KV lists.
        """
        if width < self.node_count:
            raise ValueError("graph width cannot truncate an LOOPAHEAD tree")
        rows = torch.zeros((width, width), dtype=torch.int32)
        cumulative = [0]
        for row in range(width):
            path = (
                [index for index, present in enumerate(self.ancestor_mask[row]) if present]
                if row < self.node_count else [row]
            )
            if len(path) != (self.depths[row] + 1 if row < self.node_count else 1):
                raise ValueError("tree depth disagrees with decode ancestors")
            rows[row, :len(path)] = torch.tensor(path, dtype=torch.int32)
            cumulative.append(cumulative[-1] + len(path))
        return rows, torch.tensor(cumulative, dtype=torch.int32)

    def custom_mask(self, prefix_length: int, *, width: int | None = None) -> torch.Tensor:
        """Flatten [query, prefix + tree] mask as SGLang Triton expects.

        All tree queries see the already-verified prefix.  A real tree query
        sees only its own ancestors in the draft suffix.  Padding queries see
        themselves so their attention softmax is well defined; no real query
        can attend a padded node.
        """
        if prefix_length < 0:
            raise ValueError("prefix length must be nonnegative")
        width = self.node_count if width is None else width
        if width < self.node_count:
            raise ValueError("graph width cannot truncate an LOOPAHEAD tree")
        mask = torch.zeros((width, prefix_length + width), dtype=torch.bool)
        mask[:, :prefix_length] = True
        mask[: self.node_count, prefix_length : prefix_length + self.node_count] = (
            torch.tensor(self.ancestor_mask, dtype=torch.bool)
        )
        for index in range(self.node_count, width):
            mask[index, prefix_length + index] = True
        return mask.flatten()

    def select_greedy_path(self, q1_logits: torch.Tensor) -> AcceptedTreePath:
        """Take the longest root-anchored path accepted by q1's greedy logits.

        q1_logits is [N, vocab] in tree node order.  The returned next token
        comes from the last accepted node and is not itself accepted yet.  A
        tie follows LOOPAHEAD's retrieval-path order, never logits of a sibling.
        """
        if q1_logits.ndim != 2 or q1_logits.shape[0] < self.node_count:
            raise ValueError("q1 logits must have one row per real tree node")
        predicted = q1_logits[: self.node_count].argmax(dim=-1).tolist()
        return self.select_greedy_path_from_predictions(predicted)

    def select_greedy_path_from_predictions(
        self, predicted: Sequence[int]
    ) -> AcceptedTreePath:
        """Choose a path from one already-read-back q1 argmax vector.

        The serving path reuses this vector for every accepted node.  It must
        not launch and synchronize a fresh GPU argmax for each node after the
        initial tree-wide decision.
        """
        if len(predicted) < self.node_count:
            raise ValueError("q1 predictions must cover every tree node")
        best_index = 0
        best_length = 1
        for index, path in enumerate(self.paths):
            accepted = 1
            for parent, child in zip(path, path[1:]):
                if predicted[parent] != self.tokens[child]:
                    break
                accepted += 1
            if accepted > best_length:
                best_index, best_length = index, accepted
        nodes = self.paths[best_index][:best_length]
        return AcceptedTreePath(
            tokens=tuple(self.tokens[node] for node in nodes),
            node_indices=nodes,
            next_token=int(predicted[nodes[-1]]),
            path_index=best_index,
            node_sources=tuple(self.sources[node] for node in nodes),
        )

    def matching_child(self, parent_index: int, token: int) -> int | None:
        """Return the unique child matching one greedy prediction."""
        if not 0 <= parent_index < self.node_count:
            raise ValueError("tree parent index is out of range")
        match: int | None = None
        for path in self.paths:
            for parent, child in zip(path, path[1:]):
                if parent != parent_index or self.tokens[child] != int(token):
                    continue
                if match is not None and match != child:
                    raise ValueError(
                        "LOOPAHEAD tree has duplicate same-token children under one parent"
                    )
                match = child
        return match

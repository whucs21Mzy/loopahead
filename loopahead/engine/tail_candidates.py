"""Bounded, proposal-only continuation sources for a real q1 tree tail.

Short suffix matches are *not* exact future-context logits.  This module has
no model state, KV, or commit authority: every returned input must still run
through q1 and the ordinary final verifier.  Callers must supply only the
selected lane's inherited overlay, never overlays from sibling branches.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Sequence


@dataclass(frozen=True, slots=True)
class TailDraftBuffer:
    """The existing LOOPAHEAD DraftBuffer protocol, without importing torch."""

    tree_candidates: list[int]
    position_ids: list[int]
    candidates: list[list[int]]
    attn_mask: list[list[int]]
    retrieve_indices: list[list[int]]
    node_sources: list[str]


@dataclass(frozen=True, slots=True)
class TailCandidateProposal:
    buffer: TailDraftBuffer
    tokens: tuple[int, ...]
    accepted: bool  # CPU admission only; NOT q1 or final acceptance.
    sources: tuple[str, ...]
    suffix_lengths: tuple[int, ...]
    supports: tuple[int, ...]
    statistics: dict[str, int]


@dataclass(slots=True)
class _Evidence:
    counts: dict[int, int] = field(default_factory=dict)
    total: int = 0

    def observe(self, token: int, capacity: int) -> None:
        self.total += 1
        if token in self.counts or len(self.counts) < capacity:
            self.counts[token] = self.counts.get(token, 0) + 1
        # Untracked alternatives remain in the denominator. Eviction must
        # never manufacture unanimity by forgetting contradicting tokens.


class TailCandidateIndex:
    """Incremental short-suffix history plus visible branch-local q1 votes.

    History stores only the seed prompt/first token and explicit final appends.
    Append work depends on ``max_suffix``, not generated context length. Both
    the history key count and each key's continuation count are bounded.

    ``min_support=1`` deliberately allows one historical occurrence; use 2 for
    a more conservative ablation. ``min_confidence`` is a top-1 frequency, not
    a model probability. An observed ambiguous longest suffix blocks shorter
    backoff for that source instead of bypassing contradictory evidence.
    """

    def __init__(
        self,
        prompt_and_first: Sequence[int],
        *,
        ngram: int,
        min_suffix: int = 2,
        max_suffix: int | None = None,
        min_support: int = 1,
        min_confidence: float = 1.0,
        max_contexts: int = 4096,
        max_continuations: int = 8,
        max_overlay_rows: int = 256,
    ) -> None:
        maximum = ngram - 1 if max_suffix is None else max_suffix
        if ngram < 3 or not 2 <= min_suffix <= maximum < ngram:
            raise ValueError('tail suffix range must be 2 <= min <= max < ngram')
        if min_support < 1 or not 0.5 < min_confidence <= 1.0:
            raise ValueError('tail support must be positive and confidence in (0.5, 1]')
        if min(max_contexts, max_continuations, max_overlay_rows) < 1:
            raise ValueError('tail index capacities must be positive')
        self.ngram = ngram
        self.min_suffix = min_suffix
        self.max_suffix = maximum
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.max_contexts = max_contexts
        self.max_continuations = max_continuations
        self.max_overlay_rows = max_overlay_rows
        self.committed_tokens: list[int] = []
        self._rows: OrderedDict[tuple[int, ...], _Evidence] = OrderedDict()
        self.observed_transitions = 0
        self.evicted_contexts = 0
        for token in prompt_and_first:
            self.append(int(token))

    @property
    def context_count(self) -> int:
        return len(self._rows)

    def append(self, token: int, *, context: Sequence[int] | None = None) -> None:
        """Publish a FINAL token; speculative candidate construction never calls it.

        Optional ``context`` checks the full committed prefix or its exact
        retained suffix. Pipeline lanes may omit the early prompt, whereas the
        proposal index intentionally seeds from the entire prompt. An empty,
        overlong or differing supplied suffix fails before publishing anything.
        Callers already inside final commit can omit this bounded-context check.
        """
        token = int(token)
        if token < 0:
            raise ValueError('negative committed token')
        if context is not None:
            retained = tuple(map(int, context))
            if (not retained or len(retained) > len(self.committed_tokens)
                    or retained != tuple(self.committed_tokens[-len(retained):])):
                raise ValueError('tail history append must extend the exact committed context suffix')
        for length in range(self.min_suffix, min(self.max_suffix, len(self.committed_tokens)) + 1):
            key = tuple(self.committed_tokens[-length:])
            evidence = self._rows.get(key)
            if evidence is None:
                evidence = self._rows[key] = _Evidence()
            evidence.observe(token, self.max_continuations)
            self._rows.move_to_end(key)
            self.observed_transitions += 1
            while len(self._rows) > self.max_contexts:
                self._rows.popitem(last=False)
                self.evicted_contexts += 1
        self.committed_tokens.append(token)

    def _select(self, evidence: _Evidence, stats: dict[str, int], source: str):
        if not evidence.counts:
            return None, False
        token, count = max(evidence.counts.items(), key=lambda item: item[1])
        if count / evidence.total < self.min_confidence:
            stats[source + '_ambiguous'] += 1
            return None, True
        if count < self.min_support:
            stats[source + '_low_support'] += 1
            return None, False
        return (token, count), False

    def _history(self, context: tuple[int, ...], stats: dict[str, int]):
        for length in range(min(self.max_suffix, len(context)), self.min_suffix - 1, -1):
            evidence = self._rows.get(context[-length:])
            if evidence is None:
                continue
            selected, blocked = self._select(evidence, stats, 'history')
            if selected is not None:
                return selected[0], length, selected[1], 'history', ()
            if blocked:
                return None
        return None

    def _visible_overlay(self, overlay: Sequence[tuple], cycle: int, stats: dict[str, int]):
        # Latest VISIBLE observation of a context wins. Duplicate copies of a
        # row do not increase support; delayed newer rows cannot hide older
        # visible rows. No overlay is retained across candidate calls.
        rows = {}
        for entry in reversed(overlay[-self.max_overlay_rows:]):
            if len(entry) not in (2, 3):
                raise ValueError('tail overlay entries must have 2 or 3 fields')
            key, row = entry[:2]
            available = int(entry[2]) if len(entry) == 3 else 0
            if available > cycle:
                stats['q1_delayed_rows'] += 1
                continue
            key = tuple(map(int, key))
            if len(key) < self.min_suffix or key in rows:
                continue
            tokens = tuple(dict.fromkeys(int(token) for token in row if int(token) >= 0))
            if tokens:
                rows[key] = tokens
        stats['q1_visible_rows'] = len(rows)
        return rows

    def _local(self, context: tuple[int, ...], rows: dict, stats: dict[str, int], used: set):
        for length in range(min(self.max_suffix, len(context)), self.min_suffix - 1, -1):
            suffix = context[-length:]
            evidence = _Evidence()
            for key, row in rows.items():
                if key not in used and len(key) >= length and key[-length:] == suffix:
                    evidence.observe(row[0], self.max_continuations)
            selected, blocked = self._select(evidence, stats, 'q1')
            if selected is not None:
                witnesses = tuple(key for key, row in rows.items()
                                  if key not in used and len(key) >= length
                                  and key[-length:] == suffix and row[0] == selected[0])
                return selected[0], length, selected[1], 'q1_local', witnesses
            if blocked:
                return None
        return None

    def candidate(
        self,
        context: Sequence[int],
        overlay: Sequence[tuple] = (),
        *,
        cycle: int,
        budget: int = 4,
        source: str = 'history',
        min_path: int = 3,
    ) -> TailCandidateProposal:
        """Propose a bounded chain anchored at the *actual* tail input token.

        ``hybrid`` prefers a visible local q1 consensus, then committed-history
        evidence. This is draft source selection only, never a logits/KV alias.
        Top-k alternatives are intentionally not expanded in this first cheap
        chain ablation. A partial chain is returned even when admission fails.
        """
        if source not in {'history', 'q1_local', 'hybrid'}:
            raise ValueError('tail source must be history, q1_local, or hybrid')
        if budget < 1 or min_path < 2 or cycle < 0:
            raise ValueError('invalid tail budget, path length, or cycle')
        # Only bounded keys are used for proposal lookup. Full input context,
        # position, attention and branch identity stay unchanged in the caller.
        parent = tuple(map(int, context[-self.max_suffix:]))
        if not parent or any(token < 0 for token in parent):
            raise ValueError('tail candidate requires a nonempty token context')
        stats = {name: 0 for name in (
            'history_nodes', 'q1_nodes', 'history_ambiguous', 'q1_ambiguous',
            'history_low_support', 'q1_low_support', 'q1_delayed_rows',
            'q1_visible_rows', 'q1_consumed_rows', 'history_reused_edges', 'missing_continuation',
        )}
        visible = self._visible_overlay(overlay, cycle, stats) if source != 'history' else {}
        tokens, sources, lengths, supports = [parent[-1]], ['root'], [0], [0]
        used_overlay, used_history = set(), set()
        while len(tokens) < budget:
            found = self._local(parent, visible, stats, used_overlay) if source != 'history' else None
            if found is None and source != 'q1_local':
                found = self._history(parent, stats)
            if found is None:
                stats['missing_continuation'] += 1
                break
            token, length, support, provenance, witnesses = found
            tokens.append(token)
            sources.append(provenance)
            lengths.append(length)
            supports.append(support)
            stats['q1_nodes' if provenance == 'q1_local' else 'history_nodes'] += 1
            if provenance == 'q1_local':
                # One real row cannot repeatedly stand in for many unseen
                # future contexts through a self-looping short-suffix alias.
                used_overlay.update(witnesses)
                stats['q1_consumed_rows'] += len(witnesses)
            else:
                edge = parent[-length:], token
                stats['history_reused_edges'] += int(edge in used_history)
                used_history.add(edge)
            parent = (*parent, token)[-self.max_suffix:]
        size = len(tokens)
        buffer = TailDraftBuffer(
            tree_candidates=list(tokens),
            position_ids=list(range(size)),
            candidates=[list(tokens)],
            attn_mask=[[int(column <= row) for column in range(size)] for row in range(size)],
            retrieve_indices=[list(range(size))],
            # Protocol-compatible coarse source labels. Detailed provenance
            # remains in the proposal; none means an exact model-state reuse.
            node_sources=['branch_overlay' if item == 'q1_local' else 'history'
                          for item in sources],
        )
        return TailCandidateProposal(buffer, tuple(tokens), size >= min_path,
                                     tuple(sources), tuple(lengths), tuple(supports), stats)

"""Choose greedy tokens and transfer compact endpoint decisions to the CPU.

LoopAheadExecutor calls queue -> read -> resolve for prefill's first token
and decode readouts. SamplingDecisionPolicy reuses the transfer/result classes,
but packs five integers per row instead of greedy's single token ID. Neither
policy updates executor statistics here; the executor counts final results.
"""

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import torch

from .pipeline import AlternateDraft, PipelineLane, PipelineSchedule
from .candidates import EarlyBonusAutomaton


@dataclass
class DecisionBatch:
    """Describe one pending readback and optional GPU proposal distributions.

    staged describes the shared readback buffer, not an independent snapshot.
    proposal_states is empty for greedy and first-token sampling; sampling q1/q2
    may populate it with original lane-row keys and CUDA [vocab_size] vectors.
    These vectors are probabilities, not recurrent hidden states or slot IDs.
    """

    staged: tuple[int, int]  # (Number of endpoint rows, integer columns per row).
    proposal_states: dict[int, torch.Tensor] = field(default_factory=dict)
    sync_wait_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class DecisionOutcome:
    """Policy-independent result consumed by the pipeline executor."""

    prediction: int  # Proposed token at q1/q2, or the selected final token.
    proposed: bool = False  # Whether this readout offers a new speculative child.
    proposal_state: torch.Tensor | None = None  # CUDA [vocab_size], sampling only.
    accepted_stage: int | None = None  # Accepted proposal's zero-based core depth.
    proposal_action: str | None = None  # q2 child kind: "argmax" or "residual".
    first_rejected: bool = False  # Final verification rejected the q1 proposal.
    second_rejected: bool = False  # Final verification also rejected q2, if tried.


class DecisionReadback:
    """Copy compact GPU decisions to CPU with one synchronization.

    One buffer/event serves one outstanding batch: callers must read it before
    staging another batch. This is not a multi-thread/multi-stream queue.
    """

    def __init__(self, max_rows: int, device: torch.device | str, *, max_columns: int = 5) -> None:
        """Allocate pinned CPU storage for max_rows decisions (five columns by default).

        max_rows is the internal lane capacity, not external request count.
        device must describe CUDA. The event binds when recorded; the caller
        must use the current stream on the decisions tensor's CUDA device.
        """
        if torch.device(device).type != "cuda":
            raise RuntimeError("LoopAhead decision readback requires CUDA")
        if max_columns < 1:
            raise ValueError('decision readback needs a positive column capacity')
        self.max_rows, self.max_columns = max_rows, max_columns
        self.host = torch.empty(max_rows * max_columns, dtype=torch.int64, pin_memory=True)
        self.ready = torch.cuda.Event()
        self.last_wait_seconds = 0.0
        self.calls = 0

    def stage(self, decisions: torch.Tensor) -> tuple[int, int]:
        """Enqueue GPU-to-CPU copying and return (rows, columns) without waiting.

        decisions is CUDA int64 [M, C], with M <= max_rows. C=1 for native
        greedy, up to 5 with optional target top-k reuse; sampling uses C=5:
        token, proposed, accepted_code, q1_reject, q2_reject.
        Input rows follow the endpoint dictionary's iteration order. The caller
        ensures capacity and does not overwrite the source before the copy.
        """
        rows, columns = decisions.shape
        if rows > self.max_rows or columns > self.max_columns:
            raise ValueError('decision readback capacity exceeded')
        target = self.host[: rows * columns].view(rows, columns)
        target.copy_(decisions, non_blocking=True)
        # Record after the copy so read() waits for CPU-visible results, not
        # merely for the GPU token-selection kernels that produced them.
        self.ready.record()
        return rows, columns

    def read(self, staged: tuple[int, int]) -> list[list[int]]:
        """Wait for the staged copy and return independent Python integer rows.

        staged is the tuple returned by the most recent stage() call. tolist()
        detaches the result from the reusable pinned buffer, so later batches
        cannot change an already returned decision list.
        """
        rows, columns = staged
        wait_started = time.perf_counter()
        self.ready.synchronize()
        self.calls += 1
        self.last_wait_seconds = time.perf_counter() - wait_started
        return self.host[: rows * columns].view(rows, columns).tolist()


class GreedyDecisionPolicy:
    """Select greedy tokens and copy them back with one synchronization."""

    def __init__(
        self, max_rows: int, device: torch.device | str, *, target_topk_width: int = 0,
        q1_topk_width: int = 0,
        q2_topk_width: int = 0,
    ) -> None:
        """Create reusable readback storage for at most max_rows CUDA decisions."""
        if not 0 <= target_topk_width <= 4:
            raise ValueError("target top-k width must be in [0, 4]")
        if not 0 <= q1_topk_width <= 4:
            raise ValueError("q1 top-k width must be in [0, 4]")
        if not 0 <= q2_topk_width <= 4:
            raise ValueError("q2 top-k width must be in [0, 4]")
        if len({w for w in (target_topk_width, q1_topk_width, q2_topk_width) if w}) > 1:
            raise ValueError("combined endpoint top-k widths must agree")
        self.readback = DecisionReadback(max_rows, device)
        self.target_topk_width = target_topk_width
        self.q1_topk_width = q1_topk_width
        self.q2_topk_width = q2_topk_width

    def _choices(self, logits: torch.Tensor, endpoints: Mapping[int, str]) -> torch.Tensor:
        # Keep argmax independent of topk: ties in topk must never change the
        # authoritative greedy ID. Only q1 rows pay the optional early-logit
        # reduction; no additional model forward or CPU synchronization.
        choices = torch.argmax(logits, dim=-1, keepdim=True)
        if self.target_topk_width:
            topk = logits.topk(min(self.target_topk_width, logits.shape[-1]), dim=-1).indices
        elif getattr(self, "q1_topk_width", 0) or getattr(self, "q2_topk_width", 0):
            width = min(max(getattr(self, "q1_topk_width", 0),
                            getattr(self, "q2_topk_width", 0)), logits.shape[-1])
            topk = torch.full((logits.shape[0], width), -1, device=logits.device, dtype=torch.int64)
            kinds = list(endpoints.values())
            selected = {name for name in ("q1", "q2") if getattr(self, f"{name}_topk_width", 0)}
            start = 0
            while start < len(kinds):
                if kinds[start] not in selected:
                    start += 1
                    continue
                end = start + 1
                while end < len(kinds) and kinds[end] in selected:
                    end += 1
                topk[start:end] = logits[start:end].topk(width, dim=-1).indices
                start = end
        else:
            return choices
        return torch.cat((choices, topk), dim=1)

    def queue(
        self,
        post_output: Any,
        endpoints: Mapping[int, str],
        lanes: Sequence[PipelineLane],
    ) -> DecisionBatch:
        """Queue argmax selection for endpoint logits and their CPU transfer.

        post_output exposes CUDA next_token_logits [M, vocab_size]. It is a
        LogitsProcessorOutput for decode or a SimpleNamespace for first-token
        selection; Any avoids importing SGLang only to annotate this interface.
        Its rows follow endpoints order, where each key is an index into lanes
        and each value is "q1", "q2", or "final". Greedy argmax needs no
        lane history. Optional early top-k sampling uses the endpoint labels.
        Return a pending DecisionBatch with the greedy ID in column zero and,
        when enabled, top-k IDs in the remaining columns (-1 for unsampled
        non-q1 rows in early-only mode).
        """
        del lanes
        logits = post_output.next_token_logits
        choices = self._choices(logits, endpoints)
        return DecisionBatch(self.readback.stage(choices))

    def read(
        self,
        lanes: Sequence[PipelineLane],
        endpoints: Mapping[int, str],
        batch: DecisionBatch,
    ) -> dict[int, list[int]]:
        """Wait for queue()'s result and map each [token_id] to its original row.

        endpoints must keep the same keys/order used for queue(). Sparse keys
        are preserved: logits rows 0,1 can belong to lane rows 2,5. zip(strict)
        rejects row-count mismatches. lanes is unused by greedy readback but is
        needed by sampling's rejection path, so both policies accept it.
        """
        del lanes
        decisions = self.readback.read(batch.staged)
        batch.sync_wait_seconds = self.readback.last_wait_seconds
        return dict(zip(endpoints, decisions, strict=True))

    def resolve(
        self,
        lane: PipelineLane,
        endpoint_kind: str,
        decision: list[int],
        proposal_state: torch.Tensor | None,
        schedule: PipelineSchedule,
    ) -> DecisionOutcome:
        """Interpret one CPU [token_id] as a proposal or final greedy decision.

        lane holds earlier q1/q2 token IDs; endpoint_kind is "q1", "q2", or
        "final". q1 always proposes, q2 proposes only if its argmax differs from
        q1, and final compares against q1 then q2 to identify reusable progress.
        With no q1 token (including the temporary prefill lane), final only
        selects a token and does not report a rejection or acceptance.

        schedule converts an accepted proposal into its core iteration index.
        proposal_state is passed through unchanged (normally None for greedy),
        keeping the shared outcome interface. Return a DecisionOutcome without
        mutating lane, allocating a branch, launching CUDA, or changing metrics.
        """
        prediction = decision[0]
        proposed = endpoint_kind == "q1" or (endpoint_kind == "q2" and prediction != lane.first_token)

        accepted_stage = None
        first_rejected = second_rejected = False
        # None means no prior proposal; token ID 0 is a valid proposal to compare.
        if endpoint_kind == "final" and lane.first_token is not None:
            first_rejected = prediction != lane.first_token
            if not first_rejected:
                accepted_stage = schedule.proposal_stage
            elif lane.second_token is not None:
                second_rejected = prediction != lane.second_token
                if not second_rejected:
                    accepted_stage = schedule.second_stage

        return DecisionOutcome(
            prediction=prediction,
            proposed=proposed,
            proposal_state=proposal_state,
            accepted_stage=accepted_stage,
            proposal_action=(
                "argmax"
                if endpoint_kind == "q2" and proposed
                else None
            ),
            first_rejected=first_rejected,
            second_rejected=second_rejected,
        )


@dataclass
class DeferredGreedyBatch(DecisionBatch):
    choices: Any = None  # Independent argmax tensor, never a logits view.
    peer: Any = None
    decoded: list[list[int]] | None = None


class WindowGreedyDecisionPolicy(GreedyDecisionPolicy):
    """Keep two ordinary argmax tensors on device, transfer/await once.

    The second batch's resolve is deliberately delayed until its actual logical
    cycle, after first-cycle q2/final selection updates the real lane history.
    """
    def __init__(self, max_rows, device, *, target_topk_width=0, q1_topk_width=0,
                 q2_topk_width=0):
        super().__init__(max_rows * 2, device, target_topk_width=target_topk_width,
                         q1_topk_width=q1_topk_width, q2_topk_width=q2_topk_width)

    def queue(self, post_output, endpoints, lanes):
        logits = post_output.next_token_logits
        choices = self._choices(logits, endpoints)
        return DeferredGreedyBatch(tuple(choices.shape), choices=choices)

    def read(self, lanes, endpoints, batch):
        if batch.decoded is None:
            choices = batch.choices
            if batch.peer is not None:
                choices = torch.cat((choices, batch.peer.choices), dim=0)
            values = self.readback.read(self.readback.stage(choices))
            batch.sync_wait_seconds = self.readback.last_wait_seconds
            batch.decoded = values[:batch.staged[0]]
            if batch.peer is not None:
                batch.peer.decoded = values[batch.staged[0]:]
            # Do not retain GPU snapshots after CPU consumption.
            batch.choices = None
            if batch.peer is not None:
                batch.peer.choices = None
        return dict(zip(endpoints, batch.decoded, strict=True))


@dataclass
class DraftDecisionBatch(DecisionBatch):
    """A greedy decision batch that also carries q1 top-k bonus logits."""

    q1_contexts: list[tuple[int, ...]] = field(default_factory=list)
    q1_positions: list[int] = field(default_factory=list)
    q1_chains: list[tuple[int, ...]] = field(default_factory=list)
    q1_sources: list[tuple[str, ...]] = field(default_factory=list)


class TreeDecisionPolicy(GreedyDecisionPolicy):
    """Greedy LoopAhead policy with LOOPAHEAD-style automaton-backed q1 drafts.

    q1 choices can come from the bonus automaton.  q2 and final choices remain
    model argmax values, so the final readout retains the usual lossless
    greedy verification boundary.
    """

    def __init__(
        self,
        max_rows: int,
        device: torch.device | str,
        *,
        ngram: int,
        max_breadth: int,
        chain_depth: int = 0,
        chain_branches: int = 1,
        chain_logit_gap: float = 1.0,
        history_min_support: int = 1,
        history_min_agreement: float = 0.0,
        history_logit_gap: float | None = None,
        bonus_logit_gap: float | None = None,
    ) -> None:
        super().__init__(max_rows, device)
        if chain_depth < 0 or chain_logit_gap < 0:
            raise ValueError("LOOPAHEAD chain depth and logit gap must be nonnegative")
        if chain_branches not in (1, 2) or (chain_branches > 1 and chain_depth == 0):
            raise ValueError("LOOPAHEAD multi-chain requires depth and supports at most 2 q1 children")
        if history_min_support < 1 or not 0 <= history_min_agreement <= 1:
            raise ValueError("LOOPAHEAD history support must be positive and agreement in [0, 1]")
        if (history_logit_gap is not None and history_logit_gap < 0) or (
            bonus_logit_gap is not None and bonus_logit_gap < 0
        ):
            raise ValueError("LOOPAHEAD source-specific logit gaps must be nonnegative")
        self.automaton = EarlyBonusAutomaton(ngram, max_breadth)
        self.defer_verified_history = False
        self.max_breadth = max_breadth
        self.chain_depth = chain_depth
        self.chain_branches = chain_branches
        self.chain_logit_gap = chain_logit_gap
        self.history_min_support = history_min_support
        self.history_min_agreement = history_min_agreement
        self.history_logit_gap = chain_logit_gap if history_logit_gap is None else history_logit_gap
        self.bonus_logit_gap = chain_logit_gap if bonus_logit_gap is None else bonus_logit_gap
        self.chain_offered = 0
        self.chain_selected = 0
        self.chain_accepted = 0
        # Offered/selected include speculative q1 lanes; verified counts only
        # proposals that actually reach a final readout.
        self.chain_offered_by_source = dict.fromkeys(("history", "bonus"), 0)
        self.chain_selected_by_source = dict.fromkeys(("history", "bonus"), 0)
        self.chain_verified_by_source = dict.fromkeys(("history", "bonus"), 0)
        self.chain_accepted_by_source = dict.fromkeys(("history", "bonus"), 0)
        self.chain_selected_override = 0
        self.chain_verified_override = 0
        self.chain_accepted_override = 0
        self.chain_verified = 0
        self.chain_override_native_would_accept = 0
        self.chain_override_counts_by_source = {
            stage: dict.fromkeys(("history", "bonus"), 0)
            for stage in ("selected", "verified", "accepted", "native_would_accept")
        }
        self.multi_alternates_offered = 0
        self.multi_alternates_verified = 0
        self.multi_alternates_accepted = 0
        self.multi_alternates_by_source = {
            stage: dict.fromkeys(("history", "bonus"), 0)
            for stage in ("offered", "verified", "accepted")
        }
        self.host = torch.empty(
            (max_rows, max_breadth + 3), dtype=torch.int64, pin_memory=True
        )
        self.ready = torch.cuda.Event()

    def queue(self, post_output, endpoints, lanes):
        logits = post_output.next_token_logits
        choices = torch.argmax(logits, dim=-1, keepdim=True)
        native_choices = choices.clone()
        used_chain = torch.zeros(len(endpoints), dtype=torch.bool, device=logits.device)
        # ``endpoints`` keys are indexes into the full live-lane list, whereas
        # post_output rows are packed in endpoint insertion order.  Keep both
        # coordinate systems separate: lane rows select context metadata and
        # endpoint positions select logits/packed tensors.
        q1_positions = [
            position
            for position, kind in enumerate(endpoints.values())
            if kind == "q1"
        ]
        q1_lane_rows = [list(endpoints)[position] for position in q1_positions]
        q1_chains: list[tuple[int, ...]] = []
        q1_sources: list[tuple[str, ...]] = []
        chain_allow: dict[int, bool] = {}
        chain_source_by_position: dict[int, str] = {}
        width = min(self.max_breadth, logits.shape[-1])
        topk = (
            torch.topk(logits[q1_positions], k=width, dim=-1).indices
            if q1_positions
            else None
        )
        if q1_lane_rows:
            # The automaton is host-resident. Upload only candidate IDs; keep
            # confidence gating and top-k membership on GPU before readback.
            if self.chain_depth:
                drafts = [
                    (lanes[row].chain_suffix, lanes[row].chain_suffix_sources)
                    if lanes[row].chain_suffix
                    else self.automaton.chain_with_sources(
                        lanes[row].context,
                        self.chain_depth,
                        min_history_support=self.history_min_support,
                        min_history_agreement=self.history_min_agreement,
                    )
                    for row in q1_lane_rows
                ]
                q1_chains = [tokens for tokens, _ in drafts]
                q1_sources = [sources for _, sources in drafts]
                if any(len(chain) != len(sources) for chain, sources in drafts):
                    raise RuntimeError("LOOPAHEAD chain tokens and source labels diverged")
                self.chain_offered += sum(bool(chain) for chain in q1_chains)
                for sources in q1_sources:
                    if sources:
                        self.chain_offered_by_source[sources[0]] += 1
                for position, lane_row, chain, sources in zip(
                    q1_positions, q1_lane_rows, q1_chains, q1_sources, strict=True
                ):
                    if not chain:
                        continue
                    chain_source_by_position[position] = sources[0]
                    if sources[0] == "history":
                        support, total = self.automaton.history_head_stats(
                            lanes[lane_row].context, chain[0]
                        )
                        chain_allow[position] = (
                            support >= self.history_min_support
                            and support / total >= self.history_min_agreement
                        )
                    else:
                        chain_allow[position] = True
                cached = [
                    (position, chain[0])
                    for position, chain in zip(q1_positions, q1_chains, strict=True)
                    if chain
                ]
            else:
                cached = [
                    (position, self.automaton.candidate(lanes[row].context))
                    for position, row in zip(q1_positions, q1_lane_rows, strict=True)
                ]
                cached = [(position, token) for position, token in cached if token is not None]
            if cached:
                rows = torch.tensor([position for position, _ in cached], device=choices.device)
                tokens = torch.tensor(
                    [token for _, token in cached], device=choices.device, dtype=choices.dtype
                )
                if self.chain_depth:
                    # Compare on GPU: no extra host synchronization. The token
                    # must be in q1's top-k and close to its native top-1.
                    local_rows = torch.tensor(
                        [q1_positions.index(position) for position, _ in cached],
                        device=choices.device,
                    )
                    in_topk = (topk[local_rows] == tokens[:, None]).any(dim=1)
                    gap = logits[rows, choices[rows, 0]] - logits[rows, tokens]
                    gap_limits = torch.tensor(
                        [
                            self.history_logit_gap
                            if chain_source_by_position[position] == "history"
                            else self.bonus_logit_gap
                            for position, _ in cached
                        ],
                        device=choices.device, dtype=gap.dtype,
                    )
                    use_chain = in_topk & (gap <= gap_limits)
                    use_chain &= torch.tensor(
                        [chain_allow[position] for position, _ in cached],
                        device=choices.device, dtype=torch.bool,
                    )
                    # Equal logits can have different token IDs. A zero gap
                    # must reproduce native argmax exactly, including ties.
                    use_chain &= (gap_limits != 0) | (tokens == choices[rows, 0])
                    used_chain[rows] = use_chain
                    if self.chain_branches == 1:
                        choices[rows, 0] = torch.where(use_chain, tokens, choices[rows, 0])
                else:
                    choices[rows, 0] = tokens
        packed = torch.empty((len(endpoints), self.max_breadth + 3), dtype=torch.int64, device=logits.device)
        packed[:, 0] = choices[:, 0]
        # Preserve the native argmax separately: topk's ordering may differ
        # on tied logits. The explicit gate flag prevents counting a fallback
        # to native argmax as selected when its ID happens to equal the chain.
        packed[:, 1] = native_choices[:, 0]
        packed[:, 2] = used_chain
        packed[:, 3:] = -1
        if topk is not None:
            packed[
                torch.tensor(q1_positions, device=logits.device), 3 : width + 3
            ] = topk
        rows = packed.shape[0]
        self.host[:rows].copy_(packed, non_blocking=True)
        self.ready.record()
        return DraftDecisionBatch(
            staged=(rows, self.max_breadth + 3),
            q1_contexts=[lanes[row].context for row in q1_lane_rows],
            q1_positions=q1_positions,
            q1_chains=q1_chains,
            q1_sources=q1_sources,
        )

    def read(self, lanes, endpoints, batch):
        rows, _ = batch.staged
        wait_started = time.perf_counter()
        self.ready.synchronize()
        batch.sync_wait_seconds = time.perf_counter() - wait_started
        values = self.host[:rows].tolist()
        for context, position in zip(batch.q1_contexts, batch.q1_positions, strict=True):
            row = values[position]
            self.automaton.observe(context, row[3:])
        if self.chain_depth:
            for position, chain, sources in zip(
                batch.q1_positions,
                batch.q1_chains,
                batch.q1_sources,
                strict=True,
            ):
                lane_row = list(endpoints)[position]
                selected = bool(chain and values[position][2])
                source = sources[0] if selected else ""
                if self.chain_branches > 1:
                    # Native q1 remains the primary child. The LOOPAHEAD head is a
                    # sibling only when distinct; both share this one readback.
                    alternate = selected and chain[0] != values[position][1]
                    lanes[lane_row].q1_alternates = (
                        (AlternateDraft(chain[0], chain[1:], sources[1:], source),)
                        if alternate else ()
                    )
                    lanes[lane_row].chain_suffix = chain[1:] if selected and not alternate else ()
                    lanes[lane_row].chain_suffix_sources = (
                        sources[1:] if selected and not alternate else ()
                    )
                    lanes[lane_row].chain_selected = bool(selected and not alternate)
                    lanes[lane_row].chain_source = source if selected and not alternate else ""
                    lanes[lane_row].chain_overrode_native = False
                    lanes[lane_row].chain_native_token = values[position][1]
                    if selected and not alternate:
                        self.chain_selected += 1
                        self.chain_selected_by_source[source] += 1
                    if alternate:
                        self.multi_alternates_offered += 1
                        self.multi_alternates_by_source["offered"][source] += 1
                    continue
                overrode_native = bool(selected and values[position][0] != values[position][1])
                lanes[lane_row].chain_selected = selected
                lanes[lane_row].chain_source = source
                lanes[lane_row].chain_overrode_native = overrode_native
                lanes[lane_row].chain_native_token = values[position][1] if selected else None
                lanes[lane_row].chain_suffix = chain[1:] if selected else ()
                lanes[lane_row].chain_suffix_sources = sources[1:] if selected else ()
                self.chain_selected += selected
                if selected:
                    self.chain_selected_by_source[source] += 1
                    self.chain_selected_override += overrode_native
                    if overrode_native:
                        self.chain_override_counts_by_source["selected"][source] += 1
        return {
            lane_row: [values[index][0]]
            for index, lane_row in enumerate(endpoints)
        }

    def resolve(self, lane, endpoint_kind, decision, proposal_state, schedule):
        outcome = super().resolve(lane, endpoint_kind, decision, proposal_state, schedule)
        if self.chain_branches > 1 and lane.q1_alternates:
            alternate = lane.q1_alternates[0]
            if endpoint_kind == "q2" and outcome.prediction == alternate.token:
                outcome = replace(outcome, proposed=False, proposal_action=None)
            elif endpoint_kind == "final" and lane.first_token is not None:
                self.multi_alternates_verified += 1
                source = alternate.source
                self.multi_alternates_by_source["verified"][source] += 1
                if outcome.prediction == alternate.token:
                    self.multi_alternates_accepted += 1
                    self.multi_alternates_by_source["accepted"][source] += 1
                    outcome = replace(
                        outcome,
                        accepted_stage=schedule.proposal_stage,
                        first_rejected=False,
                        second_rejected=False,
                    )
        if self.chain_depth and endpoint_kind == "final" and lane.context:
            if not self.defer_verified_history:
                self.automaton.observe_verified(lane.context, outcome.prediction)
            if lane.chain_selected and lane.first_token is not None:
                accepted = outcome.accepted_stage == schedule.proposal_stage
                self.chain_verified += 1
                self.chain_verified_by_source[lane.chain_source] += 1
                self.chain_accepted += accepted
                self.chain_accepted_by_source[lane.chain_source] += accepted
                if lane.chain_overrode_native:
                    self.chain_verified_override += 1
                    self.chain_accepted_override += accepted
                    self.chain_override_counts_by_source["verified"][lane.chain_source] += 1
                    self.chain_override_counts_by_source["accepted"][lane.chain_source] += accepted
                    native_would_accept = outcome.prediction == lane.chain_native_token
                    self.chain_override_native_would_accept += native_would_accept
                    self.chain_override_counts_by_source["native_would_accept"][lane.chain_source] += native_would_accept
        return outcome

"""SGLang-backed batch-1 serving runtime for lossless recurrent LoopAhead.

The external workload contains one request at a time. Internal lanes process
token replicas at different recurrent depths. This class connects those lanes
to SGLang batches, branch-local KV timelines, and graph-owned state banks.
"""

import logging
import os
import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from copy import copy
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch

from sglang.srt.sampling.sampling_params import SamplingParams

from ..modeling.contracts import RecurrentState
from .batch_pool import DecodeBatchPool
from .branching.manager import BranchManager, TimelineCursor
from .block_stage_plan import Q1BlockStagePlan
from .metadata import MetadataRow

# These modules are already loaded by the runtime imports above; importing
# their types here adds no new model/runtime module initialization.
from torch import Tensor

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner

from .pipeline import PipelineLane, VerifiedQ1Block
from .draft_tree import AcceptedTreePath, DraftTree
from .tree_graph import greedy_path_metadata, select_greedy_path_gpu, select_prediction_path_gpu
from .graph_ops import allocate_decode_slots
from .ordinary_causal import causal_cursor_views
from .q1_diagnostics import q1_block_diagnostics_enabled
from .raven_refill import refill_catchup_target
from .raven_causal_block import terminal_tail_receipt
from .raven_role_group import core_plan_groups
from .raven_tail_merge import eligible_tail, split_final_slots

logger = logging.getLogger(__name__)


class NonFiniteQ1Block(RuntimeError):
    """A speculative block produced invalid values and must be discarded."""


class _RavenBlockStates:
    """Private dense state, independent of graph-owned replay output buffers.

    A shrinking/expanding stage frontier uses row views, not per-row clone and
    restack. Copy each core result before another replay can overwrite it.
    Operations run on the caller's CUDA stream; no host reads or new kernels
    affecting the model's arithmetic are introduced.
    """

    def __init__(self, hidden_rows: Sequence[Tensor], injected_rows: Sequence[Tensor]):
        self.hidden = torch.stack(tuple(hidden_rows))
        self.injected = torch.stack(tuple(injected_rows))

    def inputs(self, active_start: int = 0) -> tuple[Tensor, Tensor]:
        return self.hidden[active_start:], self.injected[active_start:]

    def update(self, active_start: int, output: tuple[Tensor, Tensor]) -> None:
        hidden, injected = self.inputs(active_start)
        if hidden.shape != output[0].shape or injected.shape != output[1].shape:
            raise ValueError("Raven block state frontier has inconsistent shape")
        hidden.copy_(output[0])
        injected.copy_(output[1])

    def rows(self) -> tuple[list[Tensor], list[Tensor]]:
        return list(self.hidden.unbind(0)), list(self.injected.unbind(0))


def _gather_owned_kv_slots(
    mapping: Tensor, cursors: Sequence[TimelineCursor], positions: Sequence[int],
) -> tuple[int, ...]:
    """Read cached slot IDs with one GPU transfer, validating before mutation."""
    if len(cursors) != len(positions):
        raise ValueError("Raven cached KV cursor/position count differs")
    if not cursors:
        return ()
    for cursor, position in zip(cursors, positions, strict=True):
        if not 0 <= position < cursor.seq_len:
            raise RuntimeError("Raven cached KV position is outside its source cursor")
    rows = torch.tensor([cursor.req_pool_idx for cursor in cursors],
                        dtype=torch.long, device=mapping.device)
    columns = torch.tensor(positions, dtype=torch.long, device=mapping.device)
    slots = tuple(map(int, mapping[rows, columns].tolist()))
    for cursor, slot in zip(cursors, slots, strict=True):
        if slot not in cursor.owned_kv_slots:
            raise RuntimeError("Raven cached KV slot is not owned by its source cursor")
    return slots


def _scatter_kv_slots(
    mapping: Tensor, rows: Sequence[int], positions: Sequence[int], slots: Sequence[int],
) -> None:
    """Install a validated block's sparse role mappings in one GPU operation."""
    if not len(rows) == len(positions) == len(slots):
        raise ValueError("Raven block mapping lengths differ")
    if not rows:
        return
    if len(set(zip(rows, positions))) != len(rows):
        raise RuntimeError("Raven block mapping contains duplicate destinations")
    values = torch.tensor(list(zip(rows, positions, slots)),
                          dtype=torch.long, device=mapping.device)
    mapping[values[:, 0], values[:, 1]] = values[:, 2].to(mapping.dtype)


@dataclass
class Q1TreeVerification:
    """One target-verify pass and its accepted shallow path."""

    path: AcceptedTreePath
    hidden: Tensor
    topk: tuple[tuple[int, ...], ...]
    slots: tuple[int, ...]
    injected: Tensor | None = None
    state_slots: tuple[int, ...] | None = None
    role_kv_slots: tuple[tuple[tuple[str, int, int], ...], ...] = ()
    future_topk: tuple[tuple[int, ...], ...] = ()
    proposal_probabilities: Tensor | None = None  # Real nodes, not padded rows.


@dataclass
class Q2PathVerification:
    """q2 hidden states and logits on one q1-accepted chain."""

    hidden: Tensor
    predictions: tuple[int, ...]
    slots: tuple[int, ...]


@dataclass(frozen=True)
class Q1BlockVerification:
    """Final-model acceptance of one q1-verified causal block."""

    accepted_count: int
    next_token: int
    predictions: tuple[int, ...]
    # Actual private role work, including speculative/rejected tail rows.
    # Separate from ordinary recurrent_rows; not a FLOP count.
    raven_work: tuple[int, int, int, int, int] | None = None
    raven_refill: dict | None = None


@dataclass
class PendingQ1BlockPrefix:
    """Stages the q1 block's remaining loops beside the ordinary wavefront."""

    lane_branch: int
    lane_index: int
    shadow_branch: int
    parent_branch: int
    tree: DraftTree
    # Each row stores (cursor, first written position, reserved slots,
    # accepted-path offset). Stage 1 can reuse the root KV (offset 1);
    # parent-inclusive final-q owns one extra parent row (offset -1).
    records: list[tuple[TimelineCursor, int, tuple[int, ...], int]]
    hidden: Tensor
    reference_stage1_hidden: Tensor | None
    block_stage1_hidden: Tensor | None
    stage1_root_slot: int
    root_state_slot: int
    stage2_input: tuple[int, Tensor, Tensor, int, Tensor]
    middle_inputs: tuple[tuple[int, Tensor, Tensor, int, Tensor], ...]
    stage3_input: tuple[int, Tensor, Tensor, int, Tensor] | None
    done: torch.cuda.Event
    started: torch.cuda.Event
    stage1_done: torch.cuda.Event
    keepalive: tuple[Tensor, ...]
    stage2_queued: bool = False
    stage2_started: torch.cuda.Event | None = None
    stage2_done: torch.cuda.Event | None = None
    stage3_started: torch.cuda.Event | None = None
    stage3_queued: bool = False
    parallel_tail: bool = False
    final_logits: Tensor | None = None
    # Opt-in final-q experiment: replay the parent token and the block in one
    # causal graph, so the block no longer waits for the ordinary parent's KV.
    final_parent_inclusive: bool = False
    final_parent_replace: bool = False
    final_parent_hidden: Tensor | None = None
    final_inclusive_hidden: Tensor | None = None
    final_parent_logits: Tensor | None = None
    final_parent_state_slot: int | None = None
    final_parent_split: bool = False
    final_parent_done: torch.cuda.Event | None = None
    final_parent_started: torch.cuda.Event | None = None
    final_parent_input: tuple[int, Tensor, Tensor, int, Tensor] | None = None
    root_reused_stages: tuple[int, ...] = ()
    root_reused_slots: dict[int, int] | None = None
    root_resume_hidden: Tensor | None = None
    root_resume_stage: int | None = None
    # Diagnostic-only q2 predictions; never used to prune the authoritative
    # final-model verification path.
    q2_suffix_logits: Tensor | None = None
    q2_root_prediction: int | None = None
    role_started: torch.cuda.Event | None = None
    role_done: torch.cuda.Event | None = None
    stage1_role_started: torch.cuda.Event | None = None
    stage1_role_done: torch.cuda.Event | None = None
    stage2_role_started: torch.cuda.Event | None = None
    stage2_role_done: torch.cuda.Event | None = None
    host_wait_seconds: float = 0.0
    bonus_continuation_started: torch.cuda.Event | None = None
    bonus_continuation_done: torch.cuda.Event | None = None
    bonus_continuation_late_spans: tuple[
        tuple[torch.cuda.Event, torch.cuda.Event], ...
    ] = ()


@dataclass
class PendingRavenQ1Block:
    """Raven block suffix taking over, rather than duplicating, live lane work."""

    lane_branch: int
    parent_branch: int
    tokens: tuple[int, ...]
    path_branches: tuple[int | None, ...]
    progress: tuple[int, ...]
    hidden_rows: list[Tensor]
    injected_rows: list[Tensor]
    root_stage: int
    # Each row stores role, stage, shadow branch/cursor, prefix, reserved KV,
    # and the first suffix row represented by that causal graph.
    records: list[
        tuple[str, int, int | None, TimelineCursor | None, int, tuple[int, ...], int]
    ]
    shadow_branches: set[int]
    ready: torch.cuda.Event
    done: torch.cuda.Event
    stream: torch.cuda.Stream
    keepalive: tuple[Tensor, ...]
    # Immutable fence for the parked prefix. ``done`` is later rerecorded for
    # the completed block tail, so overlap work must wait on this event instead.
    prefix_done: torch.cuda.Event | None = None
    block_role_events: dict[tuple[str, int], torch.cuda.Event] | None = None
    private_window_job: object | None = None
    overlap_anchor: torch.cuda.Event | None = None
    block_overlap_start: torch.cuda.Event | None = None
    block_overlap_end: torch.cuda.Event | None = None
    continuation_overlap_start: torch.cuda.Event | None = None
    continuation_overlap_end: torch.cuda.Event | None = None
    continuation_overlap_queued_early: bool = False
    continuation_overlap_seconds: float = 0.0
    target_core_rows: int = 0
    target_core_launches: int = 0
    target_core_group_launches: int = 0
    target_core_group_rows: int = 0
    target_post_rows: int = 0
    cached_kv_slot_reads: int = 0
    cached_kv_readback_batches: int = 0
    root_ready: torch.cuda.Event | None = None
    fused_final_done: torch.cuda.Event | None = None
    fused_final_logits: Tensor | None = None
    fused_suffix_logits: Tensor | None = None
    fused_final_post_stage: int | None = None
    # An exact-context ordinary successor is advanced on its own shadow
    # timelines while the block tail is verified. It is committed only after
    # full block acceptance, token/context equality, and the executor's
    # role-wise cursor-reuse check.
    continuation_lane: PipelineLane | None = None
    # Exact staged descendants of continuation_lane, ordered by input index.
    # Their computations may be batched privately, but publication is gated by
    # each preceding lane's final prediction.
    continuation_lanes: tuple[PipelineLane, ...] = ()
    continuation_batch_lanes: tuple[PipelineLane, ...] = ()
    continuation_records: list[
        tuple[str, int, int | None, TimelineCursor | None, int, tuple[int, ...], int]
    ] | None = None
    continuation_shadow_branches: set[int] | None = None
    continuation_done: torch.cuda.Event | None = None
    continuation_stream: torch.cuda.Stream | None = None
    continuation_ready: torch.cuda.Event | None = None
    continuation_plan: list[tuple] | None = None
    continuation_overlap_timing: bool = False
    continuation_progress: tuple[int, ...] = ()
    continuation_hidden_rows: list[Tensor] | None = None
    continuation_injected_rows: list[Tensor] | None = None
    continuation_logits: Tensor | None = None
    continuation_hidden: Tensor | None = None
    continuation_injected: Tensor | None = None
    continuation_lanes_committed: int = 0
    continuation_stages_advanced: int = 0
    preserved_frontier_lane: PipelineLane | None = None
    continuation_target_stage: int | None = None
    refill_catchup: dict | None = None
    merged_tail_calls: int = 0
    merged_tail_rows: int = 0
    merged_tail_saved_launches: int = 0
    merged_suffix_logits: Tensor | None = None


@dataclass
class PreparedQ1BlockMetadata:
    """KV-independent block inputs built before the ordinary role graphs."""

    lane_index: int
    tree: DraftTree
    suffix_tree: DraftTree
    stage1_positions: Tensor
    stage1_mask: Tensor
    stage2_positions: Tensor
    stage2_mask: Tensor
    state: Tensor
    suffix_state: Tensor


@dataclass
class PendingQ1TreeVerification:
    """Tree replay in flight while ordinary LoopAhead roles use another stream."""

    tree: DraftTree
    max_accept: int
    graph_width: int
    requested_budget: int
    cursor: TimelineCursor
    prefix: int
    reserved: tuple[int, ...]
    hidden: Tensor | None  # Inline PRE initializes this at shared-core replay.
    q1_logits: Tensor | None  # Deferred joint core/post publishes before selection.
    tree_tokens: Tensor
    paths_gpu: Tensor
    lengths_gpu: Tensor
    breadth: int
    compact_host: Tensor
    topk_host: Tensor
    ready: torch.cuda.Event
    started: torch.cuda.Event
    model_done: torch.cuda.Event
    done: torch.cuda.Event
    selection_queued: bool
    keepalive: tuple[Tensor, ...]
    host_wait_seconds: float = 0.0
    phase_events: tuple[torch.cuda.Event, ...] | None = None
    reference_mode: bool = False
    reference_root_branch: int | None = None
    reference_root_parent_branch: int | None = None
    reference_injected: Tensor | None = None
    reference_state_slots: dict[int, int] | None = None
    reference_branch_ids: dict[int, int] | None = None
    reference_parent_ids: dict[int, int | None] | None = None
    reference_role_slots: dict[tuple[str, int], dict[int, int]] | None = None
    raven_parallel_roles: tuple[
        tuple[str, int, TimelineCursor, int, tuple[int, ...]], ...
    ] = ()
    future_topk_host: Tensor | None = None
    future_root_context: tuple[int, ...] = ()
    retain_future_logits: bool = False
    future_root_lane: PipelineLane | None = None
    bonus_reservations: tuple = ()
    prepared_verification: Q1TreeVerification | None = None
    proposal_probabilities: Tensor | None = None
    bonus_pending: "PendingQ1TreeVerification | None" = None
    bonus_prepared: bool = False
    bonus_candidate_rejected: bool = False
    bonus_reservation_ready: torch.cuda.Event | None = None
    bonus_logical_prefixes: tuple = ()
    bonus_snapshot_ready: torch.cuda.Event | None = None
    deferred_bonus_consumer: bool = False
    tail_candidate_sources: tuple[str, ...] = ()  # Draft provenance only.
    joint_normal_width: int = 0
    joint_core_steps: int = 0
    joint_pre_done: object = None
    joint_metadata: tuple = ()
    joint_ids: tuple = ()
    joint_ancestors: object = None
    joint_sums: object = None
    joint_ouro: bool = False
    joint_post_inline: bool = False
    computed_anchor: Any = None  # CPU receipt; never part of GPU tree rows.
    native_tail_segments: tuple = ()  # Completed tail tasks; all cost is counted.
    frontier_cohort_id: int | None = None  # Read-only CPU proposal attribution.
    root_graft_receipt: dict | None = None  # Pre-verification fixed-budget repair.
    q1_final_prefix_limit: int = 0  # Frozen at q1 launch, never a future KV read.


class RecurrentRequest:
    """One request with native rows for its role and recurrence timelines."""

    def __init__(
        self,
        runner: ModelRunner,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
    ) -> None:
        """Create per-request bookkeeping without running the model.

        runner must have a LoopAhead schedule and recurrent graph runner installed.
        prompt_ids is a nonempty token sequence, copied into this request.
        max_new_tokens is the completion budget including the prefill prediction.
        This object owns batch reuse and KV branch tracking, not token selection.
        """
        if not prompt_ids:
            raise ValueError("the prompt must contain at least one token")
        self.runner = runner
        model = runner.model
        self.prompt_ids = list(prompt_ids)
        self.max_new_tokens = max_new_tokens
        self.stages = runner.recurrent_stages
        schedule = runner.pipeline_schedule
        if schedule is None:
            raise ValueError("LoopAhead requires a pipeline schedule")
        self.endpoint_stages = schedule.endpoint_stages
        self.has_pre_attention = bool(model.attention_layers["pre"])
        self.has_post_attention = bool(model.attention_layers["post"])
        self.q1_bulk_materialize = os.environ.get('LOOPAHEAD_RAVEN_Q1_BULK_MATERIALIZE', '0') == '1'
        if self.q1_bulk_materialize and model.spec.family != 'raven':
            raise ValueError('bulk q1 role materialization is currently Raven-only')
        # Last prompt position, NOT the number of tokens processed by prefill.
        # For a lane predicting completion[index], its input is completion[index-1]
        # at position len(prompt_ids) + index - 1.
        self.prefill_len = len(self.prompt_ids) - 1
        # SGLang reads these settings when constructing internal Req objects and
        # building SamplingBatchInfo in prepare_for_extend(). LoopAhead calls model
        # forward, not runner.sample(), so this sampling_info does not select tokens.
        # The executor's decision policy uses the real request's sampling settings,
        # including for the first token after prefill. These internal settings must
        # still be valid; max_new_tokens also affects SGLang's prefill-only checks.
        # TODO: Separate KV timeline setup from unused SGLang sampling preparation.
        # If runner.sample() or another consumer of this sampling_info is added,
        # supply the real request settings rather than these internal defaults.
        sampling_params = SamplingParams(temperature=0, max_new_tokens=max_new_tokens + 1)
        self.batches = DecodeBatchPool(runner)
        self.branch_manager = BranchManager(runner, sampling_params)
        self.q1_block_diagnostics = q1_block_diagnostics_enabled()
        self._q1_block_prefix_diag_logged = False
        self._q1_block_kv_diag_logged = False
        self._q1_tree_layer_trace_done = False
        self.ordinary_core_graph_launches = 0
        self.ordinary_core_model_batches = 0
        self.ordinary_core_fused_cycles = 0
        self.joint_core_batches = 0
        self.joint_core_normal_rows = 0
        self.joint_core_tree_rows = 0
        self.joint_core_calls = 0
        self.joint_core_k_cycles = 0
        self.joint_core_graph_launches = 0
        self._joint_q1_pending = None
        # Core completion and post completion are separate milestones. A
        # deferred post must never be mistaken for another unfinished core.
        self._joint_q1_post_pending = None
        arena = getattr(runner.decode_cuda_graph_runner, 'q1_final_prefix', None)
        self.q1_final_prefix_policy = None
        if arena is not None and arena.captured:
            from .q1_final_prefix import Q1FinalPrefixPolicy
            self.q1_final_prefix_policy = Q1FinalPrefixPolicy(self.prompt_ids,
                mode=arena.mode, q1_stage=self.endpoint_stages[0], final_stage=self.stages - 1)
            self._q1_final_lanes = {}

    def publish_q1_final_prefix(self, lane, token):
        policy = self.q1_final_prefix_policy
        if policy is None:
            return
        cursor = self.branch_manager.peek_cursor('post', self.stages - 1, lane.branch)
        if cursor is None:
            raise RuntimeError('committed FINAL coda cursor missing')
        start, end = policy.commit(lane, token, cursor_length=cursor.seq_len,
            pending_parent=cursor.pending_parent_req_pool_idx, stage=self.stages - 1)
        graph = self.runner.decode_cuda_graph_runner
        # Enqueue before pruning can detach/recycle the source request row.
        # Previously published slots are immutable; only new positions append.
        graph.q1_final_prefix.final_slots[start:end].copy_(
            self.runner.req_to_token_pool.req_to_token[cursor.req_pool_idx, start:end])

    def recurrent_cycle(self, start_stages, tokens, branches, parents, slots, steps, *, post_rows=None, prepared_rows=()):
        """Execute the same K ordinary core roles, optionally in one graph."""
        graph = self.runner.decode_cuda_graph_runner
        stable = getattr(graph, 'raven_stable_wavefront', None)
        if post_rows is not None and stable is not None and stable.enabled:
            self.stable_wavefront_attempts = getattr(self, 'stable_wavefront_attempts', 0) + 1
            if stable.supports(self, start_stages, post_rows, steps, prepared_rows=prepared_rows):
                batch = stable.execute(self, start_stages, tokens, branches, parents, slots, post_rows)
                self.ordinary_core_graph_launches += 1
                self.ordinary_core_model_batches = getattr(self, 'ordinary_core_model_batches', 0) + steps
                self.ordinary_core_fused_cycles += 1
                return batch
            self.stable_wavefront_fallbacks = getattr(self, 'stable_wavefront_fallbacks', 0) + 1
            if getattr(self, '_joint_q1_pending', None) is not None or getattr(self, '_joint_q1_post_pending', None) is not None:
                reason = 'joint_tree'
            elif (len(tokens), len(post_rows)) not in stable.shapes:
                reason = 'width'
            elif any(stage == 0 and row not in prepared_rows for row, stage in enumerate(start_stages)):
                reason = 'birth'
            else:
                reason = 'dependency'
            key = 'stable_wavefront_fallback_' + reason
            setattr(self, key, getattr(self, key, 0) + 1)
        pending = getattr(self, '_joint_q1_pending', None)
        joint_k = getattr(getattr(graph, 'raven_joint_core', None), 'cycle', None)
        if (pending is not None and joint_k is not None
                and joint_k.supports(len(tokens), pending.graph_width, steps)):
            if steps != self.endpoint_stages[0] + 1 or getattr(self, '_raven_private_controller', None) is not None:
                raise ValueError('joint K needs the complete ordinary q1 interval')
            batch = joint_k.execute(self, pending, start_stages, tokens, branches, parents, slots)
            self.ordinary_core_graph_launches += 1
            self.ordinary_core_model_batches = getattr(self, 'ordinary_core_model_batches', 0) + steps
            self.joint_core_graph_launches += 1
            self.joint_core_k_cycles += 1
            self.joint_core_batches += steps
            self.joint_core_normal_rows += steps * len(tokens)
            self.joint_core_tree_rows += steps * pending.graph_width
            self._finish_joint_q1_core(pending)
            return batch
        grouped = getattr(self.runner.decode_cuda_graph_runner, 'raven_ordinary_core_k', None)
        causal = getattr(self, '_ordinary_causal_positions', None) is not None
        if (getattr(self, '_joint_q1_pending', None) is None
                and grouped is not None and grouped.causal == causal
                and len(tokens) in grouped.shapes):
            if steps != grouped.stride or getattr(self, '_raven_private_controller', None) is not None:
                raise ValueError('ordinary core K requires the normal full K wavefront')
            batch = grouped.execute(self, start_stages, tokens, branches, parents, slots)
            self.ordinary_core_graph_launches += 1
            self.ordinary_core_model_batches = getattr(self, 'ordinary_core_model_batches', 0) + steps
            self.ordinary_core_fused_cycles += 1
            return batch
        batch = None
        for offset in range(steps):
            batch = self.recurrent([stage + offset for stage in start_stages], tokens, branches, parents, slots)
        return batch

    def begin_decode_cycle(self) -> None:
        """Reset CPU staging-slot counters at the start of executor.forward().

        Keep allocated buffers and cached batches. This call does not itself
        wait for GPU completion; staging slots protect their own pending uploads.
        """
        if getattr(self, '_joint_q1_post_pending', None) is not None:
            raise RuntimeError('unconsumed joint q1 post crossed a decode cycle')
        if getattr(self, '_stable_post_pending', None) is not None:
            raise RuntimeError('unconsumed stable post crossed a decode cycle')
        self.batches.begin_cycle()

    def retain_branches(self, lanes: Iterable[PipelineLane]) -> None:
        """Keep KV timelines needed by lanes and release discarded branches.

        Lane branch IDs identify logical ancestry, not physical request rows.
        Passing no lanes closes the branch manager's request. Hidden-state bank
        slot ownership is tracked separately by the executor.
        """
        self.branch_manager.retain_branches(lanes)

    def _forward(
        self,
        role: str,
        forward_batch: ForwardBatch,
        state: RecurrentState | None = None,
    ) -> RecurrentState | LogitsProcessorOutput:
        """Run pre, recurrent, or post using eager prefill or an exact decode graph.

        Attach role to the batch. Eager prefill passes state explicitly between
        roles, so its hidden/injected tensors are attached to the batch too.
        Decode omits state: captured kernels gather it from GPU state banks.
        Return RecurrentState for pre/core or LogitsProcessorOutput for post.
        Returning from a graph launch does not imply GPU work has completed.
        """
        forward_batch.recurrent_role = role
        if state is not None:
            forward_batch.hidden_states = state.hidden
            forward_batch.injected = state.injected
        if forward_batch.forward_mode.is_cuda_graph():
            controller = getattr(self, "_raven_private_controller", None)
            span = controller.normal_span_start() if controller is not None and controller.async_timing else None
            result = self.runner.decode_cuda_graph_runner.execute_exact(forward_batch)
            if span is not None:
                controller.normal_span_end(span)
            return result
        result = self.runner.forward(forward_batch)
        return result.logits_output

    def prefill(self) -> Tensor:
        """Populate prompt KV timelines and return final-depth logits [1, vocab_size].

        Process every prompt token eagerly: pre once, core at every recurrence,
        and post at every readout depth that needs its own prefix KV. An
        attention-free post runs only at final depth. Only the final prompt
        position's final-depth logits are returned; the caller selects the first
        completion token. The returned tensor stays on the model's device.

        Reset shared request/KV pools first: this requires the server's single
        external-request execution model, not concurrent HTTP request execution.
        """
        processed_ids = self.prompt_ids
        self.branch_manager.reset_for_request()

        if self.has_pre_attention:
            pre_cursor, pre_batch = (self.branch_manager.create_prefilled_timeline("pre", processed_ids))
            state = self._forward("pre", pre_batch)
        else:
            pre_cursor = None
            state = None

        endpoint_states: dict[int, RecurrentState] = {}
        core_cursors: list[TimelineCursor] = []
        for stage in range(self.stages):
            cursor, core_batch = (self.branch_manager.create_prefilled_timeline(f"core-{stage}", processed_ids))
            if state is None:
                # Without pre attention, no separate pre KV timeline is needed.
                # Borrow the first core batch's prompt metadata for the pre pass.
                pre_batch = copy(core_batch)
                pre_batch.mark_forward_metadata_ready()
                state = self._forward("pre", pre_batch)
                self.pre_decode_template = pre_batch
            state.positions = core_batch.positions
            state = self._forward("recurrent", core_batch, state)
            core_cursors.append(cursor)

            if self.has_post_attention and stage in self.endpoint_stages:
                # Later core iterations may reuse tensor storage. Preserve this
                # depth's state for its post-prefill pass after the core loop.
                endpoint_states[stage] = RecurrentState(
                    hidden=state.hidden.clone(),
                    positions=state.positions,
                    injected=(None if state.injected is None else state.injected.clone()),
                )

        final_output: LogitsProcessorOutput | None = None
        post_cursors: dict[int, TimelineCursor] = {}
        if self.has_post_attention:
            # q1/q2/final post attention each needs prompt KV from its own input
            # depth. These passes fill caches; only final-depth logits are returned.
            for stage in self.endpoint_stages:
                cursor, post_batch = (self.branch_manager.create_prefilled_timeline(f"post-{stage}", processed_ids))
                endpoint_state = endpoint_states[stage]
                endpoint_state.positions = post_batch.positions
                endpoint_output = self._forward("post", post_batch, endpoint_state)
                post_cursors[stage] = cursor
                if stage == self.stages - 1:
                    final_output = endpoint_output
        else:
            # No post KV cache to populate at proposal depths. Reuse the final
            # core batch for the norm/LM-head pass that produces the first token.
            state.positions = core_batch.positions
            core_batch.mark_forward_metadata_ready()
            final_output = self._forward("post", core_batch, state)

        if final_output is None:
            raise RuntimeError("prefill did not reach the final endpoint")
        self.branch_manager.initialize_root(
            pre_cursors={} if pre_cursor is None else {0: pre_cursor},
            core_cursors=dict(enumerate(core_cursors)),
            post_cursors=dict(post_cursors),
        )

        graph_runner = self.runner.decode_cuda_graph_runner
        allocator = self.runner.token_to_kv_pool_allocator
        # Eager prefill has already consumed the initial KV allocation range.
        # Start graph-side allocation after that range to avoid overwriting it.
        allocated_slots = allocator.size - allocator.available_size()
        if graph_runner is not None:
            graph_runner.begin_recurrent_request(allocated_slots)
        if getattr(self, 'q1_final_prefix_policy', None) is not None:
            final_cursor = post_cursors[self.stages - 1]
            graph_runner.q1_final_prefix.final_slots[:len(processed_ids)].copy_(
                self.runner.req_to_token_pool.req_to_token[final_cursor.req_pool_idx, :len(processed_ids)])

        return final_output.next_token_logits[-1:]

    def finish_without_pipeline(self) -> None:
        """Release the full-prompt root when no decode lane will start."""
        self.branch_manager.retain_branches(())

    @torch.inference_mode()
    def launch_q1_tree(
        self, lane: PipelineLane, tree: DraftTree, *, max_accept: int,
        requested_budget: int | None = None,
        reference_state_slots: Sequence[int] | None = None,
        role_reservations: tuple = (), core_group: bool = False,
    ) -> PendingQ1TreeVerification:
        """Launch tree q1 on its private stream before normal role graphs.

        Reserve and consume decode-slot ring entries on the ordinary stream
        first; this orders its non-atomic GPU cursor before role-graph slot
        allocation. Then replay the isolated tree graph on a private stream.
        Parent q1 KV was produced in an earlier cycle and is already ready.
        """
        if getattr(self.runner.decode_cuda_graph_runner, "raven_q1_tree_parallel", False):
            return self._launch_raven_q1_tree_parallel(
                lane, tree, max_accept=max_accept, requested_budget=requested_budget,
                role_reservations=role_reservations, core_group=core_group,
            )
        if self.has_pre_attention or self.has_post_attention:
            if reference_state_slots is None:
                raise ValueError(
                    "Raven q1-tree reference verification needs reserved state slots"
                )
            return self._launch_raven_q1_tree_reference(
                lane, tree, max_accept=max_accept,
                requested_budget=requested_budget,
                state_slots=reference_state_slots,
            )
        if self.endpoint_stages[0] != 0:
            raise ValueError(
                "q1 tree target verification currently requires Ouro's "
                "attention-free pre/post and q1 endpoint at recurrent stage 0"
            )
        if max_accept < 1:
            raise ValueError("q1 tree requires positive accepted-path budget")
        max_accept = min(max_accept, max(map(len, tree.paths)))
        cursor = self.branch_manager.get_or_create_cursors(
            "core", [0], [lane.branch], [lane.parent_branch]
        )[0]
        prefix = cursor.seq_len
        graph_runner = self.runner.decode_cuda_graph_runner
        joint = getattr(graph_runner, 'ouro_joint_core', None)
        normal_width = getattr(self, '_joint_q1_normal_width', 0)
        self._joint_q1_normal_width = 0
        if not hasattr(graph_runner, "q1_tree_graph_key"):
            raise RuntimeError("q1 tree requires a captured SGLang TARGET_VERIFY graph")
        count = graph_runner.q1_tree_graph_width(tree.node_count)
        defer_core = joint is not None and joint.supports(normal_width, count)
        mapping = self.runner.req_to_token_pool.req_to_token
        if prefix + count > mapping.shape[1]:
            raise ValueError("LOOPAHEAD tree exceeds SGLang request mapping capacity")
        if cursor.pending_parent_req_pool_idx is not None:
            mapping[cursor.req_pool_idx, :prefix].copy_(
                mapping[cursor.pending_parent_req_pool_idx, :prefix]
            )
            cursor.pending_parent_req_pool_idx = None

        reserved = graph_runner.decode_slots.allocate(count)
        cache_locs = torch.empty(count, dtype=torch.int64, device=self.runner.device)
        markers = torch.zeros(count, dtype=torch.int32, device=self.runner.device)
        allocate_decode_slots(
            graph_runner.decode_slots.free_slots,
            graph_runner.decode_slots.allocation_cursor,
            markers,
            cache_locs,
        )
        upload_owners = ()
        paths_host, lengths_host = greedy_path_metadata(tree)
        if defer_core and joint.pack_metadata:
            from .tree_upload import upload_cpu_tensors
            values, upload_owners = upload_cpu_tensors((
                tree.padded_tokens(count, 0), tree.absolute_positions(prefix, width=count),
                *tree.decode_ancestors(count), torch.tensor(tree.tokens, dtype=torch.int32),
                paths_host, lengths_host), self.runner.device)
            ids, positions, ancestors, sums, tree_tokens, paths_gpu, lengths_gpu = values
            decode_ancestors = (ancestors, sums)
            self.joint_core_packed_upload_calls = getattr(self, 'joint_core_packed_upload_calls', 0) + 1
            self.joint_core_packed_upload_bytes = getattr(self, 'joint_core_packed_upload_bytes', 0) + upload_owners[0].numel()
        else:
            ids = tree.padded_tokens(count, 0).to(self.runner.device)
            positions = tree.absolute_positions(prefix, width=count).to(self.runner.device)
            decode_ancestors = (
                tuple(value.to(self.runner.device) for value in tree.decode_ancestors(count))
                if graph_runner.tree_decode_attention else None
            )
            tree_tokens = torch.tensor(tree.tokens, dtype=torch.int32, device=self.runner.device)
            paths_gpu = paths_host.to(self.runner.device)
            lengths_gpu = lengths_host.to(self.runner.device)
        custom_mask = (
            torch.empty(0, dtype=torch.uint8, device=self.runner.device)
            if graph_runner.tree_decode_attention
            else tree.custom_mask(prefix, width=count).to(self.runner.device)
        )
        breadth = min(
            self.runner.server_args.draft_max_breadth,
            self.runner.model_config.vocab_size,
        )
        compact_host = torch.empty(max_accept + 2, dtype=torch.int32, pin_memory=True)
        topk_host = torch.empty((max_accept, breadth), dtype=torch.int32, pin_memory=True)
        ready = torch.cuda.Event(enable_timing=True)
        started = torch.cuda.Event(enable_timing=True)
        model_done = torch.cuda.Event(enable_timing=True)
        done = torch.cuda.Event(enable_timing=True)
        ready.record(torch.cuda.current_stream(self.runner.device))
        if not hasattr(graph_runner, "q1_tree_stream"):
            graph_runner.q1_tree_stream = torch.cuda.Stream(device=self.runner.device)
        tree_stream = graph_runner.q1_tree_stream
        inline_pre = defer_core and joint.inline_pre
        if not inline_pre:
            tree_stream.wait_event(ready)
        # Inline PRE has no tree-stream producer. Don't create a cross-stream
        # round trip just to carry an embedding the shared graph computes.
        with torch.cuda.stream(torch.cuda.current_stream(self.runner.device)
                               if inline_pre else tree_stream):
            started.record(torch.cuda.current_stream(self.runner.device))
            # TARGET_VERIFY reads only the existing prefix from the request
            # mapping. Current draft K/V comes from its input block, so install
            # only the accepted slots later in finish_q1_tree().
            if defer_core:
                if self._joint_q1_pending is not None:
                    raise RuntimeError('Ouro joint q1 task already active')
                q1_logits = None
                if inline_pre:
                    hidden, pre_done = None, None
                else:
                    hidden = joint.pre(ids, positions).clone()
                    pre_done = torch.cuda.Event()
                    pre_done.record(tree_stream)
            else:
                hidden, q1_logits = graph_runner.execute_q1_tree(
                    ids, positions, custom_mask, cursor.req_pool_idx,
                    # Only the existing prefix, never prefix + draft width.
                    prefix, cache_locs, decode_ancestors,
                )
                model_done.record(tree_stream)
        pending = PendingQ1TreeVerification(
            tree=tree,
            max_accept=max_accept,
            graph_width=count,
            requested_budget=(tree.node_count if requested_budget is None else requested_budget),
            cursor=cursor,
            prefix=prefix,
            reserved=tuple(reserved),
            hidden=hidden,
            q1_logits=q1_logits,
            tree_tokens=tree_tokens,
            paths_gpu=paths_gpu,
            lengths_gpu=lengths_gpu,
            breadth=breadth,
            compact_host=compact_host,
            topk_host=topk_host,
            ready=ready,
            started=started,
            model_done=model_done,
            done=done,
            selection_queued=False,
            keepalive=(cache_locs, markers, ids, positions, custom_mask,
                       decode_ancestors,
                       tree_tokens, paths_gpu, lengths_gpu, *upload_owners),
            phase_events=getattr(
                graph_runner, "q1_tree_profile_events", {}
            ).get(count),
        )
        if defer_core:
            pending.joint_ouro = True
            if inline_pre:
                self.joint_core_inline_pre_calls = getattr(self, 'joint_core_inline_pre_calls', 0) + 1
            pending.joint_normal_width = normal_width
            pending.joint_pre_done = pre_done
            pending.joint_metadata = ((positions, custom_mask, cache_locs),)
            pending.joint_ids = (*tree.tokens, *((0,) * (count - tree.node_count)))
            pending.joint_ancestors, pending.joint_sums = decode_ancestors
            self._joint_q1_pending = pending
            self.joint_core_calls += 1
        return pending

    @torch.inference_mode()
    def queue_q1_tree_selection(self, pending: PendingQ1TreeVerification) -> None:
        """Queue compact path selection after ordinary role work is submitted."""
        if pending.selection_queued:
            return
        # No ordinary endpoint (or an unsupported width) must not leave the
        # tree waiting on an event that has never been recorded.
        self._flush_joint_q1_post(pending)
        if getattr(pending, 'joint_normal_width', 0) and pending.q1_logits is None:
            raise RuntimeError('joint q1 selection before all real core steps and post')
        tree_stream = self.runner.decode_cuda_graph_runner.q1_tree_stream
        tree_stream.wait_event(pending.model_done)
        with torch.cuda.stream(tree_stream):
            sampling = getattr(self, 'q1_tree_sampling', None)
            if sampling is None:
                predictions = pending.q1_logits[:pending.tree.node_count].argmax(-1).to(torch.int32)
            else:
                from .sampling.distributions import filtered_probabilities
                from .sampling.tree import validate_sampling_tree
                validate_sampling_tree(pending.tree)
                # Private allocation: ordinary endpoint sampler scratch and
                # graph output buffers may be reused concurrently. Draw only
                # real nodes, using disjoint request RNG draws; a selected
                # path does not resample any already-computed input.
                pending.proposal_probabilities = filtered_probabilities(
                    pending.q1_logits[:pending.tree.node_count], **sampling)
                predictions = torch.multinomial(pending.proposal_probabilities, 1,
                    generator=getattr(self, 'q1_tree_generator', None)).flatten().to(torch.int32)
            compact_gpu = select_prediction_path_gpu(
                predictions,
                pending.tree_tokens,
                pending.paths_gpu,
                pending.lengths_gpu,
                pending.max_accept,
            )
            all_rows = pending.retain_future_logits
            sibling_cache = getattr(self, 'q1_sibling_cache', None)
            readback_span = None if sibling_cache is None else sibling_cache.begin_span('selection_readback', gpu=True)
            selected_nodes = None
            if all_rows:
                # Replace selected-row top-k/readback, don't duplicate it.
                # Padded graph rows never enter the future-context cache.
                topk_gpu = pending.q1_logits[:pending.tree.node_count].topk(
                    pending.breadth, dim=-1).indices.to(torch.int32)
                pending.future_topk_host = torch.empty(
                    topk_gpu.shape, dtype=torch.int32, pin_memory=True)
                pending.future_topk_host.copy_(topk_gpu, non_blocking=True)
            else:
                selected_nodes = compact_gpu[1 : 1 + pending.max_accept].clamp_min(0).long()
                topk_gpu = pending.q1_logits.index_select(0, selected_nodes).topk(
                    pending.breadth, dim=-1
                ).indices.to(torch.int32)
                pending.topk_host.copy_(topk_gpu, non_blocking=True)
            pending.compact_host.copy_(compact_gpu, non_blocking=True)
            if (getattr(self, 'q1_sibling_cache', None) is not None
                    or getattr(self, 'q1_state_reuse', None) is not None):
                # topk()[0] need not use argmax's tie-breaking. Reuse the same
                # greedy choice as an ordinary q1, independent of update top-k.
                predictions = pending.q1_logits[:pending.tree.node_count].argmax(-1).to(torch.int32)
                pending.sibling_predictions = torch.empty_like(predictions, device='cpu', pin_memory=True)
                pending.sibling_predictions.copy_(predictions, non_blocking=True)
                pending.keepalive += (predictions,)
            if sibling_cache is not None:
                sibling_cache.end_span(readback_span)
                sibling_cache.counts['readback_bytes'] += topk_gpu.numel() * topk_gpu.element_size() + predictions.numel() * predictions.element_size()
            pending.done.record(tree_stream)
        pending.keepalive += (compact_gpu, selected_nodes, topk_gpu)
        pending.selection_queued = True

    @torch.inference_mode()
    def _trace_q1_tree_singleton_decode(
        self, pending: PendingQ1TreeVerification
    ) -> None:
        """Replay each real tree node alone with the same prefix and ancestors.

        This is an expensive opt-in diagnostic. The one-row replay uses the
        ordinary SGLang DECODE graph/kernel, while the batched graph uses the
        same request prefix plus its compacted per-node ancestor list. Comparing
        their per-layer traces separates batch-dependent attention effects from
        projection, RoPE, hidden-state, and KV-store differences.
        """
        graph = self.runner.decode_cuda_graph_runner
        if (
            os.environ.get("LOOPAHEAD_Q1_LAYER_TRACE") != "1"
            or pending.reference_mode
            or not graph.tree_decode_attention
            or self._q1_tree_layer_trace_done
        ):
            return
        if 1 not in graph.q1_tree_graphs:
            logger.warning("q1 singleton layer trace has no width-one DECODE graph")
            self._q1_tree_layer_trace_done = True
            return

        tree = pending.tree
        node_count = tree.node_count
        if node_count < int(os.environ.get("LOOPAHEAD_Q1_TRACE_MIN_NODES", "1")):
            return
        batched_trace = {
            name: value[:, :node_count].clone()
            for name, value in graph.q1_layer_trace_tree[pending.graph_width].items()
        }
        max_depth = max(tree.depths, default=0)
        mapping = self.runner.req_to_token_pool.req_to_token
        if pending.prefix + max_depth > mapping.shape[1]:
            logger.warning("q1 singleton trace skipped: request mapping lacks ancestor room")
            self._q1_tree_layer_trace_done = True
            return
        mapping_slice = mapping[
            pending.cursor.req_pool_idx,
            pending.prefix : pending.prefix + max_depth,
        ]
        saved_mapping = mapping_slice.clone()

        reference_slots = graph.decode_slots.allocate(node_count)
        cache_locs = torch.empty(
            node_count, dtype=graph.out_cache_loc.dtype, device=self.runner.device
        )
        markers = torch.zeros(
            node_count, dtype=torch.int32, device=self.runner.device
        )
        allocate_decode_slots(
            graph.decode_slots.free_slots,
            graph.decode_slots.allocation_cursor,
            markers,
            cache_locs,
        )
        singleton_trace = graph.q1_layer_trace_tree[1]
        ids = torch.empty(1, dtype=graph.input_ids.dtype, device=self.runner.device)
        positions = torch.empty(1, dtype=graph.positions.dtype, device=self.runner.device)
        singleton_ancestors = torch.zeros(
            (1, 1), dtype=torch.int32, device=self.runner.device
        )
        singleton_cumulative = torch.tensor(
            [0, 1], dtype=torch.int32, device=self.runner.device
        )
        empty_mask = torch.empty(0, dtype=torch.uint8, device=self.runner.device)
        reference_traces: list[dict[str, Tensor]] = []
        try:
            for node_index, (token, depth) in enumerate(
                zip(tree.tokens, tree.depths, strict=True)
            ):
                ancestors = [
                    parent for parent, is_ancestor
                    in enumerate(tree.ancestor_mask[node_index])
                    if is_ancestor and parent != node_index
                ]
                if len(ancestors) != depth:
                    raise RuntimeError("q1 tree ancestry length disagrees with node depth")
                if depth:
                    mapping_slice[:depth].copy_(
                        torch.tensor(
                            [pending.reserved[parent] for parent in ancestors],
                            dtype=mapping.dtype, device=self.runner.device,
                        )
                    )
                ids.fill_(token)
                positions.fill_(pending.prefix + depth)
                graph.execute_q1_tree(
                    ids,
                    positions,
                    empty_mask,
                    pending.cursor.req_pool_idx,
                    pending.prefix + depth,
                    cache_locs[node_index : node_index + 1],
                    (singleton_ancestors, singleton_cumulative),
                )
                reference_traces.append({
                    name: value[:, 0].clone()
                    for name, value in singleton_trace.items()
                })

            torch.cuda.current_stream(self.runner.device).synchronize()
            fields = (
                "block_input", "attention_input", "qkv_pre_rope", "q", "k", "v",
                "attention_output", "attention_projection", "post_attention_norm",
                "pre_feedforward_norm", "mlp_output", "post_feedforward_norm",
                "block_output",
            )
            per_field_errors: dict[str, torch.Tensor] = {}
            for name in fields:
                reference = torch.stack(
                    [trace[name] for trace in reference_traces], dim=1
                )
                error = (
                    batched_trace[name].float() - reference.float()
                ).abs().amax(dim=-1)
                per_field_errors[name] = error.cpu()

            logger.info(
                "q1 singleton DECODE layer trace nodes=%s root_prefix=%s",
                node_count, pending.prefix,
            )
            for node_index, (token, depth) in enumerate(
                zip(tree.tokens, tree.depths, strict=True)
            ):
                first = None
                for layer_index in range(len(self.runner.model.attention_layers["recurrent"])):
                    changed = [
                        name for name, error in per_field_errors.items()
                        if float(error[layer_index, node_index]) != 0.0
                    ]
                    if changed:
                        first = (
                            layer_index,
                            ",".join(changed),
                            max(
                                float(per_field_errors[name][layer_index, node_index])
                                for name in changed
                        ),
                    )
                    if changed:
                        break
                maxima = {
                    name: float(error[:, node_index].max())
                    for name, error in per_field_errors.items()
                }
                layer_zero = {
                    name: float(error[0, node_index])
                    for name, error in per_field_errors.items()
                    if float(error[0, node_index]) != 0.0
                }
                first_kv = next(
                    (
                        layer_index
                        for layer_index in range(len(self.runner.model.attention_layers["recurrent"]))
                        if float(per_field_errors["k"][layer_index, node_index]) != 0.0
                        or float(per_field_errors["v"][layer_index, node_index]) != 0.0
                    ),
                    None,
                )
                logger.info(
                    "q1 singleton node=%d token=%d depth=%d first_diff=%s "
                    "first_kv_layer=%s layer0_max_abs=%s max_abs=%s",
                    node_index, token, depth, first, first_kv,
                    {name: round(value, 7) for name, value in layer_zero.items()},
                    {name: round(value, 7) for name, value in maxima.items()},
                )

            # Check the actual cache payload independently of the traced K/V
            # arguments. Slots remain allocated until all comparisons finish.
            try:
                pool = self.runner.token_to_kv_pool
                kv_write_errors = []
                for layer_index, attention in enumerate(
                    self.runner.model.attention_layers["recurrent"]
                ):
                    key_buffer, value_buffer = pool.get_kv_buffer(attention.layer_id)
                    tree_keys = key_buffer[list(pending.reserved[:node_count])].reshape(
                        node_count, -1
                    )
                    tree_values = value_buffer[list(pending.reserved[:node_count])].reshape(
                        node_count, -1
                    )
                    ref_keys = key_buffer[list(reference_slots)].reshape(node_count, -1)
                    ref_values = value_buffer[list(reference_slots)].reshape(node_count, -1)
                    tree_k = batched_trace["k"][layer_index, :node_count].reshape(
                        node_count, -1
                    )
                    tree_v = batched_trace["v"][layer_index, :node_count].reshape(
                        node_count, -1
                    )
                    ref_k = torch.stack(
                        [trace["k"][layer_index] for trace in reference_traces]
                    ).reshape(node_count, -1)
                    ref_v = torch.stack(
                        [trace["v"][layer_index] for trace in reference_traces]
                    ).reshape(node_count, -1)
                    kv_write_errors.append(torch.stack((
                        (tree_keys.float() - tree_k.float()).abs().amax(dim=-1),
                        (tree_values.float() - tree_v.float()).abs().amax(dim=-1),
                        (ref_keys.float() - ref_k.float()).abs().amax(dim=-1),
                        (ref_values.float() - ref_v.float()).abs().amax(dim=-1),
                        (tree_keys.float() - ref_keys.float()).abs().amax(dim=-1),
                        (tree_values.float() - ref_values.float()).abs().amax(dim=-1),
                    )))
                kv_write_errors = torch.stack(kv_write_errors).amax(dim=(0, 2)).cpu()
                logger.info(
                    "q1 singleton stored KV max_abs over nodes/layers "
                    "(treeK-write,treeV-write,singleK-write,singleV-write,K-cross,V-cross)=%s",
                    [round(float(value), 7) for value in kv_write_errors],
                )
            except (AttributeError, IndexError, RuntimeError, ValueError) as exc:
                logger.warning("q1 singleton KV-write comparison unavailable: %s", exc)

            if os.environ.get("LOOPAHEAD_Q1_SHAPE_PROBE") == "1":
                block = self.runner.model.recurrent_executor.blocks[0]
                saved_trace_batch = getattr(block, "_loopahead_trace_batch", None)
                block._loopahead_trace_batch = None
                probes = (
                    ("o_proj", block.self_attn.o_proj,
                     "attention_output", "attention_projection"),
                    ("gate_up_proj", block.mlp.gate_up_proj,
                     "pre_feedforward_norm", None),
                    ("mlp", block.mlp, "pre_feedforward_norm", "mlp_output"),
                )
                for label, module, input_field, output_field in probes:
                    # Feed precisely the same saved input tensor through a
                    # width-N projection and through N width-one projections.
                    # This isolates GEMM shape from tree attention and KV maps.
                    shared_input = graph.q1_layer_trace_tree[
                        pending.graph_width
                    ][input_field][0].clone()

                    def tensor_output(result):
                        return result[0] if isinstance(result, tuple) else result

                    wide = tensor_output(module(shared_input))[:node_count].clone()
                    rows = torch.cat([
                        tensor_output(module(shared_input[index:index + 1]))
                        for index in range(node_count)
                    ], dim=0)
                    shape_error = (wide.float() - rows.float()).abs().amax(dim=-1)
                    input_error = per_field_errors[input_field][0]
                    wide_trace_error = None
                    row_trace_error = None
                    if output_field is not None:
                        wide_trace_error = (
                            wide.float() - batched_trace[output_field][0].float()
                        ).abs().amax(dim=-1)
                        row_trace_error = torch.stack([
                            (
                                rows[index].float()
                                - reference_traces[index][output_field][0].float()
                            ).abs().max()
                            for index in range(node_count)
                        ])
                    logger.info(
                        "q1 singleton shape probe module=%s width=%d "
                        "layer0_input_cross=%s wide_vs_row=%s "
                        "wide_vs_tree_trace=%s row_vs_single_trace=%s",
                        label, pending.graph_width,
                        [float(value) for value in input_error],
                        [float(value) for value in shape_error],
                        None if wide_trace_error is None else
                        [float(value) for value in wide_trace_error],
                        None if row_trace_error is None else
                        [float(value) for value in row_trace_error],
                    )
                ffn_input = graph.q1_layer_trace_tree[
                    pending.graph_width
                ]["pre_feedforward_norm"][0].clone()
                gate_up = block.mlp.gate_up_proj(ffn_input)[0]
                activated = block.mlp.act_fn(gate_up)
                wide_down = block.mlp.down_proj(activated)[0][:node_count]
                row_down = torch.cat([
                    block.mlp.down_proj(activated[index:index + 1])[0]
                    for index in range(node_count)
                ], dim=0)
                logger.info(
                    "q1 singleton shape probe module=down_proj width=%d "
                    "wide_vs_row=%s wide_vs_tree_trace=%s row_vs_single_trace=%s",
                    pending.graph_width,
                    [float(value) for value in (
                        wide_down.float() - row_down.float()
                    ).abs().amax(dim=-1)],
                    [float(value) for value in (
                        wide_down.float() - batched_trace["mlp_output"][0].float()
                    ).abs().amax(dim=-1)],
                    [float((
                        row_down[index].float()
                        - reference_traces[index]["mlp_output"][0].float()
                    ).abs().max()) for index in range(node_count)],
                )
                block._loopahead_trace_batch = saved_trace_batch
            self._q1_tree_layer_trace_done = True
        finally:
            torch.cuda.current_stream(self.runner.device).synchronize()
            mapping_slice.copy_(saved_mapping)
            graph.release_decode_slots(reference_slots)

    @torch.inference_mode()
    def _launch_raven_q1_tree_parallel(
        self,
        lane: PipelineLane,
        tree: DraftTree,
        *,
        max_accept: int,
        requested_budget: int | None,
        role_reservations: tuple = (),
        core_group: bool = False,
    ) -> PendingQ1TreeVerification:
        """Verify all Raven q1 candidates with one graph per attention role.

        Each role owns an independent parent mapping and KV allocation. A
        TARGET_VERIFY mask provides the same ancestor visibility as the Ouro
        tree graph; only the selected path's physical slots survive finish.
        """
        graph = self.runner.decode_cuda_graph_runner
        count = graph.q1_tree_graph_width(tree.node_count)
        policy = self.q1_final_prefix_policy
        final_prefix_limit = (policy.plan(lane, stage=self.endpoint_stages[0],
            input_position=self.prefill_len + lane.index, kind='tree', rows=tree.node_count)
            if policy is not None else 0)
        joint = getattr(graph, 'raven_joint_core', None)
        normal_width = getattr(self, '_joint_q1_normal_width', 0)
        # This one-shot offer belongs to the main tree, not a dependent bonus
        # launched after the ordinary batch is already over.
        self._joint_q1_normal_width = 0
        defer_core = joint is not None and joint.supports(normal_width, count)
        max_accept = min(max_accept, max(map(len, tree.paths)))
        if max_accept < 1:
            raise ValueError("Raven tree requires a nonempty accepted path")
        endpoint = self.endpoint_stages[0]
        role_keys = (
            ("pre", 0),
            *(("core", stage) for stage in range(endpoint + 1)),
            ("post", endpoint),
        )
        if role_reservations and (
            tuple(item[:2] for item in role_reservations) != role_keys
            or any(len(item[2]) != count or item[3].numel() != count for item in role_reservations)
        ):
            raise ValueError("bonus reservations must cover every q1 role at captured width")
        if core_group and endpoint > 0 and count not in graph.raven_core_group_graphs:
            raise ValueError("bonus K-step core graph was not captured")
        mapping = self.runner.req_to_token_pool.req_to_token
        records: list[
            tuple[str, int, TimelineCursor, int, tuple[int, ...]]
        ] = []
        metadata: list[tuple[Tensor, Tensor, Tensor]] = []
        shared_metadata = None
        share_metadata = os.environ.get('LOOPAHEAD_RAVEN_TREE_SHARED_METADATA', '0') == '1'
        try:
            for role, stage in role_keys:
                cursor = self.branch_manager.get_or_create_cursors(
                    role, [stage], [lane.branch], [lane.parent_branch]
                )[0]
                prefix = cursor.seq_len
                expected_position = self.prefill_len + lane.index
                if prefix != expected_position:
                    raise RuntimeError(
                        f"Raven q1 tree {role}-{stage} prefix={prefix} does not match "
                        f"input position={expected_position}, branch={lane.branch}, "
                        f"parent={lane.parent_branch}")
                if prefix + count > mapping.shape[1]:
                    raise ValueError("Raven tree exceeds request mapping capacity")
                if cursor.pending_parent_req_pool_idx is not None:
                    mapping[cursor.req_pool_idx, :prefix].copy_(
                        mapping[cursor.pending_parent_req_pool_idx, :prefix]
                    )
                    cursor.pending_parent_req_pool_idx = None
                if role_reservations:
                    _, _, reserved, cache_locs = role_reservations[len(records)]
                else:
                    reserved = tuple(graph.decode_slots.allocate(count))
                    cache_locs = torch.empty(
                        count, dtype=torch.int64, device=self.runner.device
                    )
                    markers = torch.zeros(
                        count, dtype=torch.int32, device=self.runner.device
                    )
                    allocate_decode_slots(
                        graph.decode_slots.free_slots,
                        graph.decode_slots.allocation_cursor,
                        markers, cache_locs,
                    )
                records.append((role, stage, cursor, prefix, reserved))
                # Every role has already independently passed the exact-prefix
                # check. Positions/mask are immutable and identical across
                # roles; physical cache slots and mappings remain distinct.
                if not share_metadata or shared_metadata is None:
                    shared_metadata = (
                        tree.absolute_positions(prefix, width=count).to(self.runner.device),
                        tree.custom_mask(prefix, width=count).to(self.runner.device))
                    self.raven_tree_metadata_builds = getattr(self, 'raven_tree_metadata_builds', 0) + 1
                metadata.append((*shared_metadata, cache_locs))
            ids = tree.padded_tokens(count, 0).to(self.runner.device)
            paths_host, lengths_host = greedy_path_metadata(tree)
            tree_tokens = torch.tensor(
                tree.tokens, dtype=torch.int32, device=self.runner.device
            )
            paths_gpu = paths_host.to(self.runner.device)
            lengths_gpu = lengths_host.to(self.runner.device)
            breadth = min(
                self.runner.server_args.draft_max_breadth,
                self.runner.model_config.vocab_size,
            )
            compact_host = torch.empty(
                max_accept + 2, dtype=torch.int32, pin_memory=True
            )
            topk_host = torch.empty(
                (max_accept, breadth), dtype=torch.int32, pin_memory=True
            )
            ready = torch.cuda.Event(enable_timing=True)
            started = torch.cuda.Event(enable_timing=True)
            model_done = torch.cuda.Event(enable_timing=True)
            done = torch.cuda.Event(enable_timing=True)
            ready.record(torch.cuda.current_stream(self.runner.device))
            if not hasattr(graph, "q1_tree_stream"):
                graph.q1_tree_stream = torch.cuda.Stream(device=self.runner.device)
            stream = graph.q1_tree_stream
            stream.wait_event(ready)
            with torch.cuda.stream(stream):
                started.record(stream)
                hidden = injected = None
                q1_logits = None
                for (role, stage, cursor, prefix, _), (
                    positions, mask, cache_locs
                ) in zip(records, metadata, strict=True):
                    if defer_core and role != 'pre':
                        continue
                    if core_group and endpoint > 0 and role == 'core':
                        if stage:
                            continue
                        items = [(record[2], record[3], record[4], *meta, 0)
                                 for record, meta in zip(records, metadata, strict=True)
                                 if record[0] == 'core']
                        hidden, injected = graph.execute_raven_core_group(
                            count, ids, items, hidden, injected)
                        continue
                    output = graph.execute_raven_q1_role(
                        role, stage, count, ids, positions, mask,
                        cursor.req_pool_idx, prefix, cache_locs,
                        hidden, injected,
                        q1_final_prefix_limits=(final_prefix_limit if role == 'post' else None),
                    )
                    if role == "post":
                        q1_logits = output
                    else:
                        hidden, injected = output
                if hidden is None or injected is None or (q1_logits is None and not defer_core):
                    raise RuntimeError("Raven tree role graph returned no state/logits")
                if defer_core:
                    hidden, injected = hidden.clone(), injected.clone()
                    pre_done = torch.cuda.Event()
                    pre_done.record(stream)
                else:
                    model_done.record(stream)
        except BaseException:
            if hasattr(graph, "q1_tree_stream"):
                graph.q1_tree_stream.synchronize()
            torch.cuda.current_stream(self.runner.device).synchronize()
            if not role_reservations:
                for _, _, _, _, reserved in records:
                    graph.release_decode_slots(reserved)
            raise

        core0 = records[1]
        pending = PendingQ1TreeVerification(
            tree=tree,
            max_accept=max_accept,
            graph_width=count,
            requested_budget=(
                tree.node_count if requested_budget is None else requested_budget
            ),
            cursor=core0[2],
            prefix=core0[3],
            reserved=core0[4],
            hidden=hidden,
            q1_logits=q1_logits,
            tree_tokens=tree_tokens,
            paths_gpu=paths_gpu,
            lengths_gpu=lengths_gpu,
            breadth=breadth,
            compact_host=compact_host,
            topk_host=topk_host,
            ready=ready,
            started=started,
            model_done=model_done,
            done=done,
            selection_queued=False,
            keepalive=(
                ids, tree_tokens, paths_gpu, lengths_gpu,
                *(tensor for values in metadata for tensor in values),
            ),
            reference_injected=injected,
            raven_parallel_roles=tuple(records),
            q1_final_prefix_limit=final_prefix_limit,
        )
        if defer_core:
            if self._joint_q1_pending is not None:
                raise RuntimeError('joint q1 task already active')
            ancestors, sums = tree.decode_ancestors(count)
            pending.joint_normal_width = normal_width
            pending.joint_pre_done = pre_done
            pending.joint_metadata = tuple(metadata)
            pending.joint_ids = (*tree.tokens, *((0,) * (count - tree.node_count)))
            pending.joint_ancestors = ancestors.to(self.runner.device)
            pending.joint_sums = sums.to(self.runner.device)
            self._joint_q1_pending = pending
            self.joint_core_calls += 1
        return pending

    def _launch_raven_q1_tree_reference(
        self,
        lane: PipelineLane,
        tree: DraftTree,
        *,
        max_accept: int,
        requested_budget: int | None,
        state_slots: Sequence[int],
    ) -> PendingQ1TreeVerification:
        """Walk the LOOPAHEAD tree's greedy path using ordinary Raven role graphs.

        This is a correctness baseline, not a fused tree fast path. Each chosen
        node runs pre, all recurrent passes through q1, and q1 post; siblings
        are never evaluated. Selected states and each attention role's KV are
        kept for ordinary pipeline continuation.
        """
        if max_accept < 1 or len(state_slots) < max_accept:
            raise ValueError("Raven q1 tree needs a reserved state row per accepted token")
        max_accept = min(max_accept, max(map(len, tree.paths)))
        endpoint = self.endpoint_stages[0]
        graph = self.runner.decode_cuda_graph_runner
        cursor = self.branch_manager.get_or_create_cursors(
            "core", [0], [lane.branch], [lane.parent_branch]
        )[0]
        prefix = cursor.seq_len
        mapping = self.runner.req_to_token_pool.req_to_token
        if prefix + max(map(len, tree.paths)) > mapping.shape[1]:
            raise ValueError("Raven LOOPAHEAD tree exceeds request mapping capacity")

        role_keys: list[tuple[str, int]] = []
        if self.has_pre_attention:
            role_keys.append(("pre", 0))
        if self.runner.model.attention_layers["recurrent"]:
            role_keys.extend(("core", stage) for stage in range(endpoint + 1))
        if self.has_post_attention:
            role_keys.append(("post", endpoint))
        if not role_keys:
            raise RuntimeError("Raven reference verifier found no attention KV roles")

        breadth = min(
            self.runner.server_args.draft_max_breadth,
            self.runner.model_config.vocab_size,
        )
        compact_host = torch.full(
            (max_accept + 2,), -1, dtype=torch.int32, pin_memory=True
        )
        topk_host = torch.empty(
            (max_accept, breadth), dtype=torch.int32, pin_memory=True
        )
        state_by_node: dict[int, int] = {}
        branch_by_node: dict[int, int] = {0: lane.branch}
        parent_by_node: dict[int, int | None] = {0: lane.parent_branch}
        role_slots: dict[tuple[str, int], dict[int, int]] = {}
        temporary_branches: list[int] = []
        selected_nodes: list[int] = []
        state_rows: dict[int, Tensor] = {}
        injected_rows: dict[int, Tensor] = {}

        stream = torch.cuda.current_stream(self.runner.device)
        ready = torch.cuda.Event(enable_timing=True)
        started = torch.cuda.Event(enable_timing=True)
        model_done = torch.cuda.Event(enable_timing=True)
        done = torch.cuda.Event(enable_timing=True)
        ready.record(stream)
        started.record(stream)

        node_index = 0
        branch = lane.branch
        parent_branch = lane.parent_branch
        next_token = lane.token
        try:
            for path_offset in range(max_accept):
                state_slot = int(state_slots[path_offset])
                token = tree.tokens[node_index]
                self.pre_batch(
                    [token], [lane.index + tree.depths[node_index]],
                    [branch], [parent_branch], [state_slot],
                )
                forward_batch = None
                for stage in range(endpoint + 1):
                    forward_batch = self.recurrent(
                        [stage], [token], [branch], [parent_branch], [state_slot]
                    )
                if forward_batch is None:
                    raise RuntimeError("Raven q1 tree did not reach its q1 recurrent stage")
                output = self.post(
                    forward_batch, [0], [endpoint], [branch], [parent_branch],
                    [state_slot],
                )
                logits = output.next_token_logits[0]
                if not bool(torch.isfinite(logits).all().item()):
                    raise NonFiniteQ1Block("Raven q1 tree produced non-finite logits")
                next_token = int(logits.argmax().item())
                state_rows[node_index] = graph.recurrent_hidden_bank[state_slot].detach().clone()
                if graph.recurrent_injected_bank is not None:
                    injected_rows[node_index] = (
                        graph.recurrent_injected_bank[state_slot].detach().clone()
                    )
                topk_host[path_offset].copy_(
                    logits.topk(breadth, dim=-1).indices.to(torch.int32).cpu()
                )
                state_by_node[node_index] = state_slot
                branch_by_node[node_index] = branch
                parent_by_node[node_index] = parent_branch
                selected_nodes.append(node_index)

                for role, stage in role_keys:
                    cursor_role = self.branch_manager.get_or_create_cursors(
                        role, [stage], [branch], [parent_branch]
                    )[0]
                    if not cursor_role.owned_kv_slots:
                        raise RuntimeError(f"Raven q1 tree lost {role}-{stage} KV")
                    role_slots.setdefault((role, stage), {})[node_index] = (
                        cursor_role.owned_kv_slots[-1]
                    )

                if path_offset + 1 >= max_accept:
                    break
                child = tree.matching_child(node_index, next_token)
                if child is None:
                    break
                parent_branch = branch
                branch = -(1 << 60) - child
                if branch in self.branch_manager._branch_nodes:
                    raise RuntimeError("Raven q1 temporary branch ID collision")
                temporary_branches.append(branch)
                branch_by_node[child] = branch
                parent_by_node[child] = parent_branch
                node_index = child

            compact_host[0] = len(selected_nodes)
            compact_host[1 : 1 + len(selected_nodes)].copy_(
                torch.tensor(selected_nodes, dtype=torch.int32)
            )
            compact_host[1 + max_accept] = next_token
            model_done.record(stream)

            bank = graph.recurrent_hidden_bank
            hidden = torch.zeros(
                (tree.node_count, *bank.shape[1:]), dtype=bank.dtype, device=bank.device
            )
            injected = (
                None if graph.recurrent_injected_bank is None else torch.zeros_like(hidden)
            )
            for index in state_rows:
                hidden[index].copy_(state_rows[index])
                if injected is not None:
                    injected[index].copy_(injected_rows[index])
            done.record(stream)
        except BaseException:
            stream.synchronize()
            self.branch_manager.discard_branches(tuple(reversed(temporary_branches)))
            raise

        paths_host, lengths_host = greedy_path_metadata(tree)
        tree_tokens = torch.tensor(tree.tokens, dtype=torch.int32, device=self.runner.device)
        paths_gpu = paths_host.to(self.runner.device)
        lengths_gpu = lengths_host.to(self.runner.device)
        core0_slots = role_slots.get(("core", 0), {})
        reserved = tuple(core0_slots.get(index, -1) for index in range(tree.node_count))
        q1_logits = torch.empty((0, 0), dtype=hidden.dtype, device=hidden.device)
        return PendingQ1TreeVerification(
            tree=tree,
            max_accept=max_accept,
            graph_width=len(selected_nodes),
            requested_budget=(tree.node_count if requested_budget is None else requested_budget),
            cursor=cursor,
            prefix=prefix,
            reserved=reserved,
            hidden=hidden,
            q1_logits=q1_logits,
            tree_tokens=tree_tokens,
            paths_gpu=paths_gpu,
            lengths_gpu=lengths_gpu,
            breadth=breadth,
            compact_host=compact_host,
            topk_host=topk_host,
            ready=ready,
            started=started,
            model_done=model_done,
            done=done,
            selection_queued=True,
            keepalive=(tree_tokens, paths_gpu, lengths_gpu, q1_logits, hidden),
            reference_mode=True,
            reference_root_branch=lane.branch,
            reference_root_parent_branch=lane.parent_branch,
            reference_injected=injected,
            reference_state_slots=state_by_node,
            reference_branch_ids=branch_by_node,
            reference_parent_ids=parent_by_node,
            reference_role_slots=role_slots,
        )

    @torch.inference_mode()
    def finish_q1_tree(self, pending: PendingQ1TreeVerification) -> Q1TreeVerification:
        """Read the accepted path after concurrent q2/final role work is queued."""
        self.queue_q1_tree_selection(pending)
        joint = getattr(self.runner.decode_cuda_graph_runner, 'ouro_joint_core', None)
        probe = getattr(joint, 'fixed_state_probe', None)
        readiness = (dict(model_ready_at_first_consume=pending.model_done.query(),
                          selection_ready_at_first_consume=pending.done.query())
                     if probe is not None else None)
        wait_started = time.perf_counter()
        pending.done.synchronize()
        wait_seconds = time.perf_counter() - wait_started
        pending.host_wait_seconds += wait_seconds
        if probe is not None:
            probe.record_consumer(pending, readiness, wait_seconds*1000)
        self._trace_q1_tree_singleton_decode(pending)
        tree = pending.tree
        max_accept = pending.max_accept
        cursor = pending.cursor
        prefix = pending.prefix
        reserved = pending.reserved
        hidden = pending.hidden
        graph_runner = self.runner.decode_cuda_graph_runner
        mapping = self.runner.req_to_token_pool.req_to_token
        compact = pending.compact_host.tolist()
        accepted_len = compact[0]
        if not 1 <= accepted_len <= max_accept:
            raise RuntimeError("GPU q1 tree returned invalid accepted length")
        nodes = tuple(compact[1 : 1 + accepted_len])
        if nodes[0] != 0 or any(not 0 <= node < tree.node_count for node in nodes):
            raise RuntimeError("GPU q1 tree returned invalid node indices")
        path_index = next(
            (index for index, candidate in enumerate(tree.paths)
             if candidate[:accepted_len] == nodes),
            None,
        )
        if path_index is None:
            raise RuntimeError("GPU q1 tree selected a path absent from LOOPAHEAD metadata")
        path = AcceptedTreePath(
            tokens=tuple(tree.tokens[node] for node in nodes),
            node_indices=nodes,
            next_token=compact[1 + max_accept],
            path_index=path_index,
            node_sources=tuple(tree.sources[node] for node in nodes),
        )
        future_topk = (() if pending.future_topk_host is None else
                       tuple(tuple(row) for row in pending.future_topk_host.tolist()))
        topk = (tuple(future_topk[node] for node in nodes) if future_topk else
                tuple(tuple(row) for row in pending.topk_host[:accepted_len].tolist()))
        if pending.raven_parallel_roles:
            selected_by_role: dict[tuple[str, int], tuple[int, ...]] = {}
            # Detach a bounded set of REAL off-path q1 states before ordinary
            # graph scratch is reused. Their role KV is owned by the cache,
            # not appended to the main path's cursor ownership.
            sibling_cache = getattr(self, 'q1_sibling_cache', None)
            sibling_slots = set()
            if sibling_cache is not None:
                from .q1_sibling_cache import SiblingState, sibling_candidates, repair_sibling_candidates
                snapshot_total = sibling_cache.begin_span('snapshot_total')
                root = pending.future_root_lane
                predictions = pending.sibling_predictions.tolist()
                if sibling_cache.scope == 'repair':
                    candidates = repair_sibling_candidates(root, tree, nodes, predictions,
                        future_topk, maximum=min(sibling_cache.per_tree, sibling_cache.capacity),
                        layout=sibling_cache.layout)
                    sibling_cache.counts['selective_calls'] += 1
                    sibling_cache.counts['selective_candidates'] += len(candidates)
                else:
                    candidates = sibling_candidates(root, tree, nodes,
                        predictions if sibling_cache.suffix else None)[:sibling_cache.capacity]
                if candidates and not future_topk:
                    raise RuntimeError('sibling cache needs all computed q1 top-k rows')
                pending.sibling_retained_candidates = tuple(candidates)
                if candidates:
                    snapshot_span = sibling_cache.begin_span('snapshot_gather', gpu=True)
                    indices = torch.tensor([node for _, _, node in candidates],
                                           dtype=torch.long, device=hidden.device)
                    snapshots = hidden.index_select(0, indices)
                    injected = pending.reference_injected.index_select(0, indices)
                    sibling_cache.end_span(snapshot_span)
                    sibling_cache.counts['snapshot_bytes'] += snapshots.numel() * snapshots.element_size() + injected.numel() * injected.element_size()
                for row, (index, context, node) in enumerate(candidates):
                    roles = tuple((role, stage, slots[node])
                                  for role, stage, _, _, slots in pending.raven_parallel_roles)
                    sibling_slots.update(slot for _, _, slot in roles)
                    sibling_cache.add(SiblingState(root.branch, index, context,
                        tree.tokens[node], predictions[node], future_topk[node], snapshots[row], injected[row], roles,
                        getattr(pending, 'sibling_cycle', 0),
                        repair_tail=(sibling_cache.chain and
                            context != tuple(root.context) + tuple(path.tokens[1:index - root.index + 1]))))
                sibling_cache.end_span(snapshot_total)
            state_reuse = getattr(self, 'q1_state_reuse', None)
            if state_reuse is not None:
                actual_root = SimpleNamespace(index=pending.future_root_lane.index,
                    context=pending.future_root_context)
                state_reuse.capture_tree(actual_root, tree,
                    hidden, pending.reference_injected, pending.raven_parallel_roles,
                    future_topk, pending.sibling_predictions.tolist(),
                    position=prefix, cycle=getattr(pending, 'sibling_cycle', 0),
                    read_bound=pending.q1_final_prefix_limit,
                    selected_nodes=path.node_indices)
            bulk_materialize = getattr(self, 'q1_bulk_materialize', False)
            if bulk_materialize:
                from .q1_materialize import materialize_role_paths
                selected_by_role = materialize_role_paths(self, pending.raven_parallel_roles, nodes)
            for role, stage, role_cursor, role_prefix, role_reserved in (
                pending.raven_parallel_roles
            ):
                if role_cursor.seq_len != role_prefix:
                    raise RuntimeError(
                        f"Raven tree {role}-{stage} cursor advanced during verification"
                    )
                chosen = tuple(role_reserved[node] for node in nodes)
                selected_by_role[(role, stage)] = chosen
                if not bulk_materialize:
                    mapping[
                        role_cursor.req_pool_idx,
                        role_prefix : role_prefix + len(chosen),
                    ].copy_(torch.tensor(
                        chosen, dtype=mapping.dtype, device=mapping.device,
                    ))
                selected_set = set(chosen)
                graph_runner.release_decode_slots(
                    slot for slot in role_reserved if slot not in selected_set and slot not in sibling_slots
                )
                role_cursor.owned_kv_slots.extend(chosen)
                role_cursor.seq_len = role_prefix + 1
            role_kv_slots = tuple(
                tuple(
                    (role, stage, selected_by_role[(role, stage)][index])
                    for role, stage, *_ in pending.raven_parallel_roles
                )
                for index in range(len(nodes))
            )
            return Q1TreeVerification(
                path, hidden, topk, selected_by_role[("core", 0)],
                injected=pending.reference_injected,
                role_kv_slots=role_kv_slots,
                future_topk=() if getattr(pending, 'sibling_readback_only', False) else future_topk,
                proposal_probabilities=pending.proposal_probabilities,
            )
        if pending.reference_mode:
            root_branch = pending.reference_root_branch
            root_parent_branch = pending.reference_root_parent_branch
            if root_branch is None:
                raise RuntimeError("Raven q1 tree lost its root branch identity")
            role_slots = pending.reference_role_slots or {}
            branch_ids = pending.reference_branch_ids or {}
            parent_ids = pending.reference_parent_ids or {}
            state_by_node = pending.reference_state_slots or {}
            selected_slots: list[int] = []
            selected_states: list[int] = []
            selected_role_slots: list[tuple[tuple[str, int, int], ...]] = []
            role_keys = tuple(role_slots)

            for node in path.node_indices:
                core0 = role_slots.get(("core", 0), {}).get(node)
                if core0 is None:
                    raise RuntimeError("Raven q1 tree path has no core-0 KV slot")
                selected_slots.append(core0)
                state_slot = state_by_node.get(node)
                if state_slot is None:
                    raise RuntimeError("Raven q1 tree path has no cached recurrent state")
                selected_states.append(state_slot)
                selected_role_slots.append(tuple(
                    (role, stage, int(role_slots[(role, stage)][node]))
                    for role, stage in role_keys
                ))

            # Transfer selected descendants' role KV into the real root
            # timelines before releasing their temporary branch rows.
            for role, stage in role_keys:
                root_cursor = self.branch_manager.get_or_create_cursors(
                    role, [stage], [root_branch], [root_parent_branch]
                )[0]
                for node in path.node_indices:
                    source_branch = branch_ids[node]
                    source_parent = parent_ids[node]
                    slot = int(role_slots[(role, stage)][node])
                    if source_branch != root_branch:
                        source_cursor = self.branch_manager.get_or_create_cursors(
                            role, [stage], [source_branch], [source_parent]
                        )[0]
                        position = prefix + tree.depths[node]
                        if source_cursor.seq_len != position + 1:
                            raise RuntimeError(
                                f"Raven {role}-{stage} tree cursor length mismatch: "
                                f"root_len={root_cursor.seq_len} source_len={source_cursor.seq_len} "
                                f"core_prefix={prefix} depth={tree.depths[node]} "
                                f"expected={position + 1} node={node} "
                                f"root_branch={root_branch} source_branch={source_branch}"
                            )
                        mapping[root_cursor.req_pool_idx, position] = slot
                        if slot not in root_cursor.owned_kv_slots:
                            root_cursor.owned_kv_slots.append(slot)
                        try:
                            source_cursor.owned_kv_slots.remove(slot)
                        except ValueError as error:
                            raise RuntimeError(
                                "Raven q1 tree could not transfer selected KV ownership"
                            ) from error
                root_cursor.pending_parent_req_pool_idx = None
                root_cursor.seq_len = prefix + 1

            temporary = [
                branch_ids[node] for node in path.node_indices
                if branch_ids[node] != root_branch
            ]
            self.branch_manager.discard_branches(tuple(reversed(temporary)))
            return Q1TreeVerification(
                path, hidden, topk, tuple(selected_slots),
                injected=pending.reference_injected,
                state_slots=tuple(selected_states),
                role_kv_slots=tuple(selected_role_slots),
                future_topk=future_topk,
                proposal_probabilities=pending.proposal_probabilities,
            )

        state_reuse = getattr(self, 'q1_state_reuse', None)
        if state_reuse is not None:
            # Ouro has one core role, deterministic embedding initialization
            # and no injected state. Pin real off-path slots before their tree
            # ownership is released; consumers still supply their own prefix.
            actual_root = SimpleNamespace(index=pending.future_root_lane.index,
                context=pending.future_root_context)
            state_reuse.capture_tree(actual_root, tree, hidden, None,
                (('core', 0, cursor, prefix, reserved),), future_topk,
                pending.sibling_predictions.tolist(), position=prefix,
                cycle=getattr(pending, 'sibling_cycle', 0), read_bound=0,
                selected_nodes=path.node_indices)
        selected_slots = [reserved[index] for index in path.node_indices]
        selected_set = set(selected_slots)
        mapping[cursor.req_pool_idx, prefix : prefix + len(selected_slots)].copy_(
            torch.tensor(selected_slots, dtype=mapping.dtype, device=mapping.device)
        )
        graph_runner.release_decode_slots(slot for slot in reserved if slot not in selected_set)
        cursor.owned_kv_slots.extend(selected_slots)
        # The root lane owns the full accepted path's physical KV, but its
        # logical timeline advances only by its own input token. Descendant
        # cursors may borrow longer prefixes after the caller creates them.
        cursor.seq_len = prefix + 1
        return Q1TreeVerification(path, hidden, topk, tuple(selected_slots), future_topk=future_topk,
            proposal_probabilities=pending.proposal_probabilities)

    @torch.inference_mode()
    def reserve_q1_bonus_roles(self, width=1):
        """Consume the shared allocator BEFORE ordinary graphs are queued.

        Batch all K+2 slot selections on the ordinary stream. The later bonus
        task uses these immutable locations on the private stream; it never
        races the ordinary graph's non-atomic allocation cursor.
        """
        graph = self.runner.decode_cuda_graph_runner
        endpoint = self.endpoint_stages[0]
        keys = (('pre', 0), *(('core', s) for s in range(endpoint + 1)), ('post', endpoint))
        if width < 1:
            raise ValueError('bonus reservation width must be positive')
        slots = tuple(graph.decode_slots.allocate(len(keys) * width))
        caches = torch.empty(len(keys) * width, dtype=torch.int64, device=self.runner.device)
        markers = torch.zeros(len(keys) * width, dtype=torch.int32, device=self.runner.device)
        allocate_decode_slots(graph.decode_slots.free_slots,
            graph.decode_slots.allocation_cursor, markers, caches)
        return tuple((role, stage, slots[i*width:(i+1)*width], caches[i*width:(i+1)*width])
                     for i, (role, stage) in enumerate(keys))

    def trim_q1_bonus_roles(self, reservations, width):
        """Return unused pre-reserved rows before a narrower private replay."""
        if width < 1 or any(len(slots) < width for _, _, slots, _ in reservations):
            raise ValueError('bonus reservations are narrower than the requested graph')
        for _, _, slots, _ in reservations:
            self.runner.decode_cuda_graph_runner.release_decode_slots(slots[width:])
        return tuple((role, stage, slots[:width], cache[:width])
                     for role, stage, slots, cache in reservations)

    def release_q1_bonus_roles(self, reservations):
        for _, _, slots, _ in reservations:
            self.runner.decode_cuda_graph_runner.release_decode_slots(slots)

    @torch.inference_mode()
    def launch_q1_tail_bonus(self, root, accepted, *, role_reservations=(), core_group=False,
                             tree=None, max_accept=1):
        """Queue the real bonus input on isolated q1 graphs, without waiting.

        Temporarily expose the already-owned selected q1 prefix on root's
        role cursors for input staging, then restore it immediately. Finish
        separately transfers KV ownership after completion. No q2/final cursor
        advances and no output commits here.
        """
        graph = self.runner.decode_cuda_graph_runner
        if not getattr(graph, 'raven_q1_tree_parallel', False):
            raise ValueError('tail bonus prototype requires Raven parallel q1')
        if graph.q1_tree_graph_width(1) != 1:
            raise ValueError('tail bonus requires a captured width-one q1 graph')
        count = len(accepted.path.tokens)
        base = self.prefill_len + root.index
        endpoint = self.endpoint_stages[0]
        keys = (('pre', 0), *(('core', stage) for stage in range(endpoint + 1)), ('post', endpoint))
        saved = []
        for role, stage in keys:
            cursor = self.branch_manager.get_or_create_cursors(
                role, [stage], [root.branch], [root.parent_branch])[0]
            slots = [dict(((r, s), slot) for r, s, slot in node)[(role, stage)]
                     for node in accepted.role_kv_slots]
            if (cursor.seq_len != base + 1 or len(slots) != count
                    or any(slot not in cursor.owned_kv_slots for slot in slots)):
                raise RuntimeError('bonus q1 does not own the complete selected role prefix')
            saved.append((cursor, cursor.seq_len))
        bonus = accepted.path.next_token
        tree = DraftTree.from_chain((bonus,)) if tree is None else tree
        if tree.tokens[0] != bonus:
            raise ValueError('bonus batch must be anchored at the actual q1 tail prediction')
        lane = PipelineLane(0, root.index + count, bonus, branch=root.branch,
            parent_branch=root.parent_branch,
            context=root.context + accepted.path.tokens[1:] + (bonus,))
        try:
            for cursor, _ in saved:
                cursor.seq_len = base + count
            options = ({'role_reservations': role_reservations, 'core_group': core_group}
                       if role_reservations or core_group else {})
            pending = self.launch_q1_tree(lane, tree, max_accept=max_accept, **options)
            pending.bonus_logical_prefixes = tuple(saved)
            return pending
        finally:
            for cursor, length in saved:
                cursor.seq_len = length

    @torch.inference_mode()
    def finish_q1_tail_bonus(self, pending):
        # The logical root must remain at its own input while the task is in
        # flight. Expose the private extended prefix only for ownership commit.
        saved = pending.bonus_logical_prefixes
        if any(cursor.seq_len != length for cursor, length in saved):
            raise RuntimeError('bonus root cursor advanced before private ownership commit')
        try:
            for _, _, cursor, prefix, _ in pending.raven_parallel_roles:
                cursor.seq_len = prefix
            return self.finish_q1_tree(pending)
        finally:
            for cursor, length in saved:
                cursor.seq_len = length

    @torch.inference_mode()
    def verify_q1_tail_bonus(self, root, accepted, *, core_group=False):
        """Legacy synchronous wrapper; the pipeline can launch/finish apart."""
        pending = self.launch_q1_tail_bonus(root, accepted, core_group=core_group)
        return self.finish_q1_tail_bonus(pending), pending

    @torch.inference_mode()
    def verify_q1_tree(
        self, lane: PipelineLane, tree: DraftTree, *, max_accept: int
    ) -> Q1TreeVerification:
        """Synchronous compatibility wrapper for callers outside the pipeline."""
        return self.finish_q1_tree(
            self.launch_q1_tree(lane, tree, max_accept=max_accept)
        )

    @torch.inference_mode()
    def verify_q2_path(
        self, lane: PipelineLane, tree: DraftTree, q1_hidden: Tensor
    ) -> Q2PathVerification:
        """Run one q2 tree graph on q1's selected chain and retain its KV.

        The parent core-1 pass was submitted by the normal pipeline earlier
        in this cycle. q1_hidden contains the corresponding q1 path states in
        chain order; padded graph rows do not become live branch nodes.
        """
        if self.has_pre_attention or self.has_post_attention or self.endpoint_stages[:2] != (0, 1):
            raise ValueError("q2 tree currently supports Ouro q1=0, q2=1 only")
        graph_runner = self.runner.decode_cuda_graph_runner
        if not hasattr(graph_runner, "q2_tree_graph_key"):
            raise RuntimeError("q2 tree requires a captured SGLang TARGET_VERIFY graph")
        count = graph_runner.q2_tree_graph_nodes
        if tree.node_count < 2 or tree.node_count > count or q1_hidden.shape[0] != tree.node_count:
            raise ValueError("q2 path must contain aligned multi-token q1 states")
        cursor = self.branch_manager.get_or_create_cursors(
            "core", [1], [lane.branch], [lane.parent_branch]
        )[0]
        prefix = cursor.seq_len
        mapping = self.runner.req_to_token_pool.req_to_token
        if prefix + count > mapping.shape[1]:
            raise ValueError("q2 tree exceeds SGLang request mapping capacity")
        if cursor.pending_parent_req_pool_idx is not None:
            mapping[cursor.req_pool_idx, :prefix].copy_(
                mapping[cursor.pending_parent_req_pool_idx, :prefix]
            )
            cursor.pending_parent_req_pool_idx = None
        reserved = graph_runner.decode_slots.allocate(count)
        cache_locs = torch.empty(count, dtype=torch.int64, device=self.runner.device)
        markers = torch.zeros(count, dtype=torch.int32, device=self.runner.device)
        allocate_decode_slots(
            graph_runner.decode_slots.free_slots,
            graph_runner.decode_slots.allocation_cursor,
            markers,
            cache_locs,
        )
        padded_hidden = torch.zeros_like(graph_runner.q2_tree_hidden_input)
        padded_hidden[:tree.node_count].copy_(q1_hidden)
        positions = tree.absolute_positions(prefix, width=count).to(self.runner.device)
        custom_mask = (
            torch.empty(0, dtype=torch.uint8, device=self.runner.device)
            if graph_runner.tree_decode_attention
            else tree.custom_mask(prefix, width=count).to(self.runner.device)
        )
        decode_ancestors = (
            tuple(value.to(self.runner.device) for value in tree.decode_ancestors(count))
            if graph_runner.tree_decode_attention else None
        )
        mapping[cursor.req_pool_idx, prefix : prefix + count].copy_(cache_locs)
        hidden, logits = graph_runner.execute_q2_tree(
            padded_hidden, positions, custom_mask, cursor.req_pool_idx,
            prefix if graph_runner.tree_decode_attention else prefix + count,
            cache_locs, decode_ancestors,
        )
        predictions = tuple(map(int, logits[:tree.node_count].argmax(dim=-1).tolist()))
        selected_slots = tuple(reserved[:tree.node_count])
        graph_runner.release_decode_slots(reserved[tree.node_count:])
        mapping[cursor.req_pool_idx, prefix : prefix + tree.node_count].copy_(
            torch.tensor(selected_slots, dtype=mapping.dtype, device=mapping.device)
        )
        cursor.owned_kv_slots.extend(selected_slots)
        cursor.seq_len = prefix + 1
        return Q2PathVerification(hidden, predictions, selected_slots)

    def _block_attention_mask(
        self, tree: DraftTree, prefix: int, width: int
    ) -> Tensor:
        """Only branching TARGET_VERIFY graphs need a dense custom mask."""
        graph = self.runner.decode_cuda_graph_runner
        if graph.tree_decode_attention or graph.q1_block_causal_verify:
            return torch.empty(0, dtype=torch.uint8, device=self.runner.device)
        return tree.custom_mask(prefix, width=width).to(self.runner.device)

    @torch.inference_mode()
    def prepare_q1_block_metadata(
        self, lane: PipelineLane, block: VerifiedQ1Block
    ) -> PreparedQ1BlockMetadata:
        """Build masks, positions, and q1 hidden inputs before root q2 KV exists."""
        graph = self.runner.decode_cuda_graph_runner
        width = len(block.nodes)
        if width < 2:
            raise ValueError("q1 block metadata needs at least two tokens")
        prefix = self.prefill_len + lane.index
        suffix_width = width - 1
        tree = DraftTree.from_chain(tuple(node.token for node in block.nodes))
        suffix_tree = DraftTree.from_chain(
            tuple(node.token for node in block.nodes[1:])
        )
        full_seq_len = os.environ.get("LOOPAHEAD_Q1_BLOCK_FULL_SEQ_LEN") == "1"
        suffix_prefix = prefix + 1
        state = torch.zeros_like(graph.q1_block_stage_capture(2, width)[4])
        state[1:].copy_(block.hidden[1:])
        suffix_state = torch.zeros_like(
            graph.q1_block_stage_capture(1, suffix_width, suffix=True)[4]
        )
        suffix_state.copy_(block.hidden[1:])
        return PreparedQ1BlockMetadata(
            lane_index=lane.index,
            tree=tree,
            suffix_tree=suffix_tree,
            stage1_positions=suffix_tree.absolute_positions(
                suffix_prefix, width=suffix_width
            ).to(self.runner.device),
            stage1_mask=self._block_attention_mask(suffix_tree,
                prefix + width if full_seq_len else suffix_prefix,
                suffix_width,
            ),
            stage2_positions=tree.absolute_positions(prefix, width=width).to(
                self.runner.device
            ),
            stage2_mask=self._block_attention_mask(
                tree, prefix + width if full_seq_len else prefix, width
            ),
            state=state,
            suffix_state=suffix_state,
        )

    @torch.inference_mode()
    def launch_q1_block_prefix(
        self, lane: PipelineLane, block: VerifiedQ1Block,
        prepared: PreparedQ1BlockMetadata | None = None,
    ) -> PendingQ1BlockPrefix:
        """Launch the q2 block suffix on a shadow branch.

        The caller must first queue the ordinary q2 root and the parent's
        q2/q3 KV. In the staggered path this happens one pipeline cycle
        before final verification. Separate request rows and KV slots keep
        speculative block writes disjoint from the ordinary child lane.
        """
        root_prefix_reuse = (
            os.environ.get("LOOPAHEAD_Q1_BLOCK_ROOT_PREFIX_REUSE") == "1"
        )
        if self.stages > 4 or root_prefix_reuse:
            if prepared is not None:
                raise ValueError("multi-loop block prefix has no prepared-ahead form")
            return self._launch_q1_block_prefix_general(
                lane, block, reuse_root=root_prefix_reuse,
            )
        if lane.parent_branch is None or len(block.nodes) < 2:
            raise ValueError("overlapped q1 block requires at least two tokens")
        graph = self.runner.decode_cuda_graph_runner
        width = len(block.nodes)
        graph.q1_block_stage_capture(2, width)
        if prepared is not None and (
            prepared.lane_index != lane.index or prepared.tree.node_count != width
            or prepared.tree.tokens != tuple(node.token for node in block.nodes)
        ):
            raise ValueError("prepared q1 block metadata belongs to another path")
        tree = prepared.tree if prepared is not None else DraftTree.from_chain(
            tuple(node.token for node in block.nodes)
        )
        suffix_tree = (
            prepared.suffix_tree if prepared is not None
            else DraftTree.from_chain(tuple(node.token for node in block.nodes[1:]))
        )
        suffix_width = width - 1
        mapping = self.runner.req_to_token_pool.req_to_token
        shadow_branch = -lane.branch - 1
        if lane.state is None:
            raise RuntimeError("q1 block lane has no ordinary stage-one state")
        # The root has already completed stage 1 in the ordinary wavefront.
        # Reuse that exact hidden state and KV; the suffix graph computes only
        # q2 for the remaining q1-verified path nodes.
        state = (
            prepared.state if prepared is not None
            else torch.zeros_like(graph.q1_block_stage_capture(2, width)[4])
        )
        state[0].copy_(graph.recurrent_hidden_bank[lane.state])
        if prepared is None and len(block.nodes) > 1:
            state[1 : len(block.nodes)].copy_(block.hidden[1:])
        reference_stage1_hidden = (
            state[0].clone() if self.q1_block_diagnostics else None
        )
        block_stage1_hidden = (
            state[0].clone() if self.q1_block_diagnostics else None
        )
        records: list[tuple[TimelineCursor, int, tuple[int, ...], int]] = []
        inputs: list[tuple[int, Tensor, Tensor, int, Tensor]] = []
        keepalive: list[Tensor] = [state]
        stage1_root_slot: int | None = None
        for stage in (1, 2):
            parent = self.branch_manager.get_or_create_cursors(
                "core", [stage], [lane.parent_branch], [None]
            )[0]
            cursor = self.branch_manager.get_or_create_cursors(
                "core", [stage], [shadow_branch], [lane.parent_branch]
            )[0]
            prefix = parent.seq_len
            if prefix != self.prefill_len + lane.index:
                raise RuntimeError(
                    f"q1 block parent stage {stage} prefix {prefix} "
                    f"!= expected {self.prefill_len + lane.index}"
                )
            if prefix + width > mapping.shape[1]:
                raise ValueError("q1 block exceeds request mapping capacity")
            mapping[cursor.req_pool_idx, :prefix].copy_(
                mapping[parent.req_pool_idx, :prefix]
            )
            cursor.pending_parent_req_pool_idx = None
            if stage == 1:
                ordinary = self.branch_manager.get_or_create_cursors(
                    "core", [stage], [lane.branch], [lane.parent_branch]
                )[0]
                if ordinary.seq_len != prefix + 1 or not ordinary.owned_kv_slots:
                    raise RuntimeError(
                        "q1 block root stage-1 KV is not ready for reuse"
                    )
                stage1_root_slot = ordinary.owned_kv_slots[-1]
                mapping[cursor.req_pool_idx, prefix].copy_(
                    mapping[ordinary.req_pool_idx, prefix]
                )
                suffix_prefix = prefix + 1
                reserved = tuple(graph.decode_slots.allocate(suffix_width))
                cache_locs = torch.empty(
                    suffix_width, dtype=torch.int64, device=self.runner.device
                )
                markers = torch.zeros(
                    suffix_width, dtype=torch.int32, device=self.runner.device
                )
                allocate_decode_slots(
                    graph.decode_slots.free_slots,
                    graph.decode_slots.allocation_cursor,
                    markers,
                    cache_locs,
                )
                full_seq_len = os.environ.get("LOOPAHEAD_Q1_BLOCK_FULL_SEQ_LEN") == "1"
                verify_seq_len = prefix + width if full_seq_len else suffix_prefix
                if verify_seq_len != suffix_prefix:
                    mapping[
                        cursor.req_pool_idx,
                        suffix_prefix : suffix_prefix + suffix_width,
                    ].copy_(cache_locs)
                positions = (
                    prepared.stage1_positions if prepared is not None
                    else suffix_tree.absolute_positions(
                        suffix_prefix, width=suffix_width
                    ).to(self.runner.device)
                )
                mask = (
                    prepared.stage1_mask if prepared is not None
                    else self._block_attention_mask(
                        suffix_tree, verify_seq_len, suffix_width
                    )
                )
                cursor.owned_kv_slots.extend(reserved)
                cursor.seq_len = prefix + width
                records.append((cursor, suffix_prefix, reserved, 1))
                inputs.append((stage, positions, mask, cursor.req_pool_idx, cache_locs))
                keepalive.extend((cache_locs, markers, positions, mask))
                if self.q1_block_diagnostics and not self._q1_block_prefix_diag_logged:
                    logger.info(
                        "q1 block prefix root reuse parent_len=%s child_len=%s "
                        "root_slot=%s suffix_width=%s mask_rows=%s",
                        parent.seq_len, ordinary.seq_len, stage1_root_slot,
                        suffix_width,
                        tuple(
                            int(x) for x in (
                                mask.view(suffix_width, -1).sum(1)
                                if mask.numel() else
                                torch.arange(
                                    suffix_prefix + 1,
                                    suffix_prefix + suffix_width + 1,
                                    device=self.runner.device,
                                )
                            )
                        ),
                    )
                    self._q1_block_prefix_diag_logged = True
                continue
            reserved = tuple(graph.decode_slots.allocate(width))
            cache_locs = torch.empty(width, dtype=torch.int64, device=self.runner.device)
            markers = torch.zeros(width, dtype=torch.int32, device=self.runner.device)
            allocate_decode_slots(
                graph.decode_slots.free_slots,
                graph.decode_slots.allocation_cursor,
                markers,
                cache_locs,
            )
            positions = (
                prepared.stage2_positions if prepared is not None
                else tree.absolute_positions(prefix, width=width).to(self.runner.device)
            )
            verify_seq_len = (
                prefix + width
                if os.environ.get("LOOPAHEAD_Q1_BLOCK_FULL_SEQ_LEN") == "1"
                else prefix
            )
            if verify_seq_len != prefix:
                mapping[cursor.req_pool_idx, prefix : prefix + width].copy_(cache_locs)
            mask = (
                prepared.stage2_mask if prepared is not None
                else self._block_attention_mask(tree, verify_seq_len, width)
            )
            cursor.owned_kv_slots.extend(reserved)
            cursor.seq_len = prefix + width
            records.append((cursor, prefix, reserved, 0))
            inputs.append((stage, positions, mask, cursor.req_pool_idx, cache_locs))
            keepalive.extend((cache_locs, markers, positions, mask))

        suffix_state = (
            prepared.suffix_state if prepared is not None
            else torch.zeros_like(
                graph.q1_block_stage_capture(1, suffix_width, suffix=True)[4]
            )
        )
        if prepared is None:
            suffix_state[: len(block.nodes) - 1].copy_(block.hidden[1:])
        keepalive.append(suffix_state)
        prefix_diag = os.environ.get("LOOPAHEAD_Q1_BLOCK_PREFIX_DIAG") == "1"
        q2_root_prediction = None
        if prefix_diag:
            q2_root_prediction = (
                lane.second_token
                if lane.second_token is not None
                else lane.first_token
            )
        ready = torch.cuda.Event(enable_timing=True)
        started = torch.cuda.Event(enable_timing=True)
        stage1_done = torch.cuda.Event(enable_timing=True)
        done = torch.cuda.Event(enable_timing=True)
        ready.record(torch.cuda.current_stream(self.runner.device))
        if not hasattr(graph, "q1_block_stream"):
            graph.q1_block_stream = torch.cuda.Stream(device=self.runner.device)
        stream = graph.q1_block_stream
        stream.wait_event(ready)
        with torch.cuda.stream(stream):
            started.record(stream)
            stage, positions, mask, req_pool_idx, cache_locs = inputs[0]
            prefix = (
                records[stage - 1][1] + suffix_width
                if os.environ.get("LOOPAHEAD_Q1_BLOCK_FULL_SEQ_LEN") == "1"
                else records[stage - 1][1]
            )
            suffix_state, q2_logits = graph.execute_q1_block_stage(
                stage, suffix_state, positions, mask, req_pool_idx, prefix, cache_locs,
                suffix=True,
            )
            state[1:].copy_(suffix_state)
            if prefix_diag and q2_logits is None:
                raise RuntimeError("q2-prefix diagnostic graph returned no logits")
            q2_suffix_logits = (
                q2_logits.clone() if prefix_diag and q2_logits is not None else None
            )
            stage1_done.record(stream)
        if stage1_root_slot is None:
            raise RuntimeError("q1 block root stage-1 KV was not captured")
        return PendingQ1BlockPrefix(
            lane_branch=lane.branch,
            lane_index=lane.index,
            shadow_branch=shadow_branch,
            parent_branch=lane.parent_branch,
            tree=tree,
            records=records,
            hidden=state,
            reference_stage1_hidden=reference_stage1_hidden,
            block_stage1_hidden=block_stage1_hidden,
            stage1_root_slot=stage1_root_slot,
            root_state_slot=lane.state,
            stage2_input=inputs[1],
            middle_inputs=(),
            stage3_input=None,
            done=done,
            started=started,
            stage1_done=stage1_done,
            keepalive=tuple(keepalive),
            q2_suffix_logits=q2_suffix_logits,
            q2_root_prediction=q2_root_prediction,
        )

    @torch.inference_mode()
    def _launch_q1_block_prefix_general(
        self, lane: PipelineLane, block: VerifiedQ1Block,
        *, reuse_root: bool = False,
    ) -> PendingQ1BlockPrefix:
        """Block-prefix path for any supported recurrent loop count.

        By default each graph recomputes its root. The opt-in reuse path
        aliases the ordinary root KV at already-completed stages and runs
        only child rows there. Neither path assumes a fixed q2/q3 schedule.
        """
        if self.stages < 4 or lane.parent_branch is None or len(block.nodes) < 2:
            raise ValueError("general q1 block needs at least four loops")
        plan = Q1BlockStagePlan.for_loops(self.stages)
        reuse_start_stage = int(os.environ.get(
            "LOOPAHEAD_Q1_BLOCK_ROOT_REUSE_START_STAGE", "1"
        ))
        if (
            reuse_root and reuse_start_stage != 1
            and os.environ.get(
                "LOOPAHEAD_Q1_BLOCK_ROOT_REUSE_DIAGNOSTIC_MIXED"
            ) != "1"
        ):
            raise ValueError(
                "partial root reuse mixes ordinary and block root provenance; "
                "enable it only for an explicit diagnostic"
            )
        root_reused_stages = (
            plan.reusable_root_stages(
                lane.stage, start_stage=reuse_start_stage,
            ) if reuse_root else ()
        )
        if reuse_root and (
            lane.stage != plan.final_stage - 1 or lane.state is None
            or not root_reused_stages
        ):
            raise ValueError("root reuse needs a live lane before the final prefix loop")
        graph = self.runner.decode_cuda_graph_runner
        width = len(block.nodes)
        tree = DraftTree.from_chain(tuple(node.token for node in block.nodes))
        suffix_tree = DraftTree.from_chain(tuple(node.token for node in block.nodes[1:]))
        state = torch.empty_like(graph.q1_block_stage_capture(1, width)[4])
        state.copy_(block.hidden)
        root_resume_hidden = None
        if reuse_root:
            # The bank has the root after the final reused loop. Keep this
            # snapshot separate: earlier full block loops still need their
            # own intermediate root hidden until the reused interval ends.
            root_resume_hidden = graph.recurrent_hidden_bank[lane.state].clone()
        mapping = self.runner.req_to_token_pool.req_to_token
        shadow_branch = -lane.branch - 1
        records: list[tuple[TimelineCursor, int, tuple[int, ...], int]] = []
        inputs: list[tuple[int, Tensor, Tensor, int, Tensor]] = []
        keepalive: list[Tensor] = [state]
        if root_resume_hidden is not None:
            keepalive.append(root_resume_hidden)
        root_reused_slots: dict[int, int] = {}
        for stage in plan.prefix_stages:
            parent = self.branch_manager.get_or_create_cursors(
                "core", [stage], [lane.parent_branch], [None]
            )[0]
            cursor = self.branch_manager.get_or_create_cursors(
                "core", [stage], [shadow_branch], [lane.parent_branch]
            )[0]
            prefix = parent.seq_len
            if prefix != self.prefill_len + lane.index:
                raise RuntimeError(
                    f"q1 block parent stage {stage} prefix {prefix} "
                    f"!= expected {self.prefill_len + lane.index}"
                )
            if prefix + width > mapping.shape[1]:
                raise ValueError("q1 block exceeds SGLang request mapping capacity")
            mapping[cursor.req_pool_idx, :prefix].copy_(
                mapping[parent.req_pool_idx, :prefix]
            )
            cursor.pending_parent_req_pool_idx = None
            suffix = stage in root_reused_stages
            if suffix:
                ordinary = self.branch_manager.get_or_create_cursors(
                    "core", [stage], [lane.branch], [lane.parent_branch]
                )[0]
                if ordinary.seq_len != prefix + 1 or not ordinary.owned_kv_slots:
                    raise RuntimeError(
                        f"ordinary root KV at loop {stage} is not reusable"
                    )
                root_slot = ordinary.owned_kv_slots[-1]
                if os.environ.get("LOOPAHEAD_Q1_BLOCK_ROOT_REUSE_ASSERT") == "1":
                    # Diagnostic sync only: prove the shadow child inherits
                    # the same logical prefix and physical root KV as the
                    # already-computed ordinary lane at this loop.
                    if not torch.equal(
                        mapping[parent.req_pool_idx, :prefix],
                        mapping[ordinary.req_pool_idx, :prefix],
                    ):
                        raise RuntimeError(
                            f"root KV prefix differs at loop {stage}"
                        )
                    if int(mapping[ordinary.req_pool_idx, prefix].item()) != root_slot:
                        raise RuntimeError(
                            f"root KV slot differs at loop {stage}"
                        )
                mapping[cursor.req_pool_idx, prefix].copy_(
                    mapping[ordinary.req_pool_idx, prefix]
                )
                root_reused_slots[stage] = root_slot
            graph_width = width - int(suffix)
            graph_tree = suffix_tree if suffix else tree
            graph_prefix = prefix + int(suffix)
            reserved = tuple(graph.decode_slots.allocate(graph_width))
            cache_locs = torch.empty(
                graph_width, dtype=torch.int64, device=self.runner.device
            )
            markers = torch.zeros(
                graph_width, dtype=torch.int32, device=self.runner.device
            )
            allocate_decode_slots(
                graph.decode_slots.free_slots,
                graph.decode_slots.allocation_cursor,
                markers, cache_locs,
            )
            verify_seq_len = (
                prefix + width
                if os.environ.get("LOOPAHEAD_Q1_BLOCK_FULL_SEQ_LEN") == "1"
                else graph_prefix
            )
            if verify_seq_len != graph_prefix:
                mapping[
                    cursor.req_pool_idx,
                    graph_prefix : graph_prefix + graph_width,
                ].copy_(cache_locs)
            positions = graph_tree.absolute_positions(
                graph_prefix, width=graph_width
            ).to(
                self.runner.device
            )
            mask = self._block_attention_mask(
                graph_tree, verify_seq_len, graph_width
            )
            cursor.owned_kv_slots.extend(reserved)
            cursor.seq_len = prefix + width
            records.append((cursor, graph_prefix, reserved, int(suffix)))
            inputs.append((stage, positions, mask, cursor.req_pool_idx, cache_locs))
            keepalive.extend((cache_locs, markers, positions, mask))
        ready = torch.cuda.Event()
        started = torch.cuda.Event(enable_timing=True)
        stage1_done = torch.cuda.Event(enable_timing=True)
        done = torch.cuda.Event(enable_timing=True)
        ready.record(torch.cuda.current_stream(self.runner.device))
        if not hasattr(graph, "q1_block_stream"):
            graph.q1_block_stream = torch.cuda.Stream(device=self.runner.device)
        stream = graph.q1_block_stream
        stream.wait_event(ready)
        with torch.cuda.stream(stream):
            started.record(stream)
            stage, positions, mask, req_pool_idx, cache_locs = inputs[0]
            prefix = records[0][1]
            if os.environ.get("LOOPAHEAD_Q1_BLOCK_FULL_SEQ_LEN") == "1":
                prefix += cache_locs.numel()
            if stage in root_reused_stages:
                suffix_state, _ = graph.execute_q1_block_stage(
                    stage, state[1:], positions, mask, req_pool_idx, prefix,
                    cache_locs, suffix=True,
                )
                state[1:].copy_(suffix_state)
            else:
                state, _ = graph.execute_q1_block_stage(
                    stage, state, positions, mask, req_pool_idx, prefix,
                    cache_locs,
                )
            stage1_done.record(stream)
        return PendingQ1BlockPrefix(
            lane_branch=lane.branch,
            lane_index=lane.index,
            shadow_branch=shadow_branch,
            parent_branch=lane.parent_branch,
            tree=tree,
            records=records,
            hidden=state,
            reference_stage1_hidden=None,
            block_stage1_hidden=None,
            stage1_root_slot=0,
            root_state_slot=lane.state if lane.state is not None else 0,
            stage2_input=inputs[1],
            middle_inputs=tuple(inputs[2:]),
            stage3_input=None,
            done=done,
            started=started,
            stage1_done=stage1_done,
            keepalive=tuple(keepalive),
            root_reused_stages=root_reused_stages,
            root_reused_slots=root_reused_slots,
            root_resume_hidden=root_resume_hidden,
            root_resume_stage=(lane.stage if reuse_root else None),
        )

    @torch.inference_mode()
    def prepare_q1_block_final(
        self, pending: PendingQ1BlockPrefix,
        parent_hidden: Tensor | None = None,
        parent_state_slot: int | None = None,
        *, replace_parent: bool = False,
        split_parent: bool = False,
    ) -> None:
        """Reserve the final-loop block inputs while ordinary graphs are queued."""
        if pending.stage3_input is not None:
            raise RuntimeError("q1 block final stage was already prepared")
        graph = self.runner.decode_cuda_graph_runner
        stage = Q1BlockStagePlan.for_loops(self.stages).final_stage
        inclusive = parent_hidden is not None
        if split_parent and (not inclusive or not replace_parent):
            raise ValueError("split final-q requires a replacing parent row")
        width = pending.hidden.shape[0] + int(inclusive)
        parent = self.branch_manager.get_or_create_cursors(
            "core", [stage], [pending.parent_branch], [None]
        )[0]
        cursor = self.branch_manager.get_or_create_cursors(
            "core", [stage], [pending.shadow_branch], [pending.parent_branch]
        )[0]
        prefix = parent.seq_len
        expected_prefix = self.prefill_len + pending.lane_index - int(inclusive)
        if prefix != expected_prefix:
            raise RuntimeError(
                f"q1 block final parent prefix {prefix} != expected {expected_prefix}"
            )
        mapping = self.runner.req_to_token_pool.req_to_token
        if prefix + width > mapping.shape[1]:
            raise ValueError("q1 block exceeds SGLang request mapping capacity")
        if inclusive and replace_parent and parent.pending_parent_req_pool_idx is not None:
            mapping[parent.req_pool_idx, :prefix].copy_(
                mapping[parent.pending_parent_req_pool_idx, :prefix]
            )
            parent.pending_parent_req_pool_idx = None
        mapping[cursor.req_pool_idx, :prefix].copy_(
            mapping[parent.req_pool_idx, :prefix]
        )
        cursor.pending_parent_req_pool_idx = None
        reserved = tuple(graph.decode_slots.allocate(width))
        cache_locs = torch.empty(width, dtype=torch.int64, device=self.runner.device)
        markers = torch.zeros(width, dtype=torch.int32, device=self.runner.device)
        allocate_decode_slots(
            graph.decode_slots.free_slots,
            graph.decode_slots.allocation_cursor,
            markers,
            cache_locs,
        )
        tree = (
            DraftTree.from_chain((0, *pending.tree.tokens))
            if inclusive else pending.tree
        )
        positions = tree.absolute_positions(prefix, width=width).to(self.runner.device)
        verify_seq_len = (
            prefix + width
            if os.environ.get("LOOPAHEAD_Q1_BLOCK_FULL_SEQ_LEN") == "1"
            else prefix
        )
        if verify_seq_len != prefix:
            mapping[cursor.req_pool_idx, prefix : prefix + width].copy_(cache_locs)
        mask = self._block_attention_mask(tree, verify_seq_len, width)
        cursor_slots = reserved[1:] if inclusive and replace_parent else reserved
        cursor_prefix = prefix + int(inclusive and replace_parent)
        path_offset = -1 if inclusive and not replace_parent else 0
        if inclusive and replace_parent:
            parent_slot = reserved[0]
            parent.owned_kv_slots.append(parent_slot)
            parent_mapping = mapping[parent.req_pool_idx]
            parent_mapping[prefix].copy_(cache_locs[0])
            parent.seq_len = prefix + 1
            # The same graph row computes the parent and the continuation.
            # The shadow lane starts after the parent row and owns only block
            # KVs; the parent cursor remains the owner of its new q_last slot.
            cursor_mapping = mapping[cursor.req_pool_idx]
            cursor_mapping[prefix : prefix + width].copy_(cache_locs)
            pending.final_parent_state_slot = parent_state_slot
        cursor.owned_kv_slots.extend(cursor_slots)
        cursor.seq_len = prefix + width
        pending.records.append((cursor, cursor_prefix, tuple(cursor_slots), path_offset))
        if split_parent:
            parent_tree = DraftTree.from_chain((0,))
            pending.final_parent_input = (
                stage, positions[:1],
                self._block_attention_mask(
                    parent_tree,
                    prefix + 1 if verify_seq_len != prefix else prefix,
                    1,
                ),
                parent.req_pool_idx, cache_locs[:1],
            )
            child_prefix = prefix + 1
            child_seq_len = (
                child_prefix + pending.hidden.shape[0]
                if os.environ.get("LOOPAHEAD_Q1_BLOCK_FULL_SEQ_LEN") == "1"
                else child_prefix
            )
            pending.stage3_input = (
                stage, positions[1:],
                self._block_attention_mask(pending.tree, child_seq_len,
                                           pending.hidden.shape[0]),
                cursor.req_pool_idx, cache_locs[1:],
            )
            pending.keepalive += (
                pending.final_parent_input[2], pending.stage3_input[2],
            )
        else:
            pending.stage3_input = (
                stage, positions, mask, cursor.req_pool_idx, cache_locs
            )
        pending.keepalive += (cache_locs, markers, positions, mask)
        if inclusive:
            if parent_hidden.ndim != 1 or parent_hidden.shape != pending.hidden.shape[1:]:
                raise ValueError("final-q parent hidden has the wrong shape")
            pending.final_parent_inclusive = True
            pending.final_parent_replace = replace_parent
            pending.final_parent_split = split_parent
            pending.final_parent_hidden = parent_hidden.clone()
            if not split_parent:
                pending.final_inclusive_hidden = torch.empty_like(
                    graph.q1_block_stage_capture(stage, width)[4]
                )
                pending.keepalive += (pending.final_inclusive_hidden,)
            pending.keepalive += (pending.final_parent_hidden,)

    @torch.inference_mode()
    def queue_q1_block_stage2(self, pending: PendingQ1BlockPrefix) -> None:
        """Queue the middle block loop; stage 1 may be from an earlier cycle."""
        if pending.stage2_queued:
            raise RuntimeError("q1 block continuation stage was already queued")
        graph = self.runner.decode_cuda_graph_runner
        stream = graph.q1_block_stream
        with torch.cuda.stream(stream):
            pending.stage2_started = torch.cuda.Event(enable_timing=True)
            pending.stage2_done = torch.cuda.Event(enable_timing=True)
            pending.stage2_started.record(stream)
            for stage, positions, mask, req_pool_idx, cache_locs in (
                pending.stage2_input, *pending.middle_inputs
            ):
                if stage == pending.root_resume_stage:
                    if pending.root_resume_hidden is None:
                        raise RuntimeError("reused root has no resume hidden")
                    pending.hidden[0].copy_(pending.root_resume_hidden)
                prefix = pending.records[stage - 1][1]
                if os.environ.get("LOOPAHEAD_Q1_BLOCK_FULL_SEQ_LEN") == "1":
                    prefix += cache_locs.numel()
                if stage in pending.root_reused_stages:
                    suffix_state, _ = graph.execute_q1_block_stage(
                        stage, pending.hidden[1:], positions, mask,
                        req_pool_idx, prefix, cache_locs, suffix=True,
                    )
                    pending.hidden[1:].copy_(suffix_state)
                else:
                    pending.hidden, _ = graph.execute_q1_block_stage(
                        stage, pending.hidden, positions, mask, req_pool_idx,
                        prefix, cache_locs,
                    )
            pending.stage2_done.record(stream)
        pending.stage2_queued = True

    def queue_q1_block_final(
        self,
        pending: PendingQ1BlockPrefix,
        parent_kv_ready: torch.cuda.Event | None = None,
    ) -> None:
        """Queue final block loop after the parent's final-depth KV is ready."""
        if not pending.stage2_queued or pending.stage3_queued:
            raise RuntimeError("q1 block final stage must follow stage 2 once")
        if pending.stage3_input is None:
            raise RuntimeError("q1 block final stage inputs were not prepared")
        graph = self.runner.decode_cuda_graph_runner
        parallel_tail = (
            os.environ.get("LOOPAHEAD_Q1_BLOCK_STAGGERED") == "1"
            and os.environ.get("LOOPAHEAD_Q1_BLOCK_PARALLEL_TAIL") == "1"
            and not pending.final_parent_inclusive
            and pending.stage2_queued
            and hasattr(graph, "q1_block_tail_stage_variants")
        )
        pending.parallel_tail = parallel_tail
        if parallel_tail:
            if not hasattr(graph, "q1_block_tail_stream"):
                graph.q1_block_tail_stream = torch.cuda.Stream(
                    device=self.runner.device
                )
            stream = graph.q1_block_tail_stream
        else:
            stream = graph.q1_block_stream
        if pending.final_parent_inclusive:
            # The parent hidden snapshot was copied on the ordinary stream.
            # Wait for that copy, not for the ordinary final-q recurrent graph.
            parent_hidden_ready = torch.cuda.Event()
            parent_hidden_ready.record(torch.cuda.current_stream(self.runner.device))
            stream.wait_event(parent_hidden_ready)
            if pending.final_parent_split:
                if pending.final_parent_input is None or pending.final_parent_hidden is None:
                    raise RuntimeError("split final-q parent inputs are missing")
                if os.environ.get("LOOPAHEAD_Q1_BLOCK_FINAL_PARENT_SPLIT_SERIAL") == "1":
                    parent_stream = stream
                else:
                    if not hasattr(graph, "q1_block_parent_stream"):
                        graph.q1_block_parent_stream = torch.cuda.Stream(
                            device=self.runner.device
                        )
                    parent_stream = graph.q1_block_parent_stream
                    parent_stream.wait_event(parent_hidden_ready)
                pending.final_parent_started = torch.cuda.Event(enable_timing=True)
                pending.final_parent_done = torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(parent_stream):
                    pending.final_parent_started.record(parent_stream)
                    parent_stage, parent_positions, parent_mask, parent_req, parent_cache = (
                        pending.final_parent_input
                    )
                    parent_prefix = pending.records[parent_stage - 1][1] - 1
                    if os.environ.get("LOOPAHEAD_Q1_BLOCK_FULL_SEQ_LEN") == "1":
                        parent_prefix += 1
                    parent_state, parent_logits = graph.execute_q1_block_stage(
                        parent_stage, pending.final_parent_hidden.unsqueeze(0),
                        parent_positions, parent_mask, parent_req,
                        parent_prefix,
                        parent_cache,
                    )
                    if pending.final_parent_state_slot is not None:
                        graph.recurrent_hidden_bank[
                            pending.final_parent_state_slot
                        ].copy_(parent_state[0])
                    pending.final_parent_logits = parent_logits
                    pending.final_parent_done.record(parent_stream)
                stream.wait_event(pending.final_parent_done)
        with torch.cuda.stream(stream):
            if parallel_tail and pending.stage2_done is not None:
                # The shadow-prefix stages run on q1_block_stream. The
                # independent tail graph has private inputs/attention buffers,
                # but must consume their completed hidden rows.
                stream.wait_event(pending.stage2_done)
            if parent_kv_ready is not None and not pending.final_parent_inclusive:
                # Final depth attends the parent lane's just-computed KV, but
                # not its post-head logits. Wait for the KV-producing recurrent
                # graph only, allowing block stage 3 to overlap the post graph.
                stream.wait_event(parent_kv_ready)
            pending.stage3_started = torch.cuda.Event(enable_timing=True)
            pending.stage3_started.record(stream)
            stage, positions, mask, req_pool_idx, cache_locs = pending.stage3_input
            final_hidden = pending.hidden
            if pending.final_parent_inclusive and not pending.final_parent_split:
                if pending.final_parent_hidden is None or pending.final_inclusive_hidden is None:
                    raise RuntimeError("parent-inclusive final-q buffers are missing")
                final_hidden = pending.final_inclusive_hidden
                final_hidden[0].copy_(pending.final_parent_hidden)
                final_hidden[1:].copy_(pending.hidden)
            prefix = (
                pending.records[stage - 1][1]
                + graph.q1_block_stage_capture(
                    stage, final_hidden.shape[0]
                )[4].shape[0]
                if os.environ.get("LOOPAHEAD_Q1_BLOCK_FULL_SEQ_LEN") == "1"
                else pending.records[stage - 1][1]
            )
            final_state, final_logits = graph.execute_q1_block_stage(
                stage, final_hidden, positions, mask, req_pool_idx, prefix,
                cache_locs, tail_replica=parallel_tail,
            )
            if pending.final_parent_inclusive and not pending.final_parent_split:
                if pending.final_parent_state_slot is not None:
                    graph.recurrent_hidden_bank[
                        pending.final_parent_state_slot
                    ].copy_(final_state[0])
                pending.final_parent_logits = final_logits[:1]
                pending.hidden = final_state[1:]
            else:
                pending.hidden = final_state
            pending.final_logits = (
                final_logits[1:]
                if pending.final_parent_inclusive and not pending.final_parent_split
                else final_logits
            )
            pending.done.record(stream)
        pending.stage3_queued = True

    @torch.inference_mode()
    def continue_q1_block_prefix(
        self,
        pending: PendingQ1BlockPrefix,
        parent_kv_ready: torch.cuda.Event | None = None,
    ) -> None:
        """Legacy same-cycle queueing of the middle and final block loops."""
        self.queue_q1_block_stage2(pending)
        self.queue_q1_block_final(pending, parent_kv_ready)

    @torch.inference_mode()
    def diagnose_q1_block_stage1_kv(
        self,
        lane: PipelineLane,
        pending: PendingQ1BlockPrefix,
        reference_trace: dict[str, object] | tuple[Tensor, ...] | None = None,
    ) -> None:
        """Compare the shared root mapping and, when enabled, q2 layer traces."""
        if self._q1_block_kv_diag_logged:
            return
        prefix = pending.records[0][1] - 1
        child = self.branch_manager.get_or_create_cursors(
            "core", [1], [lane.branch], [lane.parent_branch]
        )[0]
        mapping = self.runner.req_to_token_pool.req_to_token
        normal_slot = child.owned_kv_slots[-1] if child.owned_kv_slots else None
        mapped_slot = int(mapping[child.req_pool_idx, prefix].item())
        reused = (
            normal_slot == pending.stage1_root_slot
            and mapped_slot == pending.stage1_root_slot
        )
        logger.info(
            "q1 block stage1 root KV reuse lane_branch=%s prefix=%s "
            "ordinary_slot=%s block_slot=%s mapping_slot=%s reused=%s",
            lane.branch, prefix, normal_slot, pending.stage1_root_slot,
            mapped_slot, reused,
        )
        if not reused:
            raise RuntimeError("q1 block stage-1 root KV alias was lost")

        # Compare row 0 of block stage 2 against the ordinary graph captured
        # at the same recurrent stage. Stage-1's root-KV reuse is a separate
        # invariant and does not make a stage-1 hidden trace a valid reference.
        if isinstance(reference_trace, dict):
            reference_layers = reference_trace.get("layer_trace")
            graph = self.runner.decode_cuda_graph_runner
            if getattr(graph, "q1_layer_trace_enabled", False):
                if reference_layers is None:
                    raise RuntimeError(
                        "q1 q2-root ordinary-path reference has no layer trace"
                    )
                width = len(pending.records[1][2]) if len(pending.records) > 1 else 0
                trace = graph.q1_layer_trace_block.get((2, width, False, False))
                if trace is None:
                    logger.warning(
                        "q1 layer trace missing block stage2 graph width=%s", width
                    )
                else:
                    self._assert_q1_q2_root_inputs_match(
                        reference_trace, pending
                    )
                    self._compare_q1_root_layer_traces(
                        reference_layers,
                        {name: value[:, 0] for name, value in trace.items()},
                        int(reference_trace["normal_slot"]),
                        int(pending.records[1][2][0]),
                    )
                    if os.environ.get("LOOPAHEAD_Q1_ATTN_REPLAY") == "1":
                        self._replay_q1_root_attention(
                            reference_trace, pending,
                            {name: value[:, 0] for name, value in trace.items()},
                        )
        elif getattr(
            self.runner.decode_cuda_graph_runner, "q1_layer_trace_enabled", False
        ):
            raise RuntimeError(
                "q1 q2-root layer trace has no ordinary-path reference metadata"
            )
        self._q1_block_kv_diag_logged = True

    def _assert_q1_q2_root_inputs_match(
        self,
        reference: dict[str, object],
        pending: PendingQ1BlockPrefix,
    ) -> None:
        """Refuse layer comparisons unless ordinary and block q2 roots align."""
        graph = self.runner.decode_cuda_graph_runner
        normal_hidden = reference.get("parent_hidden")
        normal_kv_slots = reference.get("parent_kv_slots")
        expected_normal_kv_slots = reference.get("expected_parent_kv_slots")
        if not isinstance(normal_hidden, Tensor) or not isinstance(
            normal_kv_slots, Tensor
        ) or not isinstance(expected_normal_kv_slots, Tensor):
            raise RuntimeError("q1 q2-root reference lacks hidden/KV snapshots")
        if pending.block_stage1_hidden is None:
            raise RuntimeError("q1 q2-root block reference lacks its parent hidden")

        stage, positions, _mask, block_req_pool_idx, _cache_locs = pending.stage2_input
        if stage != 2:
            raise RuntimeError(f"q1 q2-root block stage is {stage}, expected 2")
        block_position = int(positions[0].item())
        block_token = int(pending.tree.tokens[0])
        block_parent_hidden = pending.block_stage1_hidden
        block_parent_kv_slots = graph.model_runner.req_to_token_pool.req_to_token[
            block_req_pool_idx, :block_position
        ].clone()

        normal_token = int(reference["input_token"])
        normal_expected_token = int(reference["expected_input_token"])
        normal_position = int(reference["position"])
        normal_expected_position = int(reference["expected_position"])
        normal_state_slot = int(reference["state_slot"])
        normal_req_pool_idx = int(reference["parent_req_pool_idx"])
        normal_actual_req_pool_idx = int(reference["actual_req_pool_idx"])
        normal_batch_size = int(reference["batch_size"])
        normal_kv_source_req_pool_idx = int(
            reference["parent_kv_source_req_pool_idx"]
        )
        normal_parent_kv_slots = normal_kv_slots.to(
            device=self.runner.device, dtype=torch.int64
        )
        expected_normal_parent_kv_slots = expected_normal_kv_slots.to(
            device=self.runner.device, dtype=torch.int64
        )
        block_parent_kv_slots = block_parent_kv_slots.to(
            device=self.runner.device, dtype=torch.int64
        )

        hidden_error = float(
            (normal_hidden.float() - block_parent_hidden.float()).abs().max().item()
        )
        hidden_equal = torch.equal(normal_hidden, block_parent_hidden)
        normal_map = tuple(int(slot) for slot in normal_parent_kv_slots.tolist())
        block_map = tuple(int(slot) for slot in block_parent_kv_slots.tolist())
        expected_normal_map = tuple(
            int(slot) for slot in expected_normal_parent_kv_slots.tolist()
        )
        kv_map_equal = normal_map == block_map
        normal_map_copy_equal = normal_map == expected_normal_map
        first_kv_map_difference = next(
            (
                index for index, (normal_slot, block_slot)
                in enumerate(zip(normal_map, block_map))
                if normal_slot != block_slot
            ),
            min(len(normal_map), len(block_map))
            if len(normal_map) != len(block_map) else None,
        )
        kv_payload_max_abs = float("inf")
        kv_payload_equal = False
        first_kv_payload_difference = None
        if len(normal_map) == len(block_map):
            # The ordinary and shadow requests own different request-pool rows,
            # so their physical slot IDs may differ. Compare actual cached
            # K/V values at each logical prefix position before treating them
            # as the same attention input.
            torch.cuda.synchronize(self.runner.device)
            pool = self.runner.token_to_kv_pool
            per_layer_errors = []
            kv_payload_equal = True
            for layer_index, attention in enumerate(
                self.runner.model.attention_layers["recurrent"]
            ):
                key_buffer, value_buffer = pool.get_kv_buffer(attention.layer_id)
                normal_keys = key_buffer.index_select(0, normal_parent_kv_slots)
                block_keys = key_buffer.index_select(0, block_parent_kv_slots)
                normal_values = value_buffer.index_select(0, normal_parent_kv_slots)
                block_values = value_buffer.index_select(0, block_parent_kv_slots)
                key_error = float(
                    (normal_keys.float() - block_keys.float()).abs().max().item()
                )
                value_error = float(
                    (normal_values.float() - block_values.float()).abs().max().item()
                )
                per_layer_errors.append((key_error, value_error))
                if not torch.equal(normal_keys, block_keys) or not torch.equal(
                    normal_values, block_values
                ):
                    kv_payload_equal = False
                    if first_kv_payload_difference is None:
                        first_kv_payload_difference = layer_index
            kv_payload_max_abs = max(
                (error for pair in per_layer_errors for error in pair),
                default=0.0,
            )
        token_equal = normal_token == block_token
        position_equal = normal_position == block_position
        expected_metadata_equal = (
            normal_token == normal_expected_token
            and normal_position == normal_expected_position
        )
        req_pool_equal = normal_req_pool_idx == normal_actual_req_pool_idx
        state_slot_equal = normal_state_slot == pending.root_state_slot
        identity_matches = all((
            token_equal,
            position_equal,
            expected_metadata_equal,
            req_pool_equal,
            state_slot_equal,
            hidden_equal,
            normal_map_copy_equal,
            len(normal_map) == len(block_map),
            kv_payload_equal,
        ))

        logger.info(
            "q1 q2-root input identity normal(token=%s expected_token=%s "
            "position=%s expected_position=%s state_slot=%s req_pool=%s "
            "actual_req_pool=%s batch_size=%s out_slot=%s "
            "parent_kv_source_req_pool=%s "
            "expected_parent_kv_slots=%s effective_parent_kv_slots=%s) "
            "block(token=%s position=%s "
            "state_slot=%s req_pool=%s batch_width=%s out_slot=%s "
            "parent_kv_slots=%s) "
            "matches(token=%s position=%s expected_metadata=%s req_pool=%s state_slot=%s "
            "parent_hidden=%s parent_hidden_max_abs=%.9g normal_lazy_map_copy=%s "
            "parent_kv_physical_map=%s first_physical_map_difference=%s "
            "parent_kv_payload=%s parent_kv_payload_max_abs=%.9g "
            "first_payload_difference_layer=%s)",
            normal_token, normal_expected_token, normal_position,
            normal_expected_position, normal_state_slot, normal_req_pool_idx,
            normal_actual_req_pool_idx, normal_batch_size,
            reference["normal_slot"],
            normal_kv_source_req_pool_idx, expected_normal_map, normal_map,
            block_token, block_position, pending.root_state_slot,
            block_req_pool_idx, len(pending.records[1][2]),
            pending.records[1][2][0], block_map,
            token_equal, position_equal, expected_metadata_equal, req_pool_equal,
            state_slot_equal, hidden_equal, hidden_error, normal_map_copy_equal,
            kv_map_equal,
            first_kv_map_difference, kv_payload_equal, kv_payload_max_abs,
            first_kv_payload_difference,
        )
        if not identity_matches:
            raise RuntimeError(
                "q1 q2-root ordinary/block inputs differ; refusing layerwise "
                "comparison until token, position, parent hidden, and parent "
                "KV payloads are aligned"
            )

    @torch.inference_mode()
    def _replay_q1_root_attention(
        self,
        reference: dict[str, object],
        pending: PendingQ1BlockPrefix,
        block_trace: dict[str, Tensor],
    ) -> None:
        """Isolate decode split arithmetic on the first aligned attention row.

        This deliberately runs outside the captured graphs and synchronizes.
        It uses the exact saved Q and the actual prefix/current KV payload,
        testing both physical maps at several fixed split counts.
        """
        from sglang.srt.layers.attention.triton_ops.decode_attention import (
            decode_attention_fwd,
        )

        graph = self.runner.decode_cuda_graph_runner
        normal_trace = reference["layer_trace"]
        if not isinstance(normal_trace, dict):
            raise RuntimeError("attention replay needs a layer trace")
        block_width = len(pending.records[1][2])
        block_backend = graph.q1_block_stage_capture(
            pending.stage2_input[0], block_width
        )[3]
        normal_splits = reference.get("normal_kv_splits")
        block_splits = int(block_backend.cuda_graph_num_kv_splits[0].item())
        normal_slots = torch.cat((
            reference["parent_kv_slots"].to(device=self.runner.device, dtype=torch.int64),
            torch.tensor([reference["normal_slot"]], device=self.runner.device, dtype=torch.int64),
        ))
        block_slots = torch.cat((
            self.runner.req_to_token_pool.req_to_token[
                pending.stage2_input[3], :int(pending.stage2_input[1][0].item())
            ].to(torch.int64),
            torch.tensor([pending.records[1][2][0]], device=self.runner.device, dtype=torch.int64),
        ))
        layer = self.runner.model.attention_layers["recurrent"][0]
        if layer.k_scale is not None or layer.v_scale is not None:
            raise RuntimeError("q1 attention replay currently requires unscaled Ouro KV")
        key_buffer, value_buffer = self.runner.token_to_kv_pool.get_kv_buffer(layer.layer_id)
        head_count, head_dim = layer.tp_q_head_num, layer.qk_head_dim
        max_splits = max(4, int(normal_splits or 1), block_splits)

        def run(q_flat: Tensor, slots: Tensor, splits: int) -> Tensor:
            q = q_flat.reshape(1, head_count, head_dim).contiguous()
            out = torch.empty((1, head_count, layer.v_head_dim), dtype=q.dtype, device=q.device)
            logits = torch.empty(
                (1, head_count, max_splits, layer.v_head_dim),
                dtype=torch.float32, device=q.device,
            )
            lse = torch.empty((1, head_count, max_splits), dtype=torch.float32, device=q.device)
            indptr = torch.tensor([0, slots.numel()], dtype=torch.int32, device=q.device)
            count = torch.tensor([splits], dtype=torch.int32, device=q.device)
            decode_attention_fwd(
                q, key_buffer, value_buffer, out, indptr, slots,
                logits, lse, count, max_splits, layer.scaling, 1.0, 1.0,
                has_mla=False, use_pdl=False,
            )
            return out.flatten()

        normal_q, block_q = normal_trace["q"][0], block_trace["q"][0]
        normal_recorded = normal_trace["attention_output"][0].flatten()
        block_recorded = block_trace["attention_output"][0].flatten()
        logger.info(
            "q1 attention replay root prefix=%d normal_graph_split=%s "
            "block_graph_split=%d q_equal=%s slots_equal=%s",
            normal_slots.numel() - 1, normal_splits, block_splits,
            torch.equal(normal_q, block_q), torch.equal(normal_slots, block_slots),
        )
        for splits in sorted({1, 2, 4, int(normal_splits or 1), block_splits}):
            normal_out = run(normal_q, normal_slots, splits)
            block_out = run(block_q, block_slots, splits)
            logger.info(
                "q1 attention replay splits=%d cross_max_abs=%.9g "
                "normal_vs_graph=%.9g block_vs_graph=%.9g "
                "normal_bit_equal=%s block_bit_equal=%s",
                splits,
                float((normal_out.float() - block_out.float()).abs().max().item()),
                float((normal_out.float() - normal_recorded.float()).abs().max().item()),
                float((block_out.float() - block_recorded.float()).abs().max().item()),
                torch.equal(normal_out, normal_recorded),
                torch.equal(block_out, block_recorded),
            )

    def _compare_q1_root_layer_traces(
        self,
        reference: dict[str, Tensor],
        block: dict[str, Tensor],
        normal_slot: int,
        block_slot: int,
    ) -> None:
        """Report the first layerwise Q/K/V/hidden divergence and KV write error."""
        fields = (
            "block_input", "attention_input", "qkv_pre_rope", "q", "k", "v",
            "attention_output", "block_output",
        )
        maxima: dict[str, list[float]] = {}
        for name in fields:
            if name not in reference or name not in block:
                continue
            left, right = reference[name], block[name]
            if left.shape != right.shape:
                logger.warning(
                    "q1 layer trace shape mismatch field=%s normal=%s block=%s",
                    name, tuple(left.shape), tuple(right.shape),
                )
                continue
            error = (left.float() - right.float()).abs().reshape(left.shape[0], -1)
            maxima[name] = error.amax(dim=1).cpu().tolist()

        layer_count = min(
            (len(values) for values in maxima.values()), default=0
        )
        first_difference = None
        for layer_index in range(layer_count):
            if any(maxima[name][layer_index] != 0.0 for name in maxima):
                first_difference = layer_index
                break
        logger.info(
            "q1 layer trace aligned q2-root slots normal=%s block=%s "
            "first_difference=%s",
            normal_slot, block_slot, first_difference,
        )
        if first_difference is not None:
            for name in fields:
                if name not in maxima or maxima[name][first_difference] == 0.0:
                    continue
                normal_value = reference[name][first_difference].reshape(-1)
                block_value = block[name][first_difference].reshape(-1)
                absolute_error = (normal_value.float() - block_value.float()).abs()
                element = int(absolute_error.argmax().item())
                logger.info(
                    "q1 layer trace first tensor difference layer=%d field=%s "
                    "element=%d normal=%.9g block=%.9g max_abs=%.9g",
                    first_difference, name, element,
                    float(normal_value[element].item()),
                    float(block_value[element].item()),
                    float(absolute_error[element].item()),
                )
                break
        for layer_index in range(layer_count):
            errors = " ".join(
                f"{name}={values[layer_index]:.6g}"
                for name, values in maxima.items()
            )
            logger.info("q1 layer trace layer=%d max_abs %s", layer_index, errors)

        # Compare the actual cache payloads after graph execution, not merely
        # the pre-store K/V arguments observed at RadixAttention.forward().
        pool = self.runner.token_to_kv_pool
        layers = self.runner.model.attention_layers["recurrent"]
        kv_errors: list[tuple[float, float, float, float, float, float]] = []
        try:
            for layer_index, attention in enumerate(layers):
                key_buffer, value_buffer = pool.get_kv_buffer(attention.layer_id)
                normal_expected_k = reference["k"][layer_index].reshape(-1)
                normal_expected_v = reference["v"][layer_index].reshape(-1)
                block_expected_k = block["k"][layer_index].reshape(-1)
                block_expected_v = block["v"][layer_index].reshape(-1)
                normal_k = key_buffer[normal_slot].reshape(-1).to(normal_expected_k.dtype)
                normal_v = value_buffer[normal_slot].reshape(-1).to(normal_expected_v.dtype)
                block_k = key_buffer[block_slot].reshape(-1).to(block_expected_k.dtype)
                block_v = value_buffer[block_slot].reshape(-1).to(block_expected_v.dtype)
                if (
                    normal_k.numel() != normal_expected_k.numel()
                    or normal_v.numel() != normal_expected_v.numel()
                    or block_k.numel() != block_expected_k.numel()
                    or block_v.numel() != block_expected_v.numel()
                ):
                    raise ValueError("KV cache row shape differs from traced K/V")
                kv_errors.append((
                    (normal_k.float() - normal_expected_k.float()).abs().max().item(),
                    (normal_v.float() - normal_expected_v.float()).abs().max().item(),
                    (block_k.float() - block_expected_k.float()).abs().max().item(),
                    (block_v.float() - block_expected_v.float()).abs().max().item(),
                    (normal_k.float() - block_k.float()).abs().max().item(),
                    (normal_v.float() - block_v.float()).abs().max().item(),
                ))
            logger.info(
                "q1 layer trace stored KV max_abs per_layer="
                "(normalK-write,normalV-write,blockK-write,blockV-write,K-cross,V-cross) %s",
                [tuple(round(value, 7) for value in pair) for pair in kv_errors],
            )
        except (AttributeError, IndexError, RuntimeError, ValueError) as exc:
            logger.warning("q1 layer trace could not read stored KV payloads: %s", exc)

    @torch.inference_mode()
    def discard_q1_block_prefix(self, pending: PendingQ1BlockPrefix) -> None:
        """Release an unselected shadow block after its GPU stream finishes."""
        (
            pending.done if pending.stage3_queued else
            pending.stage2_done if pending.stage2_queued else
            pending.stage1_done
        ).synchronize()
        graph = self.runner.decode_cuda_graph_runner
        for cursor, _, slots, _ in pending.records:
            graph.release_decode_slots(slots)
            cursor.owned_kv_slots.clear()

    @torch.inference_mode()
    def _try_merge_raven_block_final_tail(self, lane, block, pending) -> bool:
        """Share remaining block roles with a bounded, final-gated live tail.

        Prefix and catch-up finish on their original streams. The combined
        causal graph owns its outputs/KV independently of ordinary DECODE.
        Only disjoint, quarantined KV ownership is created here; the existing
        final-token/context/role-KV transaction publishes rows in parent order.
        """
        if os.environ.get('LOOPAHEAD_RAVEN_BLOCK_MERGED_FINAL_TAIL', '0') != '1':
            return False
        if (pending.fused_final_post_stage is not None
                or pending.continuation_done is not None
                or getattr(self, '_raven_private_controller', None) is not None
                or os.environ.get('LOOPAHEAD_RAVEN_Q1_BLOCK_TAIL_OVERLAP', '0') == '1'):
            return False
        graph = self.runner.decode_cuda_graph_runner
        maximum = int(os.environ.get('LOOPAHEAD_RAVEN_BLOCK_MERGED_TAIL_MAX', '2'))
        if maximum < 1:
            raise ValueError('merged Raven tail budget must be positive')
        # q2 progress/birth must already have run through the ordinary path.
        intermediate = self.endpoint_stages[1:-1]
        candidates = eligible_tail(pending.continuation_lanes, block_lane=lane,
            nodes=block.nodes, stages=self.stages, stop=pending.root_stage,
            q2_depth=max(intermediate, default=0), maximum=maximum)
        suffix_width = len(pending.tokens)
        # Every used width must exist; no padded verification rows.
        while candidates and ('core', 0, suffix_width + len(candidates)) not in graph.raven_q1_role_graphs:
            candidates = candidates[:-1]
        if not candidates:
            return False
        prefixes = {(role, stage): branch for role, stage, branch, shadow, prefix, reserved, _ in pending.records
                    if branch is not None and shadow is not None
                    and prefix + len(reserved) == self.prefill_len + candidates[0].index}
        if not self._queue_raven_block_continuation_chain(lane, pending, candidates,
                prefix_branch_override=candidates[0].parent_branch,
                prefix_branches_by_role_stage=prefixes,
                target_stage=pending.root_stage):
            return False
        partial_done = pending.continuation_done
        if partial_done is None:
            raise RuntimeError('merged Raven tail omitted catch-up fence')
        current = torch.cuda.current_stream(self.runner.device)
        current.wait_event(partial_done)
        tokens = pending.tokens + tuple(item.token for item in candidates)
        total_width = len(tokens)
        tree = DraftTree.from_chain(tokens)
        ids = torch.tensor(tokens, dtype=graph.input_ids.dtype, device=self.runner.device)
        # Fresh metadata mappings are prepared on the normal stream. Partial
        # outputs remain private until the combined stream passes the fence.
        plan = []
        for stage in range(pending.root_stage, self.stages):
            roles = [('core', stage)]
            if stage in self.endpoint_stages:
                roles.append(('post', stage))
            role_plan = []
            for role, role_stage in roles:
                shadow_branch = self._raven_block_shadow_id(lane.branch, role_stage)
                item = self._prepare_raven_q1_block_role(role, role_stage, lane.branch, shadow_branch, tree)
                shadow, prefix, reserved, positions, mask, cache_locs, markers = item
                # Register the complete reservation before any later operation
                # can fail, so the outer rollback can reclaim every slot.
                pending.records.append((role, role_stage, shadow_branch, shadow, prefix, reserved, 0))
                pending.shadow_branches.add(shadow_branch)
                self._stage_raven_block_shadow_slots(pending, shadow, prefix, reserved)
                block_slots, tail_prefix, tail_slots = split_final_slots(prefix, reserved, suffix_width)
                tail_branch = self._raven_block_shadow_id(candidates[0].branch, role_stage)
                tail_cursor = self.branch_manager.get_or_create_cursors(
                    role, [role_stage], [tail_branch], [lane.branch])[0]
                if tail_cursor.seq_len != prefix or tail_cursor.owned_kv_slots:
                    raise RuntimeError('merged tail shadow is not an empty matching prefix')
                mapping = self.runner.req_to_token_pool.req_to_token
                mapping[tail_cursor.req_pool_idx, :prefix + total_width].copy_(
                    mapping[shadow.req_pool_idx, :prefix + total_width])
                tail_cursor.pending_parent_req_pool_idx = None
                tail_cursor.seq_len = prefix + total_width
                tail_cursor.owned_kv_slots.extend(tail_slots)
                shadow.owned_kv_slots[:] = list(block_slots)
                pending.records[-1] = (role, role_stage, shadow_branch, shadow, prefix, block_slots, 0)
                pending.continuation_records.append((role, role_stage, tail_branch, tail_cursor,
                                                     tail_prefix, tail_slots, 0))
                pending.continuation_shadow_branches.add(tail_branch)
                pending.keepalive += (ids, positions, mask, cache_locs, markers)
                role_plan.append((role, role_stage, item))
            plan.append((stage, 0, ids, role_plan))
        tail_ready = torch.cuda.Event()
        tail_ready.record(current)
        pending.stream.wait_event(tail_ready)
        pending.stream.wait_event(partial_done)
        # These allocations were produced on the continuation stream. Keep
        # their storage alive across consumption on the block stream even
        # after the fields below are rebound to final outputs.
        partial_hidden = pending.continuation_hidden
        partial_injected = pending.continuation_injected
        if partial_hidden is None or partial_injected is None:
            raise RuntimeError('merged Raven tail omitted private catch-up states')
        pending.keepalive += (partial_hidden, partial_injected)
        work = PendingRavenQ1Block(lane_branch=lane.branch, parent_branch=lane.parent_branch,
            tokens=tokens, path_branches=(), progress=(),
            hidden_rows=[], injected_rows=[], root_stage=pending.root_stage,
            records=[], shadow_branches=set(), ready=tail_ready, done=pending.done,
            stream=pending.stream, keepalive=())
        with torch.cuda.stream(pending.stream):
            work.hidden_rows = pending.hidden_rows + list(partial_hidden.unbind(0))
            work.injected_rows = pending.injected_rows + list(partial_injected.unbind(0))
            logits = self._execute_raven_block_plan(work, plan)
            if logits is None:
                raise RuntimeError('merged Raven tail omitted final post')
            pending.merged_suffix_logits = logits[:suffix_width].clone()
            pending.continuation_logits = logits[suffix_width:].clone()
            pending.continuation_hidden = torch.stack(work.hidden_rows[suffix_width:])
            pending.continuation_injected = torch.stack(work.injected_rows[suffix_width:])
            pending.hidden_rows = work.hidden_rows[:suffix_width]
            pending.injected_rows = work.injected_rows[:suffix_width]
            pending.done.record(pending.stream)
        pending.keepalive += work.keepalive
        pending.continuation_done = pending.done
        pending.target_core_rows += work.target_core_rows
        pending.target_core_launches += work.target_core_launches
        pending.target_post_rows += work.target_post_rows
        pending.merged_tail_calls += 1
        pending.merged_tail_rows += len(candidates)
        pending.merged_tail_saved_launches += self.stages - pending.root_stage + 1
        return True

    @torch.inference_mode()
    def verify_raven_q1_block(
        self, lane: PipelineLane, block: VerifiedQ1Block,
        pending: PendingRavenQ1Block | None = None,
        *, root_prediction: int | None = None, commit: bool = True,
        continuation_reparent: Callable[[PipelineLane, int], bool] | None = None,
    ) -> Q1BlockVerification:
        """Finish a block whose suffix lanes were parked and verified in parallel.

        The ordinary wavefront's final logits for the anchor are authoritative.
        Every suffix lane is suspended when its q1 block is launched, then its
        remaining per-stage work is batched with the other lanes that still
        need that stage. This replaces in-flight lane work instead of replaying
        it a second time.
        """
        graph = self.runner.decode_cuda_graph_runner
        if not getattr(graph, "raven_q1_tree_parallel", False):
            raise ValueError("Raven block verification requires parallel q1 graphs")
        if lane.parent_branch is None or block.injected is None:
            raise ValueError("Raven block needs parent branch and injected state")
        width = len(block.nodes)
        if width < 2 or block.hidden.shape[0] != width or block.injected.shape[0] != width:
            raise ValueError("Raven block has inconsistent width/state")
        tokens = tuple(node.token for node in block.nodes)
        if root_prediction is None:
            raise ValueError("Raven block requires the ordinary root prediction")
        if pending is None:
            pending = self.launch_raven_q1_block_prefix(lane, block, (lane,))
        suffix_tokens = tokens[1:]
        suffix_width = len(suffix_tokens)
        if pending.lane_branch != lane.branch or pending.tokens != suffix_tokens:
            raise RuntimeError("Raven block prefix belongs to a different lane")

        # The root's final readout either rejects the q1 continuation or
        # licenses the suffix predictions below. In fused mode the root row
        # comes from the same causal graph as the suffix tail.
        matches = int(root_prediction) == suffix_tokens[0]
        accepted = 2 if matches else 1
        next_token = int(root_prediction) if not matches else 0
        predictions = [int(root_prediction)]
        try:
            if matches:
                if self._try_merge_raven_block_final_tail(lane, block, pending):
                    pending.done.synchronize()
                    logits = pending.merged_suffix_logits
                    if logits is None or not bool(torch.isfinite(logits).all().item()):
                        raise NonFiniteQ1Block('merged Raven suffix final logits are non-finite')
                    if (pending.continuation_logits is None
                            or not bool(torch.isfinite(pending.continuation_logits).all().item())):
                        raise NonFiniteQ1Block('merged Raven continuation final logits are non-finite')
                    suffix_predictions = tuple(map(int, logits.argmax(dim=-1).tolist()))
                elif pending.fused_final_post_stage is not None:
                    if pending.fused_final_done is None:
                        raise RuntimeError("Raven fused final has no completion event")
                    pending.fused_final_done.synchronize()
                    if pending.fused_final_logits is None or pending.fused_suffix_logits is None:
                        raise RuntimeError("Raven fused final logits were not retained")
                    if not bool(
                        torch.isfinite(pending.fused_final_logits).all().item()
                    ) or not bool(torch.isfinite(pending.fused_suffix_logits).all().item()):
                        raise NonFiniteQ1Block(
                            "Raven fused root final logits are non-finite"
                        )
                    suffix_predictions = tuple(
                        map(int, pending.fused_suffix_logits.argmax(dim=-1).tolist())
                    )
                else:
                    # Fallback: the root readout ran normally and the tail
                    # graph computes only the remaining suffix rows.
                    stream = pending.stream
                    root_ready = pending.root_ready
                    if root_ready is None:
                        root_ready = torch.cuda.Event()
                        root_ready.record(
                            torch.cuda.current_stream(self.runner.device)
                        )
                    stream.wait_event(root_ready)
                    tail_ready = torch.cuda.Event()
                    tail_plan = []
                    pending.block_role_events = {}
                    for stage in range(pending.root_stage, self.stages):
                        roles = [("core", stage)]
                        if stage in self.endpoint_stages:
                            roles.append(("post", stage))
                        for role, role_stage in roles:
                            tree = DraftTree.from_chain(suffix_tokens)
                            shadow_branch = self._raven_block_shadow_id(
                                lane.branch, role_stage
                            )
                            item = self._prepare_raven_q1_block_role(
                                role, role_stage, lane.branch, shadow_branch, tree
                            )
                            tail_plan.append((
                                role, role_stage, shadow_branch, 0, tree, item
                            ))
                            shadow, prefix, reserved, positions, mask, cache_locs, markers = item
                            pending.records.append(
                                (role, role_stage, shadow_branch, shadow, prefix,
                                 reserved, 0)
                            )
                            pending.shadow_branches.add(shadow_branch)
                            pending.keepalive += (
                                positions, mask, cache_locs, markers
                            )
                            self._stage_raven_block_shadow_slots(
                                pending, shadow, prefix, reserved
                            )
                            pending.block_role_events[(role, role_stage)] = (
                                torch.cuda.Event()
                            )
                    self._queue_raven_block_tail_overlap_if_safe(
                        lane, block, pending
                    )
                    tail_ready.record(
                        torch.cuda.current_stream(self.runner.device)
                    )
                    stream.wait_event(tail_ready)
                    if pending.overlap_anchor is not None:
                        stream.wait_event(pending.overlap_anchor)
                    logits = None
                    with torch.cuda.stream(stream):
                        ids = torch.tensor(
                            suffix_tokens, dtype=graph.input_ids.dtype,
                            device=self.runner.device,
                        )
                        if pending.overlap_anchor is not None:
                            pending.block_overlap_start = torch.cuda.Event(
                                enable_timing=True
                            )
                            pending.block_overlap_end = torch.cuda.Event(
                                enable_timing=True
                            )
                            pending.block_overlap_start.record(stream)
                        by_stage = []
                        for role, stage, _, active_start, _, item in tail_plan:
                            if not by_stage or by_stage[-1][0] != stage:
                                by_stage.append((stage, active_start, ids, []))
                            by_stage[-1][3].append((role, stage, item))
                        logits = self._execute_raven_block_plan(pending, by_stage)
                        if logits is None:
                            raise RuntimeError(
                                "Raven block tail omitted final post readout"
                            )
                        if pending.block_overlap_end is not None:
                            pending.block_overlap_end.record(stream)
                        pending.done.record(stream)
                    if pending.continuation_overlap_queued_early:
                        if not self._submit_raven_block_continuation_plan(pending):
                            pending.continuation_overlap_queued_early = False
                    pending.done.synchronize()
                    if not bool(torch.isfinite(logits).all().item()):
                        raise NonFiniteQ1Block(
                            "Raven block final logits are non-finite"
                        )
                    suffix_predictions = tuple(
                        map(int, logits.argmax(dim=-1).tolist())
                    )
                predictions.extend(suffix_predictions)
                for row in range(max(0, suffix_width - 1)):
                    if tokens[row + 2] != suffix_predictions[row]:
                        break
                    accepted += 1
                if accepted == width:
                    next_token = suffix_predictions[-1]
                else:
                    next_token = suffix_predictions[accepted - 2]
            if pending.fused_final_done is not None:
                pending.fused_final_done.synchronize()
            else:
                pending.done.synchronize()
            if pending.continuation_done is not None:
                pending.continuation_done.synchronize()
            self._record_raven_block_tail_overlap_seconds(pending)

            if not commit:
                self.discard_raven_q1_block_prefix(pending)
                return Q1BlockVerification(accepted, next_token, tuple(predictions))

            if (os.environ.get('LOOPAHEAD_RAVEN_BLOCK_TERMINAL_OUTPUT_ONLY', '0') == '1'
                    and getattr(self, 'max_new_tokens', None) is not None
                    and pending.merged_tail_calls and pending.continuation_logits is not None
                    and lane.index + accepted + len(pending.continuation_batch_lanes) >= self.max_new_tokens):
                tail_logits = pending.continuation_logits
                if not bool(torch.isfinite(tail_logits).all().item()):
                    raise NonFiniteQ1Block('terminal Raven tail logits are non-finite')
                tail_predictions = tuple(map(int, tail_logits.argmax(dim=-1).tolist()))
                receipt = terminal_tail_receipt(lane, block.nodes, accepted, next_token,
                    pending.continuation_batch_lanes, tail_predictions,
                    limit=self.max_new_tokens, prefill_len=self.prefill_len,
                    stages=self.stages, endpoints=self.endpoint_stages,
                    progress=pending.continuation_progress, records=pending.continuation_records)
                if receipt is not None:
                    # These predictions cover the request's entire remainder.
                    # No state/KV is published or represented as resumable;
                    # pipeline consumes final-authorized metadata then stops.
                    previous = lane
                    for candidate, prediction in receipt:
                        candidate.parent_branch = previous.branch
                        candidate.raven_block_tail_prediction = prediction
                        previous = candidate
                    pending.continuation_lanes_committed = len(receipt)
                    pending.refill_catchup = {'terminal_output_only': True,
                        'terminal_rows': len(receipt), 'kv_publication': False}
                    self.discard_raven_q1_block_prefix(pending)
                    return Q1BlockVerification(accepted, next_token, tuple(predictions), (
                        pending.target_core_rows, pending.target_core_launches,
                        pending.target_post_rows, pending.cached_kv_slot_reads,
                        pending.cached_kv_readback_batches), pending.refill_catchup)

            controller = getattr(self, "_raven_private_controller", None)
            if controller is not None:
                controller.before_block_kv_release(pending)
            mapping = self.runner.req_to_token_pool.req_to_token
            suffix_accepted = accepted - 1
            root_bases: dict[tuple[str, int], int] = {}
            cached_slots = {}
            bulk_kv = os.environ.get("LOOPAHEAD_RAVEN_BLOCK_BULK_KV", "0") == "1"
            map_rows, map_positions, map_slots = [], [], []
            if bulk_kv:
                cached_keys = []
                cached_cursors = []
                cached_positions = []
                for role, role_stage, _, _, _, _, active_start in pending.records:
                    if not min(suffix_accepted, active_start):
                        continue
                    child = self.branch_manager.get_or_create_cursors(
                        role, [role_stage], [lane.branch], [lane.parent_branch]
                    )[0]
                    fused_root_post = (
                        pending.fused_final_post_stage == role_stage and role == "post"
                    )
                    base = child.seq_len if fused_root_post else child.seq_len - 1
                    for offset in range(min(suffix_accepted, active_start)):
                        source_branch = pending.path_branches[offset + 1]
                        if source_branch is None:
                            raise RuntimeError("Raven cached block row lost its source lane")
                        source = self.branch_manager.get_or_create_cursors(
                            role, [role_stage], [source_branch],
                            [pending.path_branches[offset]],
                        )[0]
                        cached_keys.append((role, role_stage, offset))
                        cached_cursors.append(source)
                        cached_positions.append(base + offset + 1)
                slots = _gather_owned_kv_slots(mapping, cached_cursors, cached_positions)
                cached_slots = dict(zip(cached_keys, zip(cached_cursors, slots), strict=True))
                pending.cached_kv_slot_reads += len(slots)
                pending.cached_kv_readback_batches += bool(slots)
            for role, role_stage, shadow_branch, shadow, prefix, reserved, active_start in pending.records:
                child = self.branch_manager.get_or_create_cursors(
                    role, [role_stage], [lane.branch], [lane.parent_branch]
                )[0]
                # BranchManager may detach and reclaim a sole inactive parent
                # after this lane becomes the live wavefront. lane.parent_branch
                # remains an ancestry ID, but its cursor is no longer guaranteed
                # to exist. The selected root has already advanced exactly one
                # token on each role timeline, so recover the prefix length from
                # its live cursor rather than resolving the stale parent ID.
                fused_root_post = (
                    pending.fused_final_post_stage is not None
                    and role == "post"
                    and role_stage == pending.fused_final_post_stage
                )
                base = child.seq_len if fused_root_post else child.seq_len - 1
                if base < 0:
                    raise RuntimeError(
                        f"Raven block {role}-{role_stage} root cursor is empty"
                    )
                root_bases[(role, role_stage)] = base
                transferred: set[int] = set()
                if fused_root_post:
                    if shadow is None or not reserved:
                        raise RuntimeError("Raven fused final post has no root KV slot")
                    root_slot = reserved[0]
                    if bulk_kv:
                        map_rows.append(child.req_pool_idx)
                        map_positions.append(base)
                        map_slots.append(root_slot)
                    else:
                        mapping[child.req_pool_idx, base].fill_(root_slot)
                    try:
                        shadow.owned_kv_slots.remove(root_slot)
                    except ValueError as error:
                        raise RuntimeError(
                            "Raven fused root post KV ownership could not be transferred"
                        ) from error
                    child.owned_kv_slots.append(root_slot)
                    transferred.add(root_slot)
                for suffix_offset in range(suffix_accepted):
                    position = base + suffix_offset + 1
                    if suffix_offset < active_start:
                        if cached_slots:
                            source, slot = cached_slots[(role, role_stage, suffix_offset)]
                        else:
                            source_branch = pending.path_branches[suffix_offset + 1]
                            if source_branch is None:
                                raise RuntimeError("Raven cached block row lost its source lane")
                            source = self.branch_manager.get_or_create_cursors(
                                role, [role_stage], [source_branch],
                                [pending.path_branches[suffix_offset]],
                            )[0]
                            slot = int(mapping[source.req_pool_idx, position].item())
                            pending.cached_kv_slot_reads += 1
                            pending.cached_kv_readback_batches += 1
                        try:
                            source.owned_kv_slots.remove(slot)
                        except ValueError as error:
                            raise RuntimeError(
                                "Raven cached block KV ownership could not be transferred"
                            ) from error
                    else:
                        if shadow is None:
                            raise RuntimeError("Raven block target row has no shadow cursor")
                        slot_index = (
                            suffix_offset - active_start + int(fused_root_post)
                        )
                        slot = reserved[slot_index]
                        try:
                            shadow.owned_kv_slots.remove(slot)
                        except ValueError as error:
                            raise RuntimeError(
                                "Raven target block KV ownership could not be transferred"
                            ) from error
                    child.owned_kv_slots.append(slot)
                    transferred.add(slot)
                    if bulk_kv:
                        map_rows.append(child.req_pool_idx)
                        map_positions.append(position)
                        map_slots.append(slot)
                    else:
                        mapping[child.req_pool_idx, position].fill_(slot)
                child.seq_len = base + accepted
                if shadow is not None:
                    shadow.owned_kv_slots.clear()
                graph.release_decode_slots(slot for slot in reserved if slot not in transferred)
            if bulk_kv:
                _scatter_kv_slots(mapping, map_rows, map_positions, map_slots)
            # q1 already wrote all candidate path KV. Retain only the prefix
            # that passed the final model, across pre/core/post timelines.
            for role, stage in (
                ("pre", 0),
                *(("core", i) for i in range(self.endpoint_stages[0] + 1)),
                ("post", self.endpoint_stages[0]),
            ):
                child = self.branch_manager.get_or_create_cursors(
                    role, [stage], [lane.branch], [lane.parent_branch]
                )[0]
                base = root_bases.get((role, stage), child.seq_len - 1)
                rejected = {
                    slot
                    for node in block.nodes[accepted:]
                    for node_role, node_stage, slot in node.role_kv_slots
                    if (node_role, node_stage) == (role, stage)
                }
                if rejected:
                    child.owned_kv_slots[:] = [
                        slot for slot in child.owned_kv_slots if slot not in rejected
                    ]
                    graph.release_decode_slots(rejected)
                child.seq_len = base + accepted

            # A full block may already have an ordinary successor in flight.
            # Its speculative tail is publishable only if the final block
            # token is exactly that lane's input and its complete context is
            # the committed prefix. The callback reuses Raven's role-wise KV
            # cursor check/reparent path; failure leaves ordinary fallback
            # state untouched.
            continuation = pending.continuation_lane
            debug_tail = os.environ.get("LOOPAHEAD_RAVEN_Q1_BLOCK_TAIL_DEBUG") == "1"
            if debug_tail:
                expected_tail_context = (
                    lane.context + tuple(tokens[1:]) + (next_token,)
                )
                candidate_context = (
                    () if continuation is None else continuation.context
                )
                first_context_diff = next((
                    i for i, (expected, actual) in enumerate(
                        zip(expected_tail_context, candidate_context)
                    ) if expected != actual
                ), None)
                logger.warning(
                    "raven_block_tail_verify branch=%d accepted=%d/%d next=%d "
                    "candidate=%s token_ok=%s index_ok=%s context_ok=%s "
                    "stage=%s ctx_lens=%d/%d first_ctx_diff=%s "
                    "root_tail=%s expected_suffix=%s candidate_tail=%s",
                    lane.branch, accepted, width, next_token,
                    None if continuation is None else (
                        continuation.branch, continuation.index, continuation.token,
                        continuation.stage, len(continuation.context),
                    ),
                    continuation is not None and continuation.token == next_token,
                    continuation is not None
                    and continuation.index == lane.index + width,
                    continuation is not None
                    and continuation.context
                    == lane.context + tuple(tokens[1:]) + (next_token,),
                    None if continuation is None else continuation.stage,
                    len(expected_tail_context), len(candidate_context),
                    first_context_diff, lane.context[-8:], tokens[1:],
                    candidate_context[-16:],
                )
            if (
                accepted == width
                and continuation is not None
                and continuation.token == next_token
                and continuation.index == lane.index + width
                and continuation.context
                == lane.context + tuple(tokens[1:]) + (next_token,)
                and continuation_reparent is not None
            ):
                # The block's role KV is now materialized on lane.branch. Use
                # it as the exact prefix for a privately batched continuation
                # chain. Descendant rows are speculative until the immediately
                # preceding row's final prediction unlocks them below.
                if pending.continuation_done is None:
                    graph_widths = {
                        graph_width
                        for role, graph_stage, graph_width in getattr(
                            self.runner.decode_cuda_graph_runner,
                            "raven_q1_role_graphs", {},
                        )
                        if role == "core" and graph_stage == 0
                    }
                    max_batch_width = min(
                        self.runner.server_args.draft_q1_tree_depth,
                        max((value for value in graph_widths
                             if value <= self.runner.server_args.draft_q1_tree_depth),
                            default=1),
                    )
                    if os.environ.get(
                        "LOOPAHEAD_RAVEN_Q1_BLOCK_TAIL_FRONTIER_ADVANCE", "0"
                    ) != "1":
                        max_batch_width = 1
                    pending.continuation_batch_lanes = (
                        pending.continuation_lanes[:max_batch_width]
                    )
                    queued = self._queue_raven_block_continuation_chain(
                        lane, pending, pending.continuation_batch_lanes
                    )
                    if debug_tail:
                        logger.warning(
                            "raven_block_tail_chain_queued branch=%d queued=%s "
                            "lanes=%s",
                            lane.branch, queued,
                            [(item.branch, item.index, item.stage)
                             for item in pending.continuation_lanes],
                        )
                if pending.continuation_done is None:
                    continuation = None
                else:
                    pending.continuation_done.synchronize()
                if debug_tail:
                    logger.warning(
                        "raven_block_tail_chain_ready block=%d accepted=%s "
                        "continuation=%s queued=%s done=%s logits=%s hidden=%s "
                        "injected=%s reparent=%s",
                        lane.branch, accepted == width,
                        None if continuation is None else continuation.branch,
                        pending.continuation_done is not None,
                        pending.continuation_done.query()
                        if pending.continuation_done is not None else False,
                        None if pending.continuation_logits is None else tuple(
                            pending.continuation_logits.shape
                        ),
                        None if pending.continuation_hidden is None else tuple(
                            pending.continuation_hidden.shape
                        ),
                        None if pending.continuation_injected is None else tuple(
                            pending.continuation_injected.shape
                        ),
                        continuation_reparent is not None,
                    )
            if (
                accepted == width
                and continuation is not None
                and pending.continuation_logits is not None
                and pending.continuation_hidden is not None
                and pending.continuation_injected is not None
                and continuation.token == next_token
                and continuation.index == lane.index + width
                and continuation.context
                == lane.context + tuple(tokens[1:]) + (next_token,)
                and continuation_reparent is not None
            ):
                continuation_logits = pending.continuation_logits
                continuation_lanes = pending.continuation_batch_lanes
                if continuation_logits is None or not continuation_lanes:
                    continuation = None
                elif continuation_logits.shape[0] != len(continuation_lanes):
                    raise RuntimeError(
                        "Raven continuation logits and lane chain have different widths"
                    )
                if continuation is None:
                    continuation_logits = None
                if continuation_logits is not None:
                    if not bool(torch.isfinite(continuation_logits).all().item()):
                        raise NonFiniteQ1Block(
                            "Raven continuation final logits are non-finite"
                        )
                    continuation_predictions = tuple(
                        map(int, continuation_logits.argmax(dim=-1).tolist())
                    )
                    hidden_rows = pending.continuation_hidden
                    injected_rows = pending.continuation_injected
                    if (
                        hidden_rows is None or injected_rows is None
                        or hidden_rows.shape[0] != len(continuation_lanes)
                        or injected_rows.shape[0] != len(continuation_lanes)
                    ):
                        raise RuntimeError(
                            "Raven continuation hidden-state chain has wrong width"
                        )
                    previous_lane: PipelineLane | None = None
                    previous_prediction = next_token
                    committed_rows = 0
                    for row, candidate in enumerate(continuation_lanes):
                        expected_parent = lane if previous_lane is None else previous_lane
                        if previous_lane is None:
                            expected_index = lane.index + width
                            expected_context = (
                                lane.context + tuple(tokens[1:]) + (next_token,)
                            )
                        else:
                            expected_index = expected_parent.index + 1
                            expected_context = expected_parent.context + (candidate.token,)
                        if (
                            (
                                previous_lane is not None
                                and candidate.parent_branch != expected_parent.branch
                            )
                            or candidate.index != expected_index
                            or candidate.context != expected_context
                            or candidate.token != previous_prediction
                        ):
                            # A q1/top-1 proposal is only a batching hint. A
                            # child's final input is authorized by its parent's
                            # final logits, so reject this row and every deeper
                            # speculative descendant at the first mismatch.
                            if os.environ.get(
                                "LOOPAHEAD_RAVEN_Q1_BLOCK_TAIL_DEBUG"
                            ) == "1":
                                logger.warning(
                                    "raven_block_tail_chain_prediction_mismatch "
                                    "block=%d row=%d candidate=%d parent=%d "
                                    "token=%d expected_token=%d index=%d "
                                    "expected_index=%d parent_link_ok=%s context_ok=%s",
                                    lane.branch, row, candidate.branch,
                                    expected_parent.branch, candidate.token,
                                    previous_prediction, candidate.index,
                                    expected_index,
                                    previous_lane is None or
                                    candidate.parent_branch == expected_parent.branch,
                                    candidate.context == expected_context,
                                )
                            break
                        if candidate.state is None:
                            break
                        records = pending.continuation_records or []
                        row_commits: list[
                            tuple[
                                TimelineCursor, TimelineCursor | None,
                                TimelineCursor, int, int, str, int,
                            ]
                        ] = []
                        row_ready = True
                        row_failure = ""
                        expected_prefix = self.prefill_len + candidate.index
                        for (
                            role, stage, _shadow_branch, shadow, prefix,
                            reserved, active_start,
                        ) in records:
                            if row < active_start:
                                continue
                            row_offset = row - active_start
                            absolute_position = prefix + row_offset
                            if (
                                shadow is None
                                or row_offset >= len(reserved)
                                or absolute_position != expected_prefix
                            ):
                                row_ready = False
                                row_failure = (
                                    f"record={role}-{stage} row_offset={row_offset} "
                                    f"reserved={len(reserved)} position={absolute_position} "
                                    f"expected={expected_prefix} shadow={shadow is not None}"
                                )
                                break
                            parent_node = self.branch_manager._branch_nodes.get(
                                expected_parent.branch
                            )
                            parent_parent = (
                                None if parent_node is None or parent_node.parent is None
                                else parent_node.parent.branch_id
                            )
                            parent_cursor = self.branch_manager.get_or_create_cursors(
                                role, [stage], [expected_parent.branch], [parent_parent]
                            )[0]
                            candidate_node = self.branch_manager._branch_nodes.get(
                                candidate.branch
                            )
                            target = (
                                None if candidate_node is None else
                                getattr(candidate_node, f"{role}_cursors").get(stage)
                            )
                            slot = reserved[row_offset]
                            if (
                                parent_cursor.seq_len != expected_prefix
                                or (
                                    target is not None
                                    and target.seq_len != expected_prefix
                                )
                                or shadow.seq_len < prefix + row_offset + 1
                                or slot not in shadow.owned_kv_slots
                            ):
                                row_ready = False
                                row_failure = (
                                    f"cursor={role}-{stage} parent={parent_cursor.seq_len} "
                                    f"target={None if target is None else target.seq_len} "
                                    f"shadow={shadow.seq_len} "
                                    f"prefix={prefix} offset={row_offset} "
                                    f"slot_owned={slot in shadow.owned_kv_slots} "
                                    f"expected={expected_prefix}"
                                )
                                break
                            row_commits.append((
                                shadow, target, parent_cursor, slot,
                                expected_prefix, role, stage,
                            ))
                        if not row_ready or not row_commits:
                            if os.environ.get(
                                "LOOPAHEAD_RAVEN_Q1_BLOCK_TAIL_DEBUG"
                            ) == "1":
                                logger.warning(
                                    "raven_block_tail_chain_row_rejected block=%d "
                                    "row=%d candidate=%d parent=%d reason=%s "
                                    "roles_ready=%d",
                                    lane.branch, row, candidate.branch,
                                    expected_parent.branch, row_failure,
                                    len(row_commits),
                                )
                            break
                        # This is the same role-wise reuse gate as ordinary
                        # Raven continuation. It runs per depth so that each
                        # child is attached only after its parent row is live.
                        if not continuation_reparent(candidate, expected_parent.branch):
                            if os.environ.get(
                                "LOOPAHEAD_RAVEN_Q1_BLOCK_TAIL_DEBUG"
                            ) == "1":
                                logger.warning(
                                    "raven_block_tail_chain_reparent_rejected block=%d "
                                    "row=%d candidate=%d parent=%d stage=%d "
                                    "role_count=%d",
                                    lane.branch, row, candidate.branch,
                                    expected_parent.branch, candidate.stage,
                                    len(row_commits),
                                )
                            break
                        completed: list[
                            tuple[TimelineCursor, TimelineCursor, int, int]
                        ] = []
                        try:
                            for (
                                shadow, target, parent_cursor, slot, position,
                                role, stage,
                            ) in row_commits:
                                if target is None:
                                    target = self.branch_manager.get_or_create_cursors(
                                        role, [stage], [candidate.branch],
                                        [expected_parent.branch],
                                    )[0]
                                if target.seq_len != position:
                                    raise RuntimeError(
                                        "Raven continuation target cursor changed after "
                                        "reparent "
                                        f"(role={role}-{stage}, seq_len={target.seq_len}, "
                                        f"expected={position})"
                                    )
                                if target.pending_parent_req_pool_idx is not None:
                                    parent_map = mapping[parent_cursor.req_pool_idx, :position]
                                    mapping[target.req_pool_idx, :position].copy_(parent_map)
                                    target.pending_parent_req_pool_idx = None
                                mapping[target.req_pool_idx, position].fill_(slot)
                                shadow.owned_kv_slots.remove(slot)
                                target.owned_kv_slots.append(slot)
                                target.seq_len = position + 1
                                completed.append((shadow, target, slot, position))
                        except BaseException:
                            for shadow, target, slot, position in reversed(completed):
                                target.owned_kv_slots.remove(slot)
                                shadow.owned_kv_slots.append(slot)
                                mapping[target.req_pool_idx, position].fill_(0)
                                target.seq_len = position
                            raise
                        graph.recurrent_hidden_bank[candidate.state].copy_(
                            hidden_rows[row]
                        )
                        if graph.recurrent_injected_bank is None:
                            raise RuntimeError(
                                "Raven continuation has no injected-state bank"
                            )
                        graph.recurrent_injected_bank[candidate.state].copy_(
                            injected_rows[row]
                        )
                        candidate.stage = self.stages
                        candidate.raven_block_tail_prediction = (
                            continuation_predictions[row]
                        )
                        previous_lane = candidate
                        previous_prediction = continuation_predictions[row]
                        committed_rows += 1
                        pending.continuation_stages_advanced += max(
                            0, self.stages - pending.continuation_progress[row]
                            if row < len(pending.continuation_progress) else 0
                        )
                        if os.environ.get(
                            "LOOPAHEAD_RAVEN_Q1_BLOCK_TAIL_DEBUG"
                        ) == "1":
                            logger.warning(
                                "raven_block_tail_chain_row_committed block=%d "
                                "row=%d candidate=%d parent=%d token=%d prediction=%d "
                                "stage_from=%d roles=%d",
                                lane.branch, row, candidate.branch,
                                expected_parent.branch, candidate.token,
                                continuation_predictions[row],
                                pending.continuation_progress[row], len(row_commits),
                            )
                    pending.continuation_lanes_committed = committed_rows
                    # Only the first private batch is known when the block
                    # graph is launched. If every row in it passed its
                    # parent's *final* prediction, the last row now unlocks
                    # the next segment of the ordinary lane chain. Queue that
                    # segment from the just-committed frontier, not from the
                    # block root, and repeat until a prediction rejects a
                    # child or the candidate chain is exhausted.
                    frontier_advance = os.environ.get(
                        "LOOPAHEAD_RAVEN_Q1_BLOCK_TAIL_FRONTIER_ADVANCE", "0"
                    ) == "1"
                    if (
                        frontier_advance
                        and committed_rows == len(continuation_lanes)
                        and committed_rows > 0
                        and previous_lane is not None
                        and len(pending.continuation_lanes) > committed_rows
                    ):
                        graph_widths = {
                            graph_width
                            for role, graph_stage, graph_width in getattr(
                                self.runner.decode_cuda_graph_runner,
                                "raven_q1_role_graphs", {},
                            )
                            if role == "core" and graph_stage == 0
                        }
                        tail_batch_width = min(
                            self.runner.server_args.draft_q1_tree_depth,
                            max((value for value in graph_widths
                                 if value <= self.runner.server_args.draft_q1_tree_depth),
                                default=1),
                        )
                        total_committed = committed_rows
                        next_offset = committed_rows
                        while (
                            tail_batch_width > 0
                            and next_offset < len(pending.continuation_lanes)
                        ):
                            batch_lanes = tuple(
                                pending.continuation_lanes[
                                    next_offset:next_offset + tail_batch_width
                                ]
                            )
                            if not batch_lanes:
                                break
                            # Do not spend a GPU launch if the first child of
                            # this segment is already causally locked out.
                            first_child = batch_lanes[0]
                            if (
                                first_child.parent_branch != previous_lane.branch
                                or first_child.index != previous_lane.index + 1
                                or first_child.context
                                != previous_lane.context + (first_child.token,)
                                or first_child.token != previous_prediction
                            ):
                                break

                            self._discard_raven_block_continuation_batch(pending)
                            pending.continuation_done = None
                            queued = self._queue_raven_block_continuation_chain(
                                previous_lane, pending, batch_lanes
                            )
                            if not queued:
                                break
                            if pending.continuation_done is None:
                                break
                            pending.continuation_done.synchronize()
                            batch_committed, previous_lane, previous_prediction = (
                                self._commit_raven_block_tail_batch(
                                    lane, pending, batch_lanes, previous_lane,
                                    previous_prediction, continuation_reparent,
                                )
                            )
                            total_committed += batch_committed
                            if os.environ.get(
                                "LOOPAHEAD_RAVEN_Q1_BLOCK_TAIL_DEBUG"
                            ) == "1":
                                logger.warning(
                                    "raven_block_tail_chain_segment block=%d offset=%d "
                                    "width=%d committed=%d total=%d next_parent=%d "
                                    "next_prediction=%d",
                                    lane.branch, next_offset, len(batch_lanes),
                                    batch_committed, total_committed,
                                    previous_lane.branch, previous_prediction,
                                )
                            self._discard_raven_block_continuation_batch(pending)
                            if batch_committed != len(batch_lanes):
                                break
                            next_offset += batch_committed
                        pending.continuation_lanes_committed = total_committed
            if pending.continuation_lanes_committed and pending.preserved_frontier_lane is not None:
                final_parent = pending.continuation_lanes[
                    pending.continuation_lanes_committed - 1
                ]
                pending.refill_catchup = self._advance_raven_refill_frontier(
                    pending, pending.preserved_frontier_lane, final_parent,
                    continuation_reparent,
                )
            discard_branches = set(pending.shadow_branches)
            discard_branches.update(pending.continuation_shadow_branches or ())
            self.branch_manager.discard_branches(tuple(discard_branches))
            return Q1BlockVerification(accepted, next_token, tuple(predictions), (
                pending.target_core_rows, pending.target_core_launches,
                pending.target_post_rows, pending.cached_kv_slot_reads,
                pending.cached_kv_readback_batches,
            ), pending.refill_catchup)
        except BaseException:
            pending.stream.synchronize()
            if pending.continuation_stream is not None:
                pending.continuation_stream.synchronize()
            self._discard_raven_block_continuation_batch(pending)
            self.discard_raven_q1_block_prefix(pending)
            raise

    @torch.inference_mode()
    def _advance_raven_refill_frontier(
        self, pending: PendingRavenQ1Block, candidate: PipelineLane,
        parent: PipelineLane,
        reparent: Callable[[PipelineLane, int], bool] | None,
        *, cycles_override: int | None = None,
    ) -> dict | None:
        """Opt-in causal catch-up probe for the preserved, uncommitted head.

        Its input must already match the parent's *final* prediction. No child
        is advanced or committed using q1 alone. Private role KV is published
        only after all source/target cursors validate. The head still performs
        its final readout through the ordinary DECODE wavefront.
        """
        cycles = (int(os.environ.get("LOOPAHEAD_RAVEN_REFILL_CATCHUP_CYCLES", "0"))
                  if cycles_override is None else cycles_override)
        if not cycles:
            return None
        schedule = self.runner.pipeline_schedule
        stop = refill_catchup_target(
            candidate.stage, stages=self.stages, step_size=schedule.step_size,
            endpoints=self.endpoint_stages, cycles=cycles,
        )
        before = candidate.stage
        result = {"branch": candidate.branch, "index": candidate.index,
                  "token": candidate.token, "parent_branch": parent.branch,
                  "stage_before": before, "stage_after": before,
                  "requested_cycles": cycles, "status": "skipped"}
        if stop == before:
            result["reason"] = "readout_boundary_or_no_room"
            return result
        if (parent.stage != self.stages or parent.raven_block_tail_prediction != candidate.token
                or candidate.parent_branch != parent.branch
                or candidate.index != parent.index + 1
                or candidate.context != parent.context + (candidate.token,)
                or candidate.state is None or reparent is None):
            result["reason"] = "parent_final_or_full_context"
            return result
        if not reparent(candidate, parent.branch):
            result["reason"] = "existing_role_kv_gate"
            return result

        # The previous final tail's slots have already been transferred. Only
        # unused private allocations are reclaimed here; ordinary lanes stay live.
        self._discard_raven_block_continuation_batch(pending)
        if not self._queue_raven_block_continuation_chain(
            parent, pending, (candidate,), target_stage=stop,
        ):
            result["reason"] = "private_plan_unavailable"
            return result
        pending.continuation_done.synchronize()
        hidden, injected = pending.continuation_hidden, pending.continuation_injected
        if hidden is None or injected is None or not bool(
            torch.isfinite(hidden).all().logical_and(torch.isfinite(injected).all()).item()
        ):
            result["reason"] = "nonfinite_state"
            self._discard_raven_block_continuation_batch(pending)
            return result

        manager = self.branch_manager
        node = manager._branch_nodes[candidate.branch]
        parent_node = manager._branch_nodes[parent.branch]
        expected = self.prefill_len + candidate.index
        commits = []
        for role, stage, _, shadow, prefix, reserved, active_start in pending.continuation_records:
            parent_cursor = getattr(parent_node, f"{role}_cursors").get(stage)
            target = getattr(node, f"{role}_cursors").get(stage)
            if (role != "core" or active_start != 0 or prefix != expected
                    or len(reserved) != 1 or shadow is None
                    or shadow.seq_len != expected + 1
                    or reserved[0] not in shadow.owned_kv_slots
                    or parent_cursor is None or parent_cursor.seq_len != expected
                    or (target is not None and target.seq_len != expected)):
                result["reason"] = f"private_role_kv_gate:{role}-{stage}"
                self._discard_raven_block_continuation_batch(pending)
                return result
            commits.append((role, stage, shadow, parent_cursor, target, reserved[0]))
        if len(commits) != stop - before:
            result["reason"] = "incomplete_core_role_range"
            self._discard_raven_block_continuation_batch(pending)
            return result

        mapping = self.runner.req_to_token_pool.req_to_token
        completed = []
        rows, positions, slots = [], [], []
        try:
            for role, stage, shadow, parent_cursor, target, slot in commits:
                if target is None:
                    target = manager.get_or_create_cursors(
                        role, [stage], [candidate.branch], [parent.branch],
                    )[0]
                if target.seq_len != expected:
                    raise RuntimeError("Raven refill target cursor changed before publication")
                if target.pending_parent_req_pool_idx is not None:
                    mapping[target.req_pool_idx, :expected].copy_(
                        mapping[parent_cursor.req_pool_idx, :expected]
                    )
                    target.pending_parent_req_pool_idx = None
                shadow.owned_kv_slots.remove(slot)
                target.owned_kv_slots.append(slot)
                target.seq_len = expected + 1
                rows.append(target.req_pool_idx)
                positions.append(expected)
                slots.append(slot)
                completed.append((shadow, target, slot))
            _scatter_kv_slots(mapping, rows, positions, slots)
            graph = self.runner.decode_cuda_graph_runner
            graph.recurrent_hidden_bank[candidate.state].copy_(hidden[0])
            graph.recurrent_injected_bank[candidate.state].copy_(injected[0])
            candidate.stage = stop
        except BaseException:
            for shadow, target, slot in reversed(completed):
                target.owned_kv_slots.remove(slot)
                shadow.owned_kv_slots.append(slot)
                target.seq_len = expected
                mapping[target.req_pool_idx, expected].fill_(0)
            self._discard_raven_block_continuation_batch(pending)
            raise
        self._discard_raven_block_continuation_batch(pending)
        result.update(status="advanced", stage_after=stop,
                      parent_final_prediction=parent.raven_block_tail_prediction)
        return result

    @torch.inference_mode()
    def _commit_raven_block_tail_batch(
        self,
        block_lane: PipelineLane,
        pending: PendingRavenQ1Block,
        batch_lanes: Sequence[PipelineLane],
        parent_lane: PipelineLane,
        parent_prediction: int,
        continuation_reparent: Callable[[PipelineLane, int], bool],
    ) -> tuple[int, PipelineLane, int]:
        """Commit one already-computed tail batch in strict parent order."""
        logits = pending.continuation_logits
        hidden_rows = pending.continuation_hidden
        injected_rows = pending.continuation_injected
        if logits is None or hidden_rows is None or injected_rows is None:
            return 0, parent_lane, parent_prediction
        if (
            logits.shape[0] != len(batch_lanes)
            or hidden_rows.shape[0] != len(batch_lanes)
            or injected_rows.shape[0] != len(batch_lanes)
        ):
            raise RuntimeError("Raven continuation batch has inconsistent row counts")
        if not bool(torch.isfinite(logits).all().item()):
            raise NonFiniteQ1Block("Raven continuation final logits are non-finite")

        predictions = tuple(map(int, logits.argmax(dim=-1).tolist()))
        mapping = self.runner.req_to_token_pool.req_to_token
        graph = self.runner.decode_cuda_graph_runner
        committed = 0
        for row, candidate in enumerate(batch_lanes):
            expected_prefix = self.prefill_len + candidate.index
            expected_context = parent_lane.context + (candidate.token,)
            if (
                candidate.parent_branch != parent_lane.branch
                or candidate.index != parent_lane.index + 1
                or candidate.context != expected_context
                or candidate.token != parent_prediction
            ):
                if os.environ.get("LOOPAHEAD_RAVEN_Q1_BLOCK_TAIL_DEBUG") == "1":
                    logger.warning(
                        "raven_block_tail_batch_unlocked_reject block=%d row=%d "
                        "candidate=%d parent=%d token=%d predicted=%d "
                        "index=%d expected_index=%d context_ok=%s",
                        block_lane.branch, row, candidate.branch, parent_lane.branch,
                        candidate.token, parent_prediction, candidate.index,
                        parent_lane.index + 1, candidate.context == expected_context,
                    )
                break
            if candidate.state is None:
                break

            row_commits: list[
                tuple[
                    TimelineCursor, TimelineCursor | None, TimelineCursor,
                    int, int, str, int,
                ]
            ] = []
            row_failure = ""
            row_ready = True
            for (
                role, stage, _shadow_branch, shadow, prefix, reserved, active_start,
            ) in pending.continuation_records or ():
                if row < active_start:
                    continue
                row_offset = row - active_start
                absolute_position = prefix + row_offset
                if (
                    shadow is None
                    or row_offset >= len(reserved)
                    or absolute_position != expected_prefix
                ):
                    row_ready = False
                    row_failure = (
                        f"record={role}-{stage} row_offset={row_offset} "
                        f"reserved={len(reserved)} position={absolute_position} "
                        f"expected={expected_prefix} shadow={shadow is not None}"
                    )
                    break
                parent_node = self.branch_manager._branch_nodes.get(parent_lane.branch)
                parent_parent = (
                    None if parent_node is None or parent_node.parent is None
                    else parent_node.parent.branch_id
                )
                parent_cursor = self.branch_manager.get_or_create_cursors(
                    role, [stage], [parent_lane.branch], [parent_parent]
                )[0]
                candidate_node = self.branch_manager._branch_nodes.get(candidate.branch)
                target = (
                    None if candidate_node is None else
                    getattr(candidate_node, f"{role}_cursors").get(stage)
                )
                slot = reserved[row_offset]
                if (
                    parent_cursor.seq_len != expected_prefix
                    or (target is not None and target.seq_len != expected_prefix)
                    or shadow.seq_len < prefix + row_offset + 1
                    or slot not in shadow.owned_kv_slots
                ):
                    row_ready = False
                    row_failure = (
                        f"cursor={role}-{stage} parent={parent_cursor.seq_len} "
                        f"target={None if target is None else target.seq_len} "
                        f"shadow={shadow.seq_len} prefix={prefix} offset={row_offset} "
                        f"slot_owned={slot in shadow.owned_kv_slots} "
                        f"expected={expected_prefix}"
                    )
                    break
                row_commits.append((
                    shadow, target, parent_cursor, slot, expected_prefix, role, stage,
                ))
            if not row_ready or not row_commits:
                if os.environ.get("LOOPAHEAD_RAVEN_Q1_BLOCK_TAIL_DEBUG") == "1":
                    logger.warning(
                        "raven_block_tail_batch_cursor_reject block=%d row=%d "
                        "candidate=%d parent=%d reason=%s roles_ready=%d",
                        block_lane.branch, row, candidate.branch, parent_lane.branch,
                        row_failure, len(row_commits),
                    )
                break
            if not continuation_reparent(candidate, parent_lane.branch):
                if os.environ.get("LOOPAHEAD_RAVEN_Q1_BLOCK_TAIL_DEBUG") == "1":
                    logger.warning(
                        "raven_block_tail_batch_reparent_reject block=%d row=%d "
                        "candidate=%d parent=%d stage=%d roles=%d",
                        block_lane.branch, row, candidate.branch, parent_lane.branch,
                        candidate.stage, len(row_commits),
                    )
                break

            transferred: list[tuple[TimelineCursor, TimelineCursor, int, int]] = []
            try:
                for shadow, target, parent_cursor, slot, position, role, stage in row_commits:
                    if target is None:
                        target = self.branch_manager.get_or_create_cursors(
                            role, [stage], [candidate.branch], [parent_lane.branch]
                        )[0]
                    if target.seq_len != position:
                        raise RuntimeError(
                            "Raven continuation target changed after reparent "
                            f"(role={role}-{stage}, seq_len={target.seq_len}, "
                            f"expected={position})"
                        )
                    if target.pending_parent_req_pool_idx is not None:
                        mapping[target.req_pool_idx, :position].copy_(
                            mapping[parent_cursor.req_pool_idx, :position]
                        )
                        target.pending_parent_req_pool_idx = None
                    mapping[target.req_pool_idx, position].fill_(slot)
                    shadow.owned_kv_slots.remove(slot)
                    target.owned_kv_slots.append(slot)
                    target.seq_len = position + 1
                    transferred.append((shadow, target, slot, position))
            except BaseException:
                for shadow, target, slot, position in reversed(transferred):
                    target.owned_kv_slots.remove(slot)
                    shadow.owned_kv_slots.append(slot)
                    mapping[target.req_pool_idx, position].fill_(0)
                    target.seq_len = position
                raise

            graph.recurrent_hidden_bank[candidate.state].copy_(hidden_rows[row])
            if graph.recurrent_injected_bank is None:
                raise RuntimeError("Raven continuation has no injected-state bank")
            graph.recurrent_injected_bank[candidate.state].copy_(injected_rows[row])
            candidate.stage = self.stages
            candidate.raven_block_tail_prediction = predictions[row]
            if row < len(pending.continuation_progress):
                pending.continuation_stages_advanced += max(
                    0, self.stages - pending.continuation_progress[row]
                )
            committed += 1
            parent_lane = candidate
            parent_prediction = predictions[row]
            if os.environ.get("LOOPAHEAD_RAVEN_Q1_BLOCK_TAIL_DEBUG") == "1":
                logger.warning(
                    "raven_block_tail_batch_row_committed block=%d row=%d "
                    "candidate=%d parent=%d token=%d prediction=%d "
                    "stage_from=%d roles=%d",
                    block_lane.branch, row, candidate.branch,
                    candidate.parent_branch, candidate.token, predictions[row],
                    pending.continuation_progress[row]
                    if row < len(pending.continuation_progress) else -1,
                    len(row_commits),
                )
        return committed, parent_lane, parent_prediction

    @torch.inference_mode()
    def _discard_raven_block_continuation_batch(
        self, pending: PendingRavenQ1Block,
    ) -> None:
        """Release unused private KV rows for a completed or rejected batch."""
        graph = self.runner.decode_cuda_graph_runner
        records = pending.continuation_records or []
        for _, _, _, shadow, _, reserved, _ in records:
            if shadow is None:
                continue
            owned = set(shadow.owned_kv_slots)
            graph.release_decode_slots(slot for slot in reserved if slot in owned)
            shadow.owned_kv_slots.clear()
        if pending.continuation_shadow_branches:
            self.branch_manager.discard_branches(
                tuple(pending.continuation_shadow_branches)
            )
        pending.continuation_shadow_branches = set()
        pending.continuation_records = []

    def _stage_raven_block_shadow_slots(
        self,
        pending: PendingRavenQ1Block,
        shadow: TimelineCursor,
        prefix: int,
        reserved: Sequence[int],
    ) -> None:
        """Publish planned KV slot indices to a private shadow timeline.

        The values are safe to expose before their kernels finish because every
        consumer waits on the producer's CUDA event. This lets a continuation
        stage prepare its mapping early, while the actual KV writes remain
        causally ordered by per-role events.
        """
        if not reserved:
            return
        mapping = self.runner.req_to_token_pool.req_to_token
        end = prefix + len(reserved)
        if end > mapping.shape[1]:
            raise ValueError("Raven block shadow exceeds request mapping capacity")
        slots = torch.as_tensor(
            reserved, dtype=mapping.dtype, device=mapping.device
        )
        mapping[shadow.req_pool_idx, prefix:end].copy_(slots)
        shadow.seq_len = end
        pending.keepalive += (slots,)

    @staticmethod
    def _raven_continuation_graph_widths(
        lanes: Sequence[PipelineLane], stages: int,
    ) -> set[int]:
        progress = tuple(item.stage for item in lanes)
        if not progress:
            return set()
        widths: set[int] = set()
        for stage in range(min(progress), stages):
            active_start = next(
                (index for index, item_stage in enumerate(progress)
                 if item_stage <= stage),
                len(progress),
            )
            if active_start < len(progress):
                widths.add(len(progress) - active_start)
        return widths

    def _raven_block_continuation_batch(
        self, pending: PendingRavenQ1Block,
    ) -> tuple[PipelineLane, ...]:
        graph = self.runner.decode_cuda_graph_runner
        graph_widths = {
            graph_width
            for role, graph_stage, graph_width in getattr(
                graph, "raven_q1_role_graphs", {},
            )
            if role == "core" and graph_stage == 0
        }
        max_width = min(
            self.runner.server_args.draft_q1_tree_depth,
            max((value for value in graph_widths
                 if value <= self.runner.server_args.draft_q1_tree_depth), default=1),
        )
        if os.environ.get(
            "LOOPAHEAD_RAVEN_Q1_BLOCK_TAIL_FRONTIER_ADVANCE", "0"
        ) != "1":
            max_width = 1
        return pending.continuation_lanes[:max_width]

    def _queue_raven_block_tail_overlap_if_safe(
        self,
        lane: PipelineLane,
        block: VerifiedQ1Block,
        pending: PendingRavenQ1Block,
    ) -> bool:
        """Queue the exact staged tail against block-role KV events when safe.

        CUDA role graphs own mutable replay buffers per width. A block-tail
        graph and a continuation graph therefore must use disjoint widths while
        concurrent. Prefix KVs are taken from the block's role-specific shadow
        timelines, not from the older ordinary-wavefront parent.
        """
        if (
            os.environ.get("LOOPAHEAD_RAVEN_Q1_BLOCK_TAIL_OVERLAP", "0") != "1"
            or pending.fused_final_post_stage is not None
            or not pending.continuation_lanes
            or pending.block_role_events is None
        ):
            return False
        continuation = pending.continuation_lane
        if continuation is None or continuation.parent_branch is None:
            return False
        suffix = tuple(node.token for node in block.nodes[1:])
        expected_token = block.nodes[-1].prediction
        expected_index = lane.index + len(block.nodes)
        expected_context = lane.context + suffix + (expected_token,)
        if (
            continuation.token != expected_token
            or continuation.index != expected_index
            or continuation.context != expected_context
            or pending.continuation_lanes[0].branch != continuation.branch
        ):
            return False

        block_tail_width = len(pending.tokens)
        batch_lanes = self._raven_block_continuation_batch(pending)
        # Core and post role graphs have static input/attention buffers keyed by
        # width. Trim the first overlapped batch until its complete set of
        # frontier widths is disjoint from the block's fixed suffix width. Any
        # remaining descendants are still handled by the established serial
        # continuation batches after the block commits.
        while batch_lanes and block_tail_width in self._raven_continuation_graph_widths(
            batch_lanes, self.stages
        ):
            batch_lanes = batch_lanes[:-1]
        if not batch_lanes:
            return False

        continuation_prefixes: dict[tuple[str, int], int] = {}
        expected_prefix = self.prefill_len + continuation.index
        for role, stage, shadow_branch, shadow, prefix, reserved, active_start in pending.records:
            if (
                shadow_branch is not None
                and shadow is not None
                and prefix + len(reserved) == expected_prefix
            ):
                continuation_prefixes[(role, stage)] = shadow_branch

        anchor = torch.cuda.Event(enable_timing=True)
        pending.continuation_batch_lanes = batch_lanes
        queued = self._queue_raven_block_continuation_chain(
            lane,
            pending,
            batch_lanes,
            prefix_branch_override=continuation.parent_branch,
            prefix_branches_by_role_stage=continuation_prefixes,
            role_ready_events=pending.block_role_events,
            overlap_anchor=anchor,
            measure_overlap=True,
            defer_execution=True,
        )
        if queued:
            anchor.record(torch.cuda.current_stream(self.runner.device))
            pending.overlap_anchor = anchor
            pending.continuation_overlap_queued_early = True
        else:
            pending.overlap_anchor = None
        return queued

    @staticmethod
    def _record_raven_block_tail_overlap_seconds(
        pending: PendingRavenQ1Block,
    ) -> None:
        """Measure actual GPU interval intersection relative to a shared fence."""
        if (
            not pending.continuation_overlap_queued_early
            or pending.overlap_anchor is None
            or pending.block_overlap_start is None
            or pending.block_overlap_end is None
            or pending.continuation_overlap_start is None
            or pending.continuation_overlap_end is None
        ):
            return
        anchor = pending.overlap_anchor
        try:
            block_start = anchor.elapsed_time(pending.block_overlap_start)
            block_end = anchor.elapsed_time(pending.block_overlap_end)
            continuation_start = anchor.elapsed_time(
                pending.continuation_overlap_start
            )
            continuation_end = anchor.elapsed_time(
                pending.continuation_overlap_end
            )
        except RuntimeError:
            return
        overlap_ms = max(
            0.0,
            min(block_end, continuation_end)
            - max(block_start, continuation_start),
        )
        pending.continuation_overlap_seconds = overlap_ms / 1000.0

    @torch.inference_mode()
    def _queue_raven_block_continuation_chain(
        self,
        prefix_lane: PipelineLane,
        pending: PendingRavenQ1Block,
        lanes: Sequence[PipelineLane],
        *,
        prefix_branch_override: int | None = None,
        prefix_branches_by_role_stage: Mapping[tuple[str, int], int] | None = None,
        role_ready_events: Mapping[tuple[str, int], torch.cuda.Event] | None = None,
        overlap_anchor: torch.cuda.Event | None = None,
        measure_overlap: bool = False,
        defer_execution: bool = False,
        target_stage: int | None = None,
    ) -> bool:
        """Batch a causal lane chain privately from each row's live stage.

        The graph is allowed to speculate over descendant inputs, but nothing
        is published here. ``verify_raven_q1_block`` commits rows in order only
        when the preceding row's final prediction equals the next lane token.
        """
        graph = self.runner.decode_cuda_graph_runner
        batch_lanes = tuple(lanes)
        if not batch_lanes or graph.recurrent_injected_bank is None:
            return False
        if any(
            item.stage <= 0 or item.stage >= self.stages or item.state is None
            for item in batch_lanes
        ):
            return False
        graph_widths = {
            graph_width
            for role, graph_stage, graph_width in getattr(
                graph, "raven_q1_role_graphs", {},
            )
            if role == "core" and graph_stage == 0
        }
        max_width = min(
            self.runner.server_args.draft_q1_tree_depth,
            max((value for value in graph_widths
                 if value <= self.runner.server_args.draft_q1_tree_depth), default=1),
        )
        if len(batch_lanes) > max_width:
            return False
        progress = tuple(item.stage for item in batch_lanes)
        stop = self.stages if target_stage is None else target_stage
        if not max(progress) < stop <= self.stages:
            return False
        if any(left < right for left, right in zip(progress, progress[1:])):
            # A single causal suffix graph can only start later rows no earlier
            # than its preceding row. Refuse the chain rather than resetting a
            # descendant from q1 state and silently changing its arithmetic.
            return False

        pending.continuation_records = []
        pending.continuation_shadow_branches = set()
        pending.continuation_batch_lanes = batch_lanes
        pending.continuation_progress = progress
        pending.continuation_target_stage = stop
        current = torch.cuda.current_stream(self.runner.device)
        stream = getattr(graph, "q1_tree_continuation_stream", None)
        if stream is None:
            stream = torch.cuda.Stream(device=self.runner.device)
            graph.q1_tree_continuation_stream = stream
        pending.continuation_stream = stream

        plan = []
        try:
            hidden_rows = [
                graph.recurrent_hidden_bank[item.state].detach().clone()
                for item in lanes
            ]
            injected_rows = [
                graph.recurrent_injected_bank[item.state].detach().clone()
                for item in lanes
            ]
            pending.keepalive += tuple(hidden_rows + injected_rows)
            pending.continuation_hidden_rows = hidden_rows
            pending.continuation_injected_rows = injected_rows
            for stage in range(min(progress), stop):
                active_start = next(
                    (index for index, item_stage in enumerate(progress)
                     if item_stage <= stage),
                    len(batch_lanes),
                )
                if active_start == len(batch_lanes):
                    continue
                active_lanes = batch_lanes[active_start:]
                active_tokens = tuple(item.token for item in active_lanes)
                tree = DraftTree.from_chain(active_tokens)
                ids = torch.tensor(
                    active_tokens, dtype=graph.input_ids.dtype,
                    device=self.runner.device,
                )
                roles = [("core", stage)]
                if stage in self.endpoint_stages:
                    roles.append(("post", stage))
                role_plan = []
                for role, role_stage in roles:
                    # For the first continuation row, an overlapped block tail
                    # reads the exact role-specific shadow KV produced by the
                    # block. The serial path uses the committed block lane.
                    if active_start == 0:
                        prefix_branch = (
                            None if prefix_branches_by_role_stage is None else
                            prefix_branches_by_role_stage.get((role, role_stage))
                        )
                        if prefix_branch is None:
                            prefix_branch = prefix_branch_override
                        if prefix_branch is None:
                            prefix_branch = prefix_lane.branch
                    else:
                        prefix_branch = active_lanes[0].parent_branch
                    if prefix_branch is None:
                        raise RuntimeError(
                            "Raven continuation chain has no prefix branch"
                        )
                    shadow_branch = self._raven_block_shadow_id(
                        lanes[0].branch, role_stage
                    )
                    item = self._prepare_raven_q1_block_role(
                        role, role_stage, prefix_branch, shadow_branch, tree
                    )
                    shadow, prefix, reserved, positions, mask, cache_locs, markers = item
                    expected_prefix = self.prefill_len + active_lanes[0].index
                    if prefix != expected_prefix:
                        raise RuntimeError(
                            "Raven continuation chain has a nonmatching role prefix "
                            f"(role={role}-{role_stage}, prefix={prefix}, "
                            f"expected={expected_prefix}, "
                            f"first_lane={active_lanes[0].index})"
                        )
                    pending.continuation_records.append((
                        role, role_stage, shadow_branch, shadow, prefix,
                        reserved, active_start,
                    ))
                    pending.continuation_shadow_branches.add(shadow_branch)
                    pending.keepalive += (positions, mask, cache_locs, markers)
                    self._stage_raven_block_shadow_slots(
                        pending, shadow, prefix, reserved
                    )
                    role_plan.append((
                        role, role_stage, item,
                        None if role_ready_events is None else
                        role_ready_events.get((role, role_stage)),
                    ))
                plan.append((stage, active_start, ids, role_plan))

            ready = torch.cuda.Event(enable_timing=measure_overlap)
            ready.record(current)
            pending.continuation_ready = ready
            pending.continuation_plan = plan
            pending.continuation_overlap_timing = measure_overlap
            pending.continuation_done = torch.cuda.Event(
                enable_timing=measure_overlap
            )
            if defer_execution:
                return True
            return self._submit_raven_block_continuation_plan(
                pending, overlap_anchor=overlap_anchor
            )
        except BaseException:
            current.synchronize()
            stream.synchronize()
            for _, _, _, shadow, _, reserved, _ in pending.continuation_records:
                owned = set(shadow.owned_kv_slots) if shadow is not None else set()
                graph.release_decode_slots(slot for slot in reserved if slot in owned)
                if shadow is not None:
                    shadow.owned_kv_slots.clear()
            if pending.continuation_shadow_branches:
                self.branch_manager.discard_branches(
                    tuple(pending.continuation_shadow_branches)
                )
                pending.shadow_branches.difference_update(
                    pending.continuation_shadow_branches
                )
            pending.continuation_records.clear()
            pending.continuation_shadow_branches.clear()
            logger.exception("Raven block continuation tail was abandoned")
            return False

    @torch.inference_mode()
    def _submit_raven_block_continuation_plan(
        self,
        pending: PendingRavenQ1Block,
        *,
        overlap_anchor: torch.cuda.Event | None = None,
    ) -> bool:
        """Enqueue a prepared tail after its exact prefix/stage events."""
        graph = self.runner.decode_cuda_graph_runner
        stream = pending.continuation_stream
        ready = pending.continuation_ready
        plan = pending.continuation_plan
        if stream is None or ready is None or plan is None:
            return False
        timing = pending.continuation_overlap_timing
        if pending.prefix_done is not None:
            stream.wait_event(pending.prefix_done)
        else:
            stream.wait_event(pending.done)
        if overlap_anchor is not None:
            stream.wait_event(overlap_anchor)
        stream.wait_event(ready)
        try:
            with torch.cuda.stream(stream):
                logits = None
                states = (
                    _RavenBlockStates(
                        pending.continuation_hidden_rows,
                        pending.continuation_injected_rows,
                    )
                    if os.environ.get("LOOPAHEAD_RAVEN_BLOCK_DENSE_STATE", "0") == "1"
                    else None
                )
                if timing:
                    pending.continuation_overlap_start = torch.cuda.Event(
                        enable_timing=True
                    )
                    pending.continuation_overlap_end = torch.cuda.Event(
                        enable_timing=True
                    )
                first_role = True
                for stage, active_start, ids, role_plan in plan:
                    active_width = len(pending.continuation_batch_lanes) - active_start
                    if (
                        pending.continuation_hidden_rows is None
                        or pending.continuation_injected_rows is None
                    ):
                        raise RuntimeError(
                            "Raven continuation lost its staged state rows"
                        )
                    if states is not None:
                        hidden, injected = states.inputs(active_start)
                    else:
                        hidden = torch.stack(
                            pending.continuation_hidden_rows[active_start:]
                        )
                        injected = torch.stack(
                            pending.continuation_injected_rows[active_start:]
                        )
                    for role, role_stage, item, role_ready in role_plan:
                        if role_ready is not None:
                            stream.wait_event(role_ready)
                        if first_role and timing:
                            pending.continuation_overlap_start.record(stream)
                        first_role = False
                        shadow, prefix, reserved, positions, mask, cache_locs, _markers = item
                        output = graph.execute_raven_q1_role(
                            role, role_stage, active_width, ids, positions, mask,
                            shadow.req_pool_idx, prefix, cache_locs, hidden, injected,
                        )
                        shadow.seq_len = prefix + active_width
                        if role == "core":
                            pending.target_core_rows += active_width
                            pending.target_core_launches += 1
                            if states is not None:
                                states.update(active_start, output)
                                hidden, injected = states.inputs(active_start)
                            else:
                                pending.continuation_hidden_rows[active_start:] = [
                                    output[0][index].clone()
                                    for index in range(active_width)
                                ]
                                pending.continuation_injected_rows[active_start:] = [
                                    output[1][index].clone()
                                    for index in range(active_width)
                                ]
                                hidden = torch.stack(
                                    pending.continuation_hidden_rows[active_start:]
                                )
                                injected = torch.stack(
                                    pending.continuation_injected_rows[active_start:]
                                )
                        elif role == "post":
                            pending.target_post_rows += active_width
                            logits = output.clone()
                if logits is None and pending.continuation_target_stage == self.stages:
                    raise RuntimeError("Raven continuation omitted final post readout")
                pending.continuation_logits = logits
                if states is not None:
                    pending.continuation_hidden_rows, pending.continuation_injected_rows = states.rows()
                    pending.continuation_hidden = states.hidden
                    pending.continuation_injected = states.injected
                    pending.keepalive += (states.hidden, states.injected)
                else:
                    pending.continuation_hidden = torch.stack(
                        pending.continuation_hidden_rows
                    )
                    pending.continuation_injected = torch.stack(
                        pending.continuation_injected_rows
                    )
                if timing:
                    pending.continuation_overlap_end.record(stream)
                pending.continuation_done.record(stream)
            return True
        except BaseException:
            torch.cuda.current_stream(self.runner.device).synchronize()
            stream.synchronize()
            self._discard_raven_block_continuation_batch(pending)
            pending.continuation_done = None
            pending.continuation_ready = None
            pending.continuation_plan = None
            pending.continuation_hidden_rows = []
            pending.continuation_injected_rows = []
            logger.exception("Raven block continuation tail launch was abandoned")
            return False

    def _raven_block_shadow_id(self, branch: int, stage: int) -> int:
        """Return a stable temporary branch ID unique to a Raven block stage."""
        return -((1 << 58) + branch * (self.stages + 1) + stage + 1)

    def _prepare_raven_q1_block_role(
        self, role: str, stage: int, parent_branch: int, shadow_branch: int,
        tree: DraftTree,
    ):
        """Allocate one causal suffix role below its latest completed ancestor."""
        graph = self.runner.decode_cuda_graph_runner
        controller = getattr(self, "_raven_private_controller", None)
        if controller is not None and controller.async_k:
            controller.wait_kv(role, stage, (parent_branch,))
        width = tree.node_count
        mapping = self.runner.req_to_token_pool.req_to_token
        parent_node = self.branch_manager._branch_nodes.get(parent_branch)
        parent_parent = (
            None if parent_node is None or parent_node.parent is None
            else parent_node.parent.branch_id
        )
        parent = self.branch_manager.get_or_create_cursors(
            role, [stage], [parent_branch], [parent_parent]
        )[0]
        shadow = self.branch_manager.get_or_create_cursors(
            role, [stage], [shadow_branch], [parent_branch]
        )[0]
        prefix = parent.seq_len
        if prefix + width > mapping.shape[1]:
            raise ValueError("Raven block exceeds request mapping capacity")
        if parent.pending_parent_req_pool_idx is not None:
            mapping[parent.req_pool_idx, :prefix].copy_(
                mapping[parent.pending_parent_req_pool_idx, :prefix]
            )
            parent.pending_parent_req_pool_idx = None
        if shadow.seq_len != prefix:
            raise RuntimeError("Raven block shadow cursor has wrong causal prefix")
        mapping[shadow.req_pool_idx, :prefix].copy_(
            mapping[parent.req_pool_idx, :prefix]
        )
        shadow.pending_parent_req_pool_idx = None
        reserved = tuple(graph.decode_slots.allocate(width))
        cache_locs = torch.empty(width, dtype=torch.int64, device=self.runner.device)
        markers = torch.zeros(width, dtype=torch.int32, device=self.runner.device)
        allocate_decode_slots(
            graph.decode_slots.free_slots,
            graph.decode_slots.allocation_cursor,
            markers, cache_locs,
        )
        shadow.owned_kv_slots.extend(reserved)
        positions = tree.absolute_positions(prefix, width=width).to(self.runner.device)
        mask = tree.custom_mask(prefix, width=width).to(self.runner.device)
        return shadow, prefix, reserved, positions, mask, cache_locs, markers

    @torch.inference_mode()
    def _launch_raven_q1_block_prefix_legacy(
        self, lane: PipelineLane, block: VerifiedQ1Block,
    ) -> PendingRavenQ1Block:
        """Start suffix verification up to the anchor's current wavefront stage."""
        graph = self.runner.decode_cuda_graph_runner
        if lane.parent_branch is None or len(block.nodes) < 2:
            raise ValueError("Raven block prefix needs a parent and nonempty suffix")
        suffix_tokens = tuple(node.token for node in block.nodes[1:])
        width = len(suffix_tokens)
        if ("core", 0, width) not in graph.raven_q1_role_graphs:
            raise ValueError(f"Raven block suffix width {width} was not captured")
        tree = DraftTree.from_chain(suffix_tokens)
        ids = torch.tensor(
            suffix_tokens, dtype=graph.input_ids.dtype, device=self.runner.device
        )
        shadow_branch = -(1 << 59) - lane.branch
        if shadow_branch in self.branch_manager._branch_nodes:
            raise RuntimeError("Raven block shadow branch ID collision")
        current = torch.cuda.current_stream(self.runner.device)
        ready = torch.cuda.Event()
        done = torch.cuda.Event()
        records = []
        keepalive: tuple[Tensor, ...] = (ids,)
        first_stage = self.endpoint_stages[0] + 1
        next_stage = min(lane.stage, self.stages - 1)
        try:
            # The current ordinary cycle computes [lane.stage, lane.stage+K).
            # Earlier stages reuse the live root lane's just-produced KV.
            plan = []
            for stage in range(first_stage, next_stage):
                roles = [("core", stage)]
                if stage in self.endpoint_stages:
                    roles.append(("post", stage))
                for role, role_stage in roles:
                    item = self._prepare_raven_q1_block_role(
                        PendingRavenQ1Block(
                            lane_branch=lane.branch,
                            parent_branch=lane.parent_branch,
                            shadow_branch=shadow_branch,
                            tree=tree,
                            tokens=suffix_tokens,
                            ids=ids,
                            hidden=block.hidden[1:],
                            injected=block.injected[1:],
                            next_stage=next_stage,
                            records=[], ready=ready, done=done,
                            stream=getattr(graph, "q1_tree_stream", current),
                            keepalive=(),
                        ),
                        role, role_stage,
                    )
                    plan.append((role, role_stage, item))
                    shadow, prefix, reserved, positions, mask, cache_locs, markers = item
                    records.append((role, role_stage, shadow, prefix, reserved))
                    keepalive += (positions, mask, cache_locs, markers)
            ready.record(current)
            stream = getattr(graph, "q1_tree_stream", None)
            if stream is None:
                stream = torch.cuda.Stream(device=self.runner.device)
                graph.q1_tree_stream = stream
            stream.wait_event(ready)
            pending = PendingRavenQ1Block(
                lane_branch=lane.branch,
                parent_branch=lane.parent_branch,
                shadow_branch=shadow_branch,
                tree=tree,
                tokens=suffix_tokens,
                ids=ids,
                hidden=block.hidden[1:],
                injected=block.injected[1:],
                next_stage=next_stage,
                records=records,
                ready=ready,
                done=done,
                stream=stream,
                keepalive=keepalive + (block.hidden, block.injected),
            )
            with torch.cuda.stream(stream):
                for role, role_stage, item in plan:
                    shadow, prefix, reserved, positions, mask, cache_locs, markers = item
                    output = graph.execute_raven_q1_role(
                        role, role_stage, width, ids, positions, mask,
                        shadow.req_pool_idx, prefix, cache_locs,
                        pending.hidden, pending.injected,
                    )
                    shadow.seq_len = prefix + width
                    if role == "core":
                        pending.hidden, pending.injected = output
                done.record(stream)
            return pending
        except BaseException:
            if hasattr(graph, "q1_tree_stream"):
                graph.q1_tree_stream.synchronize()
            current.synchronize()
            for _, _, shadow, _, reserved in records:
                owned = set(shadow.owned_kv_slots)
                graph.release_decode_slots(slot for slot in reserved if slot in owned)
                shadow.owned_kv_slots.clear()
            if shadow_branch in self.branch_manager._branch_nodes:
                self.branch_manager.discard_branches((shadow_branch,))
            raise

    @torch.inference_mode()
    def _discard_raven_q1_block_prefix_legacy(self, pending: PendingRavenQ1Block) -> None:
        """Wait for an abandoned async suffix and return its temporary KV slots."""
        graph = self.runner.decode_cuda_graph_runner
        pending.done.synchronize()
        for _, _, shadow, _, reserved in pending.records:
            owned = set(shadow.owned_kv_slots)
            graph.release_decode_slots(slot for slot in reserved if slot in owned)
            shadow.owned_kv_slots.clear()
        if pending.shadow_branch in self.branch_manager._branch_nodes:
            self.branch_manager.discard_branches((pending.shadow_branch,))

    @torch.inference_mode()
    def _execute_raven_block_plan(self, pending, plan):
        """Execute private block roles, grouping K cores only when causal-safe."""
        graph = self.runner.decode_cuda_graph_runner
        stride = self.runner.pipeline_schedule.step_size if os.environ.get("LOOPAHEAD_RAVEN_BLOCK_CORE_GROUP", "0") == "1" else 1
        states = (_RavenBlockStates(pending.hidden_rows, pending.injected_rows)
                  if os.environ.get("LOOPAHEAD_RAVEN_BLOCK_DENSE_STATE", "0") == "1" else None)
        logits = None
        controller = getattr(self, "_raven_private_controller", None)
        span = controller.normal_span_start() if controller is not None and controller.async_timing else None
        window_span = None
        if controller is not None and getattr(controller, "role_window", False) and controller.async_timing:
            window_span = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            window_span[0].record(pending.stream)
        for group in core_plan_groups(plan, stride):
            _, active_start, ids, _ = group[0]
            width = len(pending.tokens) - active_start
            if states is not None:
                hidden, injected = states.inputs(active_start)
            else:
                hidden = torch.stack(pending.hidden_rows[active_start:])
                injected = torch.stack(pending.injected_rows[active_start:])
            core_items = [item[3][0][2] for item in group]
            if len(group) > 1:
                output = graph.execute_raven_core_group(width, ids, core_items, hidden, injected)
                pending.target_core_group_launches += 1
                pending.target_core_group_rows += width * len(group)
            else:
                shadow, prefix, _, positions, mask, cache_locs, _ = core_items[0]
                output = graph.execute_raven_q1_role("core", group[0][0], width, ids, positions, mask,
                                                    shadow.req_pool_idx, prefix, cache_locs, hidden, injected)
            pending.target_core_rows += width * len(group)
            pending.target_core_launches += 1
            for item, (_, _, _, role_plan) in zip(core_items, group, strict=True):
                item[0].seq_len = item[1] + width
                event = (pending.block_role_events or {}).get(("core", role_plan[0][1]))
                if event is not None:
                    event.record(pending.stream)
            if states is not None:
                states.update(active_start, output)
                hidden, injected = states.inputs(active_start)
            else:
                pending.hidden_rows[active_start:] = [output[0][i].clone() for i in range(width)]
                pending.injected_rows[active_start:] = [output[1][i].clone() for i in range(width)]
                hidden = torch.stack(pending.hidden_rows[active_start:])
                injected = torch.stack(pending.injected_rows[active_start:])
            for role, stage, item in group[-1][3][1:]:
                shadow, prefix, _, positions, mask, cache_locs, _ = item
                logits = graph.execute_raven_q1_role(role, stage, width, ids, positions, mask,
                                                     shadow.req_pool_idx, prefix, cache_locs, hidden, injected)
                shadow.seq_len = prefix + width
                pending.target_post_rows += width
                event = (pending.block_role_events or {}).get((role, stage))
                if event is not None:
                    event.record(pending.stream)
        if states is not None:
            pending.hidden_rows, pending.injected_rows = states.rows()
            pending.keepalive += (states.hidden, states.injected)
        if span is not None:
            controller.normal_span_end(span, kind="block")
        if window_span is not None:
            window_span[1].record(pending.stream)
            pending.role_window_span = window_span
        return logits

    @torch.inference_mode()
    def launch_raven_q1_block_prefix(
        self, lane: PipelineLane, block: VerifiedQ1Block,
        lanes: Sequence[PipelineLane] = (),
    ) -> PendingRavenQ1Block:
        """Take over suffix lanes at their current depths instead of replaying them."""
        graph = self.runner.decode_cuda_graph_runner
        if lane.parent_branch is None or len(block.nodes) < 2:
            raise ValueError("Raven block prefix needs a parent and nonempty suffix")
        suffix_tokens = tuple(node.token for node in block.nodes[1:])
        width = len(suffix_tokens)
        if ("core", 0, width) not in graph.raven_q1_role_graphs:
            raise ValueError(f"Raven block suffix width {width} was not captured")

        path_lanes: list[PipelineLane | None] = [lane]
        for offset, token in enumerate(suffix_tokens, start=1):
            expected_context = lane.context + suffix_tokens[:offset]
            match = max((item for item in lanes if (
                item.index == lane.index + offset
                and item.token == token
                and item.context == expected_context
                and item.state is not None
                and self.endpoint_stages[0] + 1 <= item.stage <= lane.stage
            )), key=lambda item: item.stage, default=None)
            path_lanes.append(match)

        # The block-tail continuation is the first ordinary lane after the
        # LOOPAHEAD path. Its token is not known to be correct until the block's
        # final readout, so select by full-history prefix and validate the last
        # token only after target verification. Require an already staged lane:
        # a stage-zero bonus is handled by the existing cached-bonus path.
        continuation_prefix = lane.context + suffix_tokens
        continuation_index = lane.index + len(block.nodes)
        continuation_candidates = (
            [
                item for item in lanes
                if item.index == continuation_index
                and len(item.context) == len(continuation_prefix) + 1
                and item.context[:-1] == continuation_prefix
                and item.stage > 0
                and item.stage < min(lane.stage, self.stages - 1)
                and item.state is not None
            ]
            if os.environ.get("LOOPAHEAD_RAVEN_Q1_BLOCK_TAIL_ADVANCE", "0") == "1"
            else []
        )
        continuation_lane = max(
            continuation_candidates, key=lambda item: item.stage, default=None
        )

        q1_next_stage = self.endpoint_stages[0] + 1
        root_stage = min(lane.stage, self.stages - 1)
        hidden_bank = graph.recurrent_hidden_bank
        injected_bank = graph.recurrent_injected_bank
        hidden_rows: list[Tensor] = []
        injected_rows: list[Tensor] = []
        progress: list[int] = []
        path_branches: list[int | None] = [lane.branch]
        for offset, path_lane in enumerate(path_lanes[1:], start=1):
            path_branches.append(None if path_lane is None else path_lane.branch)
            if (
                path_lane is not None
                and path_lane.state is not None
                and q1_next_stage <= path_lane.stage <= root_stage
            ):
                progress.append(path_lane.stage)
                hidden_rows.append(hidden_bank[path_lane.state].detach().clone())
                if injected_bank is None:
                    raise ValueError("Raven block expected recurrent injected state")
                injected_rows.append(injected_bank[path_lane.state].detach().clone())
            else:
                # A q1-prefetched or not-yet-born node starts from the cached
                # early-loop state; no ordinary later-loop work exists to reuse.
                progress.append(q1_next_stage)
                hidden_rows.append(block.hidden[offset].detach().clone())
                injected_rows.append(block.injected[offset].detach().clone())

        # The selected LOOPAHEAD chain advances monotonically toward shallower
        # stages. If a noncanonical lane slips into it, safely restart that
        # suffix from the cached q1 states rather than building a bad prefix.
        if any(left < right for left, right in zip(progress, progress[1:])):
            progress = [q1_next_stage] * width
            hidden_rows = [block.hidden[i + 1].detach().clone() for i in range(width)]
            injected_rows = [block.injected[i + 1].detach().clone() for i in range(width)]

        current = torch.cuda.current_stream(self.runner.device)
        ready = torch.cuda.Event()
        done = torch.cuda.Event()
        prefix_done = torch.cuda.Event()
        stream = getattr(graph, "q1_tree_stream", None)
        if stream is None:
            stream = torch.cuda.Stream(device=self.runner.device)
            graph.q1_tree_stream = stream
        pending = PendingRavenQ1Block(
            lane_branch=lane.branch,
            parent_branch=lane.parent_branch,
            tokens=suffix_tokens,
            path_branches=tuple(path_branches),
            progress=tuple(progress),
            hidden_rows=hidden_rows,
            injected_rows=injected_rows,
            root_stage=root_stage,
            records=[],
            shadow_branches=set(),
            ready=ready,
            done=done,
            stream=stream,
            keepalive=tuple((*hidden_rows, *injected_rows, block.hidden, block.injected)),
            prefix_done=prefix_done,
            block_role_events={},
            continuation_lane=continuation_lane,
            continuation_records=[],
            continuation_shadow_branches=set(),
        )
        plan = []
        try:
            for stage in range(q1_next_stage, min(progress)):
                roles = [("core", stage)]
                if stage in self.endpoint_stages:
                    roles.append(("post", stage))
                pending.records.extend(
                    (role, role_stage, None, None, 0, (), width)
                    for role, role_stage in roles
                )
            for stage in range(min(progress), root_stage):
                active_start = next(
                    (index for index, value in enumerate(progress) if value <= stage),
                    width,
                )
                roles = [("core", stage)]
                if stage in self.endpoint_stages:
                    roles.append(("post", stage))
                if active_start == width:
                    # All rows already exist in the ordinary wavefront; record
                    # a transfer-only stage so accepted KV can be compacted
                    # into the committed root timeline without another pass.
                    pending.records.extend(
                        (role, role_stage, None, None, 0, (), width)
                        for role, role_stage in roles
                    )
                    continue
                prefix_branch = path_branches[active_start]
                if prefix_branch is None:
                    raise RuntimeError("Raven block frontier lost its cached parent lane")
                active_tokens = suffix_tokens[active_start:]
                active_tree = DraftTree.from_chain(active_tokens)
                ids = torch.tensor(
                    active_tokens, dtype=graph.input_ids.dtype,
                    device=self.runner.device,
                )
                shadow_branch = self._raven_block_shadow_id(lane.branch, stage)
                role_plan = []
                for role, role_stage in roles:
                    item = self._prepare_raven_q1_block_role(
                        role, role_stage, prefix_branch, shadow_branch, active_tree
                    )
                    shadow, prefix, reserved, positions, mask, cache_locs, markers = item
                    pending.records.append((
                        role, role_stage, shadow_branch, shadow, prefix,
                        reserved, active_start,
                    ))
                    pending.shadow_branches.add(shadow_branch)
                    role_plan.append((role, role_stage, item))
                    pending.keepalive += (ids, positions, mask, cache_locs, markers)
                    self._stage_raven_block_shadow_slots(
                        pending, shadow, prefix, reserved
                    )
                    controller = getattr(self, "_raven_private_controller", None)
                    if controller is not None and getattr(controller, "role_window", False):
                        pending.block_role_events[(role, role_stage)] = torch.cuda.Event()
                plan.append((stage, active_start, ids, role_plan))

            ready.record(current)
            stream.wait_event(ready)
            with torch.cuda.stream(stream):
                self._execute_raven_block_plan(pending, plan)
                done.record(stream)
                prefix_done.record(stream)
            return pending
        except BaseException:
            current.synchronize()
            stream.synchronize()
            for _, _, _, shadow, _, reserved, _ in pending.records:
                if shadow is None:
                    continue
                owned = set(shadow.owned_kv_slots)
                graph.release_decode_slots(slot for slot in reserved if slot in owned)
                shadow.owned_kv_slots.clear()
            if pending.shadow_branches:
                self.branch_manager.discard_branches(tuple(pending.shadow_branches))
            raise

    @torch.inference_mode()
    def queue_raven_q1_block_fused_final(
        self,
        lane: PipelineLane,
        pending: PendingRavenQ1Block,
        root_state_slot: int,
        root_core_ready: torch.cuda.Event,
    ) -> None:
        """Finish the suffix tail and root final readout in one causal post graph.

        The ordinary final-cycle core work for the root remains authoritative;
        only its final post row is withheld. Suffix rows take over the remaining
        core stages, then root and suffix rows share one causal final-post graph.
        This avoids a separate root post launch plus a suffix-only tail readout.
        """
        graph = self.runner.decode_cuda_graph_runner
        suffix_width = len(pending.tokens)
        full_width = suffix_width + 1
        final_stage = self.stages - 1
        root_stage = pending.root_stage
        if ("core", 0, suffix_width) not in graph.raven_q1_role_graphs:
            raise ValueError("Raven fused final is missing its suffix core graph")
        post_graph_stage = self.runner.server_args.recurrent_step_size - 1
        if ("post", post_graph_stage, full_width) not in graph.raven_q1_role_graphs:
            raise ValueError(
                f"Raven fused final width {full_width} was not captured for post"
            )

        current = torch.cuda.current_stream(self.runner.device)
        root_hidden = graph.recurrent_hidden_bank[root_state_slot].detach().clone()
        if graph.recurrent_injected_bank is None:
            raise ValueError("Raven fused final expected recurrent injected state")
        root_injected = graph.recurrent_injected_bank[root_state_slot].detach().clone()
        suffix_tree = DraftTree.from_chain(pending.tokens)
        full_tokens = (lane.token, *pending.tokens)
        full_tree = DraftTree.from_chain(full_tokens)
        ids = torch.tensor(
            pending.tokens, dtype=graph.input_ids.dtype, device=self.runner.device
        )
        shadow_branch = self._raven_block_shadow_id(lane.branch, final_stage)
        final_item = self._prepare_raven_q1_block_role(
            "post", final_stage, lane.branch, shadow_branch, full_tree
        )
        final_shadow, final_prefix, final_reserved, positions, mask, cache_locs, markers = final_item
        pending.records.append((
            "post", final_stage, shadow_branch, final_shadow, final_prefix,
            final_reserved, 0,
        ))
        pending.shadow_branches.add(shadow_branch)
        pending.keepalive += (
            root_hidden, root_injected, ids, positions, mask,
            cache_locs, markers,
        )
        ready = torch.cuda.Event()
        ready.record(current)
        stream = pending.stream
        stream.wait_event(pending.prefix_done or pending.done)
        stream.wait_event(root_core_ready)
        stream.wait_event(ready)
        done = torch.cuda.Event()
        try:
            with torch.cuda.stream(stream):
                hidden = torch.stack(pending.hidden_rows)
                injected = torch.stack(pending.injected_rows)
                for stage in range(root_stage, self.stages):
                    core_shadow_branch = self._raven_block_shadow_id(
                        lane.branch, stage
                    )
                    core_item = self._prepare_raven_q1_block_role(
                        "core", stage, lane.branch, core_shadow_branch, suffix_tree
                    )
                    core_shadow, prefix, reserved, row_positions, row_mask, row_locs, row_markers = core_item
                    pending.records.append((
                        "core", stage, core_shadow_branch, core_shadow, prefix,
                        reserved, 0,
                    ))
                    pending.shadow_branches.add(core_shadow_branch)
                    pending.keepalive += (row_positions, row_mask, row_locs, row_markers)
                    output = graph.execute_raven_q1_role(
                        "core", stage, suffix_width, ids, row_positions, row_mask,
                        core_shadow.req_pool_idx, prefix, row_locs, hidden, injected,
                    )
                    core_shadow.seq_len = prefix + suffix_width
                    pending.target_core_rows += suffix_width
                    pending.target_core_launches += 1
                    hidden, injected = output
                    pending.hidden_rows = [hidden[i].clone() for i in range(suffix_width)]
                    pending.injected_rows = [injected[i].clone() for i in range(suffix_width)]

                    if stage in self.endpoint_stages and stage != final_stage:
                        post_shadow_branch = self._raven_block_shadow_id(
                            lane.branch, stage
                        )
                        post_item = self._prepare_raven_q1_block_role(
                            "post", stage, lane.branch, post_shadow_branch, suffix_tree
                        )
                        post_shadow, post_prefix, post_reserved, post_positions, post_mask, post_locs, post_markers = post_item
                        pending.records.append((
                            "post", stage, post_shadow_branch, post_shadow,
                            post_prefix, post_reserved, 0,
                        ))
                        pending.shadow_branches.add(post_shadow_branch)
                        pending.keepalive += (
                            post_positions, post_mask, post_locs, post_markers,
                        )
                        graph.execute_raven_q1_role(
                            "post", stage, suffix_width, ids, post_positions,
                            post_mask, post_shadow.req_pool_idx, post_prefix,
                            post_locs, hidden, injected,
                        )
                        post_shadow.seq_len = post_prefix + suffix_width
                        pending.target_post_rows += suffix_width

                # The root row has already completed ordinary core work. Its
                # withheld post row leads the suffix rows under an exact chain
                # mask, so every suffix prediction is conditional on that root.
                full_hidden = torch.cat((root_hidden.unsqueeze(0), hidden), dim=0)
                full_injected = torch.cat((root_injected.unsqueeze(0), injected), dim=0)
                logits = graph.execute_raven_q1_role(
                    "post", final_stage, full_width,
                    full_tree.padded_tokens(full_width, 0).to(self.runner.device),
                    positions, mask, final_shadow.req_pool_idx, final_prefix,
                    cache_locs, full_hidden, full_injected,
                )
                final_shadow.seq_len = final_prefix + full_width
                pending.target_post_rows += full_width
                pending.fused_final_logits = logits[0]
                pending.fused_suffix_logits = logits[1:]
                pending.fused_final_post_stage = final_stage
                done.record(stream)
            pending.fused_final_done = done
        except BaseException:
            stream.synchronize()
            self.discard_raven_q1_block_prefix(pending)
            raise

    @torch.inference_mode()
    def discard_raven_q1_block_prefix(self, pending: PendingRavenQ1Block) -> None:
        """Wait for a parked suffix batch and return its temporary KV slots."""
        graph = self.runner.decode_cuda_graph_runner
        controller = getattr(self, "_raven_private_controller", None)
        if controller is not None:
            controller.before_block_kv_release(pending)
        pending.done.synchronize()
        if pending.fused_final_done is not None:
            pending.fused_final_done.synchronize()
        if pending.continuation_done is not None:
            pending.continuation_done.synchronize()
        all_records = [*pending.records, *(pending.continuation_records or ())]
        for _, _, _, shadow, _, reserved, _ in all_records:
            if shadow is None:
                continue
            owned = set(shadow.owned_kv_slots)
            graph.release_decode_slots(slot for slot in reserved if slot in owned)
            shadow.owned_kv_slots.clear()
        shadow_branches = set(pending.shadow_branches)
        shadow_branches.update(pending.continuation_shadow_branches or ())
        if shadow_branches:
            self.branch_manager.discard_branches(tuple(shadow_branches))

    @torch.inference_mode()
    def verify_q1_block(
        self,
        lane: PipelineLane,
        block: VerifiedQ1Block,
        pending: PendingQ1BlockPrefix | None = None,
        *,
        commit: bool = True,
        timing_out: dict[str, float] | None = None,
    ) -> Q1BlockVerification:
        """Run every remaining Ouro loop on the whole q1 path at once.

        The parent has reached final, so its KV exists at every remaining
        recurrence depth. Existing single-token child KV at q2/q3 is replaced
        by a causal TARGET_VERIFY block on the same child timeline. Only the
        final-accepted prefix is retained; the first mismatch supplies the
        authoritative correction token.
        """
        if lane.parent_branch is None or self.stages < 4 or self.endpoint_stages[:2] != (0, 1):
            raise ValueError("q1 block continuation requires at least four loops with q1=0, q2=1")
        graph = self.runner.decode_cuda_graph_runner
        if not hasattr(graph, "q1_block_stages"):
            raise RuntimeError("q1 block continuation graphs were not captured")
        count = len(block.nodes)
        width = count
        if not 1 <= count <= width or block.hidden.shape[0] != count:
            raise ValueError("q1 block length/hidden state mismatch")
        tokens = tuple(node.token for node in block.nodes)
        mapping = self.runner.req_to_token_pool.req_to_token
        records: list[
            tuple[TimelineCursor, int, tuple[int, ...], Tensor | None, Tensor | None, int]
        ] = []
        try:
            if pending is not None:
                if pending.lane_branch != lane.branch or count > width:
                    raise ValueError("q1 block prefix belongs to another lane")
                # The executor synchronizes this event before collecting phase
                # timings and calling the verifier; do not block on it twice.
                if pending.final_logits is None or len(pending.records) != self.stages - 1:
                    raise RuntimeError("q1 block final-stage precompute is incomplete")
                records = [
                    (cursor, prefix, reserved, None, None, path_offset)
                    for cursor, prefix, reserved, path_offset in pending.records
                ]
                logits = pending.final_logits
            else:
                tree = DraftTree.from_chain(tokens)
                state = torch.zeros_like(graph.q1_block_stage_capture(1, width)[4])
                state[:count].copy_(block.hidden)
                logits = None
                for stage in range(1, self.stages):
                    parent = self.branch_manager.get_or_create_cursors(
                        "core", [stage], [lane.parent_branch], [None]
                    )[0]
                    cursor = self.branch_manager.get_or_create_cursors(
                        "core", [stage], [lane.branch], [lane.parent_branch]
                    )[0]
                    prefix = parent.seq_len
                    if cursor.seq_len not in (prefix, prefix + 1):
                        raise RuntimeError("q1 block child cursor is not at its root token")
                    if prefix + width > mapping.shape[1]:
                        raise ValueError("q1 block exceeds request mapping capacity")
                    # The ordinary wavefront may already have processed the root
                    # at q2/q3. Its child-only KV is no longer needed after the
                    # parent's final decision selected this block.
                    if cursor.owned_kv_slots:
                        graph.release_decode_slots(tuple(cursor.owned_kv_slots))
                        cursor.owned_kv_slots.clear()
                    cursor.seq_len = prefix
                    mapping[cursor.req_pool_idx, :prefix].copy_(
                        mapping[parent.req_pool_idx, :prefix]
                    )
                    cursor.pending_parent_req_pool_idx = None
                    reserved = tuple(graph.decode_slots.allocate(width))
                    cache_locs = torch.empty(
                        width, dtype=torch.int64, device=self.runner.device
                    )
                    markers = torch.zeros(
                        width, dtype=torch.int32, device=self.runner.device
                    )
                    allocate_decode_slots(
                        graph.decode_slots.free_slots,
                        graph.decode_slots.allocation_cursor,
                        markers,
                        cache_locs,
                    )
                    records.append((cursor, prefix, reserved, cache_locs, markers, 0))
                    positions = tree.absolute_positions(
                        prefix, width=width
                    ).to(self.runner.device)
                    custom_mask = self._block_attention_mask(tree, prefix, width)
                    state, logits = graph.execute_q1_block_stage(
                        stage, state, positions, custom_mask,
                        cursor.req_pool_idx, prefix, cache_locs,
                    )
            if logits is None:
                raise RuntimeError("final block graph returned no logits")
            finite_started = time.perf_counter() if timing_out is not None else None
            finite = bool(torch.isfinite(logits[:count]).all().item())
            if timing_out is not None:
                assert finite_started is not None
                timing_out["finite_check_ms"] = (
                    time.perf_counter() - finite_started
                ) * 1000
            if not finite:
                raise NonFiniteQ1Block("q1 block final logits are non-finite")
            argmax_started = time.perf_counter() if timing_out is not None else None
            predictions = tuple(map(int, logits[:count].argmax(dim=-1).tolist()))
            if timing_out is not None:
                assert argmax_started is not None
                timing_out["argmax_readback_ms"] = (
                    time.perf_counter() - argmax_started
                ) * 1000
            accepted = 1
            while accepted < count and tokens[accepted] == predictions[accepted - 1]:
                accepted += 1
            next_token = predictions[accepted - 1]
            if os.environ.get("LOOPAHEAD_TRACE_BLOCK_COMMITS") == "1":
                top_values, top_ids = logits[:count].float().topk(2, dim=-1)
                logger.warning(
                    "q1_block_logits_trace index=%d commit=%s accepted=%d "
                    "tokens=%s top2_ids=%s top2_values=%s",
                    lane.index, commit, accepted, tokens,
                    top_ids.tolist(), top_values.tolist(),
                )
            if not commit:
                cleanup_started = time.perf_counter() if timing_out is not None else None
                # Diagnostic-only path: preserve the ordinary q1/q2/q3 branch
                # and release every private block KV row after collecting the
                # stage-3 predictions. The normal wavefront remains the source
                # of committed tokens and later serves as the reference.
                for cursor, prefix, reserved, *_, path_offset in records:
                    graph.release_decode_slots(reserved)
                    reserved_set = set(reserved)
                    cursor.owned_kv_slots[:] = [
                        slot for slot in cursor.owned_kv_slots
                        if slot not in reserved_set
                    ]
                    cursor.seq_len = prefix + max(path_offset, 0)
                if pending is not None:
                    pending.records.clear()
                records = []
                if timing_out is not None:
                    assert cleanup_started is not None
                    timing_out["shadow_cleanup_ms"] = (
                        time.perf_counter() - cleanup_started
                    ) * 1000
                return Q1BlockVerification(accepted, next_token, predictions)
            kv_commit_started = time.perf_counter() if timing_out is not None else None
            if pending is not None:
                shadow_records = tuple(pending.records)
                pending.records.clear()
                records = []
                for stage, (shadow_cursor, prefix, reserved, path_offset) in enumerate(shadow_records, start=1):
                    child = self.branch_manager.get_or_create_cursors(
                        "core", [stage],
                        [lane.branch], [lane.parent_branch],
                    )[0]
                    if path_offset == 1:
                        root_slot = (
                            pending.root_reused_slots.get(stage)
                            if pending.root_reused_slots is not None
                            else None
                        )
                        if root_slot is None and stage == 1:
                            root_slot = pending.stage1_root_slot
                        if root_slot is None:
                            raise RuntimeError(
                                f"missing reused root KV slot for loop {stage}"
                            )
                        discarded_slots = tuple(
                            slot for slot in child.owned_kv_slots if slot != root_slot
                        )
                        graph.release_decode_slots(discarded_slots)
                        child.owned_kv_slots[:] = [
                            slot for slot in child.owned_kv_slots if slot == root_slot
                        ]
                        if root_slot not in child.owned_kv_slots:
                            child.owned_kv_slots.append(root_slot)
                    elif child.owned_kv_slots:
                        graph.release_decode_slots(tuple(child.owned_kv_slots))
                        child.owned_kv_slots.clear()
                    base_prefix = prefix - path_offset
                    mapping[child.req_pool_idx, :base_prefix].copy_(
                        mapping[shadow_cursor.req_pool_idx, :base_prefix]
                    )
                    if path_offset > 0:
                        mapping[child.req_pool_idx, base_prefix].copy_(
                            mapping[shadow_cursor.req_pool_idx, base_prefix]
                        )
                    child.pending_parent_req_pool_idx = None
                    records.append((child, prefix, reserved, None, None, path_offset))
                    shadow_cursor.owned_kv_slots.clear()
            for cursor, prefix, reserved, _, _, path_offset in records:
                accepted_rows = max(0, accepted - path_offset)
                write_prefix = prefix
                if accepted_rows:
                    mapping[cursor.req_pool_idx, write_prefix : write_prefix + accepted_rows].copy_(
                        torch.tensor(
                            reserved[:accepted_rows], dtype=mapping.dtype,
                            device=mapping.device,
                        )
                    )
                graph.release_decode_slots(reserved[accepted_rows:])
                cursor.owned_kv_slots.extend(reserved[:accepted_rows])
                cursor.seq_len = (write_prefix - path_offset) + accepted
            q1_cursor = self.branch_manager.get_or_create_cursors(
                "core", [0], [lane.branch], [lane.parent_branch]
            )[0]
            q1_prefix = q1_cursor.seq_len - 1
            if q1_prefix < 0:
                raise RuntimeError("q1 block root cursor has no verified token")
            rejected_slots = {node.kv_slot for node in block.nodes[accepted:]}
            if rejected_slots:
                q1_cursor.owned_kv_slots[:] = [
                    slot for slot in q1_cursor.owned_kv_slots if slot not in rejected_slots
                ]
                graph.release_decode_slots(rejected_slots)
            q1_cursor.seq_len = q1_prefix + accepted
            if timing_out is not None:
                assert kv_commit_started is not None
                timing_out["kv_commit_ms"] = (
                    time.perf_counter() - kv_commit_started
                ) * 1000
            return Q1BlockVerification(accepted, next_token, predictions)
        except BaseException:
            torch.cuda.synchronize(self.runner.device)
            cleanup_records = [*records]
            if pending is not None:
                cleanup_records.extend(
                    (cursor, prefix, reserved, None, None, path_offset)
                    for cursor, prefix, reserved, path_offset in pending.records
                )
            for cursor, _, reserved, _, _, _ in cleanup_records:
                owned = set(cursor.owned_kv_slots)
                graph.release_decode_slots(slot for slot in reserved if slot not in owned)
            raise

    def extend_root(
        self,
        role: str,
        cursor: TimelineCursor | None,
        prefix_ids: Sequence[int],
        token_ids: Sequence[int],
        state: RecurrentState | None = None,
        *,
        all_logits: bool = False,
        template: ForwardBatch | None = None,
    ) -> tuple[RecurrentState | LogitsProcessorOutput, ForwardBatch]:
        """Eagerly run one causal draft block, preserving its KV for rollback."""
        if cursor is None:
            if template is None:
                raise ValueError("attention-free role needs an EXTEND template")
            batch = copy(template)
            batch.mark_forward_metadata_ready()
        else:
            batch = self.branch_manager.prepare_root_extend(cursor, prefix_ids, token_ids)
        if all_logits:
            batch.loopahead_all_logits = True
        if state is not None:
            state.positions = batch.positions
        output = self._forward(role, batch, state)
        if cursor is not None:
            cursor.eager_kv_chunks.append((cursor.seq_len, batch.out_cache_loc))
            cursor.seq_len += len(token_ids)
        return output, batch

    def extend_root_pre_and_core0(
        self, prefix_ids: Sequence[int], token_ids: Sequence[int]
    ) -> tuple[RecurrentState, ForwardBatch]:
        """Run the block's pre pass and first recurrent step in causal order."""
        pre_cursors, core_cursors, _ = self.branch_manager.root_cursors()
        if self.has_pre_attention:
            state, _ = self.extend_root("pre", pre_cursors[0], prefix_ids, token_ids)
            state, core_batch = self.extend_root(
                "recurrent", core_cursors[0], prefix_ids, token_ids, state
            )
            return state, core_batch

        core_cursor = core_cursors[0]
        core_batch = self.branch_manager.prepare_root_extend(core_cursor, prefix_ids, token_ids)
        pre_batch = copy(core_batch)
        pre_batch.mark_forward_metadata_ready()
        state = self._forward("pre", pre_batch)
        state.positions = core_batch.positions
        state = self._forward("recurrent", core_batch, state)
        core_cursor.eager_kv_chunks.append((core_cursor.seq_len, core_batch.out_cache_loc))
        core_cursor.seq_len += len(token_ids)
        return state, core_batch

    def _decode(
        self,
        cursors: Sequence[TimelineCursor],
        token_ids: Sequence[int],
        role: str,
        state_input_slots: Sequence[int] | None = None,
        state_output_slots: Sequence[int] | None = None,
        *, upload_cursors: Sequence[TimelineCursor] | None = None,
    ) -> tuple[RecurrentState | LogitsProcessorOutput, ForwardBatch]:
        """Run one token per attention-bearing timeline and advance its cursor.

        cursors and token_ids have equal lengths and matching lane order. role
        selects pre/recurrent/post. Optional state-slot lists index hidden/injected
        banks; they are not KV slots. Return the role output and reusable batch.
        Record each reserved KV slot and increment prefix lengths only after
        _forward returns successfully; this is not a CUDA completion barrier.
        """
        forward_batch, graph_slots = self.batches.decode(role, cursors if upload_cursors is None else upload_cursors,
                                                        token_ids, state_input_slots, state_output_slots)
        output = self._forward(role, forward_batch)
        # The graph has been submitted: record the matching CPU KV ownership.
        # Its mapping kernel handles any pending parent-prefix copy on this pass.
        for cursor, slot in zip(cursors, graph_slots, strict=True):
            cursor.owned_kv_slots.append(slot)
            cursor.pending_parent_req_pool_idx = None
        for cursor in cursors:
            cursor.seq_len += 1
        return output, forward_batch

    def _direct_state_role(
        self,
        role: str,
        template: ForwardBatch,
        batch_size: int,
        metadata_rows: Mapping[MetadataRow, Sequence[int]],
    ) -> RecurrentState | LogitsProcessorOutput:
        """Prepare and replay attention-free pre/post without creating KV timelines.

        template seeds the cached batch on its first use; metadata_rows supplies
        current token/position/state-slot values for batch_size selected lanes.
        Return pre state or post logits; no cursor or KV ownership is advanced.
        """
        forward_batch = self.batches.direct(role, template, batch_size, metadata_rows)
        return self._forward(role, forward_batch)

    def pre_batch(
        self,
        tokens: Sequence[int],
        indexes: Sequence[int],
        branches: Sequence[int],
        parent_branches: Sequence[int | None],
        state_output_slots: Sequence[int],
    ) -> None:
        """Initialize the selected new lanes' hidden states with one pre pass.

        All sequences have matching order and length. tokens are the input IDs;
        indexes are their lanes' next-token completion indices (index=1 means
        the input is completion[0]). branches/parent_branches are logical IDs
        used only when pre has attention. state_output_slots selects GPU bank
        rows receiving pre's hidden and, for Raven, injected state. Return nothing;
        later recurrent graphs read the results from those bank slots.
        """
        if not self.has_pre_attention:
            batch_size = len(tokens)
            self._direct_state_role("pre", self.pre_decode_template, batch_size,
                {
                    MetadataRow.POSITION: [self.prefill_len + index for index in indexes],
                    MetadataRow.TOKEN: tokens,
                    MetadataRow.STATE_OUTPUT: state_output_slots,
                },
            )
            return

        cursors = self.branch_manager.get_or_create_cursors("pre", [0] * len(branches), branches, parent_branches)
        self._decode(cursors, tokens, "pre", state_output_slots=state_output_slots)

    def recurrent(
        self,
        stage_ids: Sequence[int],
        token_ids: Sequence[int],
        branch_ids: Sequence[int],
        parent_branch_ids: Sequence[int | None],
        state_slots: Sequence[int],
    ) -> ForwardBatch:
        """Execute ONE core iteration per lane, using that iteration's KV timeline.

        All sequences share lane order and length. stage_ids are zero-based
        core repetition numbers, not transformer layer IDs. branch IDs select
        logical ancestry; state_slots selects bank rows for both input and output.
        The executor calls this K times per cycle. Return the reusable batch as
        a possible post template; updated hidden states remain in the GPU bank.
        """
        controller = getattr(self, "_raven_private_controller", None)
        if controller is not None and controller.async_k:
            logical = [next((branch for branch, row in controller.rows.items()
                             if row.alias == physical), physical) for physical in branch_ids]
            controller.before_state_use(logical)
            for stage, parent in zip(stage_ids, parent_branch_ids, strict=True):
                controller.wait_kv("core", stage, (parent,))
        positions = getattr(self, '_ordinary_causal_positions', None)
        if positions is not None:
            cursors, views = causal_cursor_views(self.branch_manager, 'core', stage_ids,
                branch_ids, parent_branch_ids, [positions[branch] for branch in branch_ids])
        else:
            cursors = self.branch_manager.get_or_create_cursors("core", stage_ids, branch_ids, parent_branch_ids)
            views = None
        pending = getattr(self, '_joint_q1_pending', None)
        if pending is not None:
            if len(token_ids) != pending.joint_normal_width:
                raise RuntimeError('joint q1 ordinary width changed after launch')
            graph = self.runner.decode_cuda_graph_runner
            joint = (getattr(graph, 'ouro_joint_core', None) if getattr(pending, 'joint_ouro', False)
                     else graph.raven_joint_core)
            forward_batch = joint.execute(self, pending, cursors,
                cursors if views is None else views, token_ids, state_slots)
            self.ordinary_core_graph_launches += 1
            self.ordinary_core_model_batches = getattr(self, 'ordinary_core_model_batches', 0) + 1
            self.joint_core_graph_launches = getattr(self, 'joint_core_graph_launches', 0) + 1
            self.joint_core_batches += 1
            self.joint_core_normal_rows += len(token_ids)
            self.joint_core_tree_rows += pending.graph_width
            if pending.joint_core_steps == self.endpoint_stages[0] + 1:
                self._finish_joint_q1_core(pending)
            return forward_batch
        _, forward_batch = self._decode(cursors, token_ids, "recurrent", state_input_slots=state_slots,
                                       state_output_slots=state_slots, upload_cursors=views)
        self.ordinary_core_graph_launches += 1
        self.ordinary_core_model_batches = getattr(self, 'ordinary_core_model_batches', 0) + 1
        return forward_batch

    def _finish_joint_q1_core(self, pending):
        """Separate core completion from optional shared post publication."""
        if pending.joint_core_steps != self.endpoint_stages[0] + 1:
            raise RuntimeError('joint q1 post before its full core interval')
        if getattr(self, '_joint_q1_post_pending', None) is not None:
            raise RuntimeError('joint q1 post arena already has a pending tree')
        graph = self.runner.decode_cuda_graph_runner
        self._joint_q1_pending = None
        if getattr(pending, 'joint_post_inline', False):
            if not getattr(pending, 'joint_ouro', False) or pending.q1_logits is None:
                raise RuntimeError('inline Ouro post published without logits')
            pending.model_done.record(torch.cuda.current_stream(self.runner.device))
            self.joint_core_inline_post_calls = getattr(self, 'joint_core_inline_post_calls', 0) + 1
            return
        merged = getattr(graph, 'raven_joint_post', None)
        if merged is not None and merged.enabled:
            self._joint_q1_post_pending = pending
            self.joint_post_deferred_calls = getattr(self, 'joint_post_deferred_calls', 0) + 1
            return
        self._queue_standalone_joint_q1_post(pending)

    def _flush_joint_q1_post(self, expected=None):
        """Fallback before the first tree consumer, never discard a ready core."""
        pending = getattr(self, '_joint_q1_post_pending', None)
        if pending is None:
            return
        if expected is not None and expected is not pending:
            raise RuntimeError('joint post selection belongs to a different tree')
        self._queue_standalone_joint_q1_post(pending)
        self._joint_q1_post_pending = None
        self.joint_post_fallback_calls = getattr(self, 'joint_post_fallback_calls', 0) + 1

    def _queue_standalone_joint_q1_post(self, pending):
        """Original independent-stream post, also used by unsupported shapes."""
        graph = self.runner.decode_cuda_graph_runner
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(self.runner.device))
        graph.q1_tree_stream.wait_event(ready)
        with torch.cuda.stream(graph.q1_tree_stream):
            if getattr(pending, 'joint_ouro', False):
                pending.q1_logits = graph.ouro_joint_core.post(pending)
            else:
                role, stage, cursor, prefix, _ = pending.raven_parallel_roles[-1]
                positions, mask, cache_locs = pending.joint_metadata[-1]
                pending.q1_logits = graph.execute_raven_q1_role(role, stage,
                    pending.graph_width, pending.keepalive[0], positions, mask,
                    cursor.req_pool_idx, prefix, cache_locs, pending.hidden,
                    pending.reference_injected,
                    q1_final_prefix_limits=getattr(pending, 'q1_final_prefix_limit', 0))
            pending.model_done.record(graph.q1_tree_stream)
        pending.keepalive += (ready,)

    def post(
        self,
        forward_batch: ForwardBatch,
        rows: Collection[int],
        endpoint_stages: Sequence[int],
        branch_ids: Sequence[int],
        parent_branch_ids: Sequence[int | None],
        state_slots: Sequence[int],
    ) -> LogitsProcessorOutput:
        """Compute next-token logits for selected q1/q2/final lanes, in rows order.

        forward_batch is the last core batch, used as an attention-free template.
        rows contains indices into the full core batch (the caller passes a dict,
        whose keys preserve order). state_slots covers that full batch; select
        only rows' entries. endpoint_stages and both branch-ID sequences already
        cover only the selected lanes in the same order. Endpoint stages are the
        last core iteration before each readout, not a post-layer index.

        Return LogitsProcessorOutput with next_token_logits [len(rows), vocab_size].
        Sampling and final proposal verification happen later in the executor.
        """
        selected_state_slots = [state_slots[row] for row in rows]
        self.ordinary_post_calls = getattr(self, 'ordinary_post_calls', 0) + 1
        receipt = getattr(self, '_stable_post_pending', None)
        if receipt is not None:
            output = receipt.consume(rows, endpoint_stages, branch_ids, parent_branch_ids, state_slots)
            self._stable_post_pending = None
            self.stable_wavefront_consumed_posts = getattr(self, 'stable_wavefront_consumed_posts', 0) + 1
            return output
        if not self.has_post_attention:
            self._flush_joint_q1_post()
            return self._direct_state_role("post", forward_batch, len(rows),
                {MetadataRow.STATE_INPUT: selected_state_slots},
            )

        positions = getattr(self, '_ordinary_causal_positions', None)
        if positions is not None:
            cursors, views = causal_cursor_views(self.branch_manager, 'post', endpoint_stages,
                branch_ids, parent_branch_ids, [positions[branch] for branch in branch_ids])
        else:
            cursors = self.branch_manager.get_or_create_cursors("post", endpoint_stages, branch_ids, parent_branch_ids)
            views = None
        policy = getattr(self, 'q1_final_prefix_policy', None)
        if policy is not None:
            upload_views = cursors if views is None else views
            self._q1_final_post_limits = [policy.plan(self._q1_final_lanes[branch],
                stage=stage, input_position=view.seq_len)
                for branch, stage, view in zip(branch_ids, endpoint_stages, upload_views, strict=True)]
            self._q1_final_post_stages = tuple(endpoint_stages)
        pending = getattr(self, '_joint_q1_post_pending', None)
        if pending is not None:
            merged = self.runner.decode_cuda_graph_runner.raven_joint_post
            if merged.supports(len(rows), pending.graph_width):
                output, tree_logits = merged.execute(self, pending, cursors,
                    cursors if views is None else views, selected_state_slots)
                for name, amount in (('calls', 1), ('graph_launches', 1), ('model_batches_saved', 1),
                                     ('normal_rows', len(rows)), ('tree_rows', pending.graph_width)):
                    key = 'joint_post_' + name
                    setattr(self, key, getattr(self, key, 0) + amount)
                pending.q1_logits = tree_logits
                pending.model_done.record(torch.cuda.current_stream(self.runner.device))
                self._joint_q1_post_pending = None
                return output
            self._flush_joint_q1_post(pending)
        # In this decode path logits come from hidden states, not token IDs.
        # Attention uses the cursor positions and KV mapping prepared above.
        if policy is not None:
            self.runner.decode_cuda_graph_runner.q1_final_prefix.stage(
                self, ('ordinary', len(rows)), self._q1_final_post_limits)
        return self._decode(cursors, [0] * len(rows), "post", state_input_slots=selected_state_slots,
                            upload_cursors=views)[0]

"""Execute the logical LoopAhead pipeline using role graphs and decision policies.

pipeline.py chooses which token replicas remain live. This executor advances
them through pre/core/post, manages their GPU state-bank slot numbers, and
returns token proposals or final verification results. RecurrentRequest handles
KV timelines; the decision policy handles greedy or stochastic token selection.
"""

from __future__ import annotations

import heapq
import json
import logging
import math
import os
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, TypedDict

import torch

from sglang.srt.model_executor.model_runner import ModelRunner

from .decisions import TreeDecisionPolicy, GreedyDecisionPolicy, WindowGreedyDecisionPolicy
from .block_ledger import BlockPipelineLedger
from .raven_refill import RavenRefillWatch
from .raven_causal_block import cohort_snapshot_redundant, frontier_block_plan
from .raven_staircase import RavenPrivateStaircase
from .raven_continuous_window import plan_continuous_window, continuous_goal_chain
from .ordinary_final_reuse import OrdinaryFinalReuseAudit
from .ordinary_two_cycle import OrdinaryTwoCycleWindow
from .ordinary_patch import ordinary_patch_plan, ordinary_patch_kv_ready, CommittedWaitAudit
from .ordinary_causal import (equal_stage_edge, cached_birth_budget, ordinary_causal_enabled,
                             ordinary_causal_option, validate_ouro_causal)
from .ordinary_conflict import OrdinaryConflictParking
from .ordinary_coalesced import coalesced_ready_rows
from .joint_budget import select_joint_tree_budget
from .q1_sibling_audit import Q1SiblingOpportunityAudit
from .draft_tree import (
    AdaptiveQ1BlockWidth,
    AdaptiveQ1TreeBudget,
    DraftTree,
    CandidateMemory,
    ContextualRefillStats,
    LowYieldGate,
    load_automaton,
    merge_q1_target_topk,
    merge_q1_deeper_topk,
    uncommitted_prefix_gap,
    deliver_overlay_to_descendants,
    refill_tree_with_context_logits,
)
from .q1_evidence import Q1ContextRow
from .pipeline import (
    PipelineLane,
    PipelineResult,
    PipelineSchedule,
    PrefetchedQ1Node,
    PrefetchedQ2Node,
    VerifiedQ1Block,
    _block_path_suspension_ids,
    continue_pipelined,
)
from .request import (
    NonFiniteQ1Block,
    PendingQ1BlockPrefix,
    PendingRavenQ1Block,
    PendingQ1TreeVerification,
    PreparedQ1BlockMetadata,
    RecurrentRequest,
    _scatter_kv_slots,
)
from .raven_block_policy import (
    authorize_block_consumption,
    estimate_net_saved_cycles,
    forecast_block_successor_stage,
    limit_target_block_width,
    net_cycle_probe_due,
    select_staged_continuation,
)
from .sampling.policy import SamplingDecisionPolicy
from .q1_diagnostics import q1_block_diagnostics_enabled
from .tree_survival import ancestor_evidence, root_candidate_score, TreeSurvivalLedger
from .q1_frontier import FrozenProposalTree, Q1FrontierLedger, ReadOnlyWitnessMemory
from .q1_root_graft import Q1RootGraft, shape as root_graft_shape
from .tree_structure import describe_tree_selection
from .q1_bonus_task import DeferredQ1Bonus, bonus_work_totals, bonus_q2_join_eligible
from .q1_bonus_admission import bonus_candidate_admitted
from .continuous_coverage import ContinuousCoverageLedger
from .tail_candidates import TailCandidateIndex
from .q1_continuation import NativeQ1WavefrontAudit, Q1ContinuationPrefix, continuation_main_budget

logger = logging.getLogger(__name__)


# Integer counters for executed lane rows and final proposal verification.
# These count internal work, not concurrent HTTP requests or committed tokens.
LOOPAHEAD_METRICS = (
    "pipeline_cycles",
    "pre_rows",
    "recurrent_rows",
    "post_rows",
    "verified_proposals",
    "first_rejections",
    "second_verifications",
    "second_acceptances",
    "second_rejections",
)

_EndpointKind = Literal["q1", "q2", "final"]


class _SamplingOptions(TypedDict):
    """Real request settings used by the stochastic decision policy."""

    temperature: float
    top_k: int
    top_p: float


@dataclass(slots=True)
class _CyclePlan:
    """Inputs for one forward(lanes) call; lists follow the supplied lane order.

    Batch row indices, logical branch IDs, and GPU bank slot numbers are
    different index spaces. No hidden tensors or KV data are stored here.
    """

    start_stages: list[int]  # First core iteration to execute, counted from zero.
    end_stages: list[int]  # Last core iteration this cycle: start + K - 1.
    token_ids: list[int]  # Input token of each lane, not its next-token prediction.
    branch_ids: list[int]  # Logical IDs used to select branch-local KV timelines.
    parent_branch_ids: list[int | None]  # Parent IDs for branches not registered yet.
    state_slots: list[int]  # Hidden/injected bank rows; kept stable across recurrence.
    pre_rows: list[int]  # Batch indices of new lanes (stage == 0).
    endpoints: dict[int, _EndpointKind]  # Batch index -> q1/q2/final, NOT stage -> kind.


@dataclass(slots=True)
class _PendingEarlyBonusQ2:
    """Bonus q2 recurrence queued before ordinary q1 decision readback."""

    forward_batch: Any
    state_slot: int
    started: torch.cuda.Event
    done: torch.cuda.Event


class _StateSlotPool:
    """Assign persistent graph state rows and recycle pruned lanes."""

    def __init__(self, capacity: int) -> None:
        """Make bank indices 0 through capacity-1 available; allocate no tensors."""
        self.capacity = capacity
        self._free: list[int] = list(range(capacity))
        self._live: set[int] = set()

    def acquire(self) -> int:
        """Reserve the lowest free bank index, or raise RuntimeError if exhausted."""
        try:
            slot = heapq.heappop(self._free)
        except IndexError as error:
            raise RuntimeError(
                "pipeline requires more recurrent state slots than "
                f"configured (max_rows={self.capacity})"
            ) from error
        self._live.add(slot)
        return slot

    def retain(self, slots: Iterable[int]) -> None:
        """Keep the listed live indices and make all other live indices reusable.

        This updates CPU ownership only; it does not clear GPU bank contents.
        A newly assigned lane must initialize its slot before consuming it.
        """
        retained = set(slots)
        released = self._live - retained
        self._live.intersection_update(retained)
        for slot in released:
            heapq.heappush(self._free, slot)


class LoopAheadExecutor:
    """Execute one external request and implement pipeline.py's executor interface."""

    def __init__(
        self,
        runner: ModelRunner,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        *,
        sampling: _SamplingOptions | None = None,
        generator: torch.Generator | None = None,
        draft_ngram: int | None = None,
        draft_max_breadth: int = 8,
        draft_chain_depth: int = 0,
        draft_q1_graph_prefetch: bool = False,
        draft_q1_tree_nodes: int = 0,
        draft_q1_tree_depth: int = 3,
        draft_q1_tree_min_mean_accepted: float = 2.0,
        draft_q1_tree_min_history_support: int = 1,
        draft_q1_tree_warmup_tokens: int = 0,
        draft_q1_tree_early_launch: bool = False,
        shallow_verify_consume: bool = False,
        shallow_verify_commit: bool = False,
        shallow_verify_bonus_prefetch: bool = False,
        shallow_verify_bonus_q2_overlap: bool = False,
        shallow_verify_bonus_wavefront: bool = False,
        shallow_verify_bonus_tree_cache: bool = False,
        shallow_verify_min_tokens: int | None = None,
        shallow_verify_min_acceptance_ratio: float = 0.75,
        draft_q1_tree_static_memory: bool = False,
        draft_q1_tree_history_only: bool = False,
        draft_q1_tree_committed_logits_only: bool = False,
        draft_q1_tree_adaptive_budget: bool = False,
        draft_q1_tree_target_logits: bool = False,
        draft_q2_tree_prefetch: bool = False,
        draft_chain_branches: int = 1,
        draft_chain_logit_gap: float = 1.0,
        draft_history_min_support: int = 1,
        draft_history_min_agreement: float = 0.0,
        draft_history_logit_gap: float | None = None,
        candidates_logit_gap: float | None = None,
        should_stop: Callable[[Sequence[int]], bool],
    ) -> None:
        """Set up lane state, eagerly prefill the prompt, and select the first token.

        runner must have LoopAhead role graphs and a PipelineSchedule. prompt_ids
        supplies the nonempty prompt; max_new_tokens includes the first completion.
        sampling=None selects greedy decisions; otherwise use the supplied request
        temperature/top-k/top-p. generator controls stochastic token selection,
        not Raven's hidden initializer. should_stop receives committed completion
        IDs only and may also update the server request or emit streaming output.
        """
        schedule: PipelineSchedule | None = runner.pipeline_schedule
        if schedule is None:
            raise ValueError("LoopAhead requires a pipeline schedule")
        graph_runner = runner.decode_cuda_graph_runner
        if not graph_runner.manages_recurrent_mapping("recurrent"):
            raise RuntimeError("LoopAhead requires graph-managed decode KV")
        if draft_q1_tree_warmup_tokens < 0:
            raise ValueError("q1 tree warmup token count must be nonnegative")
        if draft_q1_tree_warmup_tokens and draft_q1_tree_nodes <= 0:
            raise ValueError("q1 tree warmup requires an enabled q1 tree")

        self.schedule: PipelineSchedule = schedule
        self.draft_q1_graph_prefetch = draft_q1_graph_prefetch
        self.draft_q1_tree_nodes = draft_q1_tree_nodes
        self.draft_q1_tree_depth = draft_q1_tree_depth
        self.draft_q1_tree_min_mean_accepted = draft_q1_tree_min_mean_accepted
        if draft_q1_tree_min_history_support < 1:
            raise ValueError("q1 tree history support must be positive")
        self.draft_q1_tree_min_history_support = draft_q1_tree_min_history_support
        self.draft_q1_tree = draft_q1_tree_nodes > 0
        self._stochastic_q1_tree = bool(self.draft_q1_tree and sampling is not None
            and os.environ.get('LOOPAHEAD_Q1_TREE_SAMPLING', '0') == '1')
        if self.draft_q1_tree and sampling is not None and not self._stochastic_q1_tree:
            raise ValueError('stochastic q1 trees require explicit LOOPAHEAD_Q1_TREE_SAMPLING=1')
        if self._stochastic_q1_tree and (shallow_verify_commit or shallow_verify_consume
                or draft_q2_tree_prefetch or draft_q1_tree_target_logits):
            raise ValueError('stochastic trees support ordinary cached q1 paths, not greedy target blocks/q2 trees')
        self.draft_q1_tree_rebalance16 = (
            os.environ.get("LOOPAHEAD_Q1_TREE_REBALANCE16") == "1"
        )
        if self.draft_q1_tree_rebalance16 and (
            draft_q1_tree_nodes != 16 or draft_q1_tree_adaptive_budget
        ):
            raise ValueError("q1 tree rebalance requires a fixed 16-node budget")
        self.draft_q1_tree_layout = os.environ.get("LOOPAHEAD_Q1_TREE_LAYOUT", "legacy")
        if self.draft_q1_tree_layout not in {"legacy", "spine", "breadth", "chain"}:
            raise ValueError("q1 tree layout must be legacy, spine, breadth, or chain")
        self.draft_q1_tree_expansion_breadth = int(os.environ.get(
            "LOOPAHEAD_Q1_TREE_EXPANSION_BREADTH", draft_max_breadth
        ))
        if not 1 <= self.draft_q1_tree_expansion_breadth <= draft_max_breadth:
            raise ValueError(
                "q1 tree expansion breadth must be between one and the stored q1 top-k width"
            )
        reserve_env = os.environ.get("LOOPAHEAD_Q1_TREE_SPINE_RESERVE")
        self.draft_q1_tree_spine_reserve = (
            min(4, draft_q1_tree_nodes // 4)
            if reserve_env is None
            else int(reserve_env)
        )
        if draft_q1_tree_nodes and not (
            0 <= self.draft_q1_tree_spine_reserve < draft_q1_tree_nodes
        ):
            raise ValueError("q1 tree spine reserve must be smaller than the node budget")
        self.draft_q1_tree_shape_stats = (
            os.environ.get("LOOPAHEAD_Q1_TREE_SHAPE_STATS") == "1"
        )
        self._q1_tree_priority = os.environ.get('LOOPAHEAD_Q1_TREE_Q1_PRIORITY', '0') == '1'
        self._q1_tree_reserve_policy = os.environ.get('LOOPAHEAD_Q1_TREE_RESERVE_POLICY', 'breadth')
        if self._q1_tree_reserve_policy not in {'breadth', 'spread', 'continuation', 'shallow', 'context_repair', 'root_cover', 'boundary'}:
            raise ValueError('unknown q1 tree reserve policy')
        self._q1_tree_shallow_depth = int(os.environ.get('LOOPAHEAD_Q1_TREE_SHALLOW_DEPTH', '2'))
        if self._q1_tree_shallow_depth < 1:
            raise ValueError('q1 tree shallow depth must be positive')
        self._q1_tree_repair_span = int(os.environ.get('LOOPAHEAD_Q1_TREE_REPAIR_SPAN', '3'))
        self._q1_tree_repair_min_tail = int(os.environ.get('LOOPAHEAD_Q1_TREE_REPAIR_MIN_TAIL', '2'))
        if (self._q1_tree_repair_span < 1
                or not 0 <= self._q1_tree_repair_min_tail < self._q1_tree_repair_span):
            raise ValueError('invalid q1 context repair span/continuation gate')
        if self._q1_tree_reserve_policy == 'context_repair' and self.draft_q1_tree_expansion_breadth > 3:
            raise ValueError('q1 context repair supports at most three shallow candidates')
        self._q1_tree_root_weak_tail = os.environ.get('LOOPAHEAD_Q1_TREE_ROOT_WEAK_TAIL', 'all')
        if self._q1_tree_root_weak_tail not in {'all', 'context'}:
            raise ValueError('invalid root coverage weak-tail policy')
        if self._q1_tree_reserve_policy == 'root_cover' and self.draft_q1_tree_expansion_breadth > 3:
            raise ValueError('root coverage supports at most three root candidates')
        if self._q1_tree_reserve_policy != 'breadth' and not self._q1_tree_priority:
            raise ValueError('q1 reserve policy requires a protected q1 spine')
        if self._q1_tree_priority and self.draft_q1_tree_layout not in {'spine', 'chain'}:
            raise ValueError('q1-priority allocation requires spine or chain layout')
        self._q1_tree_suffix_backoff = int(os.environ.get('LOOPAHEAD_Q1_TREE_SUFFIX_BACKOFF', '0'))
        self._q1_tree_suffix_support = int(os.environ.get('LOOPAHEAD_Q1_TREE_SUFFIX_SUPPORT', '2'))
        self._q1_tree_logit_only_min_path = int(os.environ.get('LOOPAHEAD_Q1_TREE_LOGIT_ONLY_MIN_PATH', '0'))
        if self._q1_tree_logit_only_min_path and not 2 <= self._q1_tree_logit_only_min_path <= draft_q1_tree_depth:
            raise ValueError('logit-only admission needs a bounded minimum path of at least two')
        self._q1_tree_coverage = dict(history_evicted_nodes=0, priority_overrides=0,
            logit_only_admitted=0, logit_only_short=0, history_root_only=0,
            cached_root_overlay_publications=0)
        self._q1_tree_tail_bridge_nodes = int(os.environ.get('LOOPAHEAD_Q1_TREE_TAIL_BRIDGE_NODES', '0'))
        self._q1_tree_tail_bridge_min_path = int(os.environ.get('LOOPAHEAD_Q1_TREE_TAIL_BRIDGE_MIN_PATH', '3'))
        if self._q1_tree_tail_bridge_nodes:
            if (not self.draft_q1_tree or sampling is not None
                    or self._q1_tree_tail_bridge_nodes not in (4, 8)
                    or not 2 <= self._q1_tree_tail_bridge_min_path <= min(self._q1_tree_tail_bridge_nodes, draft_q1_tree_depth)
                    or graph_runner.q1_tree_graph_width(self._q1_tree_tail_bridge_nodes) != self._q1_tree_tail_bridge_nodes):
                raise ValueError('tail bridge requires greedy q1 trees, exact 4/8-row capture and a bounded path')
        self._q1_tree_coverage.update(tail_bridge_checks=0, tail_bridge_short=0,
            tail_bridge_admitted=0, tail_bridge_calls=0, tail_bridge_candidate_nodes=0,
            tail_bridge_prepare_seconds=0.)
        self._tail_source_mode = os.environ.get('LOOPAHEAD_Q1_TREE_TAIL_SOURCE', 'off')
        self._tail_source_min_suffix = int(os.environ.get('LOOPAHEAD_Q1_TREE_TAIL_SOURCE_MIN_SUFFIX', '2'))
        self._tail_source_min_support = int(os.environ.get('LOOPAHEAD_Q1_TREE_TAIL_SOURCE_MIN_SUPPORT', '1'))
        self._tail_source_min_agreement = float(os.environ.get('LOOPAHEAD_Q1_TREE_TAIL_SOURCE_MIN_AGREEMENT', '0.75'))
        if self._tail_source_mode not in ('off', 'history', 'q1_local', 'hybrid'):
            raise ValueError('unknown tail candidate source policy')
        if self._tail_source_mode != 'off' and (
                not self._q1_tree_tail_bridge_nodes or draft_ngram is None
                or not 2 <= self._tail_source_min_suffix < draft_ngram
                or self._tail_source_min_support < 1
                or not 0.5 < self._tail_source_min_agreement <= 1):
            raise ValueError('tail sources need a bounded bridge and valid suffix/support/agreement')
        self._tail_candidate_index = None
        self._q1_tree_coverage.update(tail_source_attempts=0, tail_source_selected=0,
            tail_source_candidate_inputs=0, tail_source_q1_only_enables=0,
            tail_source_q1_changes_chain=0, tail_source_q1_redundant_chain=0,
            tail_source_calls=0, tail_source_accepted_inputs=0,
            tail_source_accepted_history_nodes=0, tail_source_accepted_q1_local_nodes=0,
            tail_source_update_seconds=0.)
        self._q1_tree_rebuild_links = os.environ.get('LOOPAHEAD_Q1_TREE_REBUILD_FAILURE_LINKS', '0') == '1'
        self._q1_tree_match_tail = os.environ.get('LOOPAHEAD_Q1_TREE_MATCH_TAIL', '0') == '1'
        self._q1_tree_future_mode = os.environ.get('LOOPAHEAD_Q1_TREE_FUTURE_LOGITS', 'off')
        self._q1_tree_computed_mode = os.environ.get('LOOPAHEAD_Q1_TREE_COMPUTED_LOGITS', 'off')
        if self._q1_tree_computed_mode not in {'off', 'ordinary', 'available'}:
            raise ValueError('computed q1 logits must be off, ordinary, or available')
        self._q1_tree_witness_mode = os.environ.get('LOOPAHEAD_Q1_TREE_CONTEXT_WITNESS', 'off')
        if self._q1_tree_witness_mode not in {'off', 'shadow', 'context', 'mix', 'repair'}:
            raise ValueError('q1 context witness must be off, shadow, context, mix, or repair')
        self._q1_tree_anchor_mode = os.environ.get('LOOPAHEAD_Q1_TREE_COMPUTED_ANCHOR', 'off')
        if self._q1_tree_anchor_mode not in {'off', 'prefer', 'only', 'repair', 'repair_early'}:
            raise ValueError('computed q1 anchor must be off, prefer, only, repair, or repair_early')
        self._q1_tree_native_tail_steps = int(os.environ.get('LOOPAHEAD_Q1_TREE_NATIVE_TAIL_STEPS', '0'))
        if self._q1_tree_native_tail_steps not in (0, 1, 2):
            raise ValueError('native q1 tails support only 0/1/2 actual input steps')
        self._q1_tree_native_main_budget = (continuation_main_budget(draft_q1_tree_nodes or 1,
            self._q1_tree_native_tail_steps, graph_runner.q1_tree_graph_width)
            if self._q1_tree_native_tail_steps else draft_q1_tree_nodes)
        self._q1_tree_bonus_probe = (os.environ.get('LOOPAHEAD_Q1_TREE_BONUS_PROBE', '0') == '1'
                                    or bool(self._q1_tree_native_tail_steps))
        self._q1_tree_bonus_probe_min = int(os.environ.get('LOOPAHEAD_Q1_TREE_BONUS_PROBE_MIN_ACCEPT', '2'))
        self._q1_tree_bonus_overlap = os.environ.get('LOOPAHEAD_Q1_TREE_BONUS_OVERLAP', '0') == '1'
        self._q1_tree_bonus_cross_cycle = os.environ.get('LOOPAHEAD_Q1_TREE_BONUS_CROSS_CYCLE', '0') == '1'
        self._q1_tree_bonus_join_q2 = os.environ.get('LOOPAHEAD_Q1_TREE_BONUS_JOIN_Q2', 'off')
        if self._q1_tree_bonus_join_q2 not in ('off', 'ready', 'wait'):
            raise ValueError('bonus q2 join must be off, ready, or wait')
        if self._q1_tree_bonus_join_q2 != 'off' and not self._q1_tree_bonus_cross_cycle:
            raise ValueError('bonus q2 join requires the cross-cycle lifecycle')
        self._deferred_q1_bonus = None
        if self._q1_tree_bonus_cross_cycle and not self._q1_tree_bonus_overlap:
            raise ValueError('cross-cycle bonus requires early bonus launch')
        self._q1_tree_bonus_core_group = os.environ.get('LOOPAHEAD_Q1_TREE_BONUS_CORE_GROUP', '0') == '1'
        self._q1_tree_bonus_nodes = int(os.environ.get('LOOPAHEAD_Q1_TREE_BONUS_NODES', '1'))
        self._q1_tree_bonus_min_candidate_path = int(os.environ.get('LOOPAHEAD_Q1_TREE_BONUS_MIN_CANDIDATE_PATH', '1'))
        if self._q1_tree_native_tail_steps and (
                self._q1_tree_bonus_cross_cycle or self._q1_tree_bonus_nodes != 1
                or self._q1_tree_bonus_min_candidate_path != 1 or not self._q1_tree_bonus_core_group
                or not self._q1_tree_bonus_overlap or sampling is not None or not self.draft_q1_tree
                or self._q1_tree_tail_bridge_nodes):
            raise ValueError('native tails require same-cycle greedy singleton K graphs and early launch')
        self._q1_tree_coverage.update(native_tail_passes=0, native_tail_inputs=0,
            native_tail_chains=0, native_tail_second_steps=0,
            native_tail_parent_rejects=0, native_tail_second_reject_skips=0,
            native_tail_main_budget=self._q1_tree_native_main_budget if self._q1_tree_native_tail_steps else 0)
        self._native_q1_wavefront = (NativeQ1WavefrontAudit(self.schedule.stages, self.schedule.step_size)
            if self._q1_tree_native_tail_steps else None)
        if not 1 <= self._q1_tree_bonus_min_candidate_path <= self._q1_tree_bonus_nodes:
            raise ValueError('bonus minimum candidate path must fit its node budget')
        if self._q1_tree_bonus_nodes not in (1, 2, 4):
            raise ValueError('bonus batch nodes must be 1, 2 or 4')
        if self._q1_tree_bonus_nodes > 1 and (not self._q1_tree_bonus_overlap
                or graph_runner.q1_tree_graph_width(self._q1_tree_bonus_nodes) != self._q1_tree_bonus_nodes):
            raise ValueError('bonus row batching needs early launch and an exact small graph capture')
        if (self._q1_tree_bonus_overlap or self._q1_tree_bonus_core_group) and not self._q1_tree_bonus_probe:
            raise ValueError('bonus overlap/group requires the bonus probe')
        self._q1_tree_coverage.update(bonus_probe_calls=0, bonus_probe_rows=0,
            bonus_probe_skipped=0, bonus_probe_model_seconds=0., bonus_probe_total_seconds=0.,
            bonus_probe_core_launches=0, bonus_probe_overlap_seconds=0.,
            bonus_probe_uncovered_seconds=0., bonus_probe_host_wait_seconds=0.,
            bonus_prepare_host_seconds=0., bonus_reserved_roles=0, bonus_unused_roles=0,
            bonus_batch_candidate_nodes=0, bonus_batch_multi_calls=0, bonus_batch_accepted_inputs=0)
        self._q1_tree_coverage.update(bonus_candidate_short=0, bonus_candidate_checks=0)
        self._q1_tree_coverage.update(bonus_deferred_launched=0, bonus_deferred_consumed=0,
            bonus_deferred_discarded=0, bonus_deferred_age_cycles=0,
            bonus_deferred_discard_wait_seconds=0., bonus_deferred_discarded_rows=0,
            bonus_deferred_consumed_model_seconds=0.)
        self._q1_tree_coverage.update(bonus_q2_join_checks=0, bonus_q2_join_not_ready=0,
            bonus_q2_join_dependency_holds=0, bonus_q2_join_calls=0, bonus_q2_join_inputs=0,
            bonus_q2_join_aligned_calls=0, bonus_q2_join_prepare_seconds=0.,
            bonus_q2_join_finish_wait_seconds=0., bonus_q2_join_ordinary_rows=0)
        self._bonus_q2_join_branches = set()
        if self._q1_tree_bonus_probe and (not getattr(graph_runner, 'raven_q1_tree_parallel', False)
                or graph_runner.q1_tree_graph_width(1) != 1 or self._q1_tree_bonus_probe_min < 1):
            raise ValueError('bonus probe requires Raven parallel q1 singleton graphs and a positive acceptance minimum')
        self._q1_tree_future_min_path = int(os.environ.get('LOOPAHEAD_Q1_TREE_FUTURE_MIN_PATH', '0'))
        if self._q1_tree_future_min_path and not 2 <= self._q1_tree_future_min_path <= draft_q1_tree_depth:
            raise ValueError('future-only admission needs a bounded minimum path')
        self._q1_tree_coverage.update(future_admitted=0, future_root_available=0,
            future_root_missing=0, future_chain_ge3=0, future_chain_length=0)
        self.draft_q1_tree_history_span = int(
            os.environ.get("LOOPAHEAD_LOOPAHEAD_Q1_HISTORY_SPAN", draft_ngram or 0)
        )
        if self.draft_q1_tree and self.draft_q1_tree_history_span < (draft_ngram or 0):
            raise ValueError("q1 tree history span must be at least LOOPAHEAD n-gram")
        self.draft_q1_tree_history_chain = (
            os.environ.get("LOOPAHEAD_LOOPAHEAD_Q1_HISTORY_CHAIN") == "1"
        )
        self.draft_q1_tree_block_ready_gate = (
            draft_q1_tree_nodes > 0 and shallow_verify_consume
            and os.environ.get("LOOPAHEAD_Q1_TREE_BLOCK_READY_GATE") == "1"
        )
        self.draft_q1_tree_adaptive_budget = draft_q1_tree_adaptive_budget
        update_levels = frozenset(filter(None, os.environ.get(
            "LOOPAHEAD_LOOPAHEAD_UPDATE_LEVELS", "").split(",")))
        if not update_levels <= {"q1", "q2", "final"}:
            raise ValueError("LOOPAHEAD update levels must be q1, q2, final")
        if update_levels and (not self.draft_q1_tree or sampling is not None and not self._stochastic_q1_tree):
            raise ValueError("multi-level LOOPAHEAD updates require greedy q1-tree mode")
        if self._stochastic_q1_tree and update_levels - {'q1'}:
            raise ValueError('stochastic tree updates currently support q1 only')
        if "q2" in update_levels and (schedule.second_stage is None or draft_q2_tree_prefetch):
            raise ValueError("q2 logit updates require an ordinary q2 endpoint")
        self.draft_q1_tree_target_logits = draft_q1_tree_target_logits or "final" in update_levels
        self.draft_ordinary_q1_topk = (
            self.draft_q1_tree and (sampling is None or self._stochastic_q1_tree)
            and ("q1" in update_levels or os.environ.get("LOOPAHEAD_LOOPAHEAD_ORDINARY_Q1_TOPK", "0") == "1")
        )
        if (self._q1_tree_computed_mode != 'off' or self._q1_tree_witness_mode != 'off') and (sampling is not None
                or not self.draft_q1_tree or not self.draft_ordinary_q1_topk):
            raise ValueError('computed q1 reuse requires greedy trees and existing ordinary q1 readouts')
        self.ordinary_q1_topk_rows = 0
        self.draft_ordinary_q2_topk = "q2" in update_levels
        self._repair_boundary_q2_support = int(os.environ.get('LOOPAHEAD_RAVEN_REPAIR_BOUNDARY_Q2_SUPPORT','0'))
        if self._repair_boundary_q2_support not in (0,2,4):
            raise ValueError('boundary q2 support must be 0/2/4')
        self._repair_q2_readback = (self._repair_boundary_q2_support > 0
            or os.environ.get('LOOPAHEAD_RAVEN_REPAIR_Q2_READBACK','0') == '1')
        if self._repair_q2_readback and (sampling is not None or not self.draft_ordinary_q1_topk
                or schedule.second_stage is None or draft_q2_tree_prefetch):
            raise ValueError('repair q2 readback requires greedy ordinary q2 and existing q1 readouts')
        self.ordinary_q2_topk_rows = 0
        self.ordinary_q2_topk_changed_rows = 0
        self.draft_deeper_topk_policy = os.environ.get("LOOPAHEAD_LOOPAHEAD_DEEPER_TOPK_POLICY", "augment")
        if self.draft_deeper_topk_policy not in {"augment", "interleave"}:
            raise ValueError("deeper top-k policy must be augment or interleave")
        self.draft_q2_overlay_descendants = os.environ.get("LOOPAHEAD_LOOPAHEAD_Q2_OVERLAY_DESCENDANTS", "0") == "1"
        self.ordinary_q2_overlay_descendant_rows = 0
        self.draft_q1_tree_max_uncommitted_gap = int(os.environ.get("LOOPAHEAD_Q1_TREE_MAX_UNCOMMITTED_GAP", "-1"))
        if self.draft_q1_tree_max_uncommitted_gap < -1:
            raise ValueError("q1 max uncommitted gap must be -1 (unlimited) or nonnegative")
        self.draft_q1_tree_committed_logits_only = (
            draft_q1_tree_committed_logits_only
        )
        self.draft_q1_tree_overlay_delay_cycles = int(
            os.environ.get("LOOPAHEAD_Q1_TREE_OVERLAY_DELAY_CYCLES", "0")
        )
        if self.draft_q1_tree_overlay_delay_cycles < 0:
            raise ValueError("q1 tree overlay delay must be nonnegative")
        from .q1_update_timing import parse_q1_update_timing
        self.q1_tree_update_timing = parse_q1_update_timing(
            os.environ.get('LOOPAHEAD_Q1_TREE_LOGIT_UPDATE_TIMING', 'early'))
        timing_ledger = os.environ.get('LOOPAHEAD_Q1_TREE_UPDATE_TIMING_LEDGER', '0')
        if timing_ledger not in ('0', '1'):
            raise ValueError('q1 update timing ledger switch must be 0 or 1')
        self.q1_tree_update_timing_ledger = timing_ledger == '1'
        if self.q1_tree_update_timing != 'early' and (
                not self.draft_q1_tree or sampling is not None or update_levels != {'q1'}):
            raise ValueError('q1 update timing ablation requires greedy full-target q1-only updates')
        self.draft_q1_tree_early_launch = draft_q1_tree_early_launch
        self.shallow_verify_consume = shallow_verify_consume
        # Legacy Raven caches selected states/KV and births one ordinary lane
        # per cycle. Causal-wide may materialize a bounded cached suffix into
        # live lanes, still subject to the ordinary live-row capacity.
        self.ouro_causal_wide = os.environ.get('LOOPAHEAD_OURO_ORDINARY_CAUSAL_WIDE', '0') == '1'
        if self.ouro_causal_wide:
            if os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_CAUSAL_WIDE', '0') == '1':
                raise ValueError('select one model-specific causal wavefront configuration')
            validate_ouro_causal(family=runner.model.spec.family, step_size=schedule.step_size,
                tree=self.draft_q1_tree, block=shallow_verify_consume, sampling=sampling is not None,
                stochastic_tree=self._stochastic_q1_tree,
                pre_attention=bool(runner.model.attention_layers['pre']),
                post_attention=bool(runner.model.attention_layers['post']), q2_tree=draft_q2_tree_prefetch,
                start=ordinary_causal_option('START', 'always'))
        self.q1_tree_cache_only = bool(self.draft_q1_tree
            and (getattr(graph_runner, 'raven_q1_tree_parallel', False) or self.ouro_causal_wide)
            and (not shallow_verify_consume or os.environ.get(
                'LOOPAHEAD_RAVEN_BLOCK_CACHE_ONLY', '1') == '1'))
        if self._stochastic_q1_tree and not self.q1_tree_cache_only:
            raise ValueError('stochastic q1 trees need native parallel cache-only verification')
        self.ordinary_two_cycle = os.environ.get("LOOPAHEAD_RAVEN_ORDINARY_TWO_CYCLE", "0") == "1"
        self.ordinary_causal_wide = ordinary_causal_enabled()
        causal_start = ordinary_causal_option('START', 'always' if self.ouro_causal_wide else 'block')
        allowed_starts = ('always', 'off') if self.ouro_causal_wide else ('block', 'always')
        if self.ordinary_causal_wide and causal_start not in allowed_starts:
            raise ValueError(f'ordinary causal start must be one of {allowed_starts}')
        self.ordinary_causal_active = self.ordinary_causal_wide and causal_start == 'always'
        self.ordinary_causal_births = 0
        self.ordinary_causal_cached_birth_batches = 0
        self.ordinary_causal_deferred_cached_birth_rows = 0
        self.ordinary_causal_max_cached_birth_width = 0
        self.ordinary_causal_same_stage_rows = 0
        self.ordinary_causal_final_batches = 0
        self.ordinary_causal_extra_finals = 0
        self.ordinary_causal_batched_commits = 0
        self.ordinary_causal_target_bypasses = 0
        conflict_mode = os.environ.get('LOOPAHEAD_OURO_CONFLICT_PARK', 'off') if self.ouro_causal_wide else os.environ.get('LOOPAHEAD_RAVEN_CONFLICT_PARK', 'off')
        self._ordinary_conflict = None
        if conflict_mode != 'off':
            if (not self.ordinary_causal_active or sampling is not None
                    or shallow_verify_consume or self.ordinary_two_cycle
                    or int(os.environ.get('LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_CYCLES', '0'))):
                raise ValueError('conflict parking requires greedy always-active causal-wide, no target/private blocks')
            self._ordinary_conflict = OrdinaryConflictParking(
                stages=self.schedule.stages, step_size=self.schedule.step_size,
                proposal_stage=self.schedule.proposal_stage, second_stage=self.schedule.second_stage,
                mode=conflict_mode,
                hold_mode=os.environ.get('LOOPAHEAD_OURO_CONFLICT_HOLD' if self.ouro_causal_wide
                                         else 'LOOPAHEAD_RAVEN_CONFLICT_HOLD', 'early'),
                include_births=self.ouro_causal_wide and os.environ.get('LOOPAHEAD_OURO_CONFLICT_BIRTHS', '0') == '1',
                include_direct=os.environ.get('LOOPAHEAD_OURO_CONFLICT_DIRECT' if self.ouro_causal_wide
                    else 'LOOPAHEAD_RAVEN_CONFLICT_DIRECT', '0') == '1')
        self.ordinary_patch_batches = int(os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_PATCH_BATCHES', '0'))
        self.ordinary_patch_rows = int(os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_PATCH_ROWS', '6'))
        self.ordinary_patch_window = int(os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_PATCH_WINDOW', '6'))
        self.ordinary_patch_policy = os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_PATCH_POLICY', 'final')
        if self.ordinary_patch_policy not in ('bounded', 'final', 'frontier', 'wide', 'critical', 'window'):
            raise ValueError('invalid ordinary patch policy')
        if (self.ordinary_patch_batches < 0 or self.ordinary_patch_rows < 1
                or self.ordinary_patch_window < 1):
            raise ValueError('invalid ordinary patch budget')
        if self.ordinary_patch_batches and not self.ordinary_causal_wide:
            raise ValueError('ordinary patch requires ordinary causal wide')
        self.ordinary_patch_counts = dict.fromkeys(
            ('batches', 'core_rows', 'core_launches', 'aligned_rows', 'joined_final_rows', 'kv_skips', 'host_seconds'), 0)
        self._ordinary_patch_committed_parent = None
        self.ordinary_coalesced_passes = int(os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_COALESCED_PASSES', '0'))
        self.ordinary_coalesced_min_rows = int(os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_COALESCED_MIN_ROWS', '16'))
        self.ordinary_coalesced_counts = dict.fromkeys(
            ('extra_passes', 'core_batches', 'extra_core_rows', 'endpoint_rows',
             'width_stops', 'root_stops', 'host_seconds'), 0)
        if self.ordinary_coalesced_passes < 0 or self.ordinary_coalesced_min_rows < 1:
            raise ValueError('invalid coalesced ordinary budget')
        if self.ordinary_coalesced_passes and (
                not self.ordinary_causal_wide or shallow_verify_consume
                or self.ordinary_patch_batches):
            raise ValueError('coalesced ordinary requires causal-wide tree only, no block/patch')
        self._ordinary_patch_fused = os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_PATCH_FUSED', '0') == '1'
        wait_directory = os.environ.get('LOOPAHEAD_ORDINARY_WAIT_LEDGER_DIR')
        self._ordinary_wait_audit = CommittedWaitAudit(self.schedule.stages,
            self.schedule.step_size, wait_directory) if (self.ordinary_causal_wide and (
                self.ordinary_patch_batches or self.ordinary_coalesced_passes or wait_directory
                or os.environ.get('LOOPAHEAD_ORDINARY_WAIT_AUDIT', '0') == '1')) else None
        if os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_PATCH_FUSED', '0') == '1' and (
                self.ordinary_patch_policy not in ('critical', 'window') or not self.ordinary_patch_batches):
            raise ValueError('ordinary patch fusion requires the critical committed-root policy')
        if self.ordinary_causal_wide and (
                (not getattr(graph_runner, 'raven_q1_tree_parallel', False) and not self.ouro_causal_wide)
                or not self.draft_q1_tree or sampling is not None and not self._stochastic_q1_tree or draft_q2_tree_prefetch
                or self.ordinary_two_cycle
                or int(os.environ.get('LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_CYCLES', '0'))
                or q1_block_diagnostics_enabled()):
            raise ValueError('ordinary causal wide requires supported greedy q1 trees, no private/q2-tree/diagnostics')
        grouped_core = getattr(graph_runner, 'raven_ordinary_core_k', None)
        if self.ordinary_causal_wide and grouped_core is not None and not grouped_core.causal:
            raise ValueError('ordinary causal wide requires causal role metadata in the K graph')
        self._ordinary_repair = None
        from .ordinary_repair import (
            OrdinaryRepairPolicy, ordinary_repair_defaults, ordinary_repair_lifecycle_defaults,
            resolve_ordinary_repair_mode)
        repair_supported = (self.ordinary_causal_wide and not self.ouro_causal_wide
            and self.draft_ordinary_q1_topk and sampling is None and not shallow_verify_consume
            and not self.ordinary_two_cycle and not self.ordinary_patch_batches
            and not self.ordinary_coalesced_passes
            and not int(os.environ.get('LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_CYCLES', '0')))
        repair_mode = resolve_ordinary_repair_mode(
            os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_REPAIR'), supported=repair_supported)
        repair_second = (self.schedule.second_stage + 1
            if self.schedule.second_stage is not None else None)
        repair_leaves = int(os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_REPAIR_LEAVES', '4'))
        repair_span, repair_gain = ordinary_repair_defaults(
            repair_mode, second_loop=repair_second, max_leaves=repair_leaves)
        repair_span = int(os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_REPAIR_SPAN', str(repair_span)))
        continuation_default, early_default = ordinary_repair_lifecycle_defaults(repair_mode,
            stages=self.schedule.stages, step_size=self.schedule.step_size,
            second_loop=repair_second, span=repair_span)
        repair_continuation = os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_REPAIR_CONTINUATION', continuation_default)
        if repair_continuation not in ('off', 'keep', 'cached'):
            raise ValueError('repair continuation must be off/keep/cached')
        if repair_continuation != 'off' and repair_mode == 'off':
            raise ValueError('repair continuation requires enabled ordinary repair')
        repair_early = os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_REPAIR_EARLY_SUCCESSORS', early_default)
        repair_boundary = os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_REPAIR_BOUNDARY', 'off')
        if repair_boundary not in ('off', 'frontier', 'aligned', 'both'):
            raise ValueError('repair boundary must be off/frontier/aligned/both')
        if repair_boundary != 'off' and (repair_mode != 'top2_critical'
                or repair_early == 'off' or repair_continuation == 'off'):
            raise ValueError('repair boundary requires critical repair, parking and retained wavefront')
        if self._repair_boundary_q2_support and repair_boundary not in ('aligned','both'):
            raise ValueError('boundary q2 support requires aligned/both repair')
        repair_boundary_tail = os.environ.get('LOOPAHEAD_RAVEN_REPAIR_BOUNDARY_TAIL', 'off')
        if repair_boundary_tail not in ('off', 'spare', 'first', 'chain') or (
                repair_boundary_tail != 'off' and repair_boundary not in ('aligned', 'both')):
            raise ValueError('boundary tail requires aligned/both and off/spare/first/chain')
        if repair_early not in ('off', 'spare', 'tails'):
            raise ValueError('early successors must be off/spare/tails')
        if repair_early != 'off' and repair_mode != 'top2_critical':
            raise ValueError('early successors require critical Raven ordinary repair')
        if repair_mode != 'off':
            if repair_mode == 'top2_q2_gate' and self.schedule.second_stage is None:
                raise ValueError('q2-gated ordinary repair requires a q2 readout')
            repair_class, repair_extra = OrdinaryRepairPolicy, {'mode': repair_mode}
            repair_window = int(os.environ.get('LOOPAHEAD_RAVEN_REPAIR_FRONTIER_WINDOW', '-1'))
            repair_survival = float(os.environ.get('LOOPAHEAD_RAVEN_REPAIR_MIN_SURVIVAL', '0'))
            repair_active = int(os.environ.get('LOOPAHEAD_RAVEN_REPAIR_ACTIVE_ROWS', '0'))
            if repair_window < -1:
                raise ValueError('repair frontier window must be -1 or nonnegative')
            if repair_active < 0:
                raise ValueError('repair active row limit must be nonnegative')
            if repair_window != -1 or repair_survival or repair_active:
                if repair_mode != 'top2_critical':
                    raise ValueError('repair frontier/survival admission requires top2_critical')
                repair_extra.update(frontier_window=None if repair_window == -1 else repair_window,
                                    min_survival=repair_survival, max_active_rows=repair_active or None)
            if repair_early != 'off':
                repair_extra['early_successors'] = repair_early
            if repair_boundary != 'off':
                repair_extra['boundary'] = repair_boundary
                repair_extra['boundary_q2_support'] = self._repair_boundary_q2_support
                repair_extra['boundary_tail'] = repair_boundary_tail
            if repair_mode == 'block_critical':
                from .ordinary_block_repair import BlockRepairPolicy
                repair_class, repair_extra = BlockRepairPolicy, {
                    'rank_limit': int(os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_REPAIR_RANK', '3')),
                    'loss_weight': float(os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_REPAIR_LOSS_WEIGHT', '1'))}
            self._ordinary_repair = repair_class(step_size=self.schedule.step_size,
                max_leaves=repair_leaves,
                **repair_extra,
                span=repair_span,
                stages=self.schedule.stages,
                second_loop=repair_second,
                continuation=repair_continuation,
                min_gain=float(os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_REPAIR_MIN_GAIN', str(repair_gain))))
        ouro_boundary_mode = os.environ.get('LOOPAHEAD_OURO_BOUNDARY_REPAIR', 'off')
        if ouro_boundary_mode not in ('off', 'audit', 'heads', 'tails'):
            raise ValueError('Ouro boundary repair must be off/audit/heads/tails')
        if ouro_boundary_mode != 'off':
            # Extra inputs run the existing ordinary causal graph, never a
            # second target path. Keep this experiment isolated from snapshots,
            # broad repair forests, parking and independent block/private work.
            if (not self.ouro_causal_wide or not self.ordinary_causal_active
                    or not self.draft_ordinary_q1_topk or sampling is not None
                    or self.schedule.step_size != 1 or repair_second is None
                    or getattr(graph_runner, 'ouro_joint_core', None) is None
                    or shallow_verify_consume or draft_q2_tree_prefetch
                    or self.ordinary_two_cycle or self.ordinary_patch_batches
                    or self.ordinary_coalesced_passes or self._ordinary_conflict is not None
                    or self._ordinary_repair is not None
                    or int(os.environ.get('LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_CYCLES', '0'))
                    or os.environ.get('LOOPAHEAD_OURO_Q1_STATE_REUSE', 'off') != 'off'
                    or int(os.environ.get('LOOPAHEAD_OURO_ROOT_REPAIR_ROWS', '0'))
                    or int(os.environ.get('LOOPAHEAD_Q1_TREE_NATIVE_TAIL_STEPS', '0'))
                    or os.environ.get('LOOPAHEAD_Q1_TREE_BONUS_PROBE', '0') == '1'):
                raise ValueError('Ouro boundary repair requires greedy always-active joined causal q1 '
                                 'graphs with K=1 and q2, no block/private/parking/state-cache/repair-forest')
            from .ouro_boundary_repair import OuroBoundaryRepairPolicy
            self._ordinary_repair = OuroBoundaryRepairPolicy(
                stages=self.schedule.stages, step_size=self.schedule.step_size,
                second_loop=repair_second, mode=ouro_boundary_mode,
                scope=os.environ.get('LOOPAHEAD_OURO_BOUNDARY_REPAIR_SCOPE', 'frontier'),
                min_gain=float(os.environ.get('LOOPAHEAD_OURO_BOUNDARY_REPAIR_MIN_GAIN', '0.0125')))
        final_gain_mode = os.environ.get('LOOPAHEAD_ORDINARY_REPAIR_FINAL_GAIN', 'off')
        if final_gain_mode != 'off':
            if self._ordinary_repair is None:
                raise ValueError('FINAL gain requires an existing supported ordinary repair policy')
            self._ordinary_repair.configure_final_gain(final_gain_mode,
                warmup=int(os.environ.get('LOOPAHEAD_ORDINARY_REPAIR_FINAL_WARMUP', '8')),
                probe_interval=int(os.environ.get('LOOPAHEAD_ORDINARY_REPAIR_FINAL_PROBE', '8')),
                prior_count=int(os.environ.get('LOOPAHEAD_ORDINARY_REPAIR_FINAL_PRIOR', '8')))
        head_mode = os.environ.get('LOOPAHEAD_ORDINARY_REPAIR_HEAD', 'off')
        if head_mode != 'off':
            if (self._ordinary_repair is None or not self.ordinary_causal_active
                    or graph_runner.model_runner.model.spec.family != 'raven'
                    or shallow_verify_consume or self.ordinary_two_cycle
                    or self.ordinary_patch_batches or self.ordinary_coalesced_passes):
                raise ValueError('specific repair heads require the unpatched Raven ordinary causal wavefront')
            from .repair_head_admission import RepairMarginalCosts
            from .repair_marginal_probe import marginal_identity
            profile_path = os.environ.get('LOOPAHEAD_ORDINARY_REPAIR_MARGIN_PROFILE')
            costs = None if not profile_path else RepairMarginalCosts(
                json.loads(Path(profile_path).read_text()),
                identity=marginal_identity(graph_runner,self.schedule.step_size))
            self._ordinary_repair.configure_head_admission(head_mode,costs=costs,
                margin=float(os.environ.get('LOOPAHEAD_ORDINARY_REPAIR_MARGIN', '.10')),
                probe_interval=int(os.environ.get('LOOPAHEAD_ORDINARY_REPAIR_HEAD_PROBE', '8')),
                keep_records=os.environ.get('LOOPAHEAD_ORDINARY_REPAIR_HEAD_RECORDS','0') == '1')
        self._ordinary_profiler = None
        self._ordinary_profile_dir = os.environ.get('LOOPAHEAD_ORDINARY_DECODE_PROFILE', '') if max_new_tokens >= 64 else ''
        if os.environ.get("LOOPAHEAD_RAVEN_ORDINARY_CORE_K", "0") == "1" and (
                not getattr(graph_runner, 'raven_ordinary_core_k', None)
                or shallow_verify_consume
                or int(os.environ.get('LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_CYCLES', '0'))
                or q1_block_diagnostics_enabled()):
            raise ValueError('ordinary core K currently excludes block/private/diagnostics')
        if self.ordinary_two_cycle and (
                not getattr(graph_runner, "raven_q1_tree_parallel", False)
                or not self.draft_q1_tree or sampling is not None
                or shallow_verify_consume or draft_q2_tree_prefetch
                or int(os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_CYCLES", "0"))
                or q1_block_diagnostics_enabled()
                or os.environ.get("LOOPAHEAD_TRACE_FINAL_LOGITS", "")):
            raise ValueError("ordinary two-cycle requires greedy Raven parallel q1-tree only, no block/private/q2-tree/diagnostics")
        self._ordinary_final_reuse_audit = None
        if os.environ.get("LOOPAHEAD_RAVEN_ORDINARY_FINAL_REUSE_AUDIT", "0") == "1":
            if (not getattr(graph_runner, "raven_q1_tree_parallel", False)
                    or shallow_verify_consume
                    or sampling is not None
                    or int(os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_CYCLES", "0"))):
                raise ValueError("ordinary final reuse audit requires greedy Raven parallel-tree only (no block/private)")
            self._ordinary_final_reuse_audit = OrdinaryFinalReuseAudit(
                self.schedule.stages, self.schedule.step_size,
                os.environ.get("LOOPAHEAD_RAVEN_ORDINARY_FINAL_REUSE_DIR"))
        self.raven_q1_block = bool(
            shallow_verify_consume
            and getattr(graph_runner, "raven_q1_tree_parallel", False)
        )
        self.raven_causal_block_policy = os.environ.get('LOOPAHEAD_RAVEN_CAUSAL_BLOCK_POLICY', 'legacy')
        if self.raven_causal_block_policy not in ('legacy', 'frontier'):
            raise ValueError('Raven causal block policy must be legacy or frontier')
        if self.raven_causal_block_policy == 'frontier' and not self.ordinary_causal_wide:
            raise ValueError('frontier block policy requires ordinary causal wide graphs')
        self.raven_causal_block_counts = dict.fromkeys(
            ('snapshot_skipped_cohort', 'snapshot_skipped_rows', 'gate_calls',
             'gate_skips', 'missing_live_path', 'unchanged_frontier',
             'no_tail_lead', 'tail_deadline', 'snapshot_skipped_interior',
             'terminal_output_calls', 'terminal_output_rows'), 0)
        self.raven_block_net_cycle_gate = bool(
            self.raven_q1_block
            and os.environ.get("LOOPAHEAD_RAVEN_Q1_BLOCK_NET_CYCLE_GATE", "1")
            == "1"
        )
        self.raven_fuse_q1_block_root_final = bool(
            self.raven_q1_block
            and os.environ.get("LOOPAHEAD_RAVEN_Q1_FUSE_ROOT_FINAL") == "1"
        )
        self.q1_block_fused_root_final_calls = 0
        self.raven_block_reuse_wavefront = bool(
            self.raven_q1_block
            and os.environ.get("LOOPAHEAD_RAVEN_REUSE_WAVEFRONT", "1") == "1"
        )
        self.raven_block_reuse_subtree = bool(
            self.raven_block_reuse_wavefront
            and os.environ.get("LOOPAHEAD_RAVEN_REUSE_SUBTREE", "1") == "1"
        )
        self.raven_block_wavefront_reuse_count = 0
        self.raven_block_stage0_cache_reuse_count = 0
        self.raven_block_wavefront_reuse_stage_sum = 0
        self.raven_block_wavefront_candidate_count = 0
        self.raven_block_tail_attempts = 0
        self.raven_block_tail_commits = 0
        self.raven_block_tail_overlap_attempts = 0
        self.raven_block_tail_overlap_queued = 0
        self.raven_block_tail_overlap_seconds = 0.0
        self.raven_block_tail_frontier_attempts = 0
        self.raven_block_tail_frontier_commits = 0
        self.raven_block_tail_frontier_stages = 0
        self.raven_block_target_core_rows = 0
        self.raven_block_target_core_launches = 0
        self.raven_block_target_post_rows = 0
        self.raven_block_merged_tail_calls = 0
        self.raven_block_merged_tail_rows = 0
        self.raven_block_merged_tail_saved_launches = 0
        self.raven_continuous_window_policy = os.environ.get("LOOPAHEAD_RAVEN_CONTINUOUS_WINDOW", "off")
        self.raven_continuous_window_max_tokens = int(os.environ.get("LOOPAHEAD_RAVEN_CONTINUOUS_WINDOW_MAX_TOKENS", "8"))
        if self.raven_continuous_window_policy not in ("off", "bridge", "cached") or self.raven_continuous_window_max_tokens < 2:
            raise ValueError("invalid Raven continuous window policy/cap")
        if self.raven_continuous_window_policy != "off" and not self.raven_q1_block:
            raise ValueError("continuous Raven window requires Raven parallel greedy q1 blocks")
        self.raven_continuous_window_counts = dict.fromkeys(
            ("plans", "added_nodes", "ownership_skips", "accepted_extra", "next_root_reused",
             "early_map_slots", "head_goal_rows", "head_goal_stages",
             "chain_goal_rows", "chain_goal_stages"), 0)
        self.raven_continuous_window_head_goal = os.environ.get("LOOPAHEAD_RAVEN_CONTINUOUS_WINDOW_HEAD_GOAL", "0") == "1"
        self.raven_continuous_window_chain_goal = os.environ.get("LOOPAHEAD_RAVEN_CONTINUOUS_WINDOW_CHAIN_GOAL", "0") == "1"
        self.raven_block_cached_kv_slot_reads = 0
        self.raven_block_cached_kv_readback_batches = 0
        # 0 preserves the unbounded experimental tail-chain implementation.
        # A small positive budget finishes only its oldest lanes and leaves
        # younger staged descendants for the ordinary overlapping wavefront.
        self.raven_block_tail_max_lanes = int(os.environ.get(
            "LOOPAHEAD_RAVEN_Q1_BLOCK_TAIL_MAX_LANES", "0"
        ))
        if self.raven_block_tail_max_lanes < 0:
            raise ValueError("Raven block tail lane budget must be nonnegative")
        self.raven_block_net_cycle_gate_calls = 0
        self.raven_block_net_cycle_gate_skips = 0
        self.raven_block_net_cycle_gate_probes = 0
        self.raven_block_net_cycle_estimate_sum = 0.0
        self.raven_block_net_cycle_remaining_sum = 0
        self.raven_block_net_cycle_verify_sum = 0.0
        self.raven_block_net_cycle_stage_sum = 0
        self._raven_block_net_cycle_skips_since_probe = 0
        self.raven_block_net_cycle_probe_interval = int(os.environ.get(
            "LOOPAHEAD_RAVEN_BLOCK_NET_CYCLE_PROBE_INTERVAL", "0"))
        if self.raven_block_net_cycle_probe_interval < 0:
            raise ValueError("Raven block probe interval must be nonnegative")
        self.raven_block_snapshot_rows = 0
        self.raven_block_snapshot_skipped_short = 0
        self._raven_forward_cycle_seconds_ema = 0.0
        self._raven_block_verify_seconds_ema = 0.0
        ledger_dir = os.environ.get("LOOPAHEAD_Q1_BLOCK_LEDGER_DIR")
        self._block_ledger = (
            BlockPipelineLedger(ledger_dir, prompt_ids, max_new_tokens)
            if ledger_dir and shallow_verify_consume else None
        )
        self._raven_refill_watch = (
            RavenRefillWatch(self._block_ledger)
            if self._block_ledger is not None and self.raven_q1_block else None
        )
        private_cycles = int(os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_CYCLES", "0"))
        if private_cycles < 0 or int(os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_MAX_LANES", "32")) < 1:
            raise ValueError("private Raven staircase requires nonnegative cycles and positive capacity")
        if private_cycles and not self.raven_q1_block:
            raise ValueError("private Raven staircase currently requires Raven greedy tree mode")
        self._raven_staircase = None
        self.shallow_verify_causal_verify = bool(
            getattr(graph_runner, "q1_block_causal_verify", False)
        )
        self.shallow_verify_staggered = (
            shallow_verify_consume
            and schedule.stages == 4
            and os.environ.get("LOOPAHEAD_Q1_BLOCK_STAGGERED") == "1"
        )
        self.shallow_verify_root_prefix_reuse = (
            shallow_verify_consume
            and os.environ.get("LOOPAHEAD_Q1_BLOCK_ROOT_PREFIX_REUSE") == "1"
        )
        if self.shallow_verify_root_prefix_reuse and self.shallow_verify_staggered:
            raise ValueError(
                "root-prefix reuse currently requires same-cycle block launch"
            )
        self.shallow_verify_final_parent_inclusive = (
            shallow_verify_consume
            and os.environ.get("LOOPAHEAD_Q1_BLOCK_FINAL_PARENT_INCLUSIVE") == "1"
        )
        self.shallow_verify_final_parent_replace = (
            self.shallow_verify_final_parent_inclusive
            and os.environ.get("LOOPAHEAD_Q1_BLOCK_FINAL_PARENT_REPLACE") == "1"
        )
        if (
            os.environ.get("LOOPAHEAD_Q1_BLOCK_FINAL_PARENT_REPLACE") == "1"
            and not self.shallow_verify_final_parent_inclusive
        ):
            raise ValueError(
                "parent final-q replacement requires "
                "LOOPAHEAD_Q1_BLOCK_FINAL_PARENT_INCLUSIVE=1"
            )
        self.shallow_verify_final_parent_prelaunch = (
            self.shallow_verify_final_parent_inclusive
            and self.shallow_verify_staggered
            and os.environ.get("LOOPAHEAD_Q1_BLOCK_FINAL_PARENT_PRELAUNCH") == "1"
        )
        self.shallow_verify_final_parent_split = (
            self.shallow_verify_final_parent_replace
            and os.environ.get("LOOPAHEAD_Q1_BLOCK_FINAL_PARENT_SPLIT") == "1"
        )
        if (
            os.environ.get("LOOPAHEAD_Q1_BLOCK_FINAL_PARENT_SPLIT") == "1"
            and not self.shallow_verify_final_parent_replace
        ):
            raise ValueError("split final-q requires parent replacement")
        self.shallow_verify_final_parent_split_serial = (
            self.shallow_verify_final_parent_split
            and os.environ.get("LOOPAHEAD_Q1_BLOCK_FINAL_PARENT_SPLIT_SERIAL") == "1"
        )
        self.shallow_verify_parent_async_readback = (
            self.shallow_verify_final_parent_replace
            and os.environ.get("LOOPAHEAD_Q1_BLOCK_PARENT_ASYNC_READBACK") == "1"
        )
        if (
            os.environ.get("LOOPAHEAD_Q1_BLOCK_PARENT_ASYNC_READBACK") == "1"
            and not self.shallow_verify_final_parent_replace
        ):
            raise ValueError("async parent readback requires parent replacement")
        if self.shallow_verify_final_parent_inclusive and schedule.step_size != 1:
            raise ValueError("parent-inclusive final-q requires one loop per pipeline step")
        if self.shallow_verify_final_parent_replace and sampling is not None:
            raise ValueError(
                "replacing the parent final-q row currently requires greedy decoding"
            )
        self.shallow_verify_prepare_ahead = (
            self.shallow_verify_staggered
            and os.environ.get("LOOPAHEAD_Q1_BLOCK_PREPARE_AHEAD") == "1"
        )
        self.shallow_verify_parallel_tail = (
            self.shallow_verify_staggered
            and os.environ.get("LOOPAHEAD_Q1_BLOCK_PARALLEL_TAIL") == "1"
        )
        self.q1_block_diagnostics = q1_block_diagnostics_enabled()
        self.shallow_verify_commit = shallow_verify_commit
        if (
            self.shallow_verify_final_parent_inclusive
            and shallow_verify_commit
            and os.environ.get("LOOPAHEAD_Q1_BLOCK_FINAL_PARENT_UNSAFE_COMMIT") != "1"
        ):
            raise ValueError(
                "parent-inclusive final-q is a shadow prototype; committed "
                "tokens require LOOPAHEAD_Q1_BLOCK_FINAL_PARENT_UNSAFE_COMMIT=1"
            )
        self.shallow_verify_adaptive_width = (
            shallow_verify_consume and shallow_verify_commit
            and os.environ.get("LOOPAHEAD_Q1_BLOCK_ADAPTIVE_WIDTH") == "1"
        )
        self.shallow_verify_bonus_prefetch = shallow_verify_bonus_prefetch
        self.shallow_verify_bonus_q2_overlap = shallow_verify_bonus_q2_overlap
        self.shallow_verify_bonus_wavefront = shallow_verify_bonus_wavefront
        self.shallow_verify_bonus_tree_cache = shallow_verify_bonus_tree_cache
        self.shallow_verify_bonus_early_wavefront = bool(
            self.shallow_verify_staggered
            and shallow_verify_bonus_wavefront
            and not shallow_verify_bonus_tree_cache
        )
        requested_early_bonus_q2 = (
            os.environ.get("LOOPAHEAD_Q1_BONUS_Q2_EARLY") == "1"
        )
        self.shallow_verify_bonus_q2_early = bool(
            requested_early_bonus_q2
            and shallow_verify_bonus_q2_overlap
            and not shallow_verify_bonus_tree_cache
            and not self.shallow_verify_bonus_early_wavefront
        )
        if requested_early_bonus_q2 and not self.shallow_verify_bonus_q2_early:
            raise ValueError(
                "early bonus q2 requires uncached bonus q2 overlap without "
                "the staggered early wavefront"
            )
        self.shallow_verify_min_tokens = (
            max(2, draft_q1_tree_depth - 1)
            if shallow_verify_min_tokens is None
            else shallow_verify_min_tokens
        )
        self.shallow_verify_min_acceptance_ratio = shallow_verify_min_acceptance_ratio
        self.raven_block_max_tokens = (
            int(os.environ.get("LOOPAHEAD_RAVEN_BLOCK_MAX_TOKENS", "0"))
            if self.raven_q1_block else 0
        )
        if self.raven_q1_block:
            limit_target_block_width(
                1, self.shallow_verify_min_tokens, self.raven_block_max_tokens,
            )
        self._q1_tree_yield_gate = LowYieldGate(draft_q1_tree_min_mean_accepted)
        from .q1_parent_gate import Q1ParentGate
        parent_floor = float(os.environ.get("LOOPAHEAD_RAVEN_Q1_TREE_MIN_PARENT_ACCEPT", "0"))
        if not 0 <= parent_floor <= 1:
            raise ValueError("Raven q1 tree parent acceptance floor must be in [0,1]")
        self._q1_tree_parent_gate = (
            Q1ParentGate(parent_floor)
            if parent_floor > 0 and self.q1_tree_cache_only else None
        )
        self._q1_tree_block_ready_gate = LowYieldGate(
            0.2, min_observations=4, probe_interval=4
        )
        self.q1_tree_skipped_block_ready = 0
        self._q1_tree_budget = (
            AdaptiveQ1TreeBudget(draft_q1_tree_nodes)
            if draft_q1_tree_adaptive_budget else None
        )
        from .joint_budget import joint_core_backend
        joint = joint_core_backend(graph_runner)
        budget_family = 'OURO' if getattr(graph_runner, 'ouro_joint_core', None) is not None else 'RAVEN'
        self._joint_tree_budget_mode = os.environ.get(f'LOOPAHEAD_{budget_family}_JOINT_Q1_TILE_BUDGET', 'off')
        self._joint_tree_base_budget = int(os.environ.get(f'LOOPAHEAD_{budget_family}_JOINT_Q1_BASE_BUDGET', '0'))
        if self._joint_tree_budget_mode not in ('off', 'cap', 'fill'):
            raise ValueError('joint q1 tile budget must be off/cap/fill')
        if not 0 <= self._joint_tree_base_budget <= draft_q1_tree_nodes:
            raise ValueError('joint base budget must fit the configured tree capacity')
        if self._joint_tree_budget_mode != 'off' or self._joint_tree_base_budget:
            if (not self.draft_q1_tree or joint is None or joint.mode != 'joined'
                    or self._q1_tree_budget is not None):
                raise ValueError('tile budget requires joined core without adaptive tree budget')
        self._q1_sibling_audit = None
        if os.environ.get('LOOPAHEAD_Q1_TREE_SIBLING_AUDIT', '0') == '1':
            if not self.draft_q1_tree or not getattr(graph_runner, 'raven_q1_tree_parallel', False):
                raise ValueError('sibling opportunity audit requires Raven parallel q1 trees')
            self._q1_sibling_audit = Q1SiblingOpportunityAudit(
                capacity=256, max_age_cycles=math.ceil(self.schedule.stages / self.schedule.step_size) + 1)
        self._q1_block_yield_gate = LowYieldGate(shallow_verify_min_acceptance_ratio)
        self._q1_block_width_policy = (
            AdaptiveQ1BlockWidth() if self.shallow_verify_adaptive_width else None
        )
        self._prelaunched_q1_tree: tuple[int, tuple[DraftTree, PendingQ1TreeVerification]] | None = None
        self.q1_tree_early_launches = 0
        self.q1_block_calls = 0
        self.q1_block_tokens = 0
        self.q1_block_accepted = 0
        self.q1_block_adaptive_width_calls = 0
        self.q1_block_adaptive_rows_saved = 0
        self.q1_block_ready_at_parent_selection = 0
        self.q1_block_pending_at_parent_selection = 0
        self.q1_block_final_full_accept_calls = 0
        self.q1_block_bonus_attempts = 0
        self.q1_block_bonus_full_accepts = 0
        self.q1_block_bonus_token_matches = 0
        self.q1_block_bonus_promotions = 0
        self.q1_block_bonus_deferred_for_wavefront = 0
        self.q1_block_bonus_skipped_no_q1_parent = 0
        self.q1_block_bonus_skipped_low_yield = 0
        self._q1_block_launch_decisions: dict[int, bool] = {}
        self.q1_block_bonus_q2_advances = 0
        self.q1_block_bonus_q2_promotions = 0
        self.q1_block_bonus_wavefront_attempts = 0
        self.q1_block_bonus_wavefront_promotions = 0
        self.q1_block_bonus_continuation_gpu_seconds = 0.0
        self.q1_block_bonus_continuation_overlap_gpu_seconds = 0.0
        self.q1_block_bonus_continuation_host_seconds = 0.0
        self.q1_block_bonus_continuation_read_wait_seconds = 0.0
        self.q1_block_bonus_q2_early_calls = 0
        self.q1_block_bonus_q2_early_gpu_seconds = 0.0
        self.q1_block_seconds = 0.0
        self.q1_block_prefix_calls = 0
        self.q1_block_early_prefix_calls = 0
        self.q1_block_parallel_tail_calls = 0
        self.q1_block_prepare_host_seconds = 0.0
        self.q1_block_launch_host_seconds = 0.0
        self.q1_block_skipped_short_path = 0
        self.q1_block_skipped_low_yield = 0
        self.q1_block_prefix_gpu_seconds = 0.0
        self.q1_block_stage1_gpu_seconds = 0.0
        self.q1_block_stage2_gpu_seconds = 0.0
        self.q1_block_stage3_gpu_seconds = 0.0
        self.q1_block_root_reused_rows = 0
        self.q1_block_final_parent_gpu_seconds = 0.0
        self.q1_block_final_parent_lead_seconds = 0.0
        self.q1_block_overlap_gpu_seconds = 0.0
        self.q1_block_two_cycle_overlap_gpu_seconds = 0.0
        self.q1_block_between_cycles_gpu_seconds = 0.0
        self.q1_block_before_role_gpu_seconds = 0.0
        self.q1_block_after_role_gpu_seconds = 0.0
        self.q1_block_host_wait_seconds = 0.0
        self.q1_block_fallbacks = 0
        self.q1_block_root_stage1_max_error = 0.0
        self.q1_block_root_stage1_nonfinite = 0
        self.q1_block_input_max_error = 0.0
        self.q1_block_stage3_probe_calls = 0
        self.q1_block_stage3_probe_tokens = 0
        self.q1_block_stage3_compared = 0
        self.q1_block_stage3_token_matches = 0
        self.q1_block_stage3_token_mismatches = 0
        self._q1_block_reference_predictions: dict[int, tuple[int, int]] = {}
        # Block results remain discard-only by default. Committing requires an
        # explicit CLI opt-in because TARGET_VERIFY has not shown broad parity.
        self._q1_block_commit_enabled = shallow_verify_commit
        # Branch IDs are monotonic within this executor/request. Keeping their
        # parent links lets the block-commit path recognize descendants even
        # when an intermediate lane has already left the live wavefront.
        self._branch_parents: dict[int, int | None] = {0: None}
        self._tree_known_lanes: dict[int, PipelineLane] = {}
        self._tree_root_policy = os.environ.get('LOOPAHEAD_Q1_TREE_ROOT_POLICY', 'birth')
        self._stochastic_root_evidence = os.environ.get(
            'LOOPAHEAD_Q1_TREE_STOCHASTIC_ROOT_EVIDENCE', 'q1')
        if self._stochastic_root_evidence not in {'legacy', 'q1'}:
            raise ValueError('stochastic root evidence must be legacy/q1')
        if self._tree_root_policy not in {'birth', 'q1_frontier', 'q2_frontier', 'reliable', 'committed'}:
            raise ValueError('unknown q1 tree root policy')
        if self._tree_root_policy != 'birth' and (sampling is not None and not self._stochastic_q1_tree or not self.draft_q1_tree):
            raise ValueError('deferred tree roots require greedy q1 tree verification')
        self._tree_selecting_root = False
        if self._q1_tree_anchor_mode != 'off' and (
                self._q1_tree_computed_mode == 'off' or self._tree_root_policy == 'birth'
                or not self.draft_q1_tree or sampling is not None
                or draft_q1_tree_static_memory or draft_q1_tree_history_only
                or draft_q1_tree_committed_logits_only):
            raise ValueError('computed anchors require deferred greedy trees and existing q1 readouts/online branch memory')
        self._q1_anchor_live = {}
        self._q1_anchor_counts = Counter()
        if self._q1_tree_anchor_mode in {'repair', 'repair_early'} and (
                self._ordinary_repair is None or self._ordinary_repair.wavefront is None
                or not self.ordinary_causal_active or self._q1_tree_computed_mode != 'available'):
            raise ValueError('repair q1 anchors require Raven ordinary causal repair continuation and available own-q1 rows')
        # Owns CPU receipts only; local acceptance is NOT FINAL authorization.
        self._repair_anchor_survival = (TreeSurvivalLedger(
            keep_records=os.environ.get('LOOPAHEAD_Q1_TREE_SURVIVAL_RECORDS', '0') == '1')
            if self._q1_tree_anchor_mode in {'repair', 'repair_early'} else None)
        self._tree_committed_length = None
        self._tree_committed_context = ()
        self._tree_root_counts = dict(selected=0, candidates=0, no_eligible=0,
            failed_admission=0, birth_q1=0, birth_q2=0, birth_final=0,
            committed_at_launch=0, unknown_edges=0, agreeing_edges=0, conflicting_edges=0)
        self._committed_cycle_sizes = {}
        self._committed_q1_compared = self._committed_q1_matched = 0
        self._tree_ancestor_policy = os.environ.get("LOOPAHEAD_Q1_TREE_ANCESTOR_GATE", "off")
        if self._tree_ancestor_policy not in {"off", "q2_consistent", "q2_confirmed", "q1_consistent"}:
            raise ValueError("unknown q1 tree ancestor gate")
        if (self._tree_ancestor_policy != "off" and sampling is not None
                and self._tree_ancestor_policy != 'q1_consistent'):
            raise ValueError("q2 ancestry admission currently requires greedy decisions")
        if self._tree_ancestor_policy == 'q1_consistent' and (
                not self.draft_q1_tree or self._stochastic_q1_tree
                and self._stochastic_root_evidence != 'q1'):
            raise ValueError('q1 ancestry admission requires q1 evidence')
        self._tree_ancestor_counts = dict(checked=0, conflict_skipped=0, pending_block_skipped=0,
            unconfirmed_skipped=0, agreeing_edges=0, conflicting_edges=0, unknown_edges=0)
        self._tree_structure_enabled = os.environ.get('LOOPAHEAD_Q1_TREE_STRUCTURE_LEDGER', '0') == '1'
        self._tree_cost_admission = None
        tree_cost_mode = os.environ.get('LOOPAHEAD_RAVEN_TREE_COST_ADMISSION', 'off')
        if tree_cost_mode not in ('off', 'audit', 'net'):
            raise ValueError('measured tree admission must be off/audit/net')
        if tree_cost_mode != 'off':
            joint = getattr(graph_runner, 'raven_joint_core', None)
            if (sampling is not None or not self.draft_q1_tree or not self.ordinary_causal_active
                    or joint is None or joint.mode != 'joined' or getattr(joint, 'cycle', None) is None
                    or self._tree_root_policy == 'birth' or shallow_verify_commit or shallow_verify_consume
                    or self._joint_tree_budget_mode != 'off' or self._q1_tree_bonus_probe
                    or self._q1_tree_native_tail_steps or self._q1_tree_anchor_mode != 'off'
                    or os.environ.get('LOOPAHEAD_RAVEN_TREE_COST_DIR')
                    or self.draft_q1_tree_early_launch or self._q1_tree_budget is not None
                    or os.environ.get('LOOPAHEAD_Q1_TREE_FINAL_YIELD_BUDGET', 'off') != 'off'):
                raise ValueError('tree cost admission requires deferred Raven joined causal K trees without rollouts/diagnostics')
            from .tree_cost_admission import TreeCostAdmission
            from .raven_tree_cost_probe import cost_identity
            profile_path = os.environ.get('LOOPAHEAD_RAVEN_TREE_COST_PROFILE')
            if not profile_path:
                raise ValueError('measured tree admission requires an explicit cost profile')
            self._tree_cost_admission = TreeCostAdmission(json.loads(Path(profile_path).read_text()),
                identity=cost_identity(graph_runner, self.schedule.step_size), mode=tree_cost_mode,
                reward=os.environ.get('LOOPAHEAD_RAVEN_TREE_COST_REWARD', 'row_share'),
                stages=self.schedule.stages, step_size=self.schedule.step_size,
                warmup=int(os.environ.get('LOOPAHEAD_RAVEN_TREE_COST_WARMUP', '8')),
                probe_interval=int(os.environ.get('LOOPAHEAD_RAVEN_TREE_COST_PROBE_INTERVAL', '8')),
                margin=float(os.environ.get('LOOPAHEAD_RAVEN_TREE_COST_MARGIN', '0.10')))
        final_yield_mode = os.environ.get('LOOPAHEAD_Q1_TREE_FINAL_YIELD_BUDGET', 'off')
        if final_yield_mode not in ('off', 'cap'):
            raise ValueError('FINAL-yield budget must be off/cap')
        self._q1_final_yield_budget = None
        if final_yield_mode == 'cap':
            if (not self.draft_q1_tree or sampling is not None and not self._stochastic_q1_tree
                    or self._q1_tree_budget is not None
                    or shallow_verify_commit or shallow_verify_consume or draft_q2_tree_prefetch
                    or self._joint_tree_budget_mode != 'off'):
                raise ValueError('FINAL-yield budget needs ordinary q1 trees without other budget controllers')
            from .final_yield_budget import FinalYieldTreeBudget
            self._q1_final_yield_budget = FinalYieldTreeBudget(draft_q1_tree_nodes,
                graph_runner.q1_tree_graph_widths,
                minimum=int(os.environ.get('LOOPAHEAD_Q1_TREE_FINAL_YIELD_MIN', '4')),
                threshold=float(os.environ.get('LOOPAHEAD_Q1_TREE_FINAL_YIELD_THRESHOLD', '1.25')))
        final_admission = os.environ.get('LOOPAHEAD_Q1_TREE_FINAL_ADMISSION', 'off')
        if final_admission not in ('off', 'global', 'ancestry', 'dispatch'):
            raise ValueError('FINAL tree admission must be off/global/ancestry/dispatch')
        self._final_tree_admission = None
        if final_admission != 'off':
            if (not self.draft_q1_tree or sampling is not None
                    or self._tree_root_policy == 'birth' or shallow_verify_consume
                    or shallow_verify_commit or draft_q2_tree_prefetch):
                raise ValueError('FINAL admission requires greedy ordinary q1 trees')
            from .final_tree_admission import FinalTreeAdmission
            policy, policy_options = FinalTreeAdmission, {}
            if final_admission == 'dispatch':
                if not self.ordinary_causal_active:
                    raise ValueError('dispatch admission requires the ordinary causal wavefront')
                from .dispatch_tree_admission import DispatchTreeAdmission
                policy = DispatchTreeAdmission
                policy_options['joined_minimum'] = float(os.environ.get(
                    'LOOPAHEAD_Q1_TREE_JOINED_FINAL_MINIMUM', '.25'))
            self._final_tree_admission = policy(mode=final_admission,
                minimum=float(os.environ.get('LOOPAHEAD_Q1_TREE_FINAL_MINIMUM', '1')),
                warmup=int(os.environ.get('LOOPAHEAD_Q1_TREE_FINAL_WARMUP', '6')),
                probe_interval=int(os.environ.get('LOOPAHEAD_Q1_TREE_FINAL_PROBE', '8')),
                **policy_options)
        self._tree_survival = (TreeSurvivalLedger(
            keep_records=os.environ.get("LOOPAHEAD_Q1_TREE_SURVIVAL_RECORDS", "0") == "1",
            collect_structure=self._tree_structure_enabled,
            on_settled=self._settled_tree_admission)
            if self.draft_q1_tree and (self._tree_structure_enabled
                or self._q1_final_yield_budget is not None
                or self._final_tree_admission is not None
                or self._tree_cost_admission is not None
                or os.environ.get("LOOPAHEAD_Q1_TREE_SURVIVAL_LEDGER", "0") == "1") else None)
        self._tree_cohort_evidence = {}
        self._q1_row_pruner = None
        row_pruning_mode = os.environ.get('LOOPAHEAD_Q1_TREE_ROW_PRUNING', 'off')
        if row_pruning_mode not in ('off', 'shadow', 'prune'):
            raise ValueError('q1 row pruning must be off/shadow/prune')
        if row_pruning_mode != 'off':
            if (not self.draft_q1_tree or sampling is not None or not self.q1_tree_cache_only
                    or shallow_verify_consume or draft_q2_tree_prefetch
                    or self._q1_tree_bonus_probe or self._q1_tree_native_tail_steps
                    or os.environ.get('LOOPAHEAD_Q1_TREE_FRONTIER_LEDGER', '0') == '1'
                    or os.environ.get('LOOPAHEAD_Q1_TREE_ROOT_GRAFT', 'off') != 'off'):
                raise ValueError('row pruning requires native greedy cache-only q1 trees without extra rollouts/frontier/graft')
            from .q1_row_pruning import Q1TreeRowPruner
            self._q1_row_pruner = Q1TreeRowPruner(mode=row_pruning_mode,
                policy=os.environ.get('LOOPAHEAD_Q1_TREE_ROW_PRUNING_POLICY', 'edge'),
                observations=int(os.environ.get('LOOPAHEAD_Q1_TREE_ROW_PRUNING_OBSERVATIONS', '3')),
                window=int(os.environ.get('LOOPAHEAD_Q1_TREE_ROW_PRUNING_WINDOW', '6')),
                probe_interval=int(os.environ.get('LOOPAHEAD_Q1_TREE_ROW_PRUNING_PROBE', '4')))
        self._q1_frontier = None
        graft_mode = os.environ.get('LOOPAHEAD_Q1_TREE_ROOT_GRAFT', 'off')
        self._q1_root_graft = None
        if graft_mode != 'off':
            if (not self.draft_q1_tree or sampling is not None
                    or self._q1_tree_witness_mode != 'shadow'
                    or draft_q1_tree_static_memory or draft_q1_tree_history_only
                    or self.draft_q1_tree_committed_logits_only
                    or self._q1_tree_bonus_probe or self._q1_tree_tail_bridge_nodes
                    or self._q1_tree_native_tail_steps
                    or os.environ.get('LOOPAHEAD_Q1_TREE_FRONTIER_LEDGER', '0') == '1'):
                raise ValueError('root graft requires baseline shadow proposals and greedy main trees without rollouts/frontier diagnostics')
            self._q1_root_graft = Q1RootGraft(graft_mode,
                min_depth=int(os.environ.get('LOOPAHEAD_Q1_TREE_ROOT_GRAFT_MIN_DEPTH', '3')))
        if os.environ.get('LOOPAHEAD_Q1_TREE_FRONTIER_LEDGER', '0') == '1':
            if (not self.draft_q1_tree or sampling is not None
                    or self._q1_tree_witness_mode != 'shadow'
                    or draft_q1_tree_static_memory or draft_q1_tree_history_only
                    or draft_q1_tree_committed_logits_only
                    or self._q1_tree_bonus_probe or self._q1_tree_tail_bridge_nodes
                    or self._q1_tree_native_tail_steps):
                raise ValueError('frontier diagnostics require shadow-only greedy main trees without extra rollouts')
            self._q1_frontier = Q1FrontierLedger(keep_records=
                os.environ.get('LOOPAHEAD_Q1_TREE_FRONTIER_RECORDS', '1') == '1')
        self._continuous_coverage = (ContinuousCoverageLedger()
            if os.environ.get('LOOPAHEAD_Q1_TREE_CONTINUOUS_LEDGER', '0') == '1' else None)
        self.q1_block_suspended_lanes = 0
        self._pending_q1_block_prefix: dict[int, PendingQ1BlockPrefix] = {}
        self._pending_raven_q1_blocks: dict[int, PendingRavenQ1Block] = {}
        self._q1_block_reference_trace: dict[int, dict[str, object]] = {}
        if draft_q2_tree_prefetch and (
            not self.draft_q1_tree or schedule.step_size != 1
            or schedule.second_step != 2 or sampling is not None
        ):
            raise ValueError("q2 tree requires greedy Ouro q1 tree with K=1 and q2=2")
        self.draft_q2_tree_prefetch = draft_q2_tree_prefetch
        self.q2_tree_calls = 0
        self.q2_tree_reused_rows = 0
        self.q2_tree_seconds = 0.0
        self.q1_tree_calls = 0
        self.q1_tree_paths_ge_block_min = 0
        self.q1_tree_parent_q1_selected = 0
        self.q1_tree_parent_q1_selected_long = 0
        self.q1_tree_nodes = 0
        self.q1_tree_target_rows = 0
        self.q1_tree_accepted = 0
        self.q1_tree_accept_one = 0
        self.q1_tree_accept_multi = 0
        self.q1_tree_seconds = 0.0
        self.q1_tree_skipped_no_history = 0
        self.q1_tree_skipped_low_support = 0
        self.q1_tree_skipped_low_yield = 0
        self.q1_tree_skipped_warmup = 0
        self.q1_tree_skipped_prefix_gap = 0
        self.draft_q1_tree_warmup_tokens = draft_q1_tree_warmup_tokens
        self.q1_tree_reused_rows = 0
        self.q1_tree_overlap_cycles = 0
        self.q1_tree_gpu_seconds = 0.0
        self.q1_tree_gpu_model_seconds = 0.0
        self.q1_tree_gpu_select_seconds = 0.0
        self.q1_tree_pre_gpu_seconds = 0.0
        self.q1_tree_recurrent_gpu_seconds = 0.0
        self.q1_tree_post_gpu_seconds = 0.0
        self.q1_tree_gpu_overlap_seconds = 0.0
        self.q1_tree_gpu_before_role_seconds = 0.0
        self.q1_tree_gpu_after_role_seconds = 0.0
        self.q1_tree_host_wait_seconds = 0.0
        self.decision_read_host_seconds = 0.0
        self.decision_read_sync_wait_seconds = 0.0
        self.decision_read_cpu_after_sync_seconds = 0.0
        self.q1_tree_launch_host_seconds = 0.0
        self.q1_tree_finish_host_seconds = 0.0
        self.max_new_tokens = max_new_tokens
        self.tree_ngram = draft_ngram
        from .draft_tree import parse_ngram_history_flag
        self.q1_tree_ngram_history_enabled = parse_ngram_history_flag(
            os.environ.get('LOOPAHEAD_Q1_TREE_NGRAM_HISTORY', '1'))
        if not self.q1_tree_ngram_history_enabled and not self.draft_q1_tree:
            raise ValueError('n-gram history ablation requires a q1 tree; do not disable LOOPAHEAD itself')
        if (not self.q1_tree_ngram_history_enabled
                and self._tail_source_mode in ('history', 'hybrid')):
            raise ValueError('n-gram history ablation cannot use historical tail proposals')
        self.tree_max_breadth = draft_max_breadth
        self.q1_tree_target_only_promotions = 0
        self.q1_tree_target_changed_rows = 0
        self.q1_tree_context_refill_nodes = 0
        self.q1_tree_spine_added_nodes = 0
        self.q1_tree_shape_calls = 0
        self.q1_tree_shape_initial_nodes = 0
        self.q1_tree_shape_main_spine_nodes = 0
        self.q1_tree_shape_non_spine_nodes = 0
        self.q1_tree_shape_branching_points = 0
        self.q1_tree_shape_leaf_nodes = 0
        self.q1_tree_shape_max_depth = 0
        self.q1_tree_context_cache_hits = 0
        self.q1_tree_branch_overlay_hits = 0
        self.q1_tree_candidate_nodes_by_source = dict.fromkeys(
            ("history", "context_cache", "branch_overlay"), 0
        )
        self.q1_tree_accepted_nodes_by_source = dict.fromkeys(
            ("history", "context_cache", "branch_overlay"), 0
        )
        self.q1_graph_prefetch_attempts = 0
        self.q1_graph_prefetch_matches = 0
        self.endpoint_kind: dict[int, _EndpointKind] = schedule.endpoint_kinds
        state_bank_capacity = int(getattr(
            runner.decode_cuda_graph_runner,
            "state_bank_capacity",
            schedule.max_rows,
        ))
        if state_bank_capacity < schedule.max_rows:
            raise ValueError(
                "recurrent state bank is smaller than the live-lane capacity: "
                f"{state_bank_capacity} < {schedule.max_rows}"
            )
        self._state_slots = _StateSlotPool(state_bank_capacity)
        self.request = RecurrentRequest(runner, prompt_ids, max_new_tokens)
        if self._stochastic_q1_tree:
            self.request.q1_tree_sampling = dict(sampling)
            self.request.q1_tree_generator = generator
        stable = getattr(graph_runner, 'raven_stable_wavefront', None)
        self._stable_wavefront = bool(stable is not None and stable.enabled)
        if self._stable_wavefront and (sampling is not None or shallow_verify_consume
                or shallow_verify_commit or draft_q2_tree_prefetch or self.ordinary_two_cycle
                or self.ordinary_patch_batches or self.ordinary_coalesced_passes
                or self._q1_tree_bonus_probe or self._q1_tree_native_tail_steps
                or int(os.environ.get('LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_CYCLES', '0'))
                or q1_block_diagnostics_enabled()):
            raise ValueError('stable wavefront requires unpatched greedy ordinary CORE-K, '
                             'no private/block/bonus/two-cycle paths')
        if self.request.q1_final_prefix_policy is not None:
            from .q1_final_prefix import validate_prefix_runtime
            validate_prefix_runtime(sampling=sampling is not None,
                stochastic_tree=self._stochastic_q1_tree,
                tree=self.draft_q1_tree, parallel_tree=getattr(graph_runner, 'raven_q1_tree_parallel', False),
                block=shallow_verify_commit or shallow_verify_consume,
                two_cycle=self.ordinary_two_cycle, patch=self.ordinary_patch_batches,
                coalesced=self.ordinary_coalesced_passes, bonus=self._q1_tree_bonus_probe,
                native_tail=self._q1_tree_native_tail_steps,
                private=int(os.environ.get('LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_CYCLES', '0')))
        self._q1_sibling_cache = None
        if os.environ.get('LOOPAHEAD_RAVEN_Q1_SIBLING_REUSE', '0') == '1':
            if (not self.ordinary_causal_active or not self.q1_tree_cache_only
                    or not getattr(graph_runner, 'raven_q1_tree_parallel', False)
                    or sampling is not None or shallow_verify_consume
                    or self.ordinary_two_cycle or self._q1_tree_bonus_probe
                    or self.ordinary_patch_batches or self.ordinary_coalesced_passes
                    or int(os.environ.get('LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_CYCLES', '0'))):
                raise ValueError('sibling reuse requires unpatched greedy Raven parallel tree/ordinary causal wavefront')
            from .q1_sibling_cache import Q1SiblingCache
            sibling_scope = os.environ.get('LOOPAHEAD_RAVEN_Q1_SIBLING_SCOPE', 'all')
            if sibling_scope == 'repair' and (self._ordinary_repair is None
                    or self._ordinary_repair.mode != 'top2_critical'):
                raise ValueError('selective sibling reuse requires critical ordinary repair')
            self._q1_sibling_cache = Q1SiblingCache(graph_runner.release_decode_slots,
                capacity=int(os.environ.get('LOOPAHEAD_RAVEN_Q1_SIBLING_CAPACITY', '32')),
                ttl=self.schedule.depth + 1,
                scope=sibling_scope,
                per_tree=int(os.environ.get('LOOPAHEAD_RAVEN_Q1_SIBLING_PER_TREE', '1')),
                layout=os.environ.get('LOOPAHEAD_RAVEN_Q1_SIBLING_LAYOUT', 'heads'),
                causal=os.environ.get('LOOPAHEAD_RAVEN_Q1_SIBLING_CAUSAL', '0') == '1',
                suffix=os.environ.get('LOOPAHEAD_RAVEN_Q1_SIBLING_SUFFIX', '0') == '1',
                store_only=os.environ.get('LOOPAHEAD_RAVEN_Q1_SIBLING_STORE_ONLY', '0') == '1',
                profile=os.environ.get('LOOPAHEAD_RAVEN_Q1_SIBLING_PROFILE', '0') == '1')
            self.request.q1_sibling_cache = self._q1_sibling_cache
        self._q1_state_reuse = None
        state_family = graph_runner.model_runner.model.spec.family
        state_namespace = 'LOOPAHEAD_OURO_Q1_STATE_' if state_family == 'ouro' else 'LOOPAHEAD_RAVEN_Q1_STATE_'
        self._q1_state_consumers = os.environ.get(state_namespace + 'CONSUMERS', 'all')
        if self._q1_state_consumers not in ('all', 'final', 'q2_final'):
            raise ValueError('q1 state consumers must be all/final/q2_final')
        state_reuse_mode = os.environ.get(state_namespace + 'REUSE', 'off')
        if state_reuse_mode not in ('off', 'store', 'reuse'):
            raise ValueError('q1 state reuse must be off/store/reuse')
        if state_reuse_mode != 'off':
            tree_supported = (bool(getattr(graph_runner, 'ouro_joint_core', None))
                              if state_family == 'ouro' else getattr(graph_runner, 'raven_q1_tree_parallel', False))
            if (not self.ordinary_causal_active or not self.q1_tree_cache_only
                    or not tree_supported
                    or sampling is not None or shallow_verify_consume
                    or self.ordinary_two_cycle or self._q1_tree_bonus_probe
                    or self._q1_tree_native_tail_steps
                    or self.ordinary_patch_batches or self.ordinary_coalesced_passes
                    or int(os.environ.get('LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_CYCLES', '0'))):
                raise ValueError('q1 state reuse requires native greedy joined/parallel tree and ordinary causal roles')
            if state_family == 'ouro' and (self.schedule.step_size != 1
                    or self.request.has_pre_attention or self.request.has_post_attention
                    or graph_runner.recurrent_injected_bank is not None):
                raise ValueError('Ouro q1 state reuse requires K1 and attention-free pre/post')
            if self._q1_sibling_cache is not None and (
                    self._q1_sibling_cache.suffix or self._q1_sibling_cache.chain):
                raise ValueError('q1 state reuse currently keeps selective sibling heads, not sibling-chain scheduling')
            from .q1_state_reuse import Q1StateReuse, validate_q1_initial_state
            validate_q1_initial_state(graph_runner.model_runner.model.pre_executor)
            self._q1_state_reuse = Q1StateReuse(graph_runner.decode_slots.retain,
                graph_runner.release_decode_slots, mode=state_reuse_mode,
                capacity=int(os.environ.get(state_namespace + 'CAPACITY', '8')),
                per_tree=int(os.environ.get(state_namespace + 'PER_TREE', '0')),
                ttl=self.schedule.depth + 1,
                scope=os.environ.get(state_namespace + 'SCOPE', 'tree_offpath' if state_family == 'ouro' else 'all'))
            self.request.q1_state_reuse = self._q1_state_reuse
        self._ouro_root_repairs = None
        root_repair_rows = int(os.environ.get('LOOPAHEAD_OURO_ROOT_REPAIR_ROWS', '0'))
        if root_repair_rows not in (0, 1, 2):
            raise ValueError('Ouro root repair row budget must be zero, one or two')
        if root_repair_rows:
            if (state_family != 'ouro' or self._q1_state_reuse is None
                    or self._q1_state_reuse.scope != 'tree_roots'
                    or self._q1_state_consumers not in ('final', 'q2_final')
                    or self._q1_tree_native_tail_steps or self._q1_tree_bonus_probe
                    or getattr(self, '_q1_root_graft', None) is not None
                    or getattr(self, '_q1_row_pruner', None) is not None
                    or getattr(self, '_q1_frontier', None) is not None
                    or os.environ.get('LOOPAHEAD_CAUSAL_GROUP_JOINT', '0') == '1'
                    or getattr(self, '_tree_structure_enabled', False)):
                raise ValueError('root repairs require isolated Ouro joined q1 roots-only cache and restricted consumers')
            from .ouro_root_repairs import OuroRootRepairs
            self._ouro_root_repairs = OuroRootRepairs(root_repair_rows)
        self._ouro_final_critical = None
        final_critical_mode = os.environ.get('LOOPAHEAD_OURO_FINAL_CRITICAL', 'off')
        if final_critical_mode not in ('off', 'audit', 'progress'):
            raise ValueError('Ouro FINAL critical-path policy must be off/audit/progress')
        if final_critical_mode != 'off':
            if (state_family != 'ouro' or not self.ordinary_causal_active
                    or sampling is not None or shallow_verify_consume
                    or self.ordinary_two_cycle or self.ordinary_patch_batches
                    or self.ordinary_coalesced_passes or self._q1_tree_bonus_probe
                    or self._q1_tree_native_tail_steps):
                raise ValueError('Ouro FINAL critical policy requires unpatched greedy ordinary causal wavefront')
            from .ouro_final_critical import OuroFinalCritical
            self._ouro_final_critical = OuroFinalCritical(stages=self.schedule.stages,
                step_size=self.schedule.step_size, mode=final_critical_mode,
                keep_records=os.environ.get('LOOPAHEAD_OURO_FINAL_CRITICAL_RECORDS', '0') == '1')
        self._repair_coverage = None
        if os.environ.get('LOOPAHEAD_RAVEN_Q1_REPAIR_COVERAGE', '0') == '1':
            if (not self.draft_q1_tree or not self.ordinary_causal_active
                    or self._ordinary_repair is None
                    or not getattr(graph_runner, 'raven_q1_tree_parallel', False)):
                raise ValueError('first-rejection ledger requires Raven tree/ordinary repair')
            from .repair_coverage import FirstRejectionCoverage
            self._repair_coverage = FirstRejectionCoverage(stages=schedule.stages,
                keep_records=os.environ.get('LOOPAHEAD_RAVEN_Q1_REPAIR_COVERAGE_RECORDS', '0') == '1')
        if self.shallow_verify_final_parent_replace and self.request.has_post_attention:
            raise ValueError(
                "replacing the parent final-q row currently requires attention-free post"
            )
        trace_final_logits = os.environ.get("LOOPAHEAD_TRACE_FINAL_LOGITS", "")
        self._trace_final_logit_indices = {
            int(index) for index in trace_final_logits.split(",") if index.strip()
        }
        self._trace_block_commits = os.environ.get("LOOPAHEAD_TRACE_BLOCK_COMMITS") == "1"
        if shallow_verify_bonus_q2_overlap and (
            not shallow_verify_bonus_prefetch
            or schedule.stages != 4
            or schedule.step_size != 1
            or schedule.second_stage != 1
            or sampling is not None
            or self.request.has_post_attention
        ):
            raise ValueError(
                "block-bonus q2 overlap currently requires greedy, attention-free "
                "post and the four-stage q1/q2 Ouro schedule"
            )
        raven_cached_bonus_wavefront = bool(
            self.raven_q1_block
            and shallow_verify_bonus_tree_cache
            and shallow_verify_bonus_wavefront
        )
        if shallow_verify_bonus_wavefront and not raven_cached_bonus_wavefront and (
            not shallow_verify_bonus_q2_overlap
            or self.request.has_pre_attention
            or (self.shallow_verify_staggered and not self.shallow_verify_bonus_early_wavefront)
        ):
            raise ValueError(
                "block-bonus wavefront requires q2 overlap and attention-free pre; "
                "Raven instead requires cached q1 nodes; staggering requires the "
                "no-tail-cache early bonus wavefront"
            )
        if shallow_verify_bonus_tree_cache and not shallow_verify_bonus_wavefront:
            raise ValueError("bonus tree cache requires the bonus wavefront")

        if sampling is None:
            self.decisions = (
                TreeDecisionPolicy(
                    schedule.max_rows,
                    runner.device,
                    ngram=draft_ngram,
                    max_breadth=draft_max_breadth,
                    chain_depth=max(draft_chain_depth, int(draft_q1_graph_prefetch)),
                    chain_branches=draft_chain_branches,
                    chain_logit_gap=(0.0 if draft_q1_graph_prefetch else draft_chain_logit_gap),
                    history_min_support=draft_history_min_support,
                    history_min_agreement=draft_history_min_agreement,
                    history_logit_gap=(0.0 if draft_q1_graph_prefetch else draft_history_logit_gap),
                    bonus_logit_gap=(0.0 if draft_q1_graph_prefetch else candidates_logit_gap),
                )
                if draft_ngram is not None and not self.draft_q1_tree
                else (WindowGreedyDecisionPolicy if self.ordinary_two_cycle else GreedyDecisionPolicy)(
                    schedule.max_rows,
                    runner.device,
                    target_topk_width=(
                        min(draft_max_breadth, 4)
                        if self.draft_q1_tree and self.draft_q1_tree_target_logits else 0
                    ),
                    q1_topk_width=min(draft_max_breadth, 4) if self.draft_ordinary_q1_topk else 0,
                    q2_topk_width=min(draft_max_breadth, 4) if (
                        self.draft_ordinary_q2_topk or self._repair_q2_readback) else 0,
                )
            )
        else:
            self.decisions = SamplingDecisionPolicy(
                schedule.max_rows,
                runner.device,
                sampling,
                runner.loopahead_categorical_sampler,
                generator=generator,
                q1_topk_width=min(draft_max_breadth, 4) if self.draft_ordinary_q1_topk else 0,
            )
        self._parent_decisions = (
            GreedyDecisionPolicy(
                1, runner.device,
                target_topk_width=self.decisions.target_topk_width,
            )
            if self.shallow_verify_parent_async_readback else None
        )
        if private_cycles and not isinstance(self.decisions, GreedyDecisionPolicy):
            raise ValueError("private Raven staircase requires greedy decisions")
        self._raven_staircase = RavenPrivateStaircase(self, private_cycles) if private_cycles else None
        if self._q1_tree_bonus_cross_cycle and (
                not self.ordinary_causal_active or self._raven_staircase is not None
                or self.ordinary_two_cycle or self.shallow_verify_consume):
            raise ValueError('cross-cycle bonus requires ordinary causal Raven without private staircase/target-block/two-cycle mode')
        if self._q1_tree_native_tail_steps and (
                not self.ordinary_causal_active or self._raven_staircase is not None
                or self.ordinary_two_cycle or self.shallow_verify_consume
                or self.ordinary_patch_batches or self.ordinary_coalesced_passes):
            raise ValueError('native tails require unpatched ordinary causal wavefront and full normal final verification')
        self._ordinary_two = OrdinaryTwoCycleWindow(self) if self.ordinary_two_cycle else None
        self._late_q2_decisions = None
        if self._raven_staircase is not None and self._raven_staircase.late_q2:
            if type(self.decisions) is not GreedyDecisionPolicy:
                raise ValueError("late private q2 births currently require native GreedyDecisionPolicy")
            # The ordinary decision batch is still outstanding when these
            # births run. Never reuse its single-outstanding pinned buffer.
            self._late_q2_decisions = GreedyDecisionPolicy(
                schedule.max_rows, runner.device, target_topk_width=self.decisions.target_topk_width)
        self.q1_block_parent_decision_wait_seconds = 0.0

        from .ordinary_causal import configure_block_pipeline_runtime
        configure_block_pipeline_runtime(self, tree=self.draft_q1_tree,
            cache_only=self.q1_tree_cache_only, sampling=sampling is not None,
            incompatible=bool(shallow_verify_consume or shallow_verify_commit
                or draft_q2_tree_prefetch or self.ordinary_two_cycle
                or private_cycles or self.ordinary_patch_batches
                or self.ordinary_coalesced_passes or self._q1_tree_bonus_probe
                or self._q1_tree_native_tail_steps))

        if draft_q1_graph_prefetch:
            self.decisions.defer_verified_history = True

        self.should_stop = should_stop
        self.metrics: dict[str, int] = dict.fromkeys(LOOPAHEAD_METRICS, 0)
        self._deferred_lanes: tuple[PipelineLane, ...] | None = None
        final_logits = self.request.prefill()
        self._first_token = self._sample_first_token(prompt_ids[-1], final_logits)
        final_prefix_policy = self.request.q1_final_prefix_policy
        if final_prefix_policy is not None:
            final_prefix_policy.bind(self._first_token,
                tuple(prompt_ids[-(draft_ngram - 1):]) if draft_ngram and draft_ngram > 1 else ())
        if self.draft_q1_tree:
            automaton_type = load_automaton()
            self.tree_automaton = automaton_type(30000)
            if draft_ngram is None:
                raise ValueError("q1 tree requires an LOOPAHEAD n-gram size")
            memory_type = CandidateMemory
            if os.environ.get('LOOPAHEAD_Q1_TREE_HISTORY_ANCHOR', '0') == '1':
                from .history_anchor import AnchoredQ1HistoryMemory
                memory_type = AnchoredQ1HistoryMemory
            self.tree_memory = memory_type(
                self.tree_automaton, [*prompt_ids, self._first_token], draft_ngram,
                online_updates=not draft_q1_tree_static_memory,
                promote_topk=not draft_q1_tree_history_only,
                allow_branch_overlay=not draft_q1_tree_committed_logits_only,
                history_span=self.draft_q1_tree_history_span,
                history_enabled=self.q1_tree_ngram_history_enabled,
                q1_update_timing=self.q1_tree_update_timing,
                track_update_timing=self.q1_tree_update_timing_ledger,
                branch_overlay_delay_cycles=self.draft_q1_tree_overlay_delay_cycles,
                suffix_backoff=self._q1_tree_suffix_backoff,
                suffix_min_support=self._q1_tree_suffix_support,
                suffix_local=os.environ.get('LOOPAHEAD_Q1_TREE_SUFFIX_LOCAL', '0') == '1',
                suffix_longest=os.environ.get('LOOPAHEAD_Q1_TREE_SUFFIX_LONGEST', '0') == '1',
                suffix_mix=os.environ.get('LOOPAHEAD_Q1_TREE_SUFFIX_MIX', '0') == '1',
                suffix_cross_tier=os.environ.get('LOOPAHEAD_Q1_TREE_SUFFIX_CROSS_TIER', '0') == '1',
                future_logits_mode=self._q1_tree_future_mode,
                track_context_origins=(self._q1_tree_reserve_policy == 'root_cover'
                    or self._q1_tree_witness_mode != 'off'),
                computed_logits_mode=self._q1_tree_computed_mode,
                context_witness_mode=self._q1_tree_witness_mode,
            )
            self.tree_history_contexts = self.tree_memory.verified_contexts
            if self._tail_source_mode != 'off':
                self._tail_candidate_index = TailCandidateIndex(
                    [*prompt_ids, self._first_token], ngram=draft_ngram,
                    min_suffix=self._tail_source_min_suffix,
                    min_support=self._tail_source_min_support,
                    min_confidence=self._tail_source_min_agreement)
        if isinstance(self.decisions, TreeDecisionPolicy) and self.decisions.chain_depth:
            self.decisions.automaton.seed_verified((*prompt_ids, self._first_token))

    def _sample_first_token(
        self, last_prompt_token: int, final_logits: torch.Tensor
    ) -> int:
        """Select one token from final_logits [1, vocab_size] after eager prefill.

        last_prompt_token labels a temporary lane used by the decision policy.
        This lane never enters the decode pipeline and has no earlier proposal
        to verify. Reuse the same policy as later tokens, including GPU-to-CPU
        decision readback, and return a Python token ID.
        """
        lane = PipelineLane(stage=self.schedule.stages - 1, index=0, token=last_prompt_token)
        endpoints = {0: "final"}
        post_output = SimpleNamespace(next_token_logits=final_logits)
        decision_batch = self.decisions.queue(post_output, endpoints, [lane])
        decision = self.decisions.read([lane], endpoints, decision_batch)[0]
        return self.decisions.resolve(
            lane,
            endpoints[0],
            decision,
            decision_batch.proposal_states.get(0),
            self.schedule,
        ).prediction

    def first_token(self) -> int:
        """Return the completion sampled after full-prompt prefill."""
        return self._first_token

    def prefetch_q1(self, lane: PipelineLane) -> tuple[PipelineResult, int] | None:
        """Verify one LOOPAHEAD lookahead at q1 using the existing decode graphs.

        The caller owns the new logical branch and keeps the returned lane in
        LoopAhead's ordinary pipeline. A miss still leaves this lane q1-advanced;
        only an exact q1 match may seed its next LOOPAHEAD child.
        """
        if not self.draft_q1_graph_prefetch or lane.stage != 0:
            return None
        if not isinstance(self.decisions, TreeDecisionPolicy):
            return None
        chain, _ = self.decisions.automaton.chain_with_sources(
            lane.context, 1,
            min_history_support=self.decisions.history_min_support,
            min_history_agreement=self.decisions.history_min_agreement,
        )
        if not chain:
            return None
        candidate = chain[0]
        self.q1_graph_prefetch_attempts += 1
        result, = self.forward([lane])
        if result.prediction == candidate:
            self.q1_graph_prefetch_matches += 1
        return result, candidate

    @torch.inference_mode()
    def should_prefetch_q1_tree(self, lane: PipelineLane) -> bool:
        """Use the tree only where verified n-grams have a continuation.

        LOOPAHEAD's logits refill otherwise creates a full-width tree even when
        retrieval found no history path; measured root-only calls dominate
        its overhead. Repeatedly weak contexts are also cooled down using
        their observed accepted path length. A miss stays on LoopAhead's
        ordinary q1 CUDA graph.
        """
        if getattr(lane, 'q1_repair_dormant', False):
            anchor = getattr(self, '_tree_admission_anchor', None)
            if not (getattr(self, '_q1_tree_anchor_mode', 'off') == 'repair_early'
                    and getattr(self, '_tree_selecting_root', False) and anchor is not None
                    and anchor.branch == lane.parent_branch and anchor.prediction == lane.token
                    and lane.context == anchor.context + (lane.token,)):
                return False  # No arbitrary dormant-tree or new row admission.
        if getattr(self, '_deferred_q1_bonus', None) is not None:
            return False  # Lease the shared private graph arena until consumed.
        if getattr(self, '_tree_root_policy', 'birth') != 'birth' and not getattr(self, '_tree_selecting_root', False):
            return False
        if lane.index < self.draft_q1_tree_warmup_tokens:
            self.q1_tree_skipped_warmup += 1
            return False
        support = self.tree_memory.history_support(lane.context)
        logit_only = False
        future = getattr(self.tree_memory, 'future_logits', None)
        future_only = bool(support == 0 and future is not None
            and getattr(self, '_q1_tree_future_min_path', 0)
            and future.chain_length(lane.context, self._q1_tree_future_min_path,
                cycle=self.metrics['pipeline_cycles'] + 1) >= self._q1_tree_future_min_path)
        logit_only = future_only
        tail_bridge = bool(support == 0 and getattr(self, '_q1_tree_tail_bridge_nodes', 0)
            and lane.q1_continuation_inputs >= 2 and lane.stage == 0
            and lane.state is None and lane.prefetched_q1 is None)
        if support == 0 and not future_only and getattr(self, '_q1_tree_logit_only_min_path', 0):
            context = lane.context
            for _ in range(self._q1_tree_logit_only_min_path - 1):
                row, _source = self.tree_memory.lookup_topk(context, lane.q1_tree_logit_overlay,
                    current_cycle=self.metrics['pipeline_cycles'] + 1, record_lookup=False)
                if not row or int(row[0]) < 0:
                    break
                context += (int(row[0]),)
            else:
                logit_only = True
            if not logit_only:
                self._q1_tree_coverage['logit_only_short'] += 1
        if support == 0 and not logit_only and not tail_bridge:
            self.q1_tree_skipped_no_history += 1
            return False
        if support < self.draft_q1_tree_min_history_support and not logit_only and not tail_bridge:
            self.q1_tree_skipped_low_support += 1
            return False
        gap_limit = getattr(self, "draft_q1_tree_max_uncommitted_gap", -1)
        if gap_limit >= 0 and uncommitted_prefix_gap(
                lane.index, len(self.tree_memory.committed_tokens), self.request.prefill_len) > gap_limit:
            self.q1_tree_skipped_prefix_gap += 1
            return False
        if getattr(self, "_tree_ancestor_policy", "off") != "off":
            evidence = self._tree_root_evidence(lane)
            counts = self._tree_ancestor_counts
            counts['checked'] += 1
            for key in ('agreeing', 'conflicting', 'unknown'):
                counts[key + '_edges'] += evidence[key]
            if evidence.get('pending_block_edges'):
                counts['pending_block_skipped'] += 1
                return False
            if evidence['conflicting']:
                counts['conflict_skipped'] += 1
                return False
            committed_root = (self._tree_committed_length is not None
                and lane.index <= self._tree_committed_length
                and self._tree_committed_context[:len(lane.context)] == lane.context)
            if (self._tree_ancestor_policy == 'q2_confirmed' and self.schedule.second_stage is not None
                    and not evidence['agreeing'] and not committed_root):
                counts['unconfirmed_skipped'] += 1
                return False
        # The LOOPAHEAD automaton itself is indexed by the root token, so accumulate
        # yield at that same granularity. Exact n-gram suffixes rarely repeat
        # within one request and would leave this gate permanently cold.
        key = lane.token
        if not self._q1_tree_yield_gate.should_launch(key):
            self.q1_tree_skipped_low_yield += 1
            return False
        if self.draft_q1_tree_block_ready_gate and (
            self.max_new_tokens - lane.index < self.shallow_verify_min_tokens
            or not self._q1_tree_block_ready_gate.should_launch(key)
        ):
            self.q1_tree_skipped_block_ready += 1
            return False
        parent_gate = getattr(self, "_q1_tree_parent_gate", None)
        if parent_gate is not None and not parent_gate.should_launch():
            return False
        final_admission = getattr(self, '_final_tree_admission', None)
        if (final_admission is not None and final_admission.mode != 'dispatch'
                and not final_admission.should_launch(
                lane.branch, evidence if self._tree_ancestor_policy != 'off' else {})):
            return False
        if tail_bridge and not logit_only:
            if not self._prepare_tail_bridge(lane):
                return False
        if logit_only:
            self._q1_tree_coverage['logit_only_admitted'] += 1
        if future_only:
            self._q1_tree_coverage['future_admitted'] += 1
        return True

    def _settled_tree_admission(self, cohort):
        """Ordered FINAL receipts only; no speculative q1 label leakage."""
        for policy in (getattr(self, '_q1_final_yield_budget', None),
                       getattr(self, '_tree_cost_admission', None),
                       getattr(self, '_final_tree_admission', None)):
            if policy is not None:
                policy.settled(cohort)

    def _prepare_tail_bridge(self, lane):
        """One small history/logit draft at a real accepted tail; no GPU work.

        A missing long history key is not a correctness failure. Allow a
        bounded CPU candidate here only, preserving ancestry/yield/final gates.
        Reuse the exact candidate at launch instead of retrieving/refilling twice.
        """
        started = time.perf_counter()
        counts = self._q1_tree_coverage
        counts['tail_bridge_checks'] += 1
        budget = min(self._q1_tree_tail_bridge_nodes, self.draft_q1_tree_depth,
                     self.max_new_tokens - lane.index)
        if budget < self._q1_tree_tail_bridge_min_path:
            counts['tail_bridge_short'] += 1
            return False
        buffer = self.tree_memory.retrieve_history(lane.context, budget, True,
            rebuild_links=self._q1_tree_rebuild_links, tail_match=self._q1_tree_match_tail)
        buffer, refill = refill_tree_with_context_logits(buffer, root_token=lane.token,
            context=lane.context, memory=self.tree_memory, branch_overlay=lane.q1_tree_logit_overlay,
            current_cycle=self.metrics['pipeline_cycles'] + 1, max_nodes=budget,
            breadth=1, spine_first=True, max_depth=budget, spine_reserve_nodes=0,
            collect_shape_stats=getattr(self, 'draft_q1_tree_shape_stats', False),
            collect_rank_stats=(getattr(self, '_tree_structure_enabled', False)
                                or getattr(self, '_repair_coverage', None) is not None),
            q1_priority=getattr(self, '_q1_tree_priority', False),
            reserve_policy=getattr(self, '_q1_tree_reserve_policy', 'breadth'),
            shallow_repair_depth=getattr(self, '_q1_tree_shallow_depth', 2),
            repair_span=getattr(self, '_q1_tree_repair_span', 3),
            repair_min_tail=getattr(self, '_q1_tree_repair_min_tail', 2),
            root_weak_tail=getattr(self, '_q1_tree_root_weak_tail', 'all'))
        tree = DraftTree.from_buffer(buffer, lane.token)
        lane.q1_tail_candidate_sources = ()
        index = getattr(self, '_tail_candidate_index', None)
        if (index is not None
                and not bonus_candidate_admitted(tree, self._q1_tree_tail_bridge_min_path, max_accept=budget)):
            counts['tail_source_attempts'] += 1
            overlay = (lane.q1_tree_logit_overlay if self.tree_memory.online_updates
                and self.tree_memory.promote_topk and self.tree_memory.allow_branch_overlay else ())
            proposal = index.candidate(lane.context, overlay,
                cycle=self.metrics['pipeline_cycles'] + 1, budget=budget,
                source=self._tail_source_mode, min_path=self._q1_tree_tail_bridge_min_path)
            for key, value in proposal.statistics.items():
                name = 'tail_source_' + key
                counts[name] = counts.get(name, 0) + value
            if self._tail_source_mode != 'history':
                history = index.candidate(lane.context, (),
                    cycle=self.metrics['pipeline_cycles'] + 1, budget=budget,
                    source='history', min_path=self._q1_tree_tail_bridge_min_path)
                counts['tail_source_q1_only_enables'] += proposal.accepted and not history.accepted
                counts['tail_source_q1_changes_chain'] += proposal.accepted and history.accepted and proposal.tokens != history.tokens
                counts['tail_source_q1_redundant_chain'] += proposal.accepted and history.accepted and proposal.tokens == history.tokens
            if proposal.accepted:
                buffer = proposal.buffer
                tree = DraftTree.from_buffer(buffer, lane.token)
                # These rows are approximate draft aliases, NOT new exact-
                # context logit hits or verified history promoted globally.
                width = tree.node_count
                refill = ContextualRefillStats(0, 0, 0, initial_nodes=width,
                    main_spine_nodes=width, leaf_nodes=1, max_depth=max(tree.depths) + 1)
                lane.q1_tail_candidate_sources = tuple(proposal.sources)
                counts['tail_source_selected'] += 1
                counts['tail_source_candidate_inputs'] += width
        counts['tail_bridge_prepare_seconds'] += time.perf_counter() - started
        if not bonus_candidate_admitted(tree, self._q1_tree_tail_bridge_min_path, max_accept=budget):
            counts['tail_bridge_short'] += 1
            return False
        lane.q1_tail_bridge_plan = (tuple(lane.context), buffer, refill, budget)
        counts['tail_bridge_admitted'] += 1
        return True

    def _tree_root_evidence(self, lane):
        context = getattr(self, '_tree_committed_context', ())
        known = min(len(context), len(lane.context))
        if context[:known] != lane.context[:known]:
            return dict(agreeing=0, conflicting=1, unknown=0, committed_edges=0)
        return ancestor_evidence(lane, self._tree_known_lanes, self.schedule.second_stage,
            committed_length=getattr(self, '_tree_committed_length', None),
            proposal_stage=(self.schedule.proposal_stage if
                getattr(self, '_tree_ancestor_policy', 'off') == 'q1_consistent' or
                getattr(self, '_stochastic_q1_tree', False) and
                getattr(self, '_stochastic_root_evidence', 'q1') == 'q1' else None))

    def select_next_q1_tree_root(self, lanes, committed_length, committed_context):
        """Choose one real stage0 root after final decisions and rejection pruning.

        This only schedules a q1 tree for the next ordinary birth cycle. It
        never rewinds a lane, changes its token, or publishes speculative KV.
        All accepted q1 suffix states still join the ordinary causal wavefront.
        """
        policy = getattr(self, '_tree_root_policy', 'birth')
        if policy == 'birth' or not self.draft_q1_tree:
            return None
        self._tree_committed_length = committed_length
        self._tree_committed_context = tuple(committed_context)
        self._tree_known_lanes.update((lane.branch, lane) for lane in lanes)
        anchored = getattr(self, '_q1_tree_anchor_mode', 'off') != 'off'
        if anchored:
            self._q1_anchor_live = {lane.branch: lane for lane in lanes}
        if any(lane.pending_q1_tree_max_accept for lane in lanes):
            return None
        reserve = min(8, self.schedule.max_rows // 4)
        available = self.schedule.max_rows - len(lanes) - reserve
        if available < 1:
            return None
        ranked = []
        for lane in lanes:
            if lane.index >= self.max_new_tokens:
                continue
            candidate = root_candidate_score(lane, self._tree_known_lanes,
                second_stage=self.schedule.second_stage, proposal_stage=self.schedule.proposal_stage,
                final_stage=self.schedule.stages - 1, committed_length=committed_length,
                committed_context=committed_context, policy=policy,
                stochastic_proposals=(getattr(self, '_tree_ancestor_policy', 'off') == 'q1_consistent'
                    or getattr(self, '_stochastic_q1_tree', False) and
                    getattr(self, '_stochastic_root_evidence', 'q1') == 'q1'))
            if candidate is not None:
                receipt = self._computed_q1_anchor(lane) if anchored else None
                if anchored and self._q1_tree_anchor_mode == 'only' and receipt is None:
                    continue
                ranked.append(((receipt is None, candidate[0]) if anchored else candidate[0], lane, receipt))
        self._tree_root_counts['candidates'] += len(ranked)
        if not ranked:
            self._tree_root_counts['no_eligible'] += 1
            return None
        self._tree_selecting_root = True
        try:
            for _, lane, receipt in sorted(ranked, key=lambda pair: pair[0]):
                self._tree_admission_anchor = receipt
                if not self.should_prefetch_q1_tree(lane):
                    self._tree_root_counts['failed_admission'] += 1
                    continue
                lane.pending_q1_tree_max_accept = min(
                    self.draft_q1_tree_depth + (2 if self.shallow_verify_bonus_tree_cache else 0),
                    self.max_new_tokens - lane.index, available)
                if lane.q1_tail_bridge_plan is not None:
                    lane.pending_q1_tree_max_accept = min(lane.pending_q1_tree_max_accept,
                        lane.q1_tail_bridge_plan[3])
                    if lane.pending_q1_tree_max_accept < self._q1_tree_tail_bridge_min_path:
                        lane.pending_q1_tree_max_accept = 0
                        lane.q1_tail_bridge_plan = None
                        continue
                self._tree_root_counts['selected'] += 1
                lane.q1_expansion_anchor = receipt
                if anchored:
                    self._q1_anchor_counts['selected' if receipt is not None else 'fresh_fallback'] += 1
                return lane
        finally:
            self._tree_selecting_root = False
            self._tree_admission_anchor = None

    def _computed_q1_anchor(self, child):
        """Select existing input/CPU readout without copying its hidden or KV."""
        from .q1_anchor import completed_q1_anchor
        counts = self._q1_anchor_counts
        counts['checked'] += 1
        parent = self._q1_anchor_live.get(child.parent_branch)
        if getattr(self, '_q1_tree_anchor_mode', 'off') in {'repair', 'repair_early'}:
            from .q1_anchor import repair_anchor_scope
            # Expand the exact q2/FINAL-selected repair wavefront and its
            # readout descendants, not every dormant head or suffix alias.
            counts['repair_checked'] += 1
            if not repair_anchor_scope(parent, child, getattr(self, '_ordinary_repair', None),
                    early=self._q1_tree_anchor_mode == 'repair_early'):
                counts['repair_not_selected'] += 1
                return None
        cache = getattr(self.tree_memory, 'computed_logits', None)
        receipt = completed_q1_anchor(parent, child, cache,
            steps=self.schedule.step_size, stages=self.schedule.stages,
            prefill_len=self.request.prefill_len, cycle=self.metrics['pipeline_cycles'] + 1,
            committed_length=self._tree_committed_length,
            committed_context=self._tree_committed_context)
        counts['eligible' if receipt is not None else 'unavailable'] += 1
        return receipt

    def _consume_q1_anchor(self, child):
        """Validate a live receipt and exact role cursors at first consumption."""
        anchor = getattr(child, 'q1_expansion_anchor', None)
        if anchor is None:
            return None
        from .q1_anchor import anchor_is_live, anchor_role_receipt
        counts = self._q1_anchor_counts
        parent = self._q1_anchor_live.get(anchor.branch)
        if getattr(self, '_q1_tree_anchor_mode', 'off') in {'repair', 'repair_early'}:
            from .q1_anchor import repair_anchor_scope
            if not repair_anchor_scope(parent, child, self._ordinary_repair,
                    early=self._q1_tree_anchor_mode == 'repair_early'):
                counts['repair_scope_lost'] += 1
                child.q1_expansion_anchor = None
                return None
        if not anchor_is_live(anchor, parent, child,
                steps=self.schedule.step_size, stages=self.schedule.stages):
            counts['stale_receipt'] += 1
            child.q1_expansion_anchor = None
            return None
        roles = anchor_role_receipt(self.request.branch_manager, anchor,
            steps=self.schedule.step_size, pre_attention=self.request.has_pre_attention,
            post_attention=self.request.has_post_attention)
        cache = self.tree_memory.computed_logits
        row = cache.lookup(anchor.context, cycle=self.metrics['pipeline_cycles'] + 1,
            record=False, input_index=anchor.index, position=anchor.position)
        if roles is None or row != anchor.topk:
            counts['kv_unavailable' if roles is None else 'row_unavailable'] += 1
            child.q1_expansion_anchor = None
            return None
        cache.lookup(anchor.context, cycle=self.metrics['pipeline_cycles'] + 1,
            input_index=anchor.index, position=anchor.position)
        counts['consumed'] += 1
        counts['source_' + anchor.source] += 1
        counts['native_argmax_not_topk0'] += anchor.prediction != anchor.topk[0]
        counts['borrowed_roles'] += len(roles)
        counts['anchor_stage_sum'] += parent.stage
        counts['anchor_remaining_cycles_sum'] += (self.schedule.stages - parent.stage) // self.schedule.step_size
        return anchor

    def _joint_q1_tree_budget(self, budget):
        """Choose a proposal budget before building the main tree, never KV.

        Capture capacity and runtime budget are separate so the control and
        adaptive arms can own identical arenas. No additional GPU readback.
        """
        mode = getattr(self, '_joint_tree_budget_mode', 'off')
        base = getattr(self, '_joint_tree_base_budget', 0)
        if mode == 'off' and not base:
            return budget
        budget = min(budget, base) if base else budget
        graph = self.request.runner.decode_cuda_graph_runner
        from .joint_budget import joint_core_backend
        joint = joint_core_backend(graph)
        if joint is None:
            raise RuntimeError('joint tree budget has no captured core backend')
        shapes = joint.shapes
        cycle = getattr(joint, 'cycle', None)
        if cycle is not None and cycle.enabled:
            shapes = {shape for shape in shapes if shape in cycle.shapes}
        normal = getattr(self.request, '_joint_q1_normal_width', 0)
        choice = select_joint_tree_budget(budget, normal, graph.q1_tree_graph_widths,
            shapes, mode=mode, maximum_budget=self.draft_q1_tree_nodes)
        counts = self._q1_tree_coverage
        for key, amount in (
            ('calls', 1), (choice.reason, 1), ('requested_nodes', choice.budget),
            ('normal_rows', normal), ('chosen_' + str(choice.budget), 1),
            (f'normal_{normal}_budget_{choice.budget}', 1),
        ):
            name = 'tile_budget_' + key
            counts[name] = counts.get(name, 0) + amount
        return choice.budget

    def _capture_q1_frontier(self, lane, history, refill_arguments, actual_tree, *, max_accept):
        """Freeze CPU-only equal-budget alternatives BEFORE GPU verification.

        No proposal-cache writes, CUDA calls or fresh labels are allowed here.
        Replaying the baseline catches accidental changes to the allocator.
        """
        ledger = getattr(self, '_q1_frontier', None)
        if ledger is None:
            return None
        started = time.perf_counter()
        arguments = {**refill_arguments, 'collect_rank_stats': True}
        cycle = arguments['current_cycle']
        graph = self.request.runner.decode_cuda_graph_runner
        caches = [getattr(self.tree_memory, name, None) for name in ('computed_logits', 'future_logits')]

        def computed(context):
            return any(cache.lookup(context, cycle=cycle, record=False) is not None
                       for cache in caches if cache is not None)

        trees = {}
        for policy in ('baseline', *ledger.POLICIES):
            buffer, _ = refill_tree_with_context_logits(history,
                memory=ReadOnlyWitnessMemory(self.tree_memory, policy), **arguments)
            tree = DraftTree.from_buffer(buffer, lane.token)
            if policy == 'baseline' and any(getattr(tree, key) != getattr(actual_tree, key)
                                            for key in ('tokens', 'depths', 'paths', 'sources')):
                raise RuntimeError('read-only frontier baseline changed actual proposal topology')
            trees[policy] = FrozenProposalTree.capture(tree,
                graph.q1_tree_graph_width(tree.node_count), context=lane.context, computed=computed)
        ident = ledger.launch(lane, trees.pop('baseline'), trees, cycle=cycle,
            max_accept=max_accept, budget=arguments['max_nodes'])
        ledger.counts['capture_seconds'] += time.perf_counter() - started
        return ident

    @torch.inference_mode()
    def launch_prefetch_q1_tree(
        self, lane: PipelineLane, max_accept: int
    ) -> tuple[DraftTree, PendingQ1TreeVerification] | None:
        """Start q1 tree in the root lane's own birth cycle, without readback."""
        tree_started = time.perf_counter()
        budget = (
            self._q1_tree_budget.budget(lane.token)
            if self._q1_tree_budget is not None
            else self.draft_q1_tree_nodes
        )
        final_yield = getattr(self, '_q1_final_yield_budget', None)
        if final_yield is not None:
            budget = final_yield.budget(budget)
        verify_depth = min(
            self.draft_q1_tree_depth
            + (2 if self.shallow_verify_bonus_tree_cache else 0),
            max_accept,
        )
        bridge = lane.q1_tail_bridge_plan
        anchor = self._consume_q1_anchor(lane)
        if bridge is None:
            budget = self._joint_q1_tree_budget(budget)
        if getattr(self, '_q1_tree_native_tail_steps', 0):
            budget = min(budget, self._q1_tree_native_main_budget)
        if bridge is not None:
            if bridge[0] != tuple(lane.context) or lane.state is not None or lane.stage != 0:
                raise RuntimeError('tail bridge root identity/progress changed')
            budget, verify_depth = bridge[3], min(bridge[3], verify_depth)
            lane.q1_tail_bridge_plan = None
            self._q1_tree_coverage['tail_bridge_calls'] += 1
        automaton = self.tree_automaton
        layout = getattr(self, "draft_q1_tree_layout", "legacy")
        spine_first = self.draft_q1_tree_rebalance16 if layout == "legacy" else layout in {"spine", "chain"}
        bounded_depth = self.draft_q1_tree_rebalance16 or layout != "legacy"
        future = getattr(self.tree_memory, 'future_logits', None)
        if future is not None:
            chain_length = future.chain_length(lane.context, verify_depth,
                cycle=self.metrics['pipeline_cycles'] + 1)
            self._q1_tree_coverage['future_root_available'] += chain_length > 1
            self._q1_tree_coverage['future_root_missing'] += chain_length == 1
            self._q1_tree_coverage['future_chain_ge3'] += chain_length >= 3
            self._q1_tree_coverage['future_chain_length'] += chain_length
        history_started = time.perf_counter()
        buffer = bridge[1] if bridge is not None else self.tree_memory.retrieve_history(
            lane.context,
            min(budget, verify_depth) if spine_first else budget,
            self.draft_q1_tree_history_chain or layout == "chain",
            rebuild_links=self._q1_tree_rebuild_links, tail_match=self._q1_tree_match_tail,
        )
        if anchor is not None and bridge is None:
            from .q1_anchor import successor_history
            anchored_history = self.tree_memory.retrieve_history(anchor.context,
                (min(budget, verify_depth) if spine_first else budget) + 1,
                self.draft_q1_tree_history_chain or layout == 'chain',
                rebuild_links=self._q1_tree_rebuild_links, tail_match=self._q1_tree_match_tail)
            buffer, paths = successor_history(anchored_history, anchor, fallback=buffer,
                                             max_nodes=budget, max_depth=verify_depth)
            self._q1_anchor_counts['history_paths'] += paths
        self._q1_tree_coverage['history_prepare_seconds'] = (
            self._q1_tree_coverage.get('history_prepare_seconds', 0.)
            + time.perf_counter() - history_started)
        self._q1_tree_coverage['history_root_only'] += all(len(path) <= 1 for path in buffer.candidates)
        refill_started = time.perf_counter()
        history_buffer = buffer
        refill_arguments = dict(
            root_token=lane.token,
            context=lane.context,
            branch_overlay=lane.q1_tree_logit_overlay,
            current_cycle=self.metrics["pipeline_cycles"] + 1,
            max_nodes=budget,
            breadth=1 if layout == "chain" else self.draft_q1_tree_expansion_breadth,
            spine_first=spine_first,
            max_depth=verify_depth if bounded_depth else None,
            spine_reserve_nodes=0 if layout == "chain" else self.draft_q1_tree_spine_reserve,
            strict_chain=layout == "chain",
            collect_shape_stats=self.draft_q1_tree_shape_stats,
            collect_rank_stats=(getattr(self, '_tree_structure_enabled', False)
                                or getattr(self, '_repair_coverage', None) is not None),
            q1_priority=getattr(self, '_q1_tree_priority', False),
            reserve_policy=getattr(self, '_q1_tree_reserve_policy', 'breadth'),
            shallow_repair_depth=getattr(self, '_q1_tree_shallow_depth', 2),
            repair_span=getattr(self, '_q1_tree_repair_span', 3),
            repair_min_tail=getattr(self, '_q1_tree_repair_min_tail', 2),
            root_weak_tail=getattr(self, '_q1_tree_root_weak_tail', 'all'),
        )
        buffer, refill_stats = (bridge[1], bridge[2]) if bridge is not None else refill_tree_with_context_logits(
            buffer, memory=self.tree_memory, **refill_arguments)
        self._q1_tree_coverage['refill_prepare_seconds'] = (
            self._q1_tree_coverage.get('refill_prepare_seconds', 0.)
            + time.perf_counter() - refill_started)
        self._q1_tree_coverage['history_evicted_nodes'] += refill_stats.history_evicted_nodes
        self._q1_tree_coverage['priority_overrides'] += refill_stats.priority_overrides
        for key, value in getattr(refill_stats, 'repair_statistics', ()):
            self._q1_tree_coverage[key] = self._q1_tree_coverage.get(key, 0) + value
        self.q1_tree_context_refill_nodes += refill_stats.added_nodes
        self.q1_tree_spine_added_nodes += refill_stats.spine_added_nodes
        if self.draft_q1_tree_shape_stats:
            self.q1_tree_shape_calls += 1
            self.q1_tree_shape_initial_nodes += refill_stats.initial_nodes
            self.q1_tree_shape_main_spine_nodes += refill_stats.main_spine_nodes
            self.q1_tree_shape_non_spine_nodes += refill_stats.non_spine_nodes
            self.q1_tree_shape_branching_points += refill_stats.branching_points
            self.q1_tree_shape_leaf_nodes += refill_stats.leaf_nodes
            self.q1_tree_shape_max_depth += refill_stats.max_depth
        self.q1_tree_context_cache_hits += refill_stats.cache_hits
        self.q1_tree_branch_overlay_hits += refill_stats.overlay_hits
        tree = DraftTree.from_buffer(buffer, lane.token)
        graft_receipt = None
        graft = getattr(self, '_q1_root_graft', None)
        if graft is not None:
            original = tree
            tree, graft_receipt = graft.propose(tree, self.tree_memory, lane,
                cycle=self.metrics['pipeline_cycles'] + 1)
            if graft_receipt is not None and self.draft_q1_tree_shape_stats:
                args = (self.tree_memory, lane.context, lane.q1_tree_logit_overlay,
                        self.metrics['pipeline_cycles'] + 1)
                old_shape = root_graft_shape(original, *args)
                new_shape = root_graft_shape(tree, *args, root_row=graft_receipt['proposal_root_row'])
                for key in old_shape:
                    attribute = 'q1_tree_shape_' + key
                    setattr(self, attribute, getattr(self, attribute) + new_shape[key] - old_shape[key])
        pruner = getattr(self, '_q1_row_pruner', None)
        if pruner is not None:
            tree = pruner.propose(tree,
                self.request.runner.decode_cuda_graph_runner.q1_tree_graph_width)
        frontier_cohort_id = self._capture_q1_frontier(lane, history_buffer,
            refill_arguments, tree, max_accept=verify_depth)
        root_repairs = getattr(self, '_ouro_root_repairs', None)
        if root_repairs is not None:
            tree = root_repairs.propose(tree, lane,
                self._tree_known_lanes.get(lane.parent_branch), budget=budget,
                committed_index=self._tree_committed_length,
                proposal_stage=self.schedule.proposal_stage)
        if bridge is not None:
            self._q1_tree_coverage['tail_bridge_candidate_nodes'] += tree.node_count
        cost_admission = getattr(self, '_tree_cost_admission', None)
        if cost_admission is not None:
            graph = self.request.runner.decode_cuda_graph_runner
            normal = self.request._joint_q1_normal_width
            ordinary = getattr(graph, 'raven_ordinary_core_k', None)
            choice = cost_admission.decide(normal=normal,
                tree=graph.q1_tree_graph_width(tree.node_count),
                prefix=self.request.prefill_len + lane.index,
                root_k_available=ordinary is not None and normal + 1 in ordinary.shapes)
            if not choice.launch:
                # CPU tree preparation is already done, but no graph, state
                # allocation, KV cursor, ownership or pending task was issued.
                return None
        final_admission = getattr(self, '_final_tree_admission', None)
        if final_admission is not None and final_admission.mode == 'dispatch':
            graph = self.request.runner.decode_cuda_graph_runner
            joint = getattr(graph, 'raven_joint_core', None)
            grouped = None if joint is None else joint.cycle
            normal = self.request._joint_q1_normal_width
            joined = grouped is not None and grouped.supports(normal,
                graph.q1_tree_graph_width(tree.node_count), self.schedule.step_size)
            if not final_admission.should_launch(lane.branch,
                    {}, joined=joined):
                return None
        reference_state_slots = None
        if (
            (self.request.has_pre_attention or self.request.has_post_attention)
            and not getattr(
                self.request.runner.decode_cuda_graph_runner,
                "raven_q1_tree_parallel", False,
            )
        ):
            reference_state_slots = tuple(
                self._state_slots.acquire() for _ in range(verify_depth)
            )
        pending = self.request.launch_q1_tree(
            lane, tree, max_accept=verify_depth,
            requested_budget=budget,
            reference_state_slots=reference_state_slots,
        )
        pending.future_root_context = tuple(lane.context)
        pending.frontier_cohort_id = frontier_cohort_id
        pending.root_graft_receipt = graft_receipt
        pending.future_root_lane = lane
        if anchor is not None:
            if pending.prefix != anchor.position + 1:
                raise RuntimeError('computed q1 anchor/successor graph position mismatch')
            pending.computed_anchor = anchor
            counts = self._q1_anchor_counts
            counts['launches'] += 1
            counts['suffix_nodes'] += tree.node_count
            counts['suffix_graph_rows'] += pending.graph_width
            # Structural reuse, NOT a model-batch saving relative to a fresh
            # child-root control, which also does not recompute its parent.
            counts['cached_logical_roots'] += 1
            if getattr(self, '_q1_tree_anchor_mode', 'off') in {'repair', 'repair_early'}:
                counts['repair_launches'] += 1
                counts['repair_early_launches'] += lane.q1_repair_dormant
        lane.q1_expansion_anchor = None
        pending.tail_candidate_sources = lane.q1_tail_candidate_sources if bridge is not None else ()
        if getattr(self, '_q1_tree_bonus_overlap', False):
            pending.bonus_reservations = self.request.reserve_q1_bonus_roles(self._q1_tree_bonus_nodes)
            pending.bonus_reservation_ready = torch.cuda.Event()
            pending.bonus_reservation_ready.record(torch.cuda.current_stream(self.request.runner.device))
            self._q1_tree_coverage['bonus_reserved_roles'] += sum(
                len(slots) for _, _, slots, _ in pending.bonus_reservations)
        pending.retain_future_logits = (self._q1_tree_future_mode == 'all'
            and self.tree_memory.future_logits is not None) or getattr(self, '_q1_sibling_cache', None) is not None or getattr(self, '_q1_state_reuse', None) is not None
        pending.sibling_readback_only = (getattr(getattr(self, '_q1_sibling_cache', None), 'scope', None) == 'repair'
            and not (self._q1_tree_future_mode == 'all' and self.tree_memory.future_logits is not None))
        pending.sibling_cycle = self.metrics['pipeline_cycles'] + 1
        evidence = self._tree_root_evidence(lane) if hasattr(self, '_tree_root_counts') else {}
        if anchor is not None:
            evidence = {**evidence, 'completed_anchor': dict(
                branch=anchor.branch, index=anchor.index, token=anchor.token,
                stage=anchor.stage, position=anchor.position, prediction=anchor.prediction,
                topk=list(anchor.topk), source=anchor.source)}
        if graft_receipt is not None:
            evidence = {**evidence, 'root_graft': graft_receipt}
        if hasattr(self, '_tree_root_counts'):
            origin = ('q1' if lane.origin_stage == self.schedule.proposal_stage else
                      'q2' if lane.origin_stage == self.schedule.second_stage else 'final')
            self._tree_root_counts['birth_' + origin] += 1
            self._tree_root_counts['committed_at_launch'] += (
                self._tree_committed_length is not None and lane.index <= self._tree_committed_length)
            for key in ('unknown', 'agreeing', 'conflicting'):
                self._tree_root_counts[key + '_edges'] += evidence.get(key, 0)
        if getattr(self, '_tree_survival', None) is not None:
            self._tree_cohort_evidence[id(pending)] = (lane, evidence)
        launch_elapsed = time.perf_counter() - tree_started
        self.q1_tree_seconds += launch_elapsed
        self.q1_tree_launch_host_seconds += launch_elapsed
        return tree, pending

    def observe_tree_lane(self, lane: PipelineLane) -> None:
        if (getattr(self, '_tree_ancestor_policy', 'off') != 'off' or getattr(self, '_tree_survival', None) is not None
                or getattr(self, '_tree_root_policy', 'birth') != 'birth'):
            self._tree_known_lanes[lane.branch] = lane

    def record_tree_cache_use(self, lane: PipelineLane) -> None:
        native = getattr(self, '_native_q1_wavefront', None)
        if native is not None and getattr(lane.prefetched_q1, 'native_tail', False):
            native.born(lane, lane.prefetched_q1)
        ledger = getattr(self, '_tree_survival', None)
        if ledger is not None:
            ledger.cache_used(lane)
        repair_ledger = getattr(self, '_repair_anchor_survival', None)
        if repair_ledger is not None:
            repair_ledger.cache_used(lane)
        frontier = getattr(self, '_q1_frontier', None)
        if frontier is not None:
            frontier.cache_used(lane)
        continuous = getattr(self, '_continuous_coverage', None)
        if continuous is not None:
            node = lane.prefetched_q1
            continuous.cache_used(lane, cohort=getattr(node, 'coverage_cohort', None),
                is_root=getattr(node, 'coverage_root', None))

    def extend_q1_tree_overlay(
        self, lane: PipelineLane, cached_q1: PrefetchedQ1Node | PipelineLane,
        *, produced_cycle: int | None = None,
    ) -> None:
        """Attach a computed q1 row to this lane, not the shared memory."""
        if (
            not self.draft_q1_tree
            or not self.tree_memory.online_updates
            or not self.tree_memory.promote_topk
            or not self.tree_memory.allow_branch_overlay
            or not cached_q1.q1_topk
        ):
            return
        key = self.tree_memory.context_key(lane.context)
        available_cycle = (
            (self.metrics["pipeline_cycles"] + 1 if produced_cycle is None else produced_cycle)
            + self.draft_q1_tree_overlay_delay_cycles
        )
        preserve_context = getattr(self, '_q1_tree_reserve_policy', 'breadth') == 'root_cover'
        annotate_context = preserve_context or getattr(self.tree_memory, 'context_witness', None) is not None
        if any(entry[0] == key and entry[1] == cached_q1.q1_topk
               and entry[2] <= available_cycle
               and (not preserve_context or getattr(entry, 'context', None) == lane.context)
               for entry in lane.q1_tree_logit_overlay):
            return
        entry = (Q1ContextRow(key, cached_q1.q1_topk, available_cycle, lane.context)
                 if annotate_context else (key, cached_q1.q1_topk, available_cycle))
        overlay = lane.q1_tree_logit_overlay + (
            entry,
        )
        # Keep speculative state bounded even for long completions. Committed
        # rows have their own LRU and are not constrained by this lane cap.
        lane.q1_tree_logit_overlay = overlay[-64:]

    def _consume_cached_q1_result(self, lane: PipelineLane) -> PipelineResult:
        """Publish the cached root's existing readout before its child is born.

        Called after the forward's cycle counter increment, unlike ordinary
        endpoint publication. Explicitly use that completed cycle so the same
        configured visibility delay applies to both paths. No model work,
        global history promotion or new hidden/KV publication occurs here.
        """
        cached = lane.prefetched_q1
        if cached is None or cached.token != lane.token:
            raise RuntimeError("cached q1 token differs from pipeline lane")
        lane.q1_topk = cached.q1_topk
        self._publish_computed_q1(lane.context, lane.index, cached.token, cached.q1_topk,
            source='cached', produced_cycle=self.metrics['pipeline_cycles'], prediction=cached.prediction)
        previous = lane.q1_tree_logit_overlay
        self.extend_q1_tree_overlay(lane, cached, produced_cycle=self.metrics["pipeline_cycles"])
        counts = getattr(self, '_q1_tree_coverage', None)
        if counts is not None and lane.q1_tree_logit_overlay is not previous:
            counts['cached_root_overlay_publications'] = counts.get('cached_root_overlay_publications', 0) + 1
        self.record_tree_cache_use(lane)
        if getattr(self, '_stochastic_q1_tree', False) and cached.proposal_state is None:
            raise RuntimeError('cached stochastic q1 lost its proposal probabilities')
        result = PipelineResult(state=cached.state, prediction=cached.prediction, proposed=True,
            proposal_state=cached.proposal_state)
        if getattr(self, '_q1_state_reuse', None) is not None and cached.q1_read_bound is not None:
            self._remember_completed_q1(lane, cached.state, cached.prediction,
                read_bound=cached.q1_read_bound, roles=cached.role_kv_slots, source='tree')
        lane.prefetched_q1 = None
        return result

    def _publish_computed_q1(self, context, input_index, token, topk, *, source,
                             produced_cycle=None, prediction=None):
        """Publish only an ALREADY READ q1 row under its complete input.

        Ordinary q1 readback, consumed tree states and completed bonus results
        share this CPU-only entry point. q2/final rows never enter it. It does
        not look up or install any hidden/KV and cannot wait on a GPU event.
        """
        memory = getattr(self, 'tree_memory', None)
        cache = getattr(memory, 'computed_logits', None)
        witness = getattr(memory, 'context_witness', None)
        if cache is None and witness is None:
            return False
        if not context or context[-1] != token:
            raise ValueError('computed q1 input token/full context mismatch')
        cycle = self.metrics['pipeline_cycles'] + 1 if produced_cycle is None else produced_cycle
        available = cycle + self.draft_q1_tree_overlay_delay_cycles
        published = False
        if witness is not None and prediction is not None:
            published = witness.publish(context, topk, prediction, input_index=input_index,
                position=self.request.prefill_len + input_index, source=source, available_cycle=available)
        if cache is None or memory.computed_logits_mode == 'ordinary' and source != 'ordinary':
            return published
        return cache.publish(context, topk, input_index=input_index,
            position=self.request.prefill_len + input_index, source=source,
            available_cycle=available) or published

    def _publish_computed_q1_path(self, context, input_index, tokens, topk, *, source, next_token=None):
        """Publish completed selected inputs, never their uncomputed bonus."""
        memory = getattr(self, 'tree_memory', None)
        if ((getattr(memory, 'computed_logits', None) is None or memory.computed_logits_mode != 'available')
                and getattr(memory, 'context_witness', None) is None):
            return
        if len(tokens) != len(topk) or not tokens or not context or context[-1] != tokens[0]:
            raise ValueError('computed q1 path/readout/root context mismatch')
        ctx = tuple(context)
        for offset, (token, row) in enumerate(zip(tokens, topk, strict=True)):
            if offset:
                ctx += (token,)
            prediction = tokens[offset + 1] if offset + 1 < len(tokens) else next_token
            self._publish_computed_q1(ctx, input_index + offset, token, row, source=source,
                prediction=prediction)

    def _record_endpoint_topk(self, lane, kind, decision, *, descendants=()):
        """Learn only existing endpoint readouts, with no new tensor access.

        All rows are for this input token's full context. q2 augments, rather
        than overwrites, q1's first two choices; global history still waits for
        the lane's final authorization. Shared by ordinary and deferred cycles.
        """
        sibling_audit = getattr(self, '_q1_sibling_audit', None)
        if sibling_audit is not None and kind == 'q2':
            sibling_audit.observe(lane, kind, int(decision[0]),
                cycle=self.metrics['pipeline_cycles'] + 1, parents=self._branch_parents)
        if kind == "q1" and getattr(self, "draft_ordinary_q1_topk", False):
            lane.q1_topk = tuple(decision[getattr(self.decisions, 'topk_offset', 1):])
            self._publish_computed_q1(lane.context, lane.index, lane.token, lane.q1_topk,
                                      source='ordinary', prediction=int(decision[0]))
            self.extend_q1_tree_overlay(lane, lane)
            self.ordinary_q1_topk_rows += 1
        elif kind == "q2" and (getattr(self, "draft_ordinary_q2_topk", False)
                               or getattr(self, '_repair_q2_readback', False)):
            lane.q2_topk = tuple(decision[1:])
            if not getattr(self, 'draft_ordinary_q2_topk', False):
                # Work-admission evidence only. Do NOT promote deeper logits
                # into the automaton/overlay or change the q1-only story.
                repair=getattr(self,'_ordinary_repair',None)
                if repair is not None:
                    repair.counts['q2_readback_rows'] += 1
                return
            merged = merge_q1_deeper_topk(lane.q1_topk, lane.q2_topk, self.tree_max_breadth,
                policy=getattr(self, "draft_deeper_topk_policy", "augment"))
            before = lane.q1_tree_logit_overlay
            self.extend_q1_tree_overlay(lane, SimpleNamespace(q1_topk=merged))
            if (getattr(self, "draft_q2_overlay_descendants", False)
                    and lane.q1_tree_logit_overlay != before):
                self.ordinary_q2_overlay_descendant_rows += deliver_overlay_to_descendants(
                    lane, descendants, self._branch_parents)
            self.ordinary_q2_topk_rows += 1
            self.ordinary_q2_topk_changed_rows += merged != lane.q1_topk[:self.tree_max_breadth]
        elif kind == "final" and self.draft_q1_tree_target_logits:
            lane.final_topk = tuple(decision[1:])

    @torch.inference_mode()
    def prepare_prefetch_q1_bonus(self, launched):
        """Launch bonus while ordinary graphs are in flight; consume it later.

        Allocation already happened before the ordinary window. All prefix
        compaction, graph inputs and snapshots now use the private q1 stream,
        so its ready event is not accidentally behind ordinary DECODE work.
        """
        _, pending = launched
        if pending.bonus_prepared:
            raise RuntimeError('bonus task prepared twice')
        started = time.perf_counter()
        pending.bonus_prepared = True
        graph = self.request.runner.decode_cuda_graph_runner
        with torch.cuda.stream(graph.q1_tree_stream):
            graph.q1_tree_stream.wait_event(pending.bonus_reservation_ready)
            verified = self.request.finish_q1_tree(pending)
            self.q1_tree_host_wait_seconds += pending.host_wait_seconds
            # Singleton pre/post buffers may be reused by the bonus task.
            # Snapshot before replay, including injected state, not just hidden.
            pending.prepared_verification = replace(verified,
                hidden=verified.hidden.clone(), injected=verified.injected.clone())
            if getattr(self, '_q1_tree_bonus_cross_cycle', False):
                pending.bonus_snapshot_ready = torch.cuda.Event()
                pending.bonus_snapshot_ready.record(graph.q1_tree_stream)
            if self._bonus_probe_eligible(pending, len(verified.path.tokens)):
                bonus_tree, limit = self._bonus_probe_tree(pending, verified)
                self._q1_tree_coverage['bonus_candidate_checks'] += 1
                if not bonus_candidate_admitted(bonus_tree,
                        getattr(self, '_q1_tree_bonus_min_candidate_path', 1), max_accept=limit):
                    pending.bonus_candidate_rejected = True
                    self._q1_tree_coverage['bonus_candidate_short'] += 1
                    self._q1_tree_coverage['bonus_unused_roles'] += sum(
                        len(slots) for _, _, slots, _ in pending.bonus_reservations)
                    self.request.release_q1_bonus_roles(pending.bonus_reservations)
                    pending.bonus_reservations = ()
                    self._q1_tree_coverage['bonus_prepare_host_seconds'] += time.perf_counter() - started
                    return
                width = graph.q1_tree_graph_width(bonus_tree.node_count)
                self._q1_tree_coverage['bonus_batch_candidate_nodes'] += bonus_tree.node_count
                self._q1_tree_coverage['bonus_batch_multi_calls'] += width > 1
                self._q1_tree_coverage['bonus_unused_roles'] += sum(
                    len(slots) - width for _, _, slots, _ in pending.bonus_reservations)
                pending.bonus_reservations = self.request.trim_q1_bonus_roles(pending.bonus_reservations, width)
                try:
                    pending.bonus_pending = self.request.launch_q1_tail_bonus(
                        pending.future_root_lane, verified,
                        role_reservations=pending.bonus_reservations,
                        core_group=self._q1_tree_bonus_core_group,
                        tree=bonus_tree, max_accept=limit)
                except BaseException:
                    self.request.release_q1_bonus_roles(pending.bonus_reservations)
                    pending.bonus_reservations = ()
                    raise
                # Ownership is now held by the launched task until finish.
                pending.bonus_reservations = ()
                self.request.queue_q1_tree_selection(pending.bonus_pending)
            else:
                self._q1_tree_coverage['bonus_unused_roles'] += sum(
                    len(slots) for _, _, slots, _ in pending.bonus_reservations)
                self.request.release_q1_bonus_roles(pending.bonus_reservations)
                pending.bonus_reservations = ()
        self._q1_tree_coverage['bonus_prepare_host_seconds'] += time.perf_counter() - started

    def _bonus_probe_eligible(self, pending, length):
        if getattr(pending, 'deferred_bonus_consumer', False):
            return False  # Do not recursively enqueue a bonus of this probe.
        root = pending.future_root_lane
        return (length >= self._q1_tree_bonus_probe_min and root is not None
                and length < root.pending_q1_tree_max_accept
                and root.index + length < self.max_new_tokens)

    def _bonus_probe_tree(self, pending, verified):
        """Batch actual bonus plus existing automaton proposals, never invented logits."""
        root, path = pending.future_root_lane, verified.path
        budget = min(getattr(self, '_q1_tree_bonus_nodes', 1),
            root.pending_q1_tree_max_accept - len(path.tokens),
            self.max_new_tokens - root.index - len(path.tokens))
        if budget < 1:
            raise RuntimeError('bonus batch has no reserved continuation capacity')
        if budget == 1:
            return DraftTree.from_chain((path.next_token,)), 1
        context = root.context + path.tokens[1:] + (path.next_token,)
        buffer = self.tree_memory.retrieve_history(context, budget, True,
            rebuild_links=self._q1_tree_rebuild_links, tail_match=self._q1_tree_match_tail)
        buffer, _ = refill_tree_with_context_logits(buffer, root_token=path.next_token,
            context=context, memory=self.tree_memory, branch_overlay=root.q1_tree_logit_overlay,
            current_cycle=self.metrics['pipeline_cycles'] + 1, max_nodes=budget,
            breadth=1, spine_first=True, max_depth=budget, spine_reserve_nodes=0,
            collect_rank_stats=getattr(self, '_tree_structure_enabled', False))
        return DraftTree.from_buffer(buffer, path.next_token), budget

    @torch.inference_mode()
    def _finish_native_q1_tail(self, pending, verified, result):
        """Compute a bounded REAL tail, preserving the existing owner's state.

        Each singleton gets its own q1 under the cumulative owned prefix.
        Snapshot its real state before the next replay can overwrite scratch;
        publish all inputs at stage K together through the existing suffix
        birth planner. There is no new q2/final batch and no early submission.
        Additional K-step model passes and all event/wait costs remain visible.
        """
        if not self._bonus_probe_eligible(pending, len(result)) or getattr(pending, 'bonus_candidate_rejected', False):
            self._q1_tree_coverage['bonus_probe_skipped'] += 1
            return (), verified.path.next_token
        root = pending.future_root_lane
        before = root.state, root.stage, root.index, tuple(root.context)
        prefix = Q1ContinuationPrefix.from_verified(root, verified)
        graph = self.request.runner.decode_cuda_graph_runner
        count = min(self._q1_tree_native_tail_steps,
            root.pending_q1_tree_max_accept - len(prefix.tokens),
            self.max_new_tokens - root.index - len(prefix.tokens))
        # These are already-read FINAL results, not another diagnostic read.
        # An early first task must still drain/transfer ownership; do not pay
        # for a second tail behind an already rejected whole root context.
        parent_final = getattr(self, '_native_tail_final_edges', {}).get(root.parent_branch)
        if (parent_final is not None and parent_final[0] + 1 == root.index
                and parent_final[1] == tuple(root.context[:-1]) and parent_final[2] != root.token):
            self._q1_tree_coverage['native_tail_parent_rejects'] += 1
            keep = 1 if pending.bonus_prepared and pending.bonus_pending is not None else 0
            self._q1_tree_coverage['native_tail_second_reject_skips'] += max(0, count - keep)
            count = min(count, keep)
        segments = []
        for step in range(count):
            context, index = prefix.next_context, root.index + len(prefix.tokens)
            if step == 0 and pending.bonus_prepared:
                task = pending.bonus_pending
                if task is None:
                    raise RuntimeError('native tail lost its prepared first task')
            else:
                task = self.request.launch_q1_tail_bonus(root, prefix,
                    core_group=True, tree=DraftTree.from_chain((prefix.next_token,)), max_accept=1)
                if step == 0:
                    pending.bonus_pending = task
                self.request.queue_q1_tree_selection(task)
            tail = self.request.finish_q1_tail_bonus(task)
            next_prefix = prefix.append(tail)
            node = tail.path.node_indices[0]
            slot = self._state_slots.acquire()
            graph.recurrent_hidden_bank[slot].copy_(tail.hidden[node])
            graph.recurrent_injected_bank[slot].copy_(tail.injected[node])
            result.append(PrefetchedQ1Node(prefix.next_token, slot, tail.path.next_token,
                tail.slots[0], tail.topk[0], tail.role_kv_slots[0],
                coverage_cohort=(root.branch, index), coverage_root=True, native_tail=True))
            self.tree_memory.stage_path(tail.path.tokens, tail.topk)
            self._publish_computed_q1_path(context, index, tail.path.tokens, tail.topk,
                source='bonus', next_token=tail.path.next_token)
            future = getattr(self.tree_memory, 'future_logits', None)
            if future is not None:
                future.stage(context, task.tree, tail.topk, tail.path.node_indices,
                    available_cycle=self.metrics['pipeline_cycles'] + 1 + self.draft_q1_tree_overlay_delay_cycles,
                    bonus_token=tail.path.next_token)
            segments.append((task, tail))
            counts = self._q1_tree_coverage
            counts['native_tail_passes'] += 1
            counts['native_tail_inputs'] += 1
            counts['native_tail_second_steps'] += step > 0
            counts['bonus_batch_accepted_inputs'] += 1
            counts['bonus_probe_calls'] += 1
            counts['bonus_probe_rows'] += task.graph_width
            counts['bonus_probe_model_seconds'] += task.started.elapsed_time(task.model_done) / 1000
            counts['bonus_probe_total_seconds'] += task.started.elapsed_time(task.done) / 1000
            counts['bonus_probe_host_wait_seconds'] += task.host_wait_seconds
            counts['bonus_probe_core_launches'] += 1  # One captured K-step group.
            prefix = next_prefix
        if (root.state, root.stage, root.index, tuple(root.context)) != before:
            raise RuntimeError('native continuation changed existing root progress')
        if pending.graph_width + sum(task.graph_width for task, _ in segments) > self.draft_q1_tree_nodes:
            raise RuntimeError('native continuation exceeded total captured-row budget')
        pending.native_tail_segments = tuple(segments)
        self._q1_tree_coverage['native_tail_chains'] += bool(segments)
        return tuple(segments), prefix.next_token

    @torch.inference_mode()
    def finish_prefetch_q1_tree(
        self, launched: tuple[DraftTree, PendingQ1TreeVerification]
    ) -> tuple[PrefetchedQ1Node, ...]:
        """Consume tree after the normal q2/final graphs have been submitted."""
        tree_started = time.perf_counter()
        tree, pending = launched
        verified = pending.prepared_verification
        if getattr(pending, 'bonus_snapshot_ready', None) is not None:
            # Main-path copies must await only their snapshot, NOT the later
            # bonus replay on the same private stream.
            torch.cuda.current_stream(self.request.runner.device).wait_event(pending.bonus_snapshot_ready)
        if verified is None:
            if getattr(pending, 'deferred_bonus_consumer', False):
                verified = self.request.finish_q1_tail_bonus(pending)
            else:
                verified = self.request.finish_q1_tree(pending)
            self.q1_tree_host_wait_seconds += pending.host_wait_seconds
        path = verified.path
        pruner = getattr(self, '_q1_row_pruner', None)
        if pruner is not None:
            pruner.observe(tree, path)
        graft = getattr(self, '_q1_root_graft', None)
        if graft is not None:
            graft.selected(pending.root_graft_receipt, path)
        frontier = getattr(self, '_q1_frontier', None)
        if frontier is not None:
            frontier.selected(pending.frontier_cohort_id, path.tokens, path.next_token,
                cycle=self.metrics['pipeline_cycles'] + 1)
        if getattr(pending, 'computed_anchor', None) is not None:
            self._q1_anchor_counts['accepted_suffix_inputs'] += len(path.tokens)
        sibling_audit = getattr(self, '_q1_sibling_audit', None)
        if sibling_audit is not None and pending.raven_parallel_roles:
            sibling_audit.register_tree(pending.future_root_lane, tree, path.node_indices,
                computed_nodes=range(tree.node_count), cycle=self.metrics['pipeline_cycles'] + 1)
        repair_coverage = getattr(self, '_repair_coverage', None)
        repair_boundary = getattr(getattr(self, '_ordinary_repair', None), 'boundary', None)
        if repair_boundary is not None and pending.raven_parallel_roles:
            repair_boundary.observe_tree(pending.future_root_lane, path)
        if repair_coverage is not None and pending.raven_parallel_roles:
            repair_coverage.register(pending.future_root_lane, tree, path, verified.topk,
                retained=getattr(pending, 'sibling_retained_candidates', ()),
                cycle=self.metrics['pipeline_cycles'] + 1)
        tail_sources = getattr(pending, 'tail_candidate_sources', ())
        if tail_sources:
            counts = self._q1_tree_coverage
            counts['tail_source_calls'] += 1
            counts['tail_source_accepted_inputs'] += len(path.tokens)
            for node in path.node_indices:
                source = tail_sources[node]
                if source in ('history', 'q1_local'):
                    counts['tail_source_accepted_' + source + '_nodes'] += 1
        ledger = getattr(self, '_tree_survival', None)
        staged_topk = self.tree_memory.stage_path(path.tokens, verified.topk)
        if (getattr(self.tree_memory, 'computed_logits', None) is not None
                or getattr(self.tree_memory, 'context_witness', None) is not None):
            self._publish_computed_q1_path(pending.future_root_context, pending.future_root_lane.index,
                path.tokens, staged_topk,
                next_token=path.next_token,
                source='bonus' if getattr(pending, 'deferred_bonus_consumer', False) else 'tree')
        future = getattr(self.tree_memory, 'future_logits', None)
        if future is not None:
            # The ledger entry above may already have been consumed. The
            # launch stores an independent root context on the pending task.
            context = pending.future_root_context
            rows = getattr(verified, 'future_topk', ())
            if not rows:
                selected_rows = dict(zip(path.node_indices, staged_topk, strict=True))
                rows = tuple(selected_rows.get(node, ()) for node in range(tree.node_count))
            future.stage(context, tree, rows, path.node_indices,
                available_cycle=self.metrics['pipeline_cycles'] + 1 + self.draft_q1_tree_overlay_delay_cycles,
                bonus_token=path.next_token)
        graph = self.request.runner.decode_cuda_graph_runner
        result: list[PrefetchedQ1Node] = []
        bulk_states = (getattr(self.request, 'q1_bulk_materialize', False)
                       and bool(verified.role_kv_slots) and verified.state_slots is None)
        for index, (token, node, kv_slot) in enumerate(zip(
            path.tokens, path.node_indices, verified.slots, strict=True
        )):
            if verified.state_slots is not None:
                slot = verified.state_slots[index]
            else:
                slot = self._state_slots.acquire()
                if not bulk_states:
                    graph.recurrent_hidden_bank[slot].copy_(verified.hidden[node])
                if (
                    not bulk_states
                    and
                    verified.injected is not None
                    and graph.recurrent_injected_bank is not None
                ):
                    graph.recurrent_injected_bank[slot].copy_(
                        verified.injected[node]
                    )
            prediction = (
                path.tokens[index + 1]
                if index + 1 < len(path.tokens)
                else path.next_token
            )
            result.append(PrefetchedQ1Node(
                token, slot, prediction, kv_slot, staged_topk[index],
                (
                    verified.role_kv_slots[index]
                    if verified.role_kv_slots else ()
                ),
                coverage_cohort=(pending.future_root_lane.branch, pending.future_root_lane.index),
                coverage_root=index == 0,
                q1_read_bound=getattr(pending, 'q1_final_prefix_limit', 0),
                proposal_state=(None if verified.proposal_probabilities is None else
                    verified.proposal_probabilities[node]),
            ))
        if bulk_states:
            from .q1_materialize import scatter_states
            scatter_states(self.request, verified, path.node_indices, [node.state for node in result])
        bonus_count = 0
        bonus_next = path.next_token
        native_segments = ()
        defer_bonus = (getattr(self, '_q1_tree_bonus_cross_cycle', False)
                       and pending.bonus_pending is not None)
        if defer_bonus:
            if self._deferred_q1_bonus is not None:
                raise RuntimeError('private q1 graph arena already leased')
            root = pending.future_root_lane
            self._deferred_q1_bonus = DeferredQ1Bonus(root, pending.bonus_pending,
                root.index + len(path.tokens),
                tuple(root.context) + path.tokens[1:] + (path.next_token,),
                self.metrics['pipeline_cycles'])
            self._q1_tree_coverage['bonus_deferred_launched'] += 1
        if getattr(self, '_q1_tree_native_tail_steps', 0) and not defer_bonus:
            native_segments, bonus_next = self._finish_native_q1_tail(pending, verified, result)
            bonus_count = len(native_segments)
        elif getattr(self, '_q1_tree_bonus_probe', False) and not defer_bonus:
            root = pending.future_root_lane
            if (self._bonus_probe_eligible(pending, len(result))
                    and not getattr(pending, 'bonus_candidate_rejected', False)
                    and (pending.bonus_prepared or getattr(self, '_q1_tree_bonus_min_candidate_path', 1) == 1)):
                if pending.bonus_prepared:
                    bonus_pending = pending.bonus_pending
                    if bonus_pending is None:
                        raise RuntimeError('eligible bonus task was not launched')
                    bonus_verified = self.request.finish_q1_tail_bonus(bonus_pending)
                else:
                    bonus_verified, bonus_pending = self.request.verify_q1_tail_bonus(
                        root, verified, core_group=self._q1_tree_bonus_core_group)
                    pending.bonus_pending = bonus_pending
                if not bonus_verified.path.tokens or bonus_verified.path.tokens[0] != path.next_token:
                    raise RuntimeError('bonus probe lost its exact tail input')
                for i, (token, node) in enumerate(zip(bonus_verified.path.tokens,
                                                     bonus_verified.path.node_indices, strict=True)):
                    slot = self._state_slots.acquire()
                    graph.recurrent_hidden_bank[slot].copy_(bonus_verified.hidden[node])
                    graph.recurrent_injected_bank[slot].copy_(bonus_verified.injected[node])
                    prediction = (bonus_verified.path.tokens[i+1] if i+1 < len(bonus_verified.path.tokens)
                                  else bonus_verified.path.next_token)
                    result.append(PrefetchedQ1Node(token, slot, prediction,
                        bonus_verified.slots[i], bonus_verified.topk[i], bonus_verified.role_kv_slots[i],
                        coverage_cohort=(root.branch, root.index + len(path.tokens)), coverage_root=i == 0))
                self.tree_memory.stage_path(bonus_verified.path.tokens, bonus_verified.topk)
                self._publish_computed_q1_path(
                    tuple(root.context) + path.tokens[1:] + (path.next_token,),
                    root.index + len(path.tokens), bonus_verified.path.tokens,
                    bonus_verified.topk, source='bonus', next_token=bonus_verified.path.next_token)
                bonus_count, bonus_next = len(bonus_verified.path.tokens), bonus_verified.path.next_token
                self._q1_tree_coverage['bonus_batch_accepted_inputs'] += bonus_count
                self._q1_tree_coverage['bonus_probe_calls'] += 1
                self._q1_tree_coverage['bonus_probe_rows'] += bonus_pending.graph_width
                self._q1_tree_coverage['bonus_probe_model_seconds'] += bonus_pending.started.elapsed_time(bonus_pending.model_done) / 1000
                self._q1_tree_coverage['bonus_probe_total_seconds'] += bonus_pending.started.elapsed_time(bonus_pending.done) / 1000
                self._q1_tree_coverage['bonus_probe_host_wait_seconds'] += bonus_pending.host_wait_seconds
                self._q1_tree_coverage['bonus_probe_core_launches'] += (
                    1 if self._q1_tree_bonus_core_group else self.schedule.step_size)
                if future is not None:
                    context = root.context + path.tokens[1:] + (path.next_token,)
                    bonus_rows = dict(zip(bonus_verified.path.node_indices, bonus_verified.topk, strict=True))
                    future.stage(context, bonus_pending.tree,
                        tuple(bonus_rows.get(i, ()) for i in range(bonus_pending.tree.node_count)),
                        bonus_verified.path.node_indices, available_cycle=self.metrics['pipeline_cycles'] + 1
                        + self.draft_q1_tree_overlay_delay_cycles, bonus_token=bonus_next)
            else:
                self._q1_tree_coverage['bonus_probe_skipped'] += 1
        if ledger is not None:
            root, evidence = self._tree_cohort_evidence.pop(id(pending))
            selections = []
            if getattr(self, '_tree_structure_enabled', False):
                selections.append(describe_tree_selection(tree, path, pending.max_accept))
                if bonus_count:
                    if native_segments:
                        for offset, (task, tail) in enumerate(native_segments):
                            selections.append(describe_tree_selection(task.tree, tail.path, task.max_accept,
                                segment='bonus', depth_offset=len(path.tokens) + offset))
                    else:
                        selections.append(describe_tree_selection(pending.bonus_pending.tree,
                            bonus_verified.path, pending.bonus_pending.max_accept,
                            segment='bonus', depth_offset=len(path.tokens)))
            bonus_rows = (sum(task.graph_width for task, _ in native_segments)
                          if native_segments else pending.bonus_pending.graph_width if bonus_count else 0)
            ledger.add(root, tuple(node.token for node in result), pending.graph_width + (
                bonus_rows),
                evidence, next_token=bonus_next, selections=selections)
        repair_ledger = getattr(self, '_repair_anchor_survival', None)
        anchor = getattr(pending, 'computed_anchor', None)
        if repair_ledger is not None and anchor is not None:
            repair_ledger.add(pending.future_root_lane, tuple(node.token for node in result),
                pending.graph_width, dict(completed_anchor=dict(branch=anchor.branch,
                    index=anchor.index, token=anchor.token, stage=anchor.stage,
                    prediction=anchor.prediction, source=anchor.source)), next_token=bonus_next)
        self.q1_tree_calls += 1
        self.q1_tree_paths_ge_block_min += (
            len(result) >= self.shallow_verify_min_tokens
        )
        bonus_nodes = (sum(task.tree.node_count for task, _ in native_segments)
                       if native_segments else pending.bonus_pending.tree.node_count if bonus_count else 0)
        bonus_rows = (sum(task.graph_width for task, _ in native_segments)
                      if native_segments else pending.bonus_pending.graph_width if bonus_count else 0)
        self.q1_tree_nodes += tree.node_count + bonus_nodes
        self.q1_tree_target_rows += pending.graph_width + bonus_rows
        for source in tree.sources:
            self.q1_tree_candidate_nodes_by_source[source] += 1
        for source in path.node_sources:
            self.q1_tree_accepted_nodes_by_source[source] += 1
        if bonus_count:
            self.q1_tree_candidate_nodes_by_source['bonus_probe'] = self.q1_tree_candidate_nodes_by_source.get('bonus_probe', 0) + bonus_nodes
            self.q1_tree_accepted_nodes_by_source['bonus_probe'] = self.q1_tree_accepted_nodes_by_source.get('bonus_probe', 0) + bonus_count
        if self._q1_tree_budget is not None:
            self._q1_tree_budget.observe(
                tree.tokens[0], pending.requested_budget, len(result)
            )
        self.q1_tree_accepted += len(result)
        self.q1_tree_accept_one += len(result) == 1
        self.q1_tree_accept_multi += len(result) > 1
        finish_elapsed = time.perf_counter() - tree_started
        self.q1_tree_seconds += finish_elapsed
        self.q1_tree_finish_host_seconds += finish_elapsed
        return tuple(result)

    def record_q1_tree_parent_selection(
        self, lane: PipelineLane, q1_selected: bool
    ) -> None:
        """Count which completed q1 trees survive their parent's final choice."""
        if self._block_ledger is not None:
            self._block_ledger.mark(
                lane.branch,
                parent_q1_selected=bool(q1_selected),
                parent_selection_cycle=self.metrics["pipeline_cycles"],
            )
        if not q1_selected or not lane.q1_tree_path_length:
            return
        self.q1_tree_parent_q1_selected += 1
        if lane.q1_tree_path_length >= self.shallow_verify_min_tokens:
            self.q1_tree_parent_q1_selected_long += 1
            self.q1_block_ready_at_parent_selection += lane.q1_block is not None
            self.q1_block_pending_at_parent_selection += (
                lane.branch in self._pending_q1_block_prefix
            )

    def record_q1_block_parent_decision(
        self, parent: PipelineLane, selected: PipelineLane
    ) -> None:
        """Attribute an offered block to the parent's actual final choice."""
        if self._block_ledger is None:
            return
        for branch, row in self._block_ledger.rows.items():
            if (
                row["parent_branch"] == parent.branch
                and row["index"] == selected.index
            ):
                self._block_ledger.mark(
                    branch,
                    parent_q1_selected=branch == selected.branch,
                    parent_selection_cycle=self.metrics["pipeline_cycles"],
                )

    def record_q1_block_bonus_attempt(self) -> None:
        self.q1_block_bonus_attempts += 1

    def record_q1_block_bonus_wavefront_attempt(self) -> None:
        """Count a cached Raven bonus/child pair offered to the wavefront."""
        self.q1_block_bonus_wavefront_attempts += 1

    @torch.inference_mode()
    def _prepare_q1_block_bonus_q2_prefix(
        self, bonus_lane: PipelineLane, pending: PendingQ1BlockPrefix
    ) -> None:
        """Queue the private block q2 prefix into the bonus branch row."""
        if not pending.records:
            raise RuntimeError("q1 block q2 shadow prefix is missing")
        shadow_cursor, suffix_prefix, suffix_slots, path_offset = pending.records[0]
        full_prefix = self.request.prefill_len + bonus_lane.index
        if (
            path_offset != 1
            or shadow_cursor.seq_len != full_prefix
            or suffix_prefix + len(suffix_slots) != full_prefix
        ):
            raise RuntimeError("bonus q2 shadow prefix is not the full block path")
        cursor = self.request.branch_manager.get_or_create_cursors(
            "core", [1], [bonus_lane.branch], [bonus_lane.parent_branch]
        )[0]
        mapping = self.request.runner.req_to_token_pool.req_to_token
        stream = torch.cuda.current_stream(self.request.runner.device)
        stream.wait_event(pending.stage1_done)
        cursor.pending_parent_req_pool_idx = None
        cursor.seq_len = full_prefix
        mapping[cursor.req_pool_idx, :full_prefix].copy_(
            mapping[shadow_cursor.req_pool_idx, :full_prefix]
        )
        mapping[cursor.req_pool_idx, suffix_prefix:full_prefix].copy_(
            torch.tensor(suffix_slots, dtype=mapping.dtype, device=mapping.device)
        )

    def can_prefetch_q1_block_bonus(self, lane: PipelineLane) -> bool:
        # Retention can transfer a speculative prefix's q1 cursor to a sole
        # descendant. A bonus child must only fork from a branch that still
        # owns the complete q1 path; otherwise its recurrent cursor is invalid.
        node = self.request.branch_manager._branch_nodes.get(lane.branch)
        cursor = None if node is None else node.core_cursors.get(0)
        ready = bool(
            cursor is not None
            and lane.q1_block is not None
            and cursor.seq_len >= len(lane.q1_block.nodes)
        )
        if not ready:
            self.q1_block_bonus_skipped_no_q1_parent += 1
            return False
        # Make the same yield-gate decision before allocating the bonus lane.
        # forward() consumes this one-shot result so probe counters and block
        # launch semantics remain identical to a single should_launch() call.
        if lane.branch not in self._pending_q1_block_prefix:
            launch = self._q1_block_launch_decisions.get(lane.branch)
            if launch is None:
                launch = self._q1_block_yield_gate.should_launch(
                    len(lane.q1_block.nodes)
                )
                self._q1_block_launch_decisions[lane.branch] = launch
            if not launch:
                self.q1_block_bonus_skipped_low_yield += 1
                return False
        return True

    def _estimate_raven_block_continuation_stage(
        self, lane: PipelineLane, lanes: Sequence[PipelineLane]
    ) -> int:
        """Estimate the stage of the exact lane that would follow a full block."""
        block = lane.q1_block
        if block is None or not block.nodes:
            return 0
        bonus_token = block.nodes[-1].prediction
        # Lane.index is the output index it will predict. A fully accepted
        # block commits through the bonus after its last node, so the reusable
        # lane must predict the token after that bonus (one past the block's
        # final node index), not re-predict the already committed bonus.
        expected_index = lane.index + len(block.nodes)
        expected_context = (
            lane.context
            + tuple(node.token for node in block.nodes[1:])
            + (bonus_token,)
        )
        staged = [
            candidate.stage
            for candidate in lanes
            if candidate.index == expected_index
            and candidate.token == bonus_token
            and candidate.context == expected_context
            and candidate.stage > 0
            and candidate.state is not None
        ]
        if staged:
            # At launch time role cursors can still be catching up with the
            # in-flight block parent. The final continuation selector performs
            # the strict KV rebase check at commit; here use the furthest exact
            # token/context lane to forecast its progress by then.
            return min(self.schedule.stages, max(staged))

        # Before full acceptance is known the exact successor may not have
        # been born yet. Forecast the ordinary one-token-per-cycle wavefront:
        # The bonus-input successor is N births behind the anchored root,
        # not N-1 (which would forecast the last block node instead).
        return forecast_block_successor_stage(
            stages=self.schedule.stages, step_size=self.schedule.step_size,
            root_stage=lane.stage, block_width=len(block.nodes))

    def _raven_block_net_cycle_gate_allows(
        self, lane: PipelineLane, lanes: Sequence[PipelineLane]
    ) -> bool:
        """Allow a block only when expected output lead exceeds its refill tail."""
        block = lane.q1_block
        if (getattr(self, 'raven_causal_block_policy', 'legacy') == 'frontier'
                and self.ordinary_causal_active and block is not None):
            plan = frontier_block_plan(lane, lanes, stages=self.schedule.stages,
                step_size=self.schedule.step_size, proposal_stage=self.schedule.proposal_stage,
                second_stage=self.schedule.second_stage if self.schedule.second_stage is not None else -1,
                limit=self.max_new_tokens, tail_budget=self.raven_block_tail_max_lanes,
                verification_seconds=self._raven_block_verify_seconds_ema,
                cycle_seconds=self._raven_forward_cycle_seconds_ema)
            self.raven_causal_block_counts['gate_calls'] += 1
            self.raven_causal_block_counts[plan['reason']] += 1
            self.raven_causal_block_counts['gate_skips'] += not plan['allow']
            if self._block_ledger is not None:
                self._block_ledger.mark(lane.branch, causal_frontier_plan=plan)
            return plan['allow']
        if not self.raven_block_net_cycle_gate or block is None:
            return True
        width = len(block.nodes)
        continuation_stage = self._estimate_raven_block_continuation_stage(
            lane, lanes
        )
        mean_acceptance = self._q1_block_yield_gate.mean_yield(width, default=1.0)
        net_saved, remaining, verification_cycles = estimate_net_saved_cycles(
            stages=self.schedule.stages,
            step_size=self.schedule.step_size,
            block_width=width,
            mean_acceptance_ratio=mean_acceptance,
            continuation_stage=continuation_stage,
            verification_seconds=self._raven_block_verify_seconds_ema,
            cycle_seconds=self._raven_forward_cycle_seconds_ema,
        )
        self.raven_block_net_cycle_gate_calls += 1
        self.raven_block_net_cycle_estimate_sum += net_saved
        self.raven_block_net_cycle_remaining_sum += remaining
        self.raven_block_net_cycle_verify_sum += verification_cycles
        self.raven_block_net_cycle_stage_sum += continuation_stage
        if net_saved > 0.0:
            self._raven_block_net_cycle_skips_since_probe = 0
            return True

        self.raven_block_net_cycle_gate_skips += 1
        self._raven_block_net_cycle_skips_since_probe += 1
        if net_cycle_probe_due(self._raven_block_net_cycle_skips_since_probe,
                               self.raven_block_net_cycle_probe_interval):
            self._raven_block_net_cycle_skips_since_probe = 0
            self.raven_block_net_cycle_gate_probes += 1
            return True
        return False

    def can_reuse_raven_block_continuation(
        self, lane: PipelineLane, committed_parent_branch: int
    ) -> bool:
        """Check that a staged lane can resume without inventing parent KV.

        A suspended Raven block-end lane may have cursors only through an
        earlier recurrent stage. Its already-advanced child lane can therefore
        look reusable by token/context while still lacking the parent's next
        stage cursor; BranchManager must fork each missing stage from that
        immediate parent and correctly rejects such a resume. Only retain the
        wavefront lane when every role cursor needed in its next cycle is
        already owned by the lane or available on its current parent.
        """
        manager = self.request.branch_manager
        node = manager._branch_nodes.get(lane.branch)
        if node is None:
            return False
        parent = manager._branch_nodes.get(committed_parent_branch)
        if parent is None or parent is node:
            return False
        if lane.stage == 0 and lane.prefetched_q1 is not None:
            cached = lane.prefetched_q1
            expected = self.request.prefill_len + lane.index + 1
            required = {("pre", 0), ("post", self.schedule.proposal_stage)}
            required.update(("core", stage) for stage in range(self.schedule.proposal_stage + 1))
            slots = {(role, stage): slot for role, stage, slot in cached.role_kv_slots}
            if cached.token != lane.token or cached.state != lane.state:
                return False
            for role, stage in required:
                cursor = getattr(node, f"{role}_cursors").get(stage)
                if (cursor is None or cursor.seq_len != expected
                        or cursor.pending_parent_req_pool_idx is not None
                        or slots.get((role, stage)) not in cursor.owned_kv_slots):
                    return False

        # Existing cursors can defer their prefix-map copy until the next
        # replay. A branch reparent must retarget every such lazy copy; if the
        # committed parent has no same-length cursor for one, this lane cannot
        # be safely attached even when its token/context happen to match.
        for role in ("pre", "core", "post"):
            lane_cursors = getattr(node, f"{role}_cursors")
            parent_cursors = getattr(parent, f"{role}_cursors")
            for stage, cursor in lane_cursors.items():
                if cursor.pending_parent_req_pool_idx is None:
                    continue
                parent_cursor = parent_cursors.get(stage)
                if (
                    parent_cursor is None
                    or parent_cursor.seq_len != cursor.seq_len
                ):
                    return False

        def available(role: str, stage: int) -> bool:
            cursors = getattr(node, f"{role}_cursors")
            expected_prefix = self.request.prefill_len + lane.index
            cursor = cursors.get(stage)
            if cursor is not None and cursor.seq_len == expected_prefix:
                return True
            cursor = getattr(parent, f"{role}_cursors").get(stage)
            # The new parent represents the entire block-committed prefix;
            # don't let a merely existing but short timeline masquerade as it.
            return bool(
                cursor is not None
                and cursor.seq_len == expected_prefix
            )

        cycle_end = min(
            lane.stage + self.schedule.step_size,
            self.schedule.stages,
        )
        if any(
            not available("core", stage)
            for stage in range(lane.stage, cycle_end)
        ):
            return False
        if lane.stage == 0 and not available("pre", 0):
            return False
        endpoint = lane.stage + self.schedule.step_size - 1
        if endpoint in self.endpoint_kind and not available("post", endpoint):
            return False
        return True

    def reparent_raven_block_continuation(
        self, lane: PipelineLane, committed_parent_branch: int
    ) -> None:
        """Attach an already-advanced suffix lane to the committed block root."""
        cache = getattr(self, "_raven_staircase", None)
        if cache is not None and cache.async_k:
            # Logical parent identity and lazy prefix maps must not change
            # before the private producer is fenced and its signature checked.
            cache.before_state_use((lane.branch,))
        manager = self.request.branch_manager
        node = manager._branch_nodes.get(lane.branch)
        parent = manager._branch_nodes.get(committed_parent_branch)
        if node is None or parent is None:
            raise RuntimeError("Raven continuation branch disappeared before reparent")
        if not self.can_reuse_raven_block_continuation(
            lane, committed_parent_branch
        ):
            raise RuntimeError(
                "Raven continuation cursors changed after the reuse check"
            )
        manager.reparent_branch(lane.branch, committed_parent_branch)
        for role in ("pre", "core", "post"):
            lane_cursors = getattr(node, f"{role}_cursors")
            parent_cursors = getattr(parent, f"{role}_cursors")
            for stage, cursor in lane_cursors.items():
                if cursor.pending_parent_req_pool_idx is None:
                    continue
                parent_cursor = parent_cursors.get(stage)
                if parent_cursor is None or parent_cursor.seq_len != cursor.seq_len:
                    raise RuntimeError(
                        "Raven continuation has an unrebased lazy KV prefix "
                        f"(role={role}-{stage}, lane_seq_len={cursor.seq_len}, "
                        f"new_parent_branch={committed_parent_branch})"
                )
                cursor.pending_parent_req_pool_idx = parent_cursor.req_pool_idx
        lane.parent_branch = committed_parent_branch
        self._branch_parents[lane.branch] = committed_parent_branch

    def _reparent_raven_block_continuation_if_reusable(
        self, lane: PipelineLane, committed_parent_branch: int
    ) -> bool:
        """Apply the existing role-cursor gate for a block-tail successor."""
        if not self.can_reuse_raven_block_continuation(
            lane, committed_parent_branch
        ):
            return False
        self.reparent_raven_block_continuation(lane, committed_parent_branch)
        return True

    @torch.inference_mode()
    def prepare_q1_block_bonus(
        self, block_lane: PipelineLane, bonus_lane: PipelineLane,
        cached_nodes: Sequence[PrefetchedQ1Node] = (),
    ) -> None:
        """Borrow the entire q1 tree path as the bonus successor's KV prefix."""
        block = block_lane.q1_block
        if block is None or bonus_lane.parent_branch != block_lane.branch:
            raise ValueError("q1 block bonus has no matching block parent")
        manager = self.request.branch_manager
        parent = manager.get_or_create_cursors(
            "core", [0], [block_lane.branch], [block_lane.parent_branch]
        )[0]
        cursor = manager.get_or_create_cursors(
            "core", [0], [bonus_lane.branch], [block_lane.branch]
        )[0]
        full_prefix = self.request.prefill_len + bonus_lane.index
        selected_slots = tuple(node.kv_slot for node in block.nodes)
        tree_path_start = full_prefix - len(block.nodes)
        # A tree-prefetched lane's cursor can be at the path start or one row
        # past it: finish_q1_tree installs all path KV rows but advances the
        # logical recurrent cursor by only the anchored root. Both are valid
        # layouts; requiring the latter rejected the tree's full-path cache.
        if parent.seq_len not in (tree_path_start, tree_path_start + 1):
            raise RuntimeError(
                "q1 block bonus prefix does not match its tree path "
                f"(parent_seq_len={parent.seq_len}, tree_path_start={tree_path_start}, "
                f"block_len={len(block.nodes)}, full_prefix={full_prefix}, "
                f"prefill_len={self.request.prefill_len}, "
                f"block_index={block_lane.index}, bonus_index={bonus_lane.index}, "
                f"branch={block_lane.branch}, parent_branch={block_lane.parent_branch})"
            )
        tree_slots = selected_slots + tuple(node.kv_slot for node in cached_nodes)
        # The tree's accepted path is appended to the cursor's ownership list,
        # but ordinary q1 work may append more slots before this bonus lane is
        # scheduled. Ownership order is therefore not a suffix invariant; only
        # membership matters. The request mapping below installs slots in token
        # order, independently of allocator/ownership-list order.
        owned_tree_slots = set(parent.owned_kv_slots)
        missing_tree_slots = tuple(
            slot for slot in tree_slots if slot not in owned_tree_slots
        )
        if missing_tree_slots:
            raise RuntimeError(
                "q1 block tree slots are no longer owned by the parent cursor "
                f"(branch={block_lane.branch}, missing={missing_tree_slots}, "
                f"owned_count={len(parent.owned_kv_slots)}, "
                f"owned_tail={tuple(parent.owned_kv_slots[-12:])})"
            )
        if cached_nodes and (
            len(cached_nodes) < 2
            or block.nodes[-1].prediction != cached_nodes[0].token
            or cached_nodes[0].prediction != cached_nodes[1].token
        ):
            raise RuntimeError("cached bonus q1 nodes do not extend the block path")
        mapping = self.request.runner.req_to_token_pool.req_to_token
        if full_prefix >= mapping.shape[1]:
            raise ValueError("q1 block bonus exceeds request mapping capacity")
        cursor.pending_parent_req_pool_idx = None
        cursor.seq_len = full_prefix
        mapping[cursor.req_pool_idx, :full_prefix].copy_(
            mapping[parent.req_pool_idx, :full_prefix]
        )
        if cached_nodes:
            mapping[cursor.req_pool_idx, full_prefix] = cached_nodes[0].kv_slot
            cursor.seq_len = full_prefix + 1

    @torch.inference_mode()
    def materialize_q1_block_bonus_child(
        self, bonus_lane: PipelineLane, child: PipelineLane
    ) -> None:
        """Install the cached child q1 KV only after the bonus is promoted.

        Before promotion the child is only a speculative lane object. Allocating
        its cursor during bonus prefetch lets branch retention reclaim that
        cursor before the lane becomes live, leaving a dangling branch ancestry.
        """
        cached = child.prefetched_q1
        if cached is None or child.parent_branch != bonus_lane.branch:
            raise ValueError("promoted block bonus child has no cached q1 parent")
        manager = self.request.branch_manager
        parent_cursor = manager.get_or_create_cursors(
            "core", [0], [bonus_lane.branch], [bonus_lane.parent_branch]
        )[0]
        child_cursor = manager.get_or_create_cursors(
            "core", [0], [child.branch], [bonus_lane.branch]
        )[0]
        mapping = self.request.runner.req_to_token_pool.req_to_token
        child_prefix = self.request.prefill_len + child.index
        if parent_cursor.seq_len != child_prefix:
            raise RuntimeError(
                "promoted block bonus child has an unexpected q1 parent prefix "
                f"(parent_seq_len={parent_cursor.seq_len}, child_prefix={child_prefix})"
            )
        if child_prefix >= mapping.shape[1]:
            raise ValueError("q1 block bonus child exceeds request mapping capacity")
        mapping[child_cursor.req_pool_idx, :child_prefix].copy_(
            mapping[parent_cursor.req_pool_idx, :child_prefix]
        )
        mapping[child_cursor.req_pool_idx, child_prefix] = cached.kv_slot
        child_cursor.pending_parent_req_pool_idx = None
        child_cursor.seq_len = child_prefix + 1

    @torch.inference_mode()
    def _queue_q1_block_bonus_q2_early(
        self, bonus_lane: PipelineLane, state_slot: int,
        pending: PendingQ1BlockPrefix,
    ) -> _PendingEarlyBonusQ2:
        """Queue bonus q2 recurrence while ordinary q1 IDs are still in flight.

        q2 needs the bonus lane's q1 hidden and the block's q2 KV prefix, but
        not q1's proposed child token. Leave q2 post/readback and child q1 for
        after the ordinary decision buffer has been read.
        """
        started_host = time.perf_counter()
        self._prepare_q1_block_bonus_q2_prefix(bonus_lane, pending)
        stream = torch.cuda.current_stream(self.request.runner.device)
        started = torch.cuda.Event(enable_timing=True)
        done = torch.cuda.Event(enable_timing=True)
        started.record(stream)
        forward_batch = self.request.recurrent(
            [self.schedule.second_stage], [bonus_lane.token],
            [bonus_lane.branch], [bonus_lane.parent_branch], [state_slot],
        )
        done.record(stream)
        self.q1_block_bonus_q2_early_calls += 1
        self.q1_block_bonus_continuation_host_seconds += (
            time.perf_counter() - started_host
        )
        return _PendingEarlyBonusQ2(forward_batch, state_slot, started, done)

    @torch.inference_mode()
    def _finish_q1_block_bonus_q2_early(
        self, bonus_lane: PipelineLane, early: _PendingEarlyBonusQ2,
        pending: PendingQ1BlockPrefix,
    ) -> None:
        """Read q2 and run the q1 child after q1 supplies its token ID."""
        started_host = time.perf_counter()
        stream = torch.cuda.current_stream(self.request.runner.device)
        q2_lanes = [bonus_lane]
        q2_endpoints = {0: "q2"}
        q2_post_started = torch.cuda.Event(enable_timing=True)
        q2_post_done = torch.cuda.Event(enable_timing=True)
        q2_post_started.record(stream)
        q2_output = self.request.post(
            early.forward_batch, q2_endpoints,
            [self.schedule.second_stage], [bonus_lane.branch],
            [bonus_lane.parent_branch], [early.state_slot],
        )
        q2_decision = self.decisions.queue(q2_output, q2_endpoints, q2_lanes)
        q2_post_done.record(stream)

        child = (
            bonus_lane.q1_block_bonus_child
            if self.shallow_verify_bonus_wavefront else None
        )
        child_output = None
        child_slot = None
        late_spans = [(q2_post_started, q2_post_done)]
        if child is not None:
            if bonus_lane.first_token is None:
                raise RuntimeError("bonus q1 proposal is missing before wavefront launch")
            child.token = bonus_lane.first_token
            child.context = bonus_lane.context + (child.token,)
            child.q1_tree_logit_overlay = bonus_lane.q1_tree_logit_overlay
            child_slot = self._state_slots.acquire()
            child_started = torch.cuda.Event(enable_timing=True)
            child_done = torch.cuda.Event(enable_timing=True)
            child_started.record(stream)
            self.request.pre_batch(
                [child.token], [child.index], [child.branch],
                [child.parent_branch], state_output_slots=[child_slot],
            )
            child_forward = self.request.recurrent(
                [self.schedule.proposal_stage], [child.token],
                [child.branch], [child.parent_branch], [child_slot],
            )
            child_output = self.request.post(
                child_forward, {0: "q1"}, [self.schedule.proposal_stage],
                [child.branch], [child.parent_branch], [child_slot],
            )
            child_done.record(stream)
            late_spans.append((child_started, child_done))

        read_started = time.perf_counter()
        q2_choices = self.decisions.read(q2_lanes, q2_endpoints, q2_decision)
        self.q1_block_bonus_continuation_read_wait_seconds += (
            time.perf_counter() - read_started
        )
        bonus_lane.q1_block_bonus_q2 = self._make_pipeline_result(
            bonus_lane, early.state_slot, "q2", q2_choices[0], None
        )
        self.q1_block_bonus_q2_advances += 1
        self.metrics["recurrent_rows"] += 1
        self.metrics["post_rows"] += 1

        if child is not None:
            assert child_slot is not None and child_output is not None
            child_decision_started = torch.cuda.Event(enable_timing=True)
            child_decision_done = torch.cuda.Event(enable_timing=True)
            child_decision_started.record(stream)
            child_endpoints = {0: "q1"}
            child_decision = self.decisions.queue(
                child_output, child_endpoints, [child]
            )
            child_decision_done.record(stream)
            read_started = time.perf_counter()
            child_choices = self.decisions.read(
                [child], child_endpoints, child_decision
            )
            self.q1_block_bonus_continuation_read_wait_seconds += (
                time.perf_counter() - read_started
            )
            child_result = self._make_pipeline_result(
                child, child_slot, "q1", child_choices[0], None
            )
            if not child_result.proposed:
                raise RuntimeError("block-bonus wavefront q1 did not propose")
            child.stage = self.schedule.proposal_stage + 1
            child.state = child_result.state
            child.first_token = child_result.prediction
            child.first_state = child_result.proposal_state
            late_spans.append((child_decision_started, child_decision_done))
            self.q1_block_bonus_wavefront_attempts += 1
            self.metrics["pre_rows"] += 1
            self.metrics["recurrent_rows"] += 1
            self.metrics["post_rows"] += 1

        early_gpu = early.started.elapsed_time(early.done) / 1000
        self.q1_block_bonus_q2_early_gpu_seconds += early_gpu
        self.q1_block_bonus_continuation_gpu_seconds += early_gpu + sum(
            start.elapsed_time(done) / 1000 for start, done in late_spans
        )
        pending.bonus_continuation_started = early.started
        pending.bonus_continuation_done = early.done
        pending.bonus_continuation_late_spans = tuple(late_spans)
        self.q1_block_bonus_continuation_host_seconds += (
            time.perf_counter() - started_host
        )

    @torch.inference_mode()
    def _advance_q1_block_bonus_q2(
        self, bonus_lane: PipelineLane, state_slot: int,
        pending: PendingQ1BlockPrefix,
    ) -> None:
        """Run bonus q2 beside the block's private final verification stream.

        The block's shadow q2 timeline already contains the entire selected
        path. Borrow that prefix for the bonus branch; final selection later
        either promotes the branch or releases it with the rejected frontier.
        """
        host_started = time.perf_counter()
        shadow_cursor, suffix_prefix, suffix_slots, path_offset = pending.records[0]
        full_prefix = self.request.prefill_len + bonus_lane.index
        if (
            path_offset != 1
            or shadow_cursor.seq_len != full_prefix
            or suffix_prefix + len(suffix_slots) != full_prefix
        ):
            raise RuntimeError("bonus q2 shadow prefix is not the full block path")
        manager = self.request.branch_manager
        cursor = manager.get_or_create_cursors(
            "core", [1], [bonus_lane.branch], [bonus_lane.parent_branch]
        )[0]
        mapping = self.request.runner.req_to_token_pool.req_to_token
        cursor.pending_parent_req_pool_idx = None
        cursor.seq_len = full_prefix
        mapping[cursor.req_pool_idx, :full_prefix].copy_(
            mapping[shadow_cursor.req_pool_idx, :full_prefix]
        )
        # TARGET_VERIFY writes suffix K/V through cache_locs, not necessarily
        # through req_to_token. Materialize the shadow path's physical slots
        # explicitly before the ordinary DECODE graph reads this prefix.
        mapping[cursor.req_pool_idx, suffix_prefix:full_prefix].copy_(
            torch.tensor(
                suffix_slots, dtype=mapping.dtype, device=mapping.device
            )
        )
        stream = torch.cuda.current_stream(self.request.runner.device)
        stream.wait_event(pending.stage1_done)
        gpu_started = torch.cuda.Event(enable_timing=True)
        gpu_done = torch.cuda.Event(enable_timing=True)
        gpu_started.record(stream)
        child = (
            bonus_lane.q1_block_bonus_child
            if self.shallow_verify_bonus_wavefront else None
        )
        lanes = [bonus_lane]
        stages = [1]
        state_slots = [state_slot]
        endpoints = {0: "q2"}
        if child is not None:
            if bonus_lane.first_token is None:
                raise RuntimeError("bonus q1 proposal is missing before wavefront launch")
            child.token = bonus_lane.first_token
            child.context = bonus_lane.context + (child.token,)
            child.q1_tree_logit_overlay = bonus_lane.q1_tree_logit_overlay
            child_slot = self._state_slots.acquire()
            self.request.pre_batch(
                [child.token], [child.index], [child.branch],
                [child.parent_branch], state_output_slots=[child_slot],
            )
            lanes.append(child)
            stages.append(0)
            state_slots.append(child_slot)
            endpoints[1] = "q1"
        forward_batch = self.request.recurrent(
            stages, [lane.token for lane in lanes],
            [lane.branch for lane in lanes],
            [lane.parent_branch for lane in lanes], state_slots,
        )
        post_output = self.request.post(
            forward_batch, endpoints, stages,
            [lane.branch for lane in lanes],
            [lane.parent_branch for lane in lanes], state_slots,
        )
        decision_batch = self.decisions.queue(post_output, endpoints, lanes)
        gpu_done.record(stream)
        read_started = time.perf_counter()
        decisions = self.decisions.read(lanes, endpoints, decision_batch)
        self.q1_block_bonus_continuation_read_wait_seconds += (
            time.perf_counter() - read_started
        )
        self.q1_block_bonus_continuation_gpu_seconds += (
            gpu_started.elapsed_time(gpu_done) / 1000
        )
        pending.bonus_continuation_started = gpu_started
        pending.bonus_continuation_done = gpu_done
        bonus_lane.q1_block_bonus_q2 = self._make_pipeline_result(
            bonus_lane, state_slot, "q2", decisions[0], None
        )
        self.q1_block_bonus_q2_advances += 1
        self.metrics["recurrent_rows"] += len(lanes)
        self.metrics["post_rows"] += len(lanes)
        if child is not None:
            child_result = self._make_pipeline_result(
                child, state_slots[1], "q1", decisions[1], None
            )
            if not child_result.proposed:
                raise RuntimeError("block-bonus wavefront q1 did not propose")
            child.stage = 1
            child.state = child_result.state
            child.first_token = child_result.prediction
            child.first_state = child_result.proposal_state
            self.q1_block_bonus_wavefront_attempts += 1
            self.metrics["pre_rows"] += 1
        self.q1_block_bonus_continuation_host_seconds += (
            time.perf_counter() - host_started
        )

    def record_q1_block_bonus_outcome(
        self, *, full_accept: bool, token_match: bool, promoted: bool,
        q2_promoted: bool = False, wavefront_promoted: bool = False,
        deferred_for_wavefront: bool = False,
    ) -> None:
        self.q1_block_bonus_full_accepts += full_accept
        self.q1_block_bonus_token_matches += token_match
        self.q1_block_bonus_promotions += promoted
        self.q1_block_bonus_deferred_for_wavefront += deferred_for_wavefront
        self.q1_block_bonus_q2_promotions += q2_promoted
        self.q1_block_bonus_wavefront_promotions += wavefront_promoted

    def record_q1_block_pipeline_outcome(
        self, lane: PipelineLane, *, committed_after_parent: int,
        continuation: PipelineLane | None, bonus_promoted: bool,
        bonus_attempted: bool = False, bonus_token_match: bool = False,
        bonus_deferred_for_wavefront: bool = False, stopped: bool = False,
    ) -> None:
        """Close a verified block's scheduler row after actual token commitment."""
        if self._block_ledger is None:
            return
        self._block_ledger.mark(
            lane.branch,
            status="stopped" if stopped else "committed",
            committed_after_parent=committed_after_parent,
            bonus_attempted=bool(bonus_attempted),
            bonus_token_match=bool(bonus_token_match),
            bonus_promoted=bool(bonus_promoted),
            bonus_deferred_for_wavefront=bool(bonus_deferred_for_wavefront),
            continuation_branch=(continuation.branch if continuation else None),
            continuation_stage=(continuation.stage if continuation else None),
            continuation_kind=(
                "bonus" if bonus_promoted else "raven_wavefront"
                if continuation is not None and continuation.stage > 0 else "new_stage0"
                if continuation is not None else "stopped"
            ),
            commit_cycle=self.metrics["pipeline_cycles"],
        )

    def record_raven_refill_frontier(
        self, block_lane: PipelineLane, continuation: PipelineLane,
        following: Sequence[PipelineLane],
    ) -> None:
        if (getattr(self, 'ordinary_causal_wide', False)
                and getattr(self, 'ordinary_causal_block_pipeline_enabled', True)):
            # Activate only after a real block continuation was selected.
            self.ordinary_causal_active = True
        if (block_lane.raven_continuous_window_next_index == continuation.index
                and continuation.stage > 0):
            self.raven_continuous_window_counts["next_root_reused"] += 1
        watch = getattr(self, "_raven_refill_watch", None)
        if watch is None:
            return
        cycle = self.metrics["pipeline_cycles"]
        watch.register(block_lane.branch, continuation, "first_successor", cycle)
        next_block = min(
            (item for item in following if item.index >= continuation.index
             and item.q1_block is not None),
            key=lambda item: item.index, default=None,
        )
        if next_block is not None:
            watch.register(block_lane.branch, next_block, "next_block_root", cycle)

    def record_raven_refill_cycle(
        self, lanes: Sequence[PipelineLane], runnable: Sequence[PipelineLane],
        parents: dict[int, int | None],
    ) -> None:
        watch = getattr(self, "_raven_refill_watch", None)
        if watch is not None and watch.active:
            watch.observe(
                lanes, runnable, self.metrics["pipeline_cycles"] + 1,
                parents, self.request.branch_manager,
                prefill_len=self.request.prefill_len, stages=self.schedule.stages,
                step_size=self.schedule.step_size, proposal_stage=self.schedule.proposal_stage,
                endpoints=self.schedule.endpoint_stages,
                causal_wide=getattr(self, 'ordinary_causal_active', False),
            )

    @torch.inference_mode()
    def advance_raven_selected_block_root(
        self, parent: PipelineLane, selected: PipelineLane, prediction: int,
    ) -> None:
        """Catch up a selected block root only after its ordinary parent final.

        This is a diagnostic opt-in, not speculative authorization by q1. The
        partial role publisher refuses intermediate readout crossings.
        """
        cycles = int(os.environ.get("LOOPAHEAD_RAVEN_REFILL_BLOCK_ROOT_CYCLES", "0"))
        if not cycles or not self.raven_q1_block or selected.q1_block is None:
            return
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(self.request.runner.device))
        pending = PendingRavenQ1Block(
            lane_branch=parent.branch, parent_branch=parent.parent_branch,
            tokens=(), path_branches=(), progress=(), hidden_rows=[], injected_rows=[],
            root_stage=parent.stage, records=[], shadow_branches=set(),
            ready=ready, done=ready, stream=torch.cuda.current_stream(self.request.runner.device),
            keepalive=(),
        )
        # Ordinary final lanes keep their input stage in pipeline.py. A copy
        # describes the completed computation without altering the scheduler.
        completed_parent = SimpleNamespace(
            stage=self.schedule.stages, branch=parent.branch, index=parent.index,
            context=parent.context, raven_block_tail_prediction=prediction,
        )
        result = self.request._advance_raven_refill_frontier(
            pending, selected, completed_parent,
            self._reparent_raven_block_continuation_if_reusable,
            cycles_override=cycles,
        )
        self.raven_block_target_core_rows += pending.target_core_rows
        self.raven_block_target_core_launches += pending.target_core_launches
        self.raven_block_target_post_rows += pending.target_post_rows
        if self._block_ledger is not None:
            self._block_ledger.mark(
                selected.branch, causal_root_catchup=result,
                causal_root_catchup_cycle=self.metrics["pipeline_cycles"],
            )

    def publish_raven_private_lane(self, lane: PipelineLane, parent: int, prediction: int) -> bool:
        cache = getattr(self, "_raven_staircase", None)
        if cache is None:
            return False
        promoted = cache.publish(lane, parent, prediction)
        if lane.raven_private_row is not None and not promoted:
            raise RuntimeError("parent final matched a private lane but its role KV could not be published")
        if promoted and self._block_ledger is not None:
            self._block_ledger.mark(lane.branch, private_parent_final_published=True,
                                    private_publish_cycle=self.metrics["pipeline_cycles"])
        return promoted

    def prepare_raven_private_staircase(
        self, block: PipelineLane, head: PipelineLane, following: Sequence[PipelineLane],
    ) -> tuple[PipelineLane, ...]:
        cache = getattr(self, "_raven_staircase", None)
        if cache is None:
            return ()
        # Full block/tail acceptance has already fixed this head's exact input.
        if head.raven_private_row is not None:
            if not cache.publish(head, head.parent_branch, head.token):
                raise RuntimeError("accepted Raven block could not publish its private head")
        result = cache.build(head, following)
        if result.get("rows") and not cache.publish(head, head.parent_branch, head.token):
            raise RuntimeError("private staircase could not publish final-authorized head")
        if (getattr(self, "raven_continuous_window_head_goal", False)
                and block.raven_continuous_window_next_index == head.index
                and head.q1_block is not None and head.branch in cache.async_goals
                and cache.rows[head.branch].published):
            old_goal = cache.async_goals[head.branch]
            new_goal = max(old_goal, self.schedule.stages - self.schedule.step_size)
            cache.async_goals[head.branch] = new_goal
            self.raven_continuous_window_counts["head_goal_rows"] += new_goal > old_goal
            self.raven_continuous_window_counts["head_goal_stages"] += new_goal - old_goal
            if self._block_ledger is not None:
                self._block_ledger.mark(block.branch, continuous_window_head_goal={
                    "index": head.index, "branch": head.branch, "stage": head.stage,
                    "old_goal": old_goal, "new_goal": new_goal,
                    "cycle": self.metrics["pipeline_cycles"]})
            if getattr(self, "raven_continuous_window_chain_goal", False):
                live = {lane.branch: lane for lane in following}
                tracked = {branch for branch, row in cache.rows.items() if branch in cache.async_goals
                           and live.get(branch) is row.logical
                           and row.signature == (row.logical.index, row.logical.token, row.logical.context)}
                plan = continuous_goal_chain(head, following, tracked, stages=self.schedule.stages,
                    stride=self.schedule.step_size, maximum=self.raven_continuous_window_max_tokens)
                old = [cache.async_goals[lane.branch] for lane, _ in plan]
                for (lane, target), previous in zip(plan, old, strict=True):
                    cache.async_goals[lane.branch] = max(previous, target)
                    self.raven_continuous_window_counts["chain_goal_rows"] += target > previous
                    self.raven_continuous_window_counts["chain_goal_stages"] += max(0, target - previous)
                if self._block_ledger is not None:
                    self._block_ledger.mark(block.branch, continuous_window_chain_goals={
                        "indices": [lane.index for lane, _ in plan], "old_goals": old,
                        "new_goals": [cache.async_goals[lane.branch] for lane, _ in plan],
                        "cycle": self.metrics["pipeline_cycles"]})
        if getattr(cache, "window_extra_k", False):
            cache.authorize_block_window_extra(head)
        if self._block_ledger is not None:
            self._block_ledger.mark(block.branch, private_staircase=result)
        # Crossing q2 must not silently suppress its alternative child. This
        # proposal remains speculative; parent final still gates publication.
        return tuple(cache.rows[branch].logical for branch in result.get("q2_crossed", ()))

    def roll_raven_private_targets(
        self, lanes: Sequence[PipelineLane], committed_index: int,
        committed_context: tuple[int, ...],
    ) -> None:
        cache = getattr(self, "_raven_staircase", None)
        if cache is None:
            return
        result = cache.roll_targets(lanes, committed_index, committed_context)
        if result is not None and self._block_ledger is not None:
            # Attach the CPU-only plan to any tracked block roots in the
            # rebased chain. This includes the next block, not just its bonus.
            for branch in result["branches"]:
                record = self._block_ledger.rows.get(branch)
                if record is not None:
                    record.setdefault("private_rolling_targets", []).append(result)

    def prelaunch_raven_private_step(self, lanes: Sequence[PipelineLane]) -> None:
        cache = getattr(self, "_raven_staircase", None)
        if cache is not None:
            cache.launch_async_step(lanes)

    def consume_raven_private_q2(self, lanes: Sequence[PipelineLane]) -> tuple[PipelineLane, ...]:
        cache = getattr(self, "_raven_staircase", None)
        return cache.take_async_q2(lanes) if cache is not None else ()

    @torch.inference_mode()
    def prelaunch_q1_tree_for_next_cycle(self, lanes: Sequence[PipelineLane]) -> None:
        """Start the surviving q1 child's tree before the next wavefront.

        The pipeline invokes this only after final-branch selection. The
        parent q1 KV is complete, and no pruned speculative child is launched.
        The following forward consumes the pending graph after queuing its
        ordinary role graphs.
        """
        if not self.draft_q1_tree_early_launch or getattr(self, '_deferred_q1_bonus', None) is not None:
            return
        candidates = [lane for lane in lanes if lane.pending_q1_tree_max_accept]
        if not candidates:
            return
        if getattr(self, "_raven_staircase", None) is not None:
            candidates = self._raven_staircase.runtime_views(candidates)
        if self._prelaunched_q1_tree is not None:
            if len(candidates) == 1 and candidates[0].branch == self._prelaunched_q1_tree[0]:
                return  # A held lane keeps its already-running tree.
            raise RuntimeError("prelaunched q1 tree no longer matches the pipeline")
        if len(candidates) > 1:
            raise RuntimeError("only one prelaunched q1 tree may be in flight")
        lane = candidates[0]
        launched = self.launch_prefetch_q1_tree(
            lane, lane.pending_q1_tree_max_accept
        )
        self._prelaunched_q1_tree = (lane.branch, launched)
        cache = getattr(self, "_raven_staircase", None)
        if cache is not None and getattr(cache, "async_k", False) and launched is not None:
            cache.external_span(launched[1].started, launched[1].model_done)
        self.q1_tree_early_launches += 1

    @torch.inference_mode()
    def prepare_raven_continuous_window(self, lane, lanes):
        if (getattr(self, "raven_continuous_window_policy", "off") == "off"
                or lane.q1_block is None or lane.raven_continuous_window_base_width
                or lane.branch in self._pending_raven_q1_blocks):
            return False
        plan = plan_continuous_window(
            lane, lanes, maximum=self.raven_continuous_window_max_tokens,
            q1_next_stage=self.schedule.proposal_stage + 1, stages=self.schedule.stages,
            policy=self.raven_continuous_window_policy)
        if plan is None:
            return False
        graph = self.request.runner.decode_cuda_graph_runner
        if ("core", 0, len(plan.nodes) - 1) not in graph.raven_q1_role_graphs:
            return False
        manager = self.request.branch_manager
        owner = manager._branch_nodes.get(lane.branch)
        required = {("pre", 0), ("post", self.schedule.proposal_stage),
                    *(("core", stage) for stage in range(self.schedule.proposal_stage + 1))}
        map_rows, map_positions, map_slots = [], [], []
        # Early-role slots must still be owned by this root's original q1
        # tree. Do not splice another tree's slots or copy unvalidated mappings.
        for offset, node in enumerate(plan.nodes):
            slots = {(role, stage): slot for role, stage, slot in node.role_kv_slots}
            for role, stage in required:
                cursor = None if owner is None else getattr(owner, role + "_cursors").get(stage)
                if (cursor is None or cursor.seq_len != self.request.prefill_len + lane.index + 1
                        or getattr(cursor, "pending_parent_req_pool_idx", None) is not None
                        or slots.get((role, stage)) not in cursor.owned_kv_slots):
                    self.raven_continuous_window_counts["ownership_skips"] += 1
                    return False
                map_rows.append(cursor.req_pool_idx)
                map_positions.append(self.request.prefill_len + lane.index + offset)
                map_slots.append(slots[(role, stage)])
        cache = getattr(self, "_raven_staircase", None)
        physical = cache.block_views(plan.lanes) if cache is not None else plan.lanes
        if cache is not None:
            cache.before_state_use([item.branch for item in plan.lanes])
        slots = torch.tensor([item.state for item in physical[plan.base_width:]],
                             dtype=torch.long, device=self.request.runner.device)
        old = lane.q1_block
        # A private->ordinary publication can copy only the short live cursor
        # extent. Reinstall the full selected early-role map from immutable,
        # root-owned q1 slots, without GPU readback, allocation or ownership
        # transfer. Do not assume copied future-map entries are initialized.
        _scatter_kv_slots(self.request.runner.req_to_token_pool.req_to_token,
                          map_rows, map_positions, map_slots)
        self.raven_continuous_window_counts["early_map_slots"] += len(map_slots)
        # Existing rows are guaranteed live and monotonic; launch will resume
        # each at its real stage. The independent snapshot is not a q1 restart.
        lane.q1_block = VerifiedQ1Block(
            plan.nodes,
            torch.cat((old.hidden, graph.recurrent_hidden_bank.index_select(0, slots)), dim=0),
            torch.cat((old.injected, graph.recurrent_injected_bank.index_select(0, slots)), dim=0))
        lane.raven_continuous_window_base_width = plan.base_width
        lane.raven_continuous_window_next_index = plan.next_root.index if plan.next_root is not None else None
        # Old bonus belonged to the five-node boundary. The new boundary must
        # use a validated live continuation, not resurrect metadata state IDs.
        lane.q1_block_bonus_nodes = ()
        self.raven_continuous_window_counts["plans"] += 1
        self.raven_continuous_window_counts["added_nodes"] += len(plan.nodes) - plan.base_width
        if self._block_ledger is not None:
            self._block_ledger.mark(lane.branch, width=len(plan.nodes), tokens=[node.token for node in plan.nodes],
                continuous_window={"policy": self.raven_continuous_window_policy,
                    "base_width": plan.base_width, "width": len(plan.nodes),
                    "next_root_index": lane.raven_continuous_window_next_index,
                    "cycle": self.metrics["pipeline_cycles"],
                    "source_stages": [item.stage for item in plan.lanes],
                    "source_branches": [item.branch for item in plan.lanes]})
        return True

    @torch.inference_mode()
    def prelaunch_raven_q1_block(
        self, lane: PipelineLane, lanes: Sequence[PipelineLane],
    ) -> bool:
        """Queue a selected Raven block before its root's final cycle.

        This is deliberately called only after the previous block/branch
        decision has settled.  The root then has exactly one normal pipeline
        cycle left; aligned suffix lanes are parked on the following forward
        while their not-yet-computed stage work is taken over by the block.
        """
        if (
            not self.raven_q1_block
            or not self._q1_block_commit_enabled
            or lane.q1_block is None
            or len(lane.q1_block.nodes) < self.shallow_verify_min_tokens
        ):
            return False
        final_start = self.schedule.stages - self.schedule.step_size
        if lane.stage != final_start:
            # The ordinary path remains lossless; consume_q1_block will use
            # its non-overlapped fallback if this root misses the takeover slot.
            return False
        if lane.branch in self._pending_raven_q1_blocks:
            return True
        if getattr(self, 'ordinary_causal_active', False) and any(
                item.parent_branch == lane.branch and item.stage == lane.stage
                and item.context == lane.context + (item.token,) for item in lanes):
            # These rows will finish in the same ordinary causal batch. Do not
            # park them or create a second target execution of those results.
            return False
        self.prepare_raven_continuous_window(lane, lanes)

        block_width = len(lane.q1_block.nodes) - 1
        graph = self.request.runner.decode_cuda_graph_runner
        if ("core", 0, block_width) not in graph.raven_q1_role_graphs:
            self._q1_block_launch_decisions[lane.branch] = False
            return False
        if not self.authorize_raven_q1_block_consume(lane, lanes):
            return False
        if os.environ.get("LOOPAHEAD_RAVEN_Q1_BLOCK_LATE_TAKEOVER", "0") == "1":
            # Keep the launch decision but let the entire ordinary wavefront
            # run its final-root cycle. Its K-step suffix progress is reused
            # at consume, reducing separately launched TARGET_VERIFY work.
            return False
        self._q1_block_launch_decisions.pop(lane.branch, None)

        started = time.perf_counter()
        if getattr(self, "_raven_staircase", None) is not None:
            lanes = self._raven_staircase.block_views(lanes)
        pending = self.request.launch_raven_q1_block_prefix(
            lane, lane.q1_block, lanes
        )
        self._pending_raven_q1_blocks[lane.branch] = pending
        elapsed = time.perf_counter() - started
        self.q1_block_prefix_calls += 1
        self.q1_block_early_prefix_calls += 1
        self.q1_block_launch_host_seconds += elapsed
        if self._block_ledger is not None:
            self._block_ledger.mark(
                lane.branch,
                status="prefix_launched",
                launch_cycle=self.metrics["pipeline_cycles"],
                launch_kind="post_parent_selection",
                launch_host_ms=elapsed * 1000,
                takeover_root_stage=lane.stage,
                takeover_suffix_rows=block_width,
                takeover_reused_rows=sum(
                    progress > self.request.endpoint_stages[0] + 1
                    for progress in pending.progress
                ),
            )
        return True

    def authorize_raven_q1_block_consume(
        self, lane: PipelineLane, lanes: Sequence[PipelineLane],
    ) -> bool:
        """Apply the same yield and net-cycle gates to every Raven consume path.

        Prefix prelaunch normally decides this earlier. A lane that misses the
        takeover stage reaches block verification through the ordinary
        wavefront instead, so it must not bypass the net-benefit test.
        """
        return authorize_block_consumption(
            lane,
            lanes,
            enabled=self.raven_q1_block and self._q1_block_commit_enabled,
            minimum_width=self.shallow_verify_min_tokens,
            pending_branches=self._pending_raven_q1_blocks,
            decisions=self._q1_block_launch_decisions,
            yield_gate=self._q1_block_yield_gate,
            net_cycle_gate=self._raven_block_net_cycle_gate_allows,
        )

    def prepare_raven_q1_block_tail_candidates(
        self, lane: PipelineLane, lanes: Sequence[PipelineLane],
    ) -> None:
        """Bind the latest staged exact-context successor before block verify.

        The prelaunch pass happens one wavefront cycle earlier, before some
        successors have advanced to a reusable state. Refresh from the live
        lanes immediately before the target block's final readout is consumed.
        """
        pending = self._pending_raven_q1_blocks.get(lane.branch)
        self.prepare_raven_continuous_window(lane, lanes)
        block = lane.q1_block
        cache = getattr(self, "_raven_staircase", None)
        if (cache is not None and getattr(cache, "block_window", False) and block is not None
                and (pending is not None or self._q1_block_launch_decisions.get(lane.branch) is True)):
            window = cache.prepare_block_window(lane, lanes)
            if window is not None and self._block_ledger is not None:
                self._block_ledger.mark(lane.branch, private_block_window=window)
        if (
            pending is None and block is not None
            and os.environ.get("LOOPAHEAD_RAVEN_Q1_BLOCK_LATE_TAKEOVER", "0") == "1"
            and self._q1_block_launch_decisions.get(lane.branch) is True
        ):
            started = time.perf_counter()
            sources = self._raven_staircase.block_views(lanes) if getattr(self, "_raven_staircase", None) is not None else lanes
            pending = self.request.launch_raven_q1_block_prefix(lane, block, sources)
            self._pending_raven_q1_blocks[lane.branch] = pending
            elapsed = time.perf_counter() - started
            self.q1_block_prefix_calls += 1
            self.q1_block_launch_host_seconds += elapsed
            if self._block_ledger is not None:
                self._block_ledger.mark(
                    lane.branch, status="prefix_launched",
                    launch_kind="final_readout_takeover",
                    launch_cycle=self.metrics["pipeline_cycles"],
                    takeover_root_stage=lane.stage,
                    takeover_progress=list(pending.progress),
                    launch_host_ms=elapsed * 1000,
                )
        if getattr(self, "_raven_staircase", None) is not None and pending is not None:
            if getattr(cache, "role_window", False):
                cache.prepare_role_window(lane, pending, lanes)
            # The private staircase keeps these rows at intermediate depths;
            # do not also drain the same successors to final in the old tail.
            pending.continuation_lane = None
            pending.continuation_lanes = ()
            return
        debug_tail = os.environ.get("LOOPAHEAD_RAVEN_Q1_BLOCK_TAIL_DEBUG") == "1"
        if debug_tail:
            logger.warning(
                "raven_block_tail_scan branch=%d pending=%s lanes=%d "
                "lane_index=%d lane_stage=%d block_width=%s",
                lane.branch, pending is not None, len(lanes), lane.index,
                lane.stage, None if block is None else len(block.nodes),
            )
        if os.environ.get("LOOPAHEAD_RAVEN_Q1_BLOCK_TAIL_ADVANCE", "0") != "1":
            return
        if pending is None or block is None:
            return
        suffix = tuple(node.token for node in block.nodes[1:])
        context_prefix = lane.context + suffix
        expected_index = lane.index + len(block.nodes)
        expected_token = block.nodes[-1].prediction
        # Prelaunch bound this one cycle earlier. It is not authoritative:
        # final selection may have pruned it or advanced a better equivalent
        # branch. Always refresh from the *live* wavefront, including on a hit.
        candidates = [item for item in lanes if item.index == expected_index]
        pending.continuation_lane = select_staged_continuation(
            lanes, index=expected_index, token=expected_token,
            context=context_prefix + (expected_token,),
            stages=self.schedule.stages,
        )

        root = pending.continuation_lane
        chain: list[PipelineLane] = []
        if (
            root is not None
            and root.token == expected_token
            and root.index == expected_index
            and root.context == context_prefix + (root.token,)
            and root.stage > 0
            and root.stage < self.schedule.stages
            and root.state is not None
        ):
            chain.append(root)
            parent = root
            while True:
                child_candidates = [
                    item for item in lanes
                    if item.parent_branch == parent.branch
                    and item.index == parent.index + 1
                    and item.context == parent.context + (item.token,)
                    and item.stage > 0
                    and item.stage <= parent.stage
                    and item.stage < self.schedule.stages
                    and item.state is not None
                    and all(item.branch != prior.branch for prior in chain)
                ]
                if not child_candidates:
                    break
                # Choose one speculative path. Only final logits from the
                # preceding row may unlock this child for publication.
                parent = max(child_candidates, key=lambda item: item.stage)
                chain.append(parent)
        budget = getattr(self, "raven_block_tail_max_lanes", 0)
        pending.continuation_lanes = tuple(chain[:budget] if budget else chain)
        pending.preserved_frontier_lane = (
            chain[budget] if budget and len(chain) > budget else None
        )
        if self._block_ledger is not None:
            self._block_ledger.mark(
                lane.branch,
                tail_live_chain_rows=len(chain),
                tail_advance_budget=budget,
                tail_advance_rows=len(pending.continuation_lanes),
                tail_first_stage=None if root is None else root.stage,
                tail_preserved_stage=(
                    chain[budget].stage if budget and len(chain) > budget else None
                ),
            )
        if debug_tail:
            logger.warning(
                "raven_block_tail_scan_result branch=%d expected_index=%d "
                "expected_token=%d root=%s chain=%s candidates=%s rows=%s",
                lane.branch, expected_index, expected_token,
                None if root is None else (
                    root.branch, root.index, root.token, root.stage,
                    root.first_token, len(root.context),
                ),
                [(item.branch, item.index, item.token, item.stage,
                  len(item.context)) for item in chain],
                [(item.branch, item.index, item.token, item.stage, len(item.context))
                 for item in candidates],
                [(item.branch, item.index, item.token, item.stage, len(item.context),
                  item.context[-4:])
                 for item in lanes if item.index >= expected_index - 1
                 and item.index <= expected_index + 1][:12],
            )

    @torch.inference_mode()
    def consume_q1_block(
        self, lane: PipelineLane, root_prediction: int | None = None,
    ) -> tuple[tuple[PrefetchedQ1Node, ...], int, int]:
        """Verify the whole q1 path through the remaining loop iterations."""
        if not self.shallow_verify_consume or lane.q1_block is None:
            raise ValueError("q1 block continuation is not available for this lane")
        block = lane.q1_block
        if self.raven_q1_block:
            lane.q1_block = None
            if len(block.nodes) < self.shallow_verify_min_tokens:
                self.q1_block_skipped_short_path += 1
                if self._block_ledger is not None:
                    self._block_ledger.mark(
                        lane.branch, status="skipped_short",
                        consume_cycle=self.metrics["pipeline_cycles"],
                    )
                return block.nodes, 0, 0
            pending = self._pending_raven_q1_blocks.pop(lane.branch, None)
            launch = self._q1_block_launch_decisions.pop(lane.branch, None)
            if pending is not None:
                # The gate was already passed at post-parent-selection launch.
                launch = True
            elif launch is None:
                launch = self._q1_block_yield_gate.should_launch(len(block.nodes))
            if not launch:
                self.q1_block_skipped_low_yield += 1
                if self._block_ledger is not None:
                    self._block_ledger.mark(
                        lane.branch, status="skipped_gate",
                        consume_cycle=self.metrics["pipeline_cycles"],
                    )
                return block.nodes, 0, 0
            started = time.perf_counter()
            if os.environ.get("LOOPAHEAD_RAVEN_Q1_BLOCK_TAIL_DEBUG") == "1":
                logger.warning(
                    "raven_block_tail_consume branch=%d pending=%s candidate=%s",
                    lane.branch, pending is not None,
                    None if pending is None or pending.continuation_lane is None else (
                        pending.continuation_lane.branch,
                        pending.continuation_lane.index,
                        pending.continuation_lane.token,
                        pending.continuation_lane.stage,
                        len(pending.continuation_lane.context),
                    ),
                )
            if pending is not None and pending.continuation_lane is not None:
                self.raven_block_tail_attempts += 1
            if pending is not None and len(pending.continuation_lanes) > 1:
                self.raven_block_tail_frontier_attempts += 1
            try:
                result = self.request.verify_raven_q1_block(
                    lane, block, pending,
                    root_prediction=root_prediction,
                    commit=self._q1_block_commit_enabled,
                    continuation_reparent=(
                        self._reparent_raven_block_continuation_if_reusable
                    ),
                )
            except NonFiniteQ1Block:
                self._q1_block_yield_gate.observe(len(block.nodes), 0.0)
                self.q1_block_fallbacks += 1
                return block.nodes, 0, 0
            self._q1_block_yield_gate.observe(
                len(block.nodes), result.accepted_count / len(block.nodes)
            )
            self.q1_block_calls += 1
            if pending is not None:
                self.metrics["raven_block_core_group_launches"] = self.metrics.get("raven_block_core_group_launches", 0) + pending.target_core_group_launches
                self.metrics["raven_block_core_group_rows"] = self.metrics.get("raven_block_core_group_rows", 0) + pending.target_core_group_rows
            if result.raven_work is not None:
                core_rows, core_launches, post_rows, slots, batches = result.raven_work
                self.raven_block_target_core_rows += core_rows
                self.raven_block_target_core_launches += core_launches
                self.raven_block_target_post_rows += post_rows
                self.raven_block_cached_kv_slot_reads += slots
                self.raven_block_cached_kv_readback_batches += batches
            if result.raven_refill is not None and self._block_ledger is not None:
                self._block_ledger.mark(lane.branch, refill_catchup=result.raven_refill)
            if result.raven_refill is not None and result.raven_refill.get('terminal_output_only'):
                self.raven_causal_block_counts['terminal_output_calls'] += 1
                self.raven_causal_block_counts['terminal_output_rows'] += result.raven_refill['terminal_rows']
            if pending is not None:
                self.raven_block_merged_tail_calls += pending.merged_tail_calls
                self.raven_block_merged_tail_rows += pending.merged_tail_rows
                self.raven_block_merged_tail_saved_launches += pending.merged_tail_saved_launches
            self.q1_block_tokens += len(block.nodes)
            self.q1_block_accepted += result.accepted_count
            if lane.raven_continuous_window_base_width:
                self.raven_continuous_window_counts["accepted_extra"] += max(
                    0, result.accepted_count - lane.raven_continuous_window_base_width)
            self.q1_block_final_full_accept_calls += (
                result.accepted_count == len(block.nodes)
            )
            if (
                pending is not None
                and pending.continuation_lane is not None
                and pending.continuation_lane.raven_block_tail_prediction is not None
            ):
                self.raven_block_tail_commits += 1
            if pending is not None and pending.overlap_anchor is not None:
                self.raven_block_tail_overlap_attempts += 1
            if pending is not None and pending.continuation_overlap_queued_early:
                self.raven_block_tail_overlap_queued += 1
                self.raven_block_tail_overlap_seconds += (
                    pending.continuation_overlap_seconds
                )
            if pending is not None and pending.continuation_lanes_committed > 1:
                self.raven_block_tail_frontier_commits += 1
                self.raven_block_tail_frontier_stages += (
                    pending.continuation_stages_advanced
                )
            block_elapsed = time.perf_counter() - started
            self.q1_block_seconds += block_elapsed
            if self.raven_q1_block:
                old = self._raven_block_verify_seconds_ema
                self._raven_block_verify_seconds_ema = (
                    block_elapsed if old <= 0.0 else 0.8 * old + 0.2 * block_elapsed
                )
            return (
                block.nodes,
                result.accepted_count if self._q1_block_commit_enabled else 0,
                result.next_token if self._q1_block_commit_enabled else 0,
            )
        started = time.perf_counter()
        pending = self._pending_q1_block_prefix.pop(lane.branch, None)
        if pending is None:
            lane.q1_block = None
            self.q1_block_fallbacks += 1
            if self._block_ledger is not None:
                self._block_ledger.mark(
                    lane.branch, status="fallback", fallback_reason="missing_prefix",
                    consume_cycle=self.metrics["pipeline_cycles"],
                )
            return block.nodes, 0, 0
        self.q1_block_parallel_tail_calls += pending.parallel_tail
        sync_started = time.perf_counter()
        pending.done.synchronize()
        pending.host_wait_seconds += time.perf_counter() - sync_started
        self.q1_block_host_wait_seconds += pending.host_wait_seconds
        if self._block_ledger is not None:
            self._block_ledger.capture_timeline(
                lane.branch, pending,
                host_wait_ms=pending.host_wait_seconds * 1000,
                consume_cycle=self.metrics["pipeline_cycles"],
            )
        if pending.stage3_started is not None:
            bonus_spans = list(pending.bonus_continuation_late_spans)
            if (
                pending.bonus_continuation_started is not None
                and pending.bonus_continuation_done is not None
            ):
                bonus_spans.insert(0, (
                    pending.bonus_continuation_started,
                    pending.bonus_continuation_done,
                ))
            for start, done in bonus_spans:
                duration = start.elapsed_time(done)
                final_start = start.elapsed_time(pending.stage3_started)
                final_end = start.elapsed_time(pending.done)
                self.q1_block_bonus_continuation_overlap_gpu_seconds += max(
                    0.0, min(duration, final_end) - max(0.0, final_start)
                ) / 1000
        if self.q1_block_diagnostics and self.schedule.stages == 4:
            self.request.diagnose_q1_block_stage1_kv(
                lane, pending, self._q1_block_reference_trace.pop(lane.branch, None)
            )
        if (
            pending.stage2_started is None or pending.stage2_done is None
            or pending.stage3_started is None
        ):
            raise RuntimeError("q1 block phase events are incomplete")
        spans = (
            (pending.started, pending.stage1_done,
             pending.stage1_role_started or pending.role_started,
             pending.stage1_role_done or pending.role_done),
            (pending.stage2_started, pending.stage2_done,
             pending.stage2_role_started or pending.role_started,
             pending.stage2_role_done or pending.role_done),
            (pending.stage3_started, pending.done,
             pending.role_started, pending.role_done),
        )
        phase_seconds = []
        same_cycle_overlap_ms = 0.0
        for start_event, done_event, role_start_event, role_done_event in spans:
            elapsed = start_event.elapsed_time(done_event)
            phase_seconds.append(elapsed / 1000)
            if role_start_event is not None and role_done_event is not None:
                role_start = start_event.elapsed_time(role_start_event)
                role_end = start_event.elapsed_time(role_done_event)
                overlap = max(
                    0.0, min(elapsed, role_end) - max(0.0, role_start)
                )
                same_cycle_overlap_ms += overlap
                self.q1_block_overlap_gpu_seconds += overlap / 1000
                self.q1_block_before_role_gpu_seconds += max(
                    0.0, min(elapsed, role_start)
                ) / 1000
                self.q1_block_after_role_gpu_seconds += max(
                    0.0, elapsed - max(0.0, role_end)
                ) / 1000
        two_cycle_overlap_ms = same_cycle_overlap_ms
        if (
            pending.stage1_role_done is not None
            and pending.role_started is not None
            and pending.role_done is not None
        ):
            for start_event, done_event, *_ in spans[:2]:
                elapsed = start_event.elapsed_time(done_event)
                next_start = start_event.elapsed_time(pending.role_started)
                next_end = start_event.elapsed_time(pending.role_done)
                two_cycle_overlap_ms += max(
                    0.0, min(elapsed, next_end) - max(0.0, next_start)
                )
                gap_start = start_event.elapsed_time(pending.stage1_role_done)
                self.q1_block_between_cycles_gpu_seconds += max(
                    0.0, min(elapsed, next_start) - max(0.0, gap_start)
                ) / 1000
        self.q1_block_two_cycle_overlap_gpu_seconds += two_cycle_overlap_ms / 1000
        self.q1_block_stage1_gpu_seconds += phase_seconds[0]
        self.q1_block_stage2_gpu_seconds += phase_seconds[1]
        self.q1_block_stage3_gpu_seconds += phase_seconds[2]
        if pending.final_parent_split:
            if pending.final_parent_started is None or pending.final_parent_done is None:
                raise RuntimeError("split final-q parent events are incomplete")
            self.q1_block_final_parent_gpu_seconds += (
                pending.final_parent_started.elapsed_time(pending.final_parent_done)
                / 1000
            )
            self.q1_block_final_parent_lead_seconds += (
                pending.final_parent_done.elapsed_time(pending.done) / 1000
            )
        self.q1_block_prefix_gpu_seconds += sum(phase_seconds)
        if self.q1_block_diagnostics and pending.reference_stage1_hidden is not None:
            assert pending.block_stage1_hidden is not None
            assert pending.reference_stage1_hidden is not None
            stage1_error = (
                pending.block_stage1_hidden.float()
                - pending.reference_stage1_hidden.float()
            ).abs().max().item()
            if math.isfinite(stage1_error):
                self.q1_block_root_stage1_max_error = max(
                    self.q1_block_root_stage1_max_error, stage1_error
                )
            else:
                self.q1_block_root_stage1_nonfinite += 1
        # Until parity is established, run the final block stage in shadow
        # mode and compare its predictions with the ordinary pipeline as those
        # input tokens reach final. No block result enters the output stream.
        verification_breakdown = {} if self._block_ledger is not None else None
        if not self._q1_block_commit_enabled:
            try:
                verification_started = (
                    time.perf_counter() if self._block_ledger is not None else None
                )
                result = self.request.verify_q1_block(
                    lane, block, pending, commit=False,
                    timing_out=verification_breakdown,
                )
            except NonFiniteQ1Block:
                self._q1_block_yield_gate.observe(len(block.nodes), 0.0)
                if self._q1_block_width_policy is not None:
                    self._q1_block_width_policy.observe(len(block.nodes), 1)
                self.request.discard_q1_block_prefix(pending)
                lane.q1_block = None
                self.q1_block_fallbacks += 1
                if self._block_ledger is not None:
                    self._block_ledger.mark(
                        lane.branch, status="fallback",
                        fallback_reason="nonfinite_shadow",
                        verification_breakdown_ms=verification_breakdown,
                    )
                return block.nodes, 0, 0
            except BaseException:
                self.request.discard_q1_block_prefix(pending)
                raise
            self._log_q1_block_prefix_diagnostic(lane, block, pending, result)
            if self._block_ledger is not None:
                assert verification_started is not None
                self._block_ledger.mark(
                    lane.branch, status="shadow_verified",
                    accepted_count=result.accepted_count,
                    next_token=result.next_token,
                    first_rejected_offset=(
                        result.accepted_count
                        if result.accepted_count < len(block.nodes) else None
                    ),
                    final_decision_ms=(time.perf_counter() - verification_started) * 1000,
                    verification_breakdown_ms=verification_breakdown,
                )
            self._q1_block_yield_gate.observe(
                len(block.nodes), result.accepted_count / len(block.nodes)
            )
            self.q1_block_stage3_probe_calls += 1
            self.q1_block_stage3_probe_tokens += len(block.nodes)
            for offset, prediction in enumerate(result.predictions):
                self._q1_block_reference_predictions.setdefault(
                    lane.index + offset,
                    (block.nodes[offset].token, prediction),
                )
            lane.q1_block = None
            self.q1_block_fallbacks += 1
            self.q1_block_seconds += time.perf_counter() - started
            return block.nodes, 0, 0
        try:
            verification_started = (
                time.perf_counter() if self._block_ledger is not None else None
            )
            result = self.request.verify_q1_block(
                lane, block, pending, timing_out=verification_breakdown
            )
        except NonFiniteQ1Block:
            self._q1_block_yield_gate.observe(len(block.nodes), 0.0)
            if self._q1_block_width_policy is not None:
                self._q1_block_width_policy.observe(len(block.nodes), 1)
            self.request.discard_q1_block_prefix(pending)
            lane.q1_block = None
            self.q1_block_fallbacks += 1
            if self._block_ledger is not None:
                self._block_ledger.mark(
                    lane.branch, status="fallback",
                    fallback_reason="nonfinite_commit",
                    verification_breakdown_ms=verification_breakdown,
                )
            return block.nodes, 0, 0
        if self._block_ledger is not None:
            assert verification_started is not None
            self._block_ledger.mark(
                lane.branch,
                status="verified",
                accepted_count=result.accepted_count,
                next_token=result.next_token,
                first_rejected_offset=(
                    result.accepted_count
                    if result.accepted_count < len(block.nodes) else None
                ),
                full_accept=result.accepted_count == len(block.nodes),
                final_decision_ms=(time.perf_counter() - verification_started) * 1000,
                verification_breakdown_ms=verification_breakdown,
                consume_wall_ms=(time.perf_counter() - started) * 1000,
            )
        self._log_q1_block_prefix_diagnostic(lane, block, pending, result)
        if self._trace_block_commits:
            logger.warning(
                "q1_block_commit_trace index=%d width=%d accepted=%d "
                "next=%d tokens=%s final_predictions=%s",
                lane.index, len(block.nodes), result.accepted_count,
                result.next_token,
                [node.token for node in block.nodes],
                result.predictions,
            )
        self._q1_block_yield_gate.observe(
            len(block.nodes), result.accepted_count / len(block.nodes)
        )
        if self._q1_block_width_policy is not None:
            self._q1_block_width_policy.observe(
                len(block.nodes), result.accepted_count
            )
            original_width = lane.q1_block_original_width or len(block.nodes)
            if original_width > len(block.nodes):
                self.q1_block_adaptive_width_calls += 1
                # q2 verifies width-1 suffix rows; q3 and q4 verify width rows.
                self.q1_block_adaptive_rows_saved += 3 * (
                    original_width - len(block.nodes)
                )
        self.q1_block_calls += 1
        self.q1_block_tokens += len(block.nodes)
        self.q1_block_accepted += result.accepted_count
        self.q1_block_final_full_accept_calls += (
            result.accepted_count == len(block.nodes)
        )
        self.q1_block_seconds += time.perf_counter() - started
        lane.q1_block = None
        return block.nodes, result.accepted_count, result.next_token

    @staticmethod
    def _log_q1_block_prefix_diagnostic(lane, block, pending, result) -> None:
        """Compare q2's accepted block prefix with the authoritative final one.

        This is diagnostic only: q2 is an intermediate recurrent readout and
        cannot authorize pruning final-layer verification. The hypothetical
        row count assumes stages 2 and 3 could skip every node after q2's first
        mismatch.
        """
        suffix_logits = pending.q2_suffix_logits
        root_prediction = pending.q2_root_prediction
        if suffix_logits is None or root_prediction is None or len(block.nodes) < 2:
            return

        tokens = tuple(node.token for node in block.nodes)
        suffix_predictions = suffix_logits.argmax(dim=-1).tolist()
        q2_accepted = 1
        for token_index in range(1, len(tokens)):
            if token_index == 1:
                prediction = root_prediction
            else:
                row = token_index - 2
                if row >= len(suffix_predictions):
                    break
                prediction = int(suffix_predictions[row])
            if prediction != tokens[token_index]:
                break
            q2_accepted += 1

        final_accepted = result.accepted_count
        potential_rows_saved = 2 * max(0, len(tokens) - q2_accepted)
        root_matches_q1 = root_prediction == lane.first_token
        unsafe = final_accepted > q2_accepted
        logger.info(
            "q1 block intermediate-prefix diagnostic block_len=%d "
            "q2_accepted=%d final_accepted=%d potential_downstream_rows_saved=%d "
            "final_exceeds_q2=%s root_q2_matches_q1=%s",
            len(tokens), q2_accepted, final_accepted, potential_rows_saved,
            unsafe, root_matches_q1,
        )

    @torch.inference_mode()
    def materialize_prefetched_q1(self, lane: PipelineLane) -> None:
        """Install a cached q1 node's KV only when its pipeline lane is born."""
        cache = getattr(self, "_raven_staircase", None)
        if cache is not None:
            lane = cache.runtime_views((lane,))[0]
        self._materialize_prefetched_q1_runtime(lane)

    @torch.inference_mode()
    def reuse_q2_sibling(self, lane, parents):
        """Install an exact q2 child from a previously computed q1 sibling.

        No replay and no final authorization. Validate ALL role prefixes
        before changing any state, then transfer each independently-owned slot
        to the new child's cursor. No ancestor owns these off-path slots.
        """
        cache = getattr(self, '_q1_sibling_cache', None)
        repair = (cache is not None and cache.scope == 'repair'
            and lane.q1_repair_dormant and lane.origin_stage == self.schedule.proposal_stage)
        if repair:
            policy = self._ordinary_repair
            if policy.receipts.get(lane.branch) != (lane.index, lane.token, tuple(lane.context)):
                raise RuntimeError('selective sibling consumer lacks its ordinary repair receipt')
        if cache is None or (lane.origin_stage != self.schedule.second_stage
                and not repair
                and not ((cache.suffix or cache.chain)
                         and lane.origin_stage == self.schedule.proposal_stage)):
            return self._reuse_completed_q1(lane) if getattr(self, '_q1_state_reuse', None) is not None else None
        # Logical pruning may set a live root's parent to None. Preserve the
        # physical provenance map for old branches; use parents for new births.
        lookup_span = cache.begin_span('lookup')
        entry = cache.find(lane, {**parents, **self._branch_parents}, self.metrics['pipeline_cycles'])
        cache.end_span(lookup_span)
        if entry is None:
            return self._reuse_completed_q1(lane) if getattr(self, '_q1_state_reuse', None) is not None else None
        if cache.store_only:
            cache.counts['store_only_matches'] += 1
            return None
        manager = self.request.branch_manager
        parent = manager._branch_nodes.get(lane.parent_branch)
        expected = self.request.prefill_len + lane.index
        mapping = self.request.runner.req_to_token_pool.req_to_token
        required = (('pre', 0), *(('core', s) for s in range(self.schedule.step_size)),
                    ('post', self.schedule.proposal_stage))
        if tuple((r, s) for r, s, _ in entry.roles) != required:
            raise RuntimeError('sibling cache role interval differs from q1')
        if parent is None or expected >= mapping.shape[1]:
            cache.counts['prefix_fallbacks'] += 1
            return None
        sources = []
        for role, stage, _ in entry.roles:
            cursor = getattr(parent, role + '_cursors').get(stage)
            if cursor is None or cursor.seq_len != expected or cursor.pending_parent_req_pool_idx is not None:
                cache.counts['prefix_fallbacks'] += 1
                return None
            sources.append(cursor)
        if lane.branch in manager._branch_nodes:
            cache.counts['existing_branch_fallbacks'] += 1
            return None
        graph = self.request.runner.decode_cuda_graph_runner
        install_span = cache.begin_span('install', gpu=mapping.is_cuda)
        slot = self._state_slots.acquire()
        graph.recurrent_hidden_bank[slot].copy_(entry.hidden)
        graph.recurrent_injected_bank[slot].copy_(entry.injected)
        check = os.environ.get('LOOPAHEAD_RAVEN_Q1_SIBLING_CHECK', '0') == '1'
        if check:
            if not (torch.equal(graph.recurrent_hidden_bank[slot], entry.hidden)
                    and torch.equal(graph.recurrent_injected_bank[slot], entry.injected)):
                raise RuntimeError('sibling state transfer changed hidden/injected')
        for (role, stage, physical), source in zip(entry.roles, sources, strict=True):
            cursor = manager.get_or_create_cursors(role, [stage], [lane.branch], [lane.parent_branch])[0]
            if cursor.owned_kv_slots:
                raise RuntimeError('sibling cache destination is not a fresh timeline')
            mapping[cursor.req_pool_idx, :expected].copy_(mapping[source.req_pool_idx, :expected])
            mapping[cursor.req_pool_idx, expected] = physical
            cursor.pending_parent_req_pool_idx = None
            cursor.seq_len = expected + 1
            cursor.owned_kv_slots.append(physical)
            if check:
                if (not torch.equal(mapping[cursor.req_pool_idx, :expected], mapping[source.req_pool_idx, :expected])
                        or int(mapping[cursor.req_pool_idx, expected].item()) != physical):
                    raise RuntimeError('sibling mapping transfer changed prefix or appended slot')
                cache.counts['checked_roles'] += 1
        cache.counts['checked_transfers'] += int(check)
        cache.end_span(install_span)
        cache.counts['install_mapping_bytes'] += len(entry.roles) * (expected + 1) * mapping.element_size()
        cache.counts['install_state_bytes'] += entry.hidden.numel() * entry.hidden.element_size() + entry.injected.numel() * entry.injected.element_size()
        cache.transfer(entry)
        cache.promoted(lane, repair_tail=entry.repair_tail)
        cache.counts['avoided_q1_core_rows'] += self.schedule.step_size
        cache.counts['repair_heads' if repair else
            'q2_heads' if lane.origin_stage == self.schedule.second_stage else 'q1_suffix_nodes'] += 1
        self._branch_parents[lane.branch] = lane.parent_branch
        if repair and getattr(self, '_q1_tree_anchor_mode', 'off') in {'repair', 'repair_early'}:
            # All q1 roles and the complete prefix passed transfer validation.
            # Publish the head's OWN readout, never a parent's prediction or
            # fabricated bonus-input logits. No GPU replay or new readback.
            self._publish_computed_q1(lane.context, lane.index, lane.token, entry.topk,
                source='cached', produced_cycle=self.metrics['pipeline_cycles'],
                prediction=entry.prediction)
            self._q1_anchor_counts['repair_promoted_rows'] += 1
        return PrefetchedQ1Node(lane.token, slot, entry.prediction,
            next(v for r, s, v in entry.roles if r == 'core' and s == 0), entry.topk,
            entry.roles)

    def _completed_q1_roles(self):
        return ((('pre', 0),) if self.request.has_pre_attention else ()) + tuple(
            ('core', s) for s in range(self.schedule.step_size)) + (
            (('post', self.schedule.proposal_stage),) if self.request.has_post_attention else ())

    def _remember_completed_q1(self, lane, state, prediction, *, read_bound,
                               roles=(), source='ordinary'):
        cache = self._q1_state_reuse
        if cache.scope in ('tree_offpath', 'tree_heads', 'tree_roots'):
            return  # Do not copy ordinary/accepted states that already progress.
        if lane.index < 1 or not lane.q1_topk or not lane.context:
            return
        if lane.context[-1] != lane.token:
            raise RuntimeError('q1 state producer input token does not match complete context')
        manager = self.request.branch_manager
        node = manager._branch_nodes.get(lane.branch)
        position = self.request.prefill_len + lane.index
        required = self._completed_q1_roles()
        if node is None:
            cache.counts['producer_missing'] += 1
            return
        selected = dict(((r, s), slot) for r, s, slot in roles)
        cursors = []
        for role, stage in required:
            cursor = getattr(node, role + '_cursors').get(stage)
            if (cursor is None or cursor.seq_len != position + 1
                    or cursor.pending_parent_req_pool_idx is not None
                    or (not selected and not cursor.owned_kv_slots)):
                cache.counts['producer_role_fallbacks'] += 1
                return
            cursors.append(cursor)
        if selected and set(selected) != set(required):
            cache.counts['producer_role_fallbacks'] += 1
            return
        physical = tuple((r, s, selected[(r, s)] if selected else cursor.owned_kv_slots[-1])
            for (r, s), cursor in zip(required, cursors, strict=True))
        previous = cache.entries.get(tuple(lane.context))
        if previous is not None and previous.roles == physical and previous.read_bound == read_bound:
            cache.counts['duplicate_publications'] += 1
            return
        graph = self.request.runner.decode_cuda_graph_runner
        from .q1_state_reuse import CompletedQ1State
        cache.add(CompletedQ1State(tuple(lane.context), lane.index, position,
            int(prediction), tuple(lane.q1_topk), graph.recurrent_hidden_bank[state].clone(),
            None if graph.recurrent_injected_bank is None else graph.recurrent_injected_bank[state].clone(), physical,
            self.metrics['pipeline_cycles'] + (source == 'ordinary'), int(read_bound), source))

    def _reuse_completed_q1(self, lane):
        cache = self._q1_state_reuse
        consumers = getattr(self, '_q1_state_consumers', 'all')
        if consumers != 'all':
            from .ouro_final_critical import state_consumer_allowed
            if not state_consumer_allowed(lane, policy=consumers,
                    committed_index=getattr(self, '_tree_committed_length', None),
                    committed_context=getattr(self, '_tree_committed_context', ()),
                    second_stage=getattr(self.schedule, 'second_stage', None)):
                cache.counts['consumer_scope_skips'] += 1
                return None
        position = self.request.prefill_len + lane.index
        policy = getattr(self.request, 'q1_final_prefix_policy', None)
        bound = 0 if policy is None else policy.read_bound(lane, input_position=position)
        entry = cache.find(lane, position=position, cycle=self.metrics['pipeline_cycles'], read_bound=bound)
        if entry is None:
            return None
        manager = self.request.branch_manager
        parent = manager._branch_nodes.get(lane.parent_branch)
        required = self._completed_q1_roles()
        if tuple((r, s) for r, s, _ in entry.roles) != required:
            raise RuntimeError('q1 state reuse producer roles differ from current schedule')
        if parent is None or lane.branch in manager._branch_nodes:
            cache.counts['consumer_branch_fallbacks'] += 1
            return None
        sources = []
        for role, stage in required:
            cursor = getattr(parent, role + '_cursors').get(stage)
            if (cursor is None or cursor.seq_len != position
                    or cursor.pending_parent_req_pool_idx is not None):
                cache.counts['consumer_prefix_fallbacks'] += 1
                return None
            sources.append(cursor)
        mapping = self.request.runner.req_to_token_pool.req_to_token
        if position >= mapping.shape[1]:
            cache.counts['consumer_prefix_fallbacks'] += 1
            return None
        # Every CPU identity/cursor check precedes state/ownership mutation.
        graph = self.request.runner.decode_cuda_graph_runner
        if (graph.recurrent_injected_bank is None) != (entry.injected is None):
            raise RuntimeError('q1 state reuse separate-hidden policy changed')
        slot = self._state_slots.acquire()
        graph.recurrent_hidden_bank[slot].copy_(entry.hidden)
        if entry.injected is not None:
            graph.recurrent_injected_bank[slot].copy_(entry.injected)
        cache.installed(entry, lane, steps=self.schedule.step_size)
        for (role, stage, physical), source in zip(entry.roles, sources, strict=True):
            cursor = manager.get_or_create_cursors(role, [stage], [lane.branch], [lane.parent_branch])[0]
            if cursor.owned_kv_slots:
                raise RuntimeError('q1 state reuse destination is not a fresh timeline')
            mapping[cursor.req_pool_idx, :position].copy_(mapping[source.req_pool_idx, :position])
            mapping[cursor.req_pool_idx, position] = physical
            cursor.pending_parent_req_pool_idx = None
            cursor.seq_len = position + 1
            cursor.owned_kv_slots.append(physical)
        self._branch_parents[lane.branch] = lane.parent_branch
        cache.counts['install_mapping_bytes'] += len(required) * (position + 1) * mapping.element_size()
        if (os.environ.get('LOOPAHEAD_RAVEN_Q1_STATE_CHECK', '0') == '1'
                or os.environ.get('LOOPAHEAD_OURO_Q1_STATE_CHECK', '0') == '1'):
            # Diagnostic only: no hot-path synchronizations in measured arms.
            if not (torch.equal(graph.recurrent_hidden_bank[slot], entry.hidden)
                    and (entry.injected is None or torch.equal(graph.recurrent_injected_bank[slot], entry.injected))):
                raise RuntimeError('q1 state reuse changed endpoint hidden/injected')
            target = manager._branch_nodes[lane.branch]
            for (role, stage, physical), source in zip(entry.roles, sources, strict=True):
                cursor = getattr(target, role + '_cursors')[stage]
                if (not torch.equal(mapping[cursor.req_pool_idx, :position], mapping[source.req_pool_idx, :position])
                        or int(mapping[cursor.req_pool_idx, position].item()) != physical):
                    raise RuntimeError('q1 state reuse changed role KV prefix/input slot')
                cache.counts['checked_roles'] += 1
            cache.counts['checked_state_transfers'] += 1
        return PrefetchedQ1Node(lane.token, slot, entry.prediction,
            next(v for r, s, v in entry.roles if r == 'core' and s == 0), entry.topk,
            entry.roles, q1_read_bound=entry.read_bound)

    def _materialize_prefetched_q1_runtime(self, lane: PipelineLane) -> None:
        cached = lane.prefetched_q1
        if cached is None or lane.parent_branch is None:
            raise ValueError("cached q1 successor needs a parent branch")
        manager = self.request.branch_manager
        mapping = self.request.runner.req_to_token_pool.req_to_token
        if cached.role_kv_slots:
            for role, stage, slot in cached.role_kv_slots:
                parent_cursor = manager.get_or_create_cursors(
                    role, [stage], [lane.parent_branch], [None]
                )[0]
                cursor = manager.get_or_create_cursors(
                    role, [stage], [lane.branch], [lane.parent_branch]
                )[0]
                prefix = parent_cursor.seq_len
                expected_prefix = self.request.prefill_len + lane.index
                if prefix != expected_prefix:
                    raise RuntimeError(
                        "cached Raven q1 node has an unexpected parent prefix "
                        f"(role={role}-{stage}, parent_seq_len={prefix}, "
                        f"expected={expected_prefix}, lane_index={lane.index}, "
                        f"branch={lane.branch}, parent_branch={lane.parent_branch})"
                    )
                if prefix >= mapping.shape[1]:
                    raise ValueError("cached Raven q1 node exceeds request mapping capacity")
                mapping[cursor.req_pool_idx, :prefix].copy_(
                    mapping[parent_cursor.req_pool_idx, :prefix]
                )
                mapping[cursor.req_pool_idx, prefix] = slot
                cursor.pending_parent_req_pool_idx = None
                cursor.seq_len = prefix + 1
        else:
            parent_cursor = manager.get_or_create_cursors(
                "core", [0], [lane.parent_branch], [None]
            )[0]
            prefix = parent_cursor.seq_len
            if prefix != self.request.prefill_len + lane.index:
                raise RuntimeError('cached Ouro q1 node has an unexpected parent prefix')
            if prefix >= mapping.shape[1]:
                raise ValueError('cached Ouro q1 node exceeds request mapping capacity')
            if parent_cursor.pending_parent_req_pool_idx is not None:
                raise RuntimeError('cached Ouro q1 parent prefix is not materialized')
            cursor = manager.get_or_create_cursors(
                "core", [0], [lane.branch], [lane.parent_branch]
            )[0]
            mapping[cursor.req_pool_idx, :prefix].copy_(
                mapping[parent_cursor.req_pool_idx, :prefix]
            )
            mapping[cursor.req_pool_idx, prefix] = cached.kv_slot
            cursor.pending_parent_req_pool_idx = None
            cursor.seq_len = prefix + 1

    @torch.inference_mode()
    def materialize_prefetched_q2(self, lane: PipelineLane) -> None:
        """Install a future q2 node's KV when its q1 child branch is born."""
        cached = lane.prefetched_q2
        if cached is None or lane.parent_branch is None:
            raise ValueError("cached q2 successor needs a parent branch")
        manager = self.request.branch_manager
        parent_cursor = manager.get_or_create_cursors(
            "core", [1], [lane.parent_branch], [None]
        )[0]
        cursor = manager.get_or_create_cursors(
            "core", [1], [lane.branch], [lane.parent_branch]
        )[0]
        mapping = self.request.runner.req_to_token_pool.req_to_token
        prefix = parent_cursor.seq_len
        mapping[cursor.req_pool_idx, :prefix].copy_(
            mapping[parent_cursor.req_pool_idx, :prefix]
        )
        mapping[cursor.req_pool_idx, prefix] = cached.kv_slot
        cursor.pending_parent_req_pool_idx = None
        cursor.seq_len = prefix + 1

    def record_committed_final(self, lane: PipelineLane, token: int) -> None:
        """Teach LOOPAHEAD only the final outputs the pipeline actually committed."""
        if getattr(self.request, 'q1_final_prefix_policy', None) is not None:
            self.request.publish_q1_final_prefix(lane, token)
        native = getattr(self, '_native_q1_wavefront', None)
        if native is not None:
            native.committed(lane)
        critical = getattr(self, '_ouro_final_critical', None)
        if critical is not None:
            critical.committed(lane, cycle=self.metrics['pipeline_cycles'])
        sibling_cache = getattr(self, '_q1_sibling_cache', None)
        repair = getattr(self, '_ordinary_repair', None)
        repair_coverage = getattr(self, '_repair_coverage', None)
        if repair_coverage is not None:
            repair_coverage.committed(lane, int(token), cycle=self.metrics['pipeline_cycles'],
                q2=repair.q2_tokens.get(lane.branch) if repair is not None else None)
        if sibling_cache is not None:
            sibling_cache.committed(lane)
        if getattr(self, '_q1_state_reuse', None) is not None:
            self._q1_state_reuse.committed(lane, token)
        if repair is not None:
            repair.committed(lane, int(token), cycle=self.metrics['pipeline_cycles'])
        conflict = getattr(self, '_ordinary_conflict', None)
        if conflict is not None:
            conflict.settle(lane, int(token), cycle=self.metrics['pipeline_cycles'])
        sibling_audit = getattr(self, '_q1_sibling_audit', None)
        if sibling_audit is not None:
            sibling_audit.observe(lane, 'final', int(token),
                cycle=self.metrics['pipeline_cycles'], parents=self._branch_parents)
        self._tree_committed_length = lane.index + 1
        self._tree_committed_context = lane.context + (int(token),)
        ledger = getattr(self, '_tree_survival', None)
        if ledger is not None:
            ledger.committed(lane, token)
        repair_ledger = getattr(self, '_repair_anchor_survival', None)
        if repair_ledger is not None:
            repair_ledger.committed(lane, token)
        frontier = getattr(self, '_q1_frontier', None)
        if frontier is not None:
            frontier.committed(lane, token, cycle=self.metrics['pipeline_cycles'])
        continuous = getattr(self, '_continuous_coverage', None)
        if continuous is not None:
            continuous.committed(lane, token, self.metrics['pipeline_cycles'])
        cycle_sizes = getattr(self, '_committed_cycle_sizes', None)
        if cycle_sizes is not None:
            cycle = self.metrics['pipeline_cycles']
            cycle_sizes[cycle] = cycle_sizes.get(cycle, 0) + 1
            if lane.first_token is not None:
                self._committed_q1_compared += 1
                self._committed_q1_matched += lane.first_token == token
        if self.ordinary_patch_batches or self.ordinary_coalesced_passes:
            self._ordinary_patch_committed_parent = (
                lane.branch, lane.index + 1, int(token), lane.context + (int(token),))
        if self._ordinary_wait_audit is not None:
            self._ordinary_wait_audit.committed(lane, self.metrics['pipeline_cycles'],
                getattr(self.request,'ordinary_core_graph_launches',None))
        watch = getattr(self, "_raven_refill_watch", None)
        if watch is not None:
            watch.committed(lane, token, self.metrics["pipeline_cycles"])
        expected = self._q1_block_reference_predictions.pop(lane.index, None)
        if expected is not None and expected[0] == lane.token:
            self.q1_block_stage3_compared += 1
            if expected[1] == token:
                self.q1_block_stage3_token_matches += 1
            else:
                self.q1_block_stage3_token_mismatches += 1
        if self.draft_q1_graph_prefetch:
            self.decisions.automaton.observe_verified(lane.context, token)
        if self.draft_q1_tree:
            early_topk = lane.q1_topk
            if getattr(self, "draft_ordinary_q2_topk", False):
                early_topk = merge_q1_deeper_topk(early_topk, lane.q2_topk, self.tree_max_breadth,
                    policy=getattr(self, "draft_deeper_topk_policy", "augment"))
            topk = (
                merge_q1_target_topk(
                    early_topk, lane.final_topk, self.tree_max_breadth
                )
                if self.draft_q1_tree_target_logits else early_topk
            )
            if (
                self.draft_q1_tree_target_logits
                and self.tree_memory.online_updates
                and self.tree_memory.promote_topk
                and topk
            ):
                if not lane.q1_topk:
                    self.q1_tree_target_only_promotions += 1
                if topk != tuple(lane.q1_topk[: self.tree_max_breadth]):
                    self.q1_tree_target_changed_rows += 1
            self.tree_memory.commit(
                lane.context, topk, token, cycle=self.metrics["pipeline_cycles"]
            )
            tail_index = getattr(self, '_tail_candidate_index', None)
            if tail_index is not None and self.tree_memory.online_updates:
                started = time.perf_counter()
                tail_index.append(int(token), context=lane.context)
                self._q1_tree_coverage['tail_source_update_seconds'] += time.perf_counter() - started

    def _flush_deferred_retention(
        self, current_lanes: Sequence[PipelineLane] = (),
        pending_tree: PendingQ1TreeVerification | None = None,
    ) -> None:
        """Apply previously deferred KV branch retention once and clear the record.

        Called inside forward() before pipeline.py mutates the retained lane
        objects. It does not decide which lanes survive; that list was supplied
        by the previous cycle's retain_branches() call. A staged Raven q1 tree
        still owns temporary descendant rows until finish_q1_tree() transfers
        their KV, so include those branches in this transient frontier.
        """
        lanes = self._deferred_lanes
        if lanes is None:
            return
        self._deferred_lanes = None
        # A speculative lane may be born and execute its first q1 pass in this
        # forward call (the block-bonus successor is one such lane). The prior
        # frontier did not know about it, so retaining only that frontier would
        # reclaim its freshly written KV before final selection can promote it.
        old_branches = {lane.branch for lane in lanes}
        new_lanes = tuple(
            lane for lane in current_lanes if lane.branch not in old_branches
        )
        shadow_lanes = tuple(
            PipelineLane(
                stage=0, index=0, token=0,
                branch=pending.shadow_branch,
                parent_branch=pending.parent_branch,
            )
            for pending in self._pending_q1_block_prefix.values()
        ) + tuple(
            PipelineLane(
                stage=0, index=0, token=0,
                branch=shadow_branch,
                parent_branch=self.request.branch_manager._branch_nodes[
                    shadow_branch
                ].parent.branch_id,
            )
            for pending in getattr(self, "_pending_raven_q1_blocks", {}).values()
            for shadow_branch in pending.shadow_branches
        )
        tree_lanes: tuple[PipelineLane, ...] = ()
        if pending_tree is not None and pending_tree.reference_mode:
            branch_ids = pending_tree.reference_branch_ids or {}
            parent_ids = pending_tree.reference_parent_ids or {}
            tree_lanes = tuple(
                PipelineLane(
                    stage=0, index=0, token=0,
                    branch=branch, parent_branch=parent_ids[node],
                )
                for node, branch in branch_ids.items()
                if node != 0
            )
        private_holds = self._raven_staircase.holds() if getattr(self, "_raven_staircase", None) else ()
        bonus_holds = self._bonus_holds()
        self.request.retain_branches((*lanes, *new_lanes, *shadow_lanes, *tree_lanes, *private_holds, *bonus_holds))

    def finish_without_pipeline(self) -> None:
        """Close prefill's root branch when generation stops after the first token."""
        self.request.finish_without_pipeline()

    def _prepare_cycle(self, lanes: Sequence[PipelineLane], *, begin: bool = True) -> _CyclePlan:
        """Prepare one cycle without running the model or mutating lane fields.

        lanes is the ordered list of live token replicas. Keep each existing
        lane's state-bank slot and reserve a slot for each new lane. Reset CPU
        staging counters, then select pre rows and post readouts by core depth.
        Return all role inputs together so each call uses the same lane mapping.
        """
        if begin:
            self.request.begin_decode_cycle()

        schedule = self.schedule
        start_stages = [lane.stage for lane in lanes]
        end_stages = [stage + schedule.step_size - 1 for stage in start_stages]

        return _CyclePlan(
            start_stages=start_stages,
            end_stages=end_stages,
            token_ids=[lane.token for lane in lanes],
            branch_ids=[lane.branch for lane in lanes],
            parent_branch_ids=[lane.parent_branch for lane in lanes],
            state_slots=[
                (lane.state if lane.state is not None else self._state_slots.acquire())
                for lane in lanes
            ],
            pre_rows=[row for row, lane in enumerate(lanes) if lane.stage == 0],
            endpoints={
                # row identifies a lane in this batch; end_stage is its last
                # core iteration. Only the latter indexes the readout schedule.
                row: self.endpoint_kind[end_stage]
                for row, end_stage in enumerate(end_stages)
                if end_stage in self.endpoint_kind
            },
        )

    def _resume_unlaunched_q1_root(self, lane, active_lanes, cycle, *, ordered_lanes):
        """Reserve only the root, then restore caller order for result delivery.

        The root is absent from the prepared ordinary cycle, but may precede
        its other rows in the caller's lane list. Appending its state without
        remapping every role would hand its hidden/readout to another token.
        Cached/suspended caller rows are excluded, not reordered or reserved.
        """
        extra = self._prepare_cycle([lane], begin=cycle is None)
        if cycle is None:
            cycle = extra
        else:
            offset = len(active_lanes)
            for name in ('start_stages', 'end_stages', 'token_ids', 'branch_ids',
                         'parent_branch_ids', 'state_slots'):
                getattr(cycle, name).extend(getattr(extra, name))
            cycle.pre_rows.extend(offset + row for row in extra.pre_rows)
            cycle.endpoints.update({offset + row: kind for row, kind in extra.endpoints.items()})
        active_lanes.append(lane)
        by_id = {id(item): row for row, item in enumerate(active_lanes)}
        ordered_rows = [by_id[id(item)] for item in ordered_lanes if id(item) in by_id]
        if (len(by_id) != len(active_lanes) or len(ordered_rows) != len(active_lanes)
                or len(set(ordered_rows)) != len(active_lanes)):
            raise RuntimeError('cost fallback ordinary rows differ from caller lanes')
        if ordered_rows != list(range(len(active_lanes))):
            cycle, _ = LoopAheadExecutor._compact_cycle(cycle, ordered_rows)
            active_lanes[:] = [active_lanes[row] for row in ordered_rows]
        lane.pending_q1_tree_max_accept = 0
        self.q1_tree_reused_rows -= 1
        return cycle

    @staticmethod
    def _compact_cycle(
        cycle: _CyclePlan, original_rows: Sequence[int],
    ) -> tuple[_CyclePlan, dict[int, int]]:
        """Select a stable subset of lane rows and remap cycle row indexes."""
        remap = {original: compact for compact, original in enumerate(original_rows)}
        compact = _CyclePlan(
            start_stages=[cycle.start_stages[row] for row in original_rows],
            end_stages=[cycle.end_stages[row] for row in original_rows],
            token_ids=[cycle.token_ids[row] for row in original_rows],
            branch_ids=[cycle.branch_ids[row] for row in original_rows],
            parent_branch_ids=[cycle.parent_branch_ids[row] for row in original_rows],
            state_slots=[cycle.state_slots[row] for row in original_rows],
            pre_rows=[remap[row] for row in cycle.pre_rows if row in remap],
            endpoints={
                remap[row]: kind for row, kind in cycle.endpoints.items()
                if row in remap
            },
        )
        return compact, remap

    def _make_pipeline_result(
        self,
        lane: PipelineLane,
        state_slot: int,
        endpoint_kind: _EndpointKind | None,
        decision: list[int] | None,
        proposal_state: torch.Tensor | None,
    ) -> PipelineResult:
        """Combine a lane's bank slot with its optional readout decision.

        endpoint_kind is q1/q2/final or None between readouts. decision is the
        policy's CPU integer row: greedy returns [token]; sampling returns a
        five-field decision interpreted by that policy. proposal_state is a
        CUDA probability vector [vocab_size] for sampling, otherwise None.
        Return one PipelineResult and update final-verification counters here.
        """
        if endpoint_kind is None:
            # No post pass ran for this lane. The scheduler uses state only;
            # prediction=0 is a placeholder, not a prediction of token ID zero.
            return PipelineResult(state=state_slot, prediction=0)

        outcome = self.decisions.resolve(
            lane,
            endpoint_kind,
            decision,
            proposal_state,
            self.schedule,
        )

        if endpoint_kind == 'q1' and getattr(self, '_q1_state_reuse', None) is not None:
            policy = getattr(self.request, 'q1_final_prefix_policy', None)
            position = self.request.prefill_len + lane.index
            bound = 0 if policy is None else policy.read_bound(lane, input_position=position)
            self._remember_completed_q1(lane, state_slot, outcome.prediction, read_bound=bound)

        if endpoint_kind == "final":
            if getattr(self, '_q1_tree_native_tail_steps', 0):
                self._native_tail_final_edges[lane.branch] = (lane.index, tuple(lane.context), outcome.prediction)
            parent_gate = getattr(self, "_q1_tree_parent_gate", None)
            if parent_gate is not None and lane.first_token is not None:
                parent_gate.observe(not outcome.first_rejected)
            self.metrics["verified_proposals"] += 1
            second_verified = (
                outcome.first_rejected and lane.second_token is not None
            )
            self.metrics["first_rejections"] += outcome.first_rejected
            self.metrics["second_verifications"] += second_verified
            self.metrics["second_acceptances"] += (
                second_verified
                and outcome.accepted_stage == self.schedule.second_stage
            )
            self.metrics["second_rejections"] += (
                second_verified and outcome.second_rejected
            )

        return PipelineResult(
            state=state_slot,
            prediction=outcome.prediction,
            proposed=outcome.proposed,
            proposal_state=outcome.proposal_state,
            accepted_stage=outcome.accepted_stage,
            proposal_action=outcome.proposal_action,
        )

    @torch.inference_mode()
    def forward(
        self, lanes: Sequence[PipelineLane],
    ) -> Sequence[PipelineResult]:
        if getattr(self, '_q1_tree_native_tail_steps', 0):
            self._native_tail_final_edges = {}
        if getattr(self, '_ordinary_profile_dir', '') and self._ordinary_profiler is None:
            self._ordinary_profiler = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
            self._ordinary_profiler.start()
        ordinary_two = getattr(self, "_ordinary_two", None)
        sibling_cache = getattr(self, '_q1_sibling_cache', None)
        if sibling_cache is not None:
            sibling_cache.expire(self.metrics['pipeline_cycles'])
            if not lanes:
                sibling_cache.close()
        repair_coverage = getattr(self, '_repair_coverage', None)
        if repair_coverage is not None:
            repair_coverage.retain(lanes)
        if ordinary_two is not None:
            cached_results = ordinary_two.consume(lanes)
            if cached_results is not None:
                return cached_results
        cache = getattr(self, "_raven_staircase", None)
        if cache is None:
            return self._forward_runtime(lanes)
        if getattr(cache, "async_k", False) and self.q1_block_diagnostics:
            # Synchronous numerical probes read banks BEFORE recurrent(); they
            # are consumers too. Diagnostics intentionally give up overlap.
            cache.before_state_use(tuple(lane.branch for lane in lanes))
        runtime = cache.runtime_views(lanes)
        self._late_q2_runtime_pairs = tuple(zip(lanes, runtime, strict=True))
        try:
            results = self._forward_runtime(runtime)
        finally:
            self._late_q2_runtime_pairs = ()
        cache.finish_runtime(lanes, runtime, results)
        return results

    def _service_late_q2(self):
        callback = getattr(self, "_late_q2_callback", None)
        if callback is not None:
            callback()
            for logical, runtime in getattr(self, "_late_q2_runtime_pairs", ()):
                runtime.second_token = logical.second_token

    def record_ordinary_selected_root(self, selected, final_ready):
        if self._ordinary_wait_audit is not None:
            self._ordinary_wait_audit.selected(selected, self.metrics['pipeline_cycles'], final_ready)

    def _valid_ouro_final_successor(self, lane, parent, final_ready):
        if (lane.state is None or lane.stage < self.schedule.step_size
                or lane.stage % self.schedule.step_size or lane.prefetched_q1 is not None
                or lane.pending_q1_tree_max_accept or lane.q1_repair_parked
                or lane.parent_branch != parent.branch):
            return False
        manager = self.request.branch_manager
        node = manager._branch_nodes.get(lane.branch)
        if node is None or self._branch_parents.get(lane.branch) != parent.branch:
            return False
        completed = self.schedule.stages if final_ready else lane.stage
        position = self.request.prefill_len + lane.index
        for stage in range(completed):
            cursor = node.core_cursors.get(stage)
            if (cursor is None or cursor.seq_len != position + 1
                    or cursor.pending_parent_req_pool_idx is not None):
                return False
        return True

    def select_critical_final_successor(self, parent, result, selected, rows, final_ready):
        critical = getattr(self, '_ouro_final_critical', None)
        if critical is None:
            return selected
        return critical.choose(parent, result.prediction, selected, rows,
            final_ready, self._valid_ouro_final_successor)

    def record_critical_final_successor(self, parent, result, selected, rows, final_ready):
        critical = getattr(self, '_ouro_final_critical', None)
        if critical is not None:
            critical.selected(parent, result, selected, rows, final_ready=final_ready,
                cycle=self.metrics['pipeline_cycles'], cache=getattr(self, '_q1_state_reuse', None))

    def _patch_ordinary_cohort(self, lanes, cycle):
        if (not getattr(self, 'ordinary_patch_batches', 0)
                or not self.ordinary_causal_active or self._pending_raven_q1_blocks):
            return
        plan = ordinary_patch_plan(lanes, stages=self.schedule.stages,
            step_size=self.schedule.step_size, proposal_stage=self.schedule.proposal_stage,
            endpoints=self.schedule.endpoint_stages, batches=self.ordinary_patch_batches,
            maximum_rows=min(self.ordinary_patch_rows, self.schedule.max_rows),
            window=self.ordinary_patch_window, policy=self.ordinary_patch_policy,
            committed_parent=getattr(self, '_ordinary_patch_committed_parent', None))
        if not plan:
            return
        started = time.perf_counter()
        row_by_branch = {row.branch: i for i, row in enumerate(lanes)}
        by_branch = {row.branch: row for row in lanes}
        patched = set()
        groups = getattr(self.request.runner.decode_cuda_graph_runner, 'raven_ordinary_patch_graphs', {}) if (
            getattr(self, '_ordinary_patch_fused', False) and getattr(self.request, 'runner', None) is not None) else {}
        position = 0
        while position < len(plan):
            rows, stage = plan[position]
            count = 1
            # Fixed row set + consecutive roles. Readouts are excluded by the
            # planner; use the same native gather/scatter at EVERY core step.
            if isinstance(stage, int):
                for later_rows, later_stage in plan[position+1:]:
                    if (tuple(row.branch for row in later_rows) != tuple(row.branch for row in rows)
                            or later_stage != stage + count*self.schedule.step_size):
                        break
                    count += 1
            steps = count*self.schedule.step_size
            available = [size for size, graph in groups.items() if size <= steps
                         and size % self.schedule.step_size == 0 and len(rows) in graph.shapes]
            if available:
                steps = max(available)
                count = steps // self.schedule.step_size
                grouped = groups[steps]
            else:
                count, steps, grouped = 1, self.schedule.step_size, None
            if not ordinary_patch_kv_ready(rows, stage, self.request.branch_manager,
                    step_size=steps, prefill_len=self.request.prefill_len,
                    committed_parent=getattr(self, '_ordinary_patch_committed_parent', None)):
                self.ordinary_patch_counts['kv_skips'] += 1
                break
            sources = [stage] * len(rows) if isinstance(stage, int) else list(stage)
            if any(row.stage != source for row,source in zip(rows,sources,strict=True)):
                raise RuntimeError('ordinary patch progress changed after planning')
            args = (sources, [row.token for row in rows], [row.branch for row in rows],
                    [row.parent_branch for row in rows], [row.state for row in rows])
            if grouped is not None:
                grouped.execute(self.request, *args)
                self.request.ordinary_core_graph_launches += 1
                self.request.ordinary_core_model_batches = getattr(self.request, 'ordinary_core_model_batches', 0) + steps
                self.request.ordinary_core_fused_cycles += 1
            else:
                self.request.recurrent_cycle(*args, steps)
            self.ordinary_patch_counts['batches'] += count
            work = len(rows) * steps
            self.ordinary_patch_counts['core_rows'] += work
            self.ordinary_patch_counts['core_launches'] += 1 if grouped is not None else steps
            self.metrics['recurrent_rows'] += work
            audit = getattr(self, '_ordinary_wait_audit', None)
            if audit is not None:
                audit.patched(rows, steps)
            for row in rows:
                patched.add(row.branch)
                row.stage += steps
                parent = by_branch.get(row.parent_branch)
                self.ordinary_patch_counts['aligned_rows'] += bool(parent is not None
                    and equal_stage_edge(parent, row, self.schedule.proposal_stage))
                i = row_by_branch[row.branch]
                cycle.start_stages[i] = row.stage
                cycle.end_stages[i] = row.stage + self.schedule.step_size - 1
                cycle.endpoints.pop(i, None)
                if cycle.end_stages[i] in self.endpoint_kind:
                    cycle.endpoints[i] = self.endpoint_kind[cycle.end_stages[i]]
            position += count
        self.ordinary_patch_counts['joined_final_rows'] += sum(
            cycle.endpoints.get(row_by_branch[branch]) == 'final' for branch in patched)
        self.ordinary_patch_counts['host_seconds'] += time.perf_counter() - started

    def _coalesced_ordinary_core(self, lanes, cycle):
        """Run the mandatory wide pass, then amortize catch-up on ready rows.

        Row stage is adjusted by EXTRA steps only: pipeline.py still adds its
        normal K after consuming this call. Last computed readout/state stays
        in its own slot. Endpoint rows are NEVER advanced again before post.
        """
        started = time.perf_counter()
        step = self.schedule.step_size
        progress = list(cycle.start_stages)
        completed, extra = set(), [0]*len(lanes)
        group = tuple(range(len(lanes)))
        receipt = self._ordinary_patch_committed_parent
        roots = [i for i,row in enumerate(lanes) if
                 (row.parent_branch,row.index,row.token,row.context) == receipt]
        root = roots[0] if len(roots) == 1 else None
        batch = None
        for pass_i in range(1+self.ordinary_coalesced_passes):
            if pass_i:
                if root is None or root in completed:
                    self.ordinary_coalesced_counts['root_stops'] += 1
                    break
                group = coalesced_ready_rows(lanes, progress, completed,
                    manager=self.request.branch_manager, step_size=step,
                    prefill_len=self.request.prefill_len,
                    proposal_stage=self.schedule.proposal_stage, committed_parent=receipt)
                if root not in group or len(group) < self.ordinary_coalesced_min_rows:
                    self.ordinary_coalesced_counts['width_stops'] += 1
                    break
            batch = self.request.recurrent_cycle(
                [progress[i] for i in group], [cycle.token_ids[i] for i in group],
                [cycle.branch_ids[i] for i in group], [cycle.parent_branch_ids[i] for i in group],
                [cycle.state_slots[i] for i in group], step)
            self.ordinary_coalesced_counts['core_batches'] += step
            for i in group:
                progress[i] += step
                if progress[i]-1 in self.endpoint_kind:
                    completed.add(i)
                if pass_i:
                    extra[i] += step
            if pass_i:
                self.ordinary_coalesced_counts['extra_passes'] += 1
                self.ordinary_coalesced_counts['extra_core_rows'] += len(group)*step
                self.metrics['recurrent_rows'] += len(group)*step
                if self._ordinary_wait_audit is not None:
                    self._ordinary_wait_audit.patched([lanes[i] for i in group],step)
        for i,row in enumerate(lanes):
            row.stage += extra[i]
            cycle.start_stages[i] = progress[i]-step
            cycle.end_stages[i] = progress[i]-1
        cycle.endpoints = {i:self.endpoint_kind[point] for i,point in enumerate(cycle.end_stages)
                           if point in self.endpoint_kind}
        self.ordinary_coalesced_counts['endpoint_rows'] += len(cycle.endpoints)
        self.ordinary_coalesced_counts['host_seconds'] += time.perf_counter()-started
        return batch

    @torch.inference_mode()
    def forward_late_q2_births(self, lanes):
        """Same-cycle q1 for late q2 alternatives; never another pipeline cycle."""
        if not lanes:
            return ()
        policy = self._late_q2_decisions
        if policy is None or policy is self.decisions:
            raise RuntimeError("late q2 birth has no independent decision readback")
        if any(lane.stage != 0 or lane.state is not None for lane in lanes):
            raise RuntimeError("late q2 birth must be a new stage-zero lane")
        cache = self._raven_staircase
        runtime = cache.runtime_views(lanes)
        for lane in runtime:
            self._branch_parents[lane.branch] = lane.parent_branch
        cycle = self._prepare_cycle(runtime)
        self.request.pre_batch(cycle.token_ids, [lane.index for lane in runtime],
                               cycle.branch_ids, cycle.parent_branch_ids,
                               state_output_slots=cycle.state_slots)
        for stage in range(self.schedule.step_size):
            batch = self.request.recurrent([stage] * len(runtime), cycle.token_ids,
                                           cycle.branch_ids, cycle.parent_branch_ids, cycle.state_slots)
        output = self.request.post(batch, cycle.endpoints, cycle.end_stages,
                                   cycle.branch_ids, cycle.parent_branch_ids, state_slots=cycle.state_slots)
        decision = policy.queue(output, cycle.endpoints, runtime)
        started = time.perf_counter()
        values = policy.read(runtime, cycle.endpoints, decision)
        self.decision_read_host_seconds += time.perf_counter() - started
        self.decision_read_sync_wait_seconds += decision.sync_wait_seconds
        results = [self._make_pipeline_result(lane, cycle.state_slots[i], "q1", values[i],
                                              decision.proposal_states.get(i)) for i, lane in enumerate(runtime)]
        cache.finish_runtime(lanes, runtime, results)
        self.metrics["pre_rows"] += len(lanes)
        self.metrics["recurrent_rows"] += len(lanes) * self.schedule.step_size
        self.metrics["post_rows"] += len(lanes)
        cache.async_counts["late_q2_birth_rows"] += len(lanes)
        self._late_q2_retention = tuple(runtime)
        return results

    @torch.inference_mode()
    def _forward_runtime(
        self, lanes: Sequence[PipelineLane]
    ) -> list[PipelineResult]:
        """Advance one pipeline wavefront, reusing any preverified q1 rows.

        Cached q1 lanes still enter at stage zero in their ordinary birth
        cycle; they simply contribute a precomputed q1 result instead of a
        duplicate pre/core/post graph row. Other lanes execute together in
        LoopAhead's existing role graphs and keep their stage staggering.
        """
        cycle_started = time.perf_counter()
        if (getattr(self, '_tree_ancestor_policy', 'off') != 'off' or getattr(self, '_tree_survival', None) is not None
                or getattr(self, '_tree_root_policy', 'birth') != 'birth'):
            self._tree_known_lanes.update((lane.branch, lane) for lane in lanes)
        self.request._ordinary_causal_positions = (
            {lane.branch: self.request.prefill_len + lane.index for lane in lanes}
            if getattr(self, 'ordinary_causal_active', False) else None)
        if getattr(self.request, 'q1_final_prefix_policy', None) is not None:
            self.request._q1_final_lanes = {lane.branch: lane for lane in lanes}
        if getattr(self, 'ordinary_causal_active', False):
            by_branch = {lane.branch: lane for lane in lanes}
            self.ordinary_causal_same_stage_rows += sum(
                lane.parent_branch in by_branch and by_branch[lane.parent_branch].stage == lane.stage
                for lane in lanes)
        for lane in lanes:
            previous_parent = self._branch_parents.setdefault(
                lane.branch, lane.parent_branch
            )
            if previous_parent != lane.parent_branch:
                raise RuntimeError("pipeline branch parent changed during a request")

        bonus_task = getattr(self, '_deferred_q1_bonus', None)
        bonus_consumer = None
        if bonus_task is not None:
            bonus_consumer = bonus_task.match(lanes, self._branch_parents)
            if bonus_consumer is None:
                self._discard_deferred_bonus()
            else:
                # No new q1 replay may overwrite the pending graph outputs.
                # Only the exact missing stage-zero row is replaced; all
                # already-progressing lanes stay in the ordinary wide batch.
                for lane in lanes:
                    lane.pending_q1_tree_max_accept = 0
                bonus_consumer.pending_q1_tree_max_accept = bonus_task.pending.max_accept

        block_suspended_ids: set[int] = set()
        block_lane_to_launch: PipelineLane | None = None
        block_lane_to_prelaunch: PipelineLane | None = None
        if self.shallow_verify_consume and self.q1_block_diagnostics:
            bank = self.request.runner.decode_cuda_graph_runner.recurrent_hidden_bank
            for lane in lanes:
                if lane.stage == 1 and lane.q1_block is not None and lane.state is not None:
                    error = (
                        bank[lane.state].float()
                        - lane.q1_block.hidden[0].float()
                    ).abs().max().item()
                    if math.isfinite(error):
                        self.q1_block_input_max_error = max(
                            self.q1_block_input_max_error, error
                        )
        if self.shallow_verify_consume and self.raven_q1_block:
            final_start = self.schedule.stages - self.schedule.step_size
            for branch in self._pending_raven_q1_blocks:
                root = next((lane for lane in lanes if lane.branch == branch), None)
                if root is None or root.q1_block is None:
                    continue
                suspended = _block_path_suspension_ids(
                    lanes, root, self._branch_parents
                )
                suspended.discard(id(root))
                block_suspended_ids.update(suspended)
        if self.shallow_verify_consume and not self.raven_q1_block:
            final_stage = self.schedule.stages - 1
            if self.shallow_verify_staggered:
                earlier_parents = {
                    lane.branch for lane in lanes if lane.stage == final_stage - 1
                }
                early_candidates = [
                    lane for lane in lanes
                    if lane.q1_block is not None
                    and 2 <= len(lane.q1_block.nodes) <= self.draft_q1_tree_depth
                    and lane.stage == final_stage - 2
                    and lane.parent_branch in earlier_parents
                ]
                if len(early_candidates) > 1:
                    raise RuntimeError("only one q1 block may be prelaunched per cycle")
                if early_candidates:
                    early_lane = early_candidates[0]
                    early_count = len(early_lane.q1_block.nodes)
                    if early_count < self.shallow_verify_min_tokens:
                        self.q1_block_skipped_short_path += 1
                        if self._block_ledger is not None:
                            self._block_ledger.mark(
                                early_lane.branch, status="skipped_short",
                                gate_cycle=self.metrics["pipeline_cycles"] + 1,
                            )
                        early_lane.q1_block = None
                    else:
                        launch = self._q1_block_launch_decisions.pop(
                            early_lane.branch, None
                        )
                        if launch is None:
                            launch = self._q1_block_yield_gate.should_launch(
                                early_count
                            )
                        if not launch:
                            self.q1_block_skipped_low_yield += 1
                            if self._block_ledger is not None:
                                self._block_ledger.mark(
                                    early_lane.branch, status="skipped_gate",
                                    gate_cycle=self.metrics["pipeline_cycles"] + 1,
                                )
                            early_lane.q1_block = None
                        else:
                            block_lane_to_prelaunch = early_lane
            final_branches = {
                lane.branch for lane in lanes if lane.stage == final_stage
            }
            block_candidates = [
                lane for lane in lanes
                if lane.q1_block is not None
                and 2 <= len(lane.q1_block.nodes) <= self.draft_q1_tree_depth
                and lane.stage == final_stage - 1
                and lane.parent_branch in final_branches
            ]
            if len(block_candidates) > 1:
                raise RuntimeError("only one overlapped q1 block may be launched per cycle")
            if block_candidates:
                block_lane = block_candidates[0]
                block_count = len(block_lane.q1_block.nodes)
                already_prelaunched = block_lane.branch in self._pending_q1_block_prefix
                if already_prelaunched:
                    block_lane_to_launch = block_lane
                elif block_count < self.shallow_verify_min_tokens:
                    self.q1_block_skipped_short_path += 1
                    if self._block_ledger is not None:
                        self._block_ledger.mark(
                            block_lane.branch, status="skipped_short",
                            gate_cycle=self.metrics["pipeline_cycles"] + 1,
                        )
                    block_lane.q1_block = None
                else:
                    launch = self._q1_block_launch_decisions.pop(
                        block_lane.branch, None
                    )
                    if launch is None:
                        launch = self._q1_block_yield_gate.should_launch(block_count)
                    if launch:
                        block_lane_to_launch = block_lane
                    else:
                        self.q1_block_skipped_low_yield += 1
                        if self._block_ledger is not None:
                            self._block_ledger.mark(
                                block_lane.branch, status="skipped_gate",
                                gate_cycle=self.metrics["pipeline_cycles"] + 1,
                            )
                        block_lane.q1_block = None
                if block_lane_to_launch is not None and self._q1_block_commit_enabled:
                    # A committed block replaces ordinary work for the
                    # anchored candidate and aligned descendants. Leave
                    # those lanes at their stages so they can resume if
                    # verification returns only a fallback.
                    block_suspended_ids = _block_path_suspension_ids(
                        lanes, block_lane, self._branch_parents
                    )
                    if id(block_lane) not in block_suspended_ids:
                        raise RuntimeError(
                            "q1 block anchor was not selected for suspension"
                        )
                    if self._block_ledger is not None:
                        self._block_ledger.mark(
                            block_lane.branch,
                            suspended_lanes=len(block_suspended_ids),
                        )

        tree_lanes = [
            lane for lane in lanes
            if lane.pending_q1_tree_max_accept and id(lane) not in block_suspended_ids
        ]
        q2_cached_lanes = [
            lane for lane in lanes
            if lane.prefetched_q2 is not None and lane.stage == self.schedule.second_stage
            and id(lane) not in block_suspended_ids
        ] if self.draft_q2_tree_prefetch else []
        q2_cached_ids = {id(lane) for lane in q2_cached_lanes}
        if len(tree_lanes) > 1:
            raise RuntimeError("q1 tree supports only one root per pipeline cycle")
        active_lanes = [
            lane for lane in lanes
            if lane.prefetched_q1 is None
            and not lane.pending_q1_tree_max_accept
            and id(lane) not in q2_cached_ids
            and id(lane) not in block_suspended_ids
        ]
        repair = getattr(self, '_ordinary_repair', None)
        if repair is not None:
            repair.counts['dormant_core_rows'] += self.schedule.step_size * sum(
                lane.q1_repair_dormant for lane in active_lanes)
        native = getattr(self, '_native_q1_wavefront', None)
        if native is not None:
            native.observe(active_lanes)
        join_branches = getattr(self, '_bonus_q2_join_branches', set())
        if join_branches:
            ordinary_joins = {lane.branch for lane in active_lanes
                              if lane.branch in join_branches
                              and lane.stage == self.schedule.proposal_stage + 1}
            self._q1_tree_coverage['bonus_q2_join_ordinary_rows'] += len(ordinary_joins)
            join_branches.difference_update(ordinary_joins)
        self.q1_tree_reused_rows += sum(
            (
                lane.prefetched_q1 is not None
                or bool(lane.pending_q1_tree_max_accept)
            ) and id(lane) not in block_suspended_ids
            for lane in lanes
        )
        self.q2_tree_reused_rows += len(q2_cached_lanes)
        for lane in lanes:
            if lane.prefetched_q1 is not None and lane.stage != 0:
                raise RuntimeError("cached q1 may only replace a stage-zero pass")
            if lane.pending_q1_tree_max_accept and lane.stage != 0:
                raise RuntimeError("q1 tree may only replace a stage-zero pass")

        # Build the ordinary cycle plan before starting private-stream work.
        # The old order launched q1 tree / block kernels and then spent host
        # time preparing this plan; short kernels often finished in that gap,
        # before any normal role graph had even been submitted.
        cycle = self._prepare_cycle(active_lanes) if active_lanes else None
        prepared_block: PreparedQ1BlockMetadata | None = None
        if block_lane_to_prelaunch is not None and self.shallow_verify_prepare_ahead:
            prepare_started = time.perf_counter()
            prepared_block = self.request.prepare_q1_block_metadata(
                block_lane_to_prelaunch, block_lane_to_prelaunch.q1_block
            )
            prepare_elapsed = time.perf_counter() - prepare_started
            self.q1_block_prepare_host_seconds += prepare_elapsed
            if self._block_ledger is not None:
                self._block_ledger.mark(
                    block_lane_to_prelaunch.branch,
                    prepare_host_ms=prepare_elapsed * 1000,
                )
        launched_tree = None
        early_bonus_q2: tuple[PipelineLane, _PendingEarlyBonusQ2] | None = None
        role_started = role_done = None
        block_parent_kv_ready = None
        if active_lanes and (
            tree_lanes or block_lane_to_launch is not None
            or block_lane_to_prelaunch is not None
            or self._pending_raven_q1_blocks
        ):
            role_started = torch.cuda.Event(enable_timing=True)
            role_done = torch.cuda.Event(enable_timing=True)

        # Launch the independent block prefix immediately before the ordinary
        # role graphs. Its parent q2/q3 KV is from earlier cycles, so this does
        # not wait for the current cycle's active-lane outputs.
        if block_lane_to_launch is not None:
            pending_block = self._pending_q1_block_prefix.get(
                block_lane_to_launch.branch
            )
            if pending_block is None:
                block_launch_started = (
                    time.perf_counter() if self._block_ledger is not None else None
                )
                pending_block = self.request.launch_q1_block_prefix(
                    block_lane_to_launch, block_lane_to_launch.q1_block
                )
                self.q1_block_root_reused_rows += len(
                    pending_block.root_reused_stages
                )
                self._pending_q1_block_prefix[block_lane_to_launch.branch] = pending_block
                self.q1_block_prefix_calls += 1
                if self._block_ledger is not None:
                    assert block_launch_started is not None
                    self._block_ledger.mark(
                        block_lane_to_launch.branch,
                        status="launched",
                        launch_cycle=self.metrics["pipeline_cycles"] + 1,
                        launch_kind="same_cycle",
                        launch_host_ms=(
                            time.perf_counter() - block_launch_started
                        ) * 1000,
                    )
            elif self.shallow_verify_staggered:
                # q2 and q3 were queued last cycle. Only final depth still
                # waits for this cycle's ordinary parent KV.
                if not pending_block.stage2_queued:
                    raise RuntimeError("staggered q1 block did not queue q3 early")

        if (
            block_lane_to_launch is not None
            and (
                self.shallow_verify_bonus_tree_cache
                or self.shallow_verify_bonus_early_wavefront
            )
        ):
            cached_bonuses = [
                lane for lane in lanes
                if lane.q1_block_bonus_candidate
                and (
                    lane.q1_block_bonus_tree_cached
                    or lane.q1_block_bonus_early_wavefront
                )
                and lane.parent_branch == block_lane_to_launch.branch
            ]
            if len(cached_bonuses) > 1:
                raise RuntimeError("more than one prepared block bonus lane")
            if cached_bonuses:
                self._prepare_q1_block_bonus_q2_prefix(
                    cached_bonuses[0],
                    self._pending_q1_block_prefix[block_lane_to_launch.branch],
                )

        if tree_lanes:
            lane = tree_lanes[0]
            if lane is bonus_consumer:
                pending = bonus_task.pending
                pending.deferred_bonus_consumer = True
                pending.future_root_lane = lane
                pending.future_root_context = tuple(lane.context)
                pending.bonus_prepared = True
                launched_tree = (pending.tree, pending)
                if getattr(self, '_tree_survival', None) is not None:
                    self._tree_cohort_evidence[id(pending)] = (lane, self._tree_root_evidence(lane))
            elif self._prelaunched_q1_tree is not None:
                branch, launched_tree = self._prelaunched_q1_tree
                if branch != lane.branch:
                    raise RuntimeError("prelaunched q1 tree belongs to another branch")
                self._prelaunched_q1_tree = None
            else:
                self.request._joint_q1_normal_width = len(active_lanes)
                launched_tree = self.launch_prefetch_q1_tree(
                    lane, lane.pending_q1_tree_max_accept
                )
                if launched_tree is None:
                    # Rejoin the ordinary cycle exactly once. Existing cycle
                    # state reservations remain valid; reserve ONLY this root.
                    cycle = self._resume_unlaunched_q1_root(
                        lane, active_lanes, cycle, ordered_lanes=lanes)
                    tree_lanes = []
            self.q1_tree_overlap_cycles += bool(active_lanes) and launched_tree is not None
        if role_started is not None:
            # Mark the role window after private work has been queued, but
            # after cycle planning so that those kernels cannot drain during
            # unrelated host-side setup before the normal wavefront starts.
            role_started.record(torch.cuda.current_stream(self.request.runner.device))
            if block_lane_to_launch is not None:
                self._pending_q1_block_prefix[block_lane_to_launch.branch].role_started = role_started
        active_results: list[PipelineResult] = []
        if active_lanes:
            assert cycle is not None

            # Tree work is already queued on its independent stream. Only
            # real missing iterations of a near-final q1 cohort run here;
            # then these rows join the existing broad ordinary role batch.
            # No new readout/state snapshot/shadow map/final publication.
            self._patch_ordinary_cohort(active_lanes, cycle)

            graph = self.request.runner.decode_cuda_graph_runner
            fused_parent_row: int | None = None
            if (
                self.shallow_verify_final_parent_inclusive
                and block_lane_to_launch is not None
            ):
                pending_final = self._pending_q1_block_prefix[
                    block_lane_to_launch.branch
                ]
                parent_rows = [
                    row for row, lane in enumerate(active_lanes)
                    if lane.branch == pending_final.parent_branch
                    and cycle.start_stages[row] == self.schedule.stages - 1
                ]
                if len(parent_rows) != 1:
                    raise RuntimeError(
                        "parent-inclusive final-q needs exactly one parent at "
                        "the last loop"
                    )
                parent_row = parent_rows[0]
                if cycle.endpoints.get(parent_row) != "final":
                    raise RuntimeError("fused parent row has no final endpoint")
                if not pending_final.stage3_queued:
                    parent_state_slot = cycle.state_slots[parent_row]
                    parent_hidden = graph.recurrent_hidden_bank[parent_state_slot]
                    self.request.prepare_q1_block_final(
                        pending_final,
                        parent_hidden,
                        parent_state_slot=(
                            parent_state_slot
                            if self.shallow_verify_final_parent_replace else None
                        ),
                        replace_parent=self.shallow_verify_final_parent_replace,
                        split_parent=self.shallow_verify_final_parent_split,
                    )
                    if not pending_final.stage2_queued:
                        self.request.queue_q1_block_stage2(pending_final)
                    self.request.queue_q1_block_final(pending_final)
                if self.shallow_verify_final_parent_replace:
                    fused_parent_row = parent_row

            original_rows = [
                row for row in range(len(active_lanes)) if row != fused_parent_row
            ]
            work_cycle, work_row_map = self._compact_cycle(cycle, original_rows)
            work_lanes = [active_lanes[row] for row in original_rows]

            if work_cycle.pre_rows:
                self.request.pre_batch(
                    [work_cycle.token_ids[row] for row in work_cycle.pre_rows],
                    [work_lanes[row].index for row in work_cycle.pre_rows],
                    [work_cycle.branch_ids[row] for row in work_cycle.pre_rows],
                    [work_cycle.parent_branch_ids[row] for row in work_cycle.pre_rows],
                    state_output_slots=[work_cycle.state_slots[row] for row in work_cycle.pre_rows],
                )

            q1_root_diag_inputs: dict[int, dict[str, object]] = {}
            if (
                self.q1_block_diagnostics
                and getattr(graph, "q1_layer_trace_enabled", False)
            ):
                mapping = self.request.runner.req_to_token_pool.req_to_token
                # q1-block stage 2 row 0 is compared with the ordinary
                # recurrence at the same zero-based pipeline stage. Capturing
                # lane.stage==1 (the earlier version) pairs q2 with q3: token
                # and position can match while hidden/KV parents do not.
                q1_block_root_stage = self.schedule.stages - 2
                for row, lane in enumerate(active_lanes):
                    if lane.stage != q1_block_root_stage or lane.q1_block is None:
                        continue
                    state_slot = cycle.state_slots[row]
                    cursor = self.request.branch_manager.get_or_create_cursors(
                        "core", [cycle.start_stages[row]],
                        [lane.branch], [lane.parent_branch],
                    )[0]
                    input_position = cursor.seq_len
                    parent_kv_source_req_pool_idx = (
                        cursor.pending_parent_req_pool_idx
                        if cursor.pending_parent_req_pool_idx is not None
                        else cursor.req_pool_idx
                    )
                    q1_root_diag_inputs[lane.branch] = {
                        "expected_input_token": cycle.token_ids[row],
                        "expected_position": input_position,
                        "state_slot": state_slot,
                        # Snapshot both causal inputs before the ordinary graph
                        # overwrites its recurrent state row or advances its KV
                        # cursor. The opt-in trace is intentionally synchronous.
                        "parent_hidden": graph.recurrent_hidden_bank[
                            state_slot
                        ].clone(),
                        "parent_req_pool_idx": cursor.req_pool_idx,
                        "parent_kv_source_req_pool_idx": (
                            parent_kv_source_req_pool_idx
                        ),
                        "expected_parent_kv_slots": mapping[
                            parent_kv_source_req_pool_idx, :input_position
                        ].clone(),
                    }

            forward_batch = None
            if work_lanes:
                cache = getattr(self, "_raven_staircase", None)
                groups = [tuple(range(len(work_lanes)))]
                if (cache is not None and getattr(cache, "async_k", False) and cache.async_split
                        and not self.q1_block_diagnostics):
                    independent = cache.independent_rows(work_cycle.branch_ids,
                        work_cycle.parent_branch_ids, work_cycle.start_stages)
                    dependent = tuple(i for i in range(len(work_lanes)) if i not in independent)
                    if independent and dependent:
                        # Queue causally independent lanes FIRST. Keeping every
                        # row in one graph makes one private state fence stall
                        # the entire ordinary batch and defeats this overlap.
                        groups = [independent, dependent]
                        cache.async_normal_extra_launches += self.schedule.step_size
                if self.ordinary_coalesced_passes:
                    forward_batch = self._coalesced_ordinary_core(work_lanes,work_cycle)
                    # Compact planning owns distinct lists, even without row
                    # removal. Publish exact last computed stages for readout.
                    for original,compact in work_row_map.items():
                        cycle.start_stages[original] = work_cycle.start_stages[compact]
                        cycle.end_stages[original] = work_cycle.end_stages[compact]
                    cycle.endpoints = {original_rows[i]:kind for i,kind in work_cycle.endpoints.items()}
                    groups = []
                for group in groups:
                    stable_kwargs = ({'post_rows': tuple(work_cycle.endpoints),
                                      'prepared_rows': tuple(work_cycle.pre_rows)}
                        if getattr(self, '_stable_wavefront', False) and len(groups) == 1
                        and fused_parent_row is None else {})
                    forward_batch = self.request.recurrent_cycle(
                        [work_cycle.start_stages[i] for i in group],
                        [work_cycle.token_ids[i] for i in group],
                        [work_cycle.branch_ids[i] for i in group],
                        [work_cycle.parent_branch_ids[i] for i in group],
                        [work_cycle.state_slots[i] for i in group],
                        self.schedule.step_size,
                        **stable_kwargs,
                    )

            raven_fused_root_row: int | None = None
            raven_fused_pending: PendingRavenQ1Block | None = None
            if self.raven_fuse_q1_block_root_final and work_lanes:
                final_start = self.schedule.stages - self.schedule.step_size
                fused_candidates = [
                    row for row, lane in enumerate(active_lanes)
                    if lane.branch in self._pending_raven_q1_blocks
                    and lane.stage == final_start
                    and cycle.endpoints.get(row) == "final"
                    and work_row_map.get(row) is not None
                ]
                if len(fused_candidates) > 1:
                    raise RuntimeError("only one Raven fused root final is supported")
                if fused_candidates:
                    if fused_parent_row is not None:
                        raise RuntimeError(
                            "Raven fused root final cannot share the legacy parent-final graph"
                        )
                    raven_fused_root_row = fused_candidates[0]
                    root_lane = active_lanes[raven_fused_root_row]
                    raven_fused_pending = self._pending_raven_q1_blocks[
                        root_lane.branch
                    ]
                    root_core_ready = torch.cuda.Event()
                    root_core_ready.record(
                        torch.cuda.current_stream(self.request.runner.device)
                    )
                    self.request.queue_raven_q1_block_fused_final(
                        root_lane,
                        raven_fused_pending,
                        cycle.state_slots[raven_fused_root_row],
                        root_core_ready,
                    )
                    self.q1_block_fused_root_final_calls += 1

            if q1_root_diag_inputs:
                for row, lane in enumerate(active_lanes):
                    inputs = q1_root_diag_inputs.get(lane.branch)
                    compact_row = work_row_map.get(row)
                    if inputs is None or compact_row is None or forward_batch is None:
                        continue
                    self._q1_block_reference_trace[lane.branch] = {
                        "input_token": int(forward_batch.input_ids[compact_row].item()),
                        "position": int(forward_batch.positions[compact_row].item()),
                        "actual_req_pool_idx": int(
                            forward_batch.req_pool_indices[compact_row].item()
                        ),
                        "batch_size": int(forward_batch.batch_size),
                        "normal_slot": int(forward_batch.out_cache_loc[compact_row].item()),
                        "normal_kv_splits": (
                            int(graph.attn_backend.cuda_graph_num_kv_splits[compact_row].item())
                            if os.environ.get("LOOPAHEAD_Q1_ATTN_REPLAY") == "1"
                            else None
                        ),
                        **inputs,
                        # Mapping copy from a forked parent is graph-lazy. Read
                        # the child row after replay, excluding the just-written
                        # slot at `position`, to capture the actual prefix used.
                        "parent_kv_slots": mapping[
                            int(forward_batch.req_pool_indices[compact_row].item()),
                            : int(forward_batch.positions[compact_row].item()),
                        ].clone(),
                        "legacy": (
                            (
                                graph.q1_attn_normal_trace[:, compact_row].clone(),
                                graph.q1_attn_normal_q[compact_row].clone(),
                                graph.q1_attn_normal_input[compact_row].clone(),
                                graph.q1_attn_normal_core_input[compact_row].clone(),
                            )
                            if hasattr(graph, "q1_attn_normal_trace")
                            else None
                        ),
                        "layer_trace": {
                            name: value[:, compact_row].clone()
                            for name, value in graph.q1_layer_trace_normal.items()
                        },
                    }

            if block_lane_to_prelaunch is not None:
                launch_started = time.perf_counter()
                pending_early = self.request.launch_q1_block_prefix(
                    block_lane_to_prelaunch, block_lane_to_prelaunch.q1_block,
                    prepared=prepared_block,
                )
                pending_early.stage1_role_started = role_started
                pending_early.stage2_role_started = role_started
                # Prioritize the block whose result is consumed at this
                # pipeline frontier. Queue the next block's independent prefix
                # behind its final-q graph instead of placing two graph
                # replays on the current block's commit critical path.
                self.request.queue_q1_block_stage2(pending_early)
                if self.shallow_verify_final_parent_prelaunch:
                    parent_rows = [
                        row for row, lane in enumerate(active_lanes)
                        if lane.branch == pending_early.parent_branch
                        and cycle.start_stages[row] == self.schedule.stages - 2
                    ]
                    if len(parent_rows) != 1:
                        raise RuntimeError(
                            "early final-q needs exactly one parent at the "
                            "penultimate loop"
                        )
                    parent_hidden = graph.recurrent_hidden_bank[
                        cycle.state_slots[parent_rows[0]]
                    ]
                    self.request.prepare_q1_block_final(
                        pending_early,
                        parent_hidden,
                        parent_state_slot=(
                            cycle.state_slots[parent_rows[0]]
                            if self.shallow_verify_final_parent_replace else None
                        ),
                        replace_parent=self.shallow_verify_final_parent_replace,
                        split_parent=self.shallow_verify_final_parent_split,
                    )
                    self.request.queue_q1_block_final(pending_early)
                self.q1_block_launch_host_seconds += time.perf_counter() - launch_started
                self._pending_q1_block_prefix[block_lane_to_prelaunch.branch] = pending_early
                self.q1_block_prefix_calls += 1
                self.q1_block_early_prefix_calls += 1
                if self._block_ledger is not None:
                    self._block_ledger.mark(
                        block_lane_to_prelaunch.branch,
                        status="launched",
                        launch_cycle=self.metrics["pipeline_cycles"] + 1,
                        launch_kind="staggered",
                        launch_host_ms=(
                            time.perf_counter() - launch_started
                        ) * 1000,
                    )

            if block_lane_to_launch is not None:
                pending_block = self._pending_q1_block_prefix[
                    block_lane_to_launch.branch
                ]
                final_queue_started = (
                    time.perf_counter() if self._block_ledger is not None else None
                )
                if not pending_block.stage3_queued:
                    if pending_block.stage3_input is None:
                        self.request.prepare_q1_block_final(pending_block)
                    # The ordinary path reads its parent's newly written KV.
                    # The opt-in parent-inclusive path was already launched
                    # before the ordinary recurrent graph above.
                    block_parent_kv_ready = torch.cuda.Event()
                    block_parent_kv_ready.record(
                        torch.cuda.current_stream(self.request.runner.device)
                    )
                    if pending_block.stage2_queued:
                        self.request.queue_q1_block_final(
                            pending_block, block_parent_kv_ready
                        )
                    else:
                        self.request.continue_q1_block_prefix(
                            pending_block, block_parent_kv_ready
                        )
                if self._block_ledger is not None:
                    assert final_queue_started is not None
                    self._block_ledger.mark(
                        block_lane_to_launch.branch,
                        final_queue_host_ms=(
                            time.perf_counter() - final_queue_started
                        ) * 1000,
                        final_queue_cycle=self.metrics["pipeline_cycles"] + 1,
                    )

            decision_batch = None
            parent_decision_batch = None
            if cycle.endpoints:
                normal_post_output = None
                fused_raven_compact_row = (
                    None if raven_fused_root_row is None
                    else work_row_map[raven_fused_root_row]
                )
                post_endpoints = {
                    row: kind for row, kind in work_cycle.endpoints.items()
                    if row != fused_raven_compact_row
                }
                if post_endpoints:
                    if forward_batch is None:
                        raise RuntimeError("post endpoint has no recurrent batch")
                    post_rows = list(post_endpoints)
                    normal_post_output = self.request.post(
                        forward_batch,
                        post_rows,
                        [work_cycle.end_stages[row] for row in post_rows],
                        [work_cycle.branch_ids[row] for row in post_rows],
                        [work_cycle.parent_branch_ids[row] for row in post_rows],
                        state_slots=work_cycle.state_slots,
                    )
                logits_by_original_row: dict[int, torch.Tensor] = {}
                if normal_post_output is not None:
                    for post_row, compact_row in enumerate(post_rows):
                        logits_by_original_row[original_rows[compact_row]] = (
                            normal_post_output.next_token_logits[post_row]
                        )
                if raven_fused_root_row is not None:
                    if raven_fused_pending is None or raven_fused_pending.fused_final_logits is None:
                        raise RuntimeError("Raven fused root final logits are missing")
                    fused_ready = raven_fused_pending.fused_final_done
                    if fused_ready is None:
                        raise RuntimeError("Raven fused root final graph was not queued")
                    torch.cuda.current_stream(
                        self.request.runner.device
                    ).wait_event(fused_ready)
                    logits_by_original_row[raven_fused_root_row] = (
                        raven_fused_pending.fused_final_logits
                    )
                if fused_parent_row is not None:
                    pending_final = self._pending_q1_block_prefix[
                        block_lane_to_launch.branch
                    ]
                    if pending_final.final_parent_logits is None:
                        raise RuntimeError("fused parent final-q logits are missing")
                    parent_ready = (
                        pending_final.final_parent_done
                        if pending_final.final_parent_split else pending_final.done
                    )
                    if not self.shallow_verify_parent_async_readback:
                        # Legacy combined readback: the ordinary decision
                        # stream waits for the entire block graph.
                        torch.cuda.current_stream(
                            self.request.runner.device
                        ).wait_event(parent_ready)
                    logits_by_original_row[fused_parent_row] = (
                        pending_final.final_parent_logits[0]
                    )
                if self._trace_final_logit_indices:
                    for row, kind in cycle.endpoints.items():
                        lane = active_lanes[row]
                        if kind != "final" or lane.index not in self._trace_final_logit_indices:
                            continue
                        if (
                            row == fused_parent_row
                            and self.shallow_verify_parent_async_readback
                        ):
                            # Diagnostic top-k runs on the ordinary stream.
                            torch.cuda.current_stream(
                                self.request.runner.device
                            ).wait_event(parent_ready)
                        values, ids = logits_by_original_row[row].float().topk(4)
                        logger.warning(
                            "final_logit_trace index=%d input=%d branch=%d "
                            "q1=%s q2=%s ids=%s values=%s",
                            lane.index, lane.token, lane.branch,
                            lane.first_token, lane.second_token,
                            ids.tolist(), values.tolist(),
                        )
                if fused_parent_row is not None and self.shallow_verify_parent_async_readback:
                    if normal_post_output is not None:
                        decision_batch = self.decisions.queue(
                            normal_post_output, post_endpoints, work_lanes
                        )
                    if self._parent_decisions is None:
                        raise RuntimeError("async parent decision policy is missing")
                    if not hasattr(graph, "q1_block_parent_decision_stream"):
                        graph.q1_block_parent_decision_stream = torch.cuda.Stream(
                            device=self.request.runner.device
                        )
                    parent_stream = graph.q1_block_parent_decision_stream
                    parent_stream.wait_event(parent_ready)
                    with torch.cuda.stream(parent_stream):
                        parent_decision_batch = self._parent_decisions.queue(
                            SimpleNamespace(
                                next_token_logits=pending_final.final_parent_logits
                            ),
                            {fused_parent_row: "final"}, active_lanes,
                        )
                else:
                    post_output = SimpleNamespace(
                        next_token_logits=torch.stack(
                            [logits_by_original_row[row] for row in cycle.endpoints],
                            dim=0,
                        )
                    )
                    decision_batch = self.decisions.queue(
                        post_output, cycle.endpoints, active_lanes
                    )
            if role_done is not None:
                role_done.record(torch.cuda.current_stream(self.request.runner.device))
                if block_lane_to_prelaunch is not None:
                    pending_early = self._pending_q1_block_prefix[block_lane_to_prelaunch.branch]
                    pending_early.stage1_role_done = role_done
                    pending_early.stage2_role_done = role_done
                if block_lane_to_launch is not None:
                    self._pending_q1_block_prefix[block_lane_to_launch.branch].role_done = role_done
                final_start = self.schedule.stages - self.schedule.step_size
                for branch, pending_raven in self._pending_raven_q1_blocks.items():
                    if any(
                        lane.branch == branch and lane.stage == final_start
                        for lane in lanes
                    ):
                        pending_raven.root_ready = role_done

            if launched_tree is not None:
                # Queue compact path selection only after normal role graphs
                # are in flight, then let it overlap with role completion and
                # CPU-side decision resolution below.
                self.request.queue_q1_tree_selection(launched_tree[1])
                if (getattr(self, '_q1_tree_bonus_overlap', False)
                        and not launched_tree[1].bonus_prepared):
                    self.prepare_prefetch_q1_bonus(launched_tree)

            # Preserve LoopAhead's CPU/GPU overlap: release the prior frontier
            # after this cycle is queued, before decision readback waits.
            self._service_late_q2()
            self._flush_deferred_retention(
                (*lanes, *getattr(self, "_late_q2_retention", ())),
                launched_tree[1] if launched_tree is not None else None
            )
            self._late_q2_retention = ()

            if self.shallow_verify_bonus_q2_early and block_lane_to_launch is not None:
                early_candidates = [
                    lane for lane in lanes
                    if lane.q1_block_bonus_candidate
                    and lane.parent_branch == block_lane_to_launch.branch
                ]
                if len(early_candidates) > 1:
                    raise RuntimeError("more than one early block bonus q2 lane")
                if early_candidates:
                    bonus = early_candidates[0]
                    row = next(
                        (i for i, lane in enumerate(active_lanes) if lane is bonus),
                        None,
                    )
                    if row is None or cycle.endpoints.get(row) != "q1":
                        raise RuntimeError("early block bonus q1 row is missing")
                    early_bonus_q2 = (
                        bonus,
                        self._queue_q1_block_bonus_q2_early(
                            bonus, cycle.state_slots[row],
                            self._pending_q1_block_prefix[block_lane_to_launch.branch],
                        ),
                    )

            self.metrics["pre_rows"] += len(cycle.pre_rows)
            self.metrics["recurrent_rows"] += (
                len(active_lanes) * self.schedule.step_size
            )
            self.metrics["post_rows"] += len(cycle.endpoints)

            decisions_by_row: dict[int, list[int]] = {}
            proposal_states: dict[int, torch.Tensor] = {}
            if decision_batch is not None:
                ordinary_two = getattr(self, "_ordinary_two", None)
                if ordinary_two is not None:
                    ordinary_two.queue_second(lanes, decision_batch)
                decision_read_started = time.perf_counter()
                if parent_decision_batch is not None:
                    compact_decisions = self.decisions.read(
                        work_lanes, work_cycle.endpoints, decision_batch
                    )
                    decisions_by_row = {
                        original_rows[row]: values
                        for row, values in compact_decisions.items()
                    }
                    proposal_states = {
                        original_rows[row]: value
                        for row, value in decision_batch.proposal_states.items()
                    }
                else:
                    decisions_by_row = self.decisions.read(
                        active_lanes, cycle.endpoints, decision_batch
                    )
                    proposal_states = decision_batch.proposal_states
                self.decision_read_host_seconds += (
                    time.perf_counter() - decision_read_started
                )
                self.decision_read_sync_wait_seconds += decision_batch.sync_wait_seconds
                self.decision_read_cpu_after_sync_seconds += max(
                    0.0,
                    time.perf_counter() - decision_read_started
                    - decision_batch.sync_wait_seconds,
                )
                if self._block_ledger is not None and block_lane_to_launch is not None:
                    self._block_ledger.mark(
                        block_lane_to_launch.branch,
                        ordinary_decision_read_ms=(
                            time.perf_counter() - decision_read_started
                        ) * 1000,
                        ordinary_decision_sync_wait_ms=(
                            decision_batch.sync_wait_seconds * 1000
                        ),
                    )
            if parent_decision_batch is not None:
                if self._parent_decisions is None or fused_parent_row is None:
                    raise RuntimeError("async parent decision has no owner")
                parent_read_started = time.perf_counter()
                decisions_by_row.update(self._parent_decisions.read(
                    active_lanes, {fused_parent_row: "final"},
                    parent_decision_batch,
                ))
                parent_read_seconds = time.perf_counter() - parent_read_started
                self.q1_block_parent_decision_wait_seconds += parent_read_seconds
                self.decision_read_host_seconds += parent_read_seconds
                self.decision_read_sync_wait_seconds += (
                    parent_decision_batch.sync_wait_seconds
                )
                self.decision_read_cpu_after_sync_seconds += max(
                    0.0, parent_read_seconds
                    - parent_decision_batch.sync_wait_seconds,
                )
            if (self.draft_q1_tree_target_logits or getattr(self, "draft_ordinary_q1_topk", False)
                    or getattr(self, "draft_ordinary_q2_topk", False)
                    or getattr(self, '_q1_sibling_audit', None) is not None):
                for row, kind in cycle.endpoints.items():
                    self._record_endpoint_topk(active_lanes[row], kind, decisions_by_row[row], descendants=lanes)

            active_results = [
                self._make_pipeline_result(
                    lane,
                    cycle.state_slots[row],
                    cycle.endpoints.get(row),
                    decisions_by_row.get(row),
                    proposal_states.get(row),
                )
                for row, lane in enumerate(active_lanes)
            ]
            if getattr(self, 'ordinary_causal_active', False):
                final_count = sum(kind == 'final' for kind in cycle.endpoints.values())
                if final_count > 1:
                    self.ordinary_causal_final_batches += 1
                    self.ordinary_causal_extra_finals += final_count - 1
            if (
                self.shallow_verify_bonus_q2_overlap
                and block_lane_to_launch is not None
            ):
                bonus_candidates = [
                    lane for lane in lanes
                    if lane.q1_block_bonus_candidate
                    and lane.parent_branch == block_lane_to_launch.branch
                ]
                if len(bonus_candidates) > 1:
                    raise RuntimeError("more than one block-end bonus q2 lane")
                if bonus_candidates:
                    bonus = bonus_candidates[0]
                    row = next(
                        (i for i, lane in enumerate(active_lanes) if lane is bonus),
                        None,
                    )
                    if row is None:
                        raise RuntimeError("block-end bonus q1 row is missing")
                    if (
                        bonus.q1_block_bonus_tree_cached
                        or bonus.q1_block_bonus_early_wavefront
                    ):
                        if cycle.end_stages[row] != self.schedule.second_stage:
                            raise RuntimeError("prepared bonus lane did not reach q2")
                        bonus.q1_block_bonus_q2 = active_results[row]
                        self.q1_block_bonus_q2_advances += 1
                        self.q1_block_bonus_wavefront_attempts += bool(
                            bonus.q1_block_bonus_child is not None
                        )
                    else:
                        if not active_results[row].proposed:
                            raise RuntimeError("block-end bonus q1 did not propose")
                        bonus.first_token = active_results[row].prediction
                        bonus.first_state = active_results[row].proposal_state
                        pending_bonus_block = self._pending_q1_block_prefix[
                            block_lane_to_launch.branch
                        ]
                        if early_bonus_q2 is not None:
                            if early_bonus_q2[0] is not bonus:
                                raise RuntimeError("early bonus q2 belongs to another lane")
                            self._finish_q1_block_bonus_q2_early(
                                bonus, early_bonus_q2[1], pending_bonus_block,
                            )
                        else:
                            self._advance_q1_block_bonus_q2(
                                bonus, cycle.state_slots[row], pending_bonus_block,
                            )
        else:
            self._service_late_q2()
            self._flush_deferred_retention(
                (*lanes, *getattr(self, "_late_q2_retention", ())),
                launched_tree[1] if launched_tree is not None else None
            )
            self._late_q2_retention = ()
            if block_lane_to_launch is not None:
                pending_block = self._pending_q1_block_prefix[
                    block_lane_to_launch.branch
                ]
                final_queue_started = (
                    time.perf_counter() if self._block_ledger is not None else None
                )
                if pending_block.stage3_input is None:
                    self.request.prepare_q1_block_final(pending_block)
                if pending_block.stage2_queued:
                    self.request.queue_q1_block_final(pending_block)
                else:
                    self.request.continue_q1_block_prefix(pending_block)
                if self._block_ledger is not None:
                    assert final_queue_started is not None
                    self._block_ledger.mark(
                        block_lane_to_launch.branch,
                        final_queue_host_ms=(
                            time.perf_counter() - final_queue_started
                        ) * 1000,
                        final_queue_cycle=self.metrics["pipeline_cycles"] + 1,
                    )

        if launched_tree is not None:
            if not launched_tree[1].selection_queued:
                self.request.queue_q1_tree_selection(launched_tree[1])
            if (getattr(self, '_q1_tree_bonus_overlap', False)
                    and not launched_tree[1].bonus_prepared):
                self.prepare_prefetch_q1_bonus(launched_tree)
            lane = tree_lanes[0]
            accepted = self.finish_prefetch_q1_tree(launched_tree)
            pending = launched_tree[1]
            if (lane.q1_repair_dormant and getattr(pending, 'computed_anchor', None) is not None
                    and pending.raven_parallel_roles
                    and getattr(self, '_q1_tree_anchor_mode', 'off') == 'repair_early'):
                # Only this real own-input K-step tree result can license
                # subsequent equal-K causal work. A native bonus guess cannot.
                lane.q1_repair_computed_causal = True
            bonus_tasks = (tuple(task for task, _ in getattr(pending, 'native_tail_segments', ()))
                           or ((pending.bonus_pending,) if pending.bonus_pending is not None else ()))
            for bonus_pending in bonus_tasks if not getattr(self, '_q1_tree_bonus_cross_cycle', False) else ():
                duration = bonus_pending.started.elapsed_time(bonus_pending.done) / 1000
                overlap = 0.
                if role_started is not None and role_done is not None:
                    begin = bonus_pending.ready.elapsed_time(bonus_pending.started)
                    end = bonus_pending.ready.elapsed_time(bonus_pending.done)
                    ordinary_begin = bonus_pending.ready.elapsed_time(role_started)
                    ordinary_end = bonus_pending.ready.elapsed_time(role_done)
                    overlap = max(0., min(end, ordinary_end) - max(begin, ordinary_begin)) / 1000
                self._q1_tree_coverage['bonus_probe_overlap_seconds'] += overlap
                self._q1_tree_coverage['bonus_probe_uncovered_seconds'] += max(0., duration - overlap)
            self.q1_tree_gpu_seconds += pending.started.elapsed_time(pending.done) / 1000
            self.q1_tree_gpu_model_seconds += (
                pending.started.elapsed_time(pending.model_done) / 1000
            )
            if pending.phase_events is not None:
                phase_events = pending.phase_events
                self.q1_tree_pre_gpu_seconds += (
                    phase_events[0].elapsed_time(phase_events[1]) / 1000
                )
                self.q1_tree_recurrent_gpu_seconds += (
                    phase_events[1].elapsed_time(phase_events[2]) / 1000
                )
                self.q1_tree_post_gpu_seconds += (
                    phase_events[2].elapsed_time(phase_events[3]) / 1000
                )
            self.q1_tree_gpu_select_seconds += (
                pending.model_done.elapsed_time(pending.done) / 1000
            )
            if role_started is not None and role_done is not None:
                if pending.reference_mode:
                    # Raven's staged reference path runs synchronously on the
                    # ordinary stream before these role events are recorded.
                    # Its tree completion is already synchronized by finish;
                    # role_done may still be in flight here, so do not query
                    # elapsed time against that incomplete event.
                    self.q1_tree_gpu_before_role_seconds += (
                        pending.started.elapsed_time(pending.done) / 1000
                    )
                else:
                    tree_start = pending.ready.elapsed_time(pending.started)
                    tree_end = pending.ready.elapsed_time(pending.done)
                    role_start = pending.ready.elapsed_time(role_started)
                    role_end = pending.ready.elapsed_time(role_done)
                    self.q1_tree_gpu_before_role_seconds += max(
                        0.0, min(tree_end, role_start) - tree_start
                    ) / 1000
                    self.q1_tree_gpu_overlap_seconds += max(
                        0.0, min(tree_end, role_end) - max(tree_start, role_start)
                    ) / 1000
                    self.q1_tree_gpu_after_role_seconds += max(
                        0.0, tree_end - max(tree_start, role_end)
                    ) / 1000
            if not accepted or accepted[0].token != lane.token:
                raise RuntimeError("q1 tree did not preserve its anchored root")
            for parent_node, successor in zip(accepted, accepted[1:]):
                if parent_node.prediction != successor.token:
                    raise RuntimeError("q1 tree accepted a non-greedy child")
            lane.prefetched_q1 = accepted[0]
            if lane is bonus_consumer:
                # Finish attached physical slots to the pinned ancestor;
                # install the exact role mappings on the actual descendant.
                self.materialize_prefetched_q1(lane)
                self._q1_tree_coverage['bonus_deferred_consumed'] += 1
                self._q1_tree_coverage['bonus_deferred_age_cycles'] += (
                    self.metrics['pipeline_cycles'] - bonus_task.launch_cycle)
                self._record_deferred_bonus_cost(pending, len(accepted), role_started, role_done)
                self._deferred_q1_bonus = None
            lane.q1_tree_path_length = len(accepted)
            tree_yield_key = lane.token
            self._q1_tree_yield_gate.observe(tree_yield_key, len(accepted))
            if self.draft_q1_tree_block_ready_gate:
                self._q1_tree_block_ready_gate.observe(
                    tree_yield_key,
                    float(len(accepted) >= self.shallow_verify_min_tokens),
                )
            lane.state = accepted[0].state
            lane.prefetched_q1_suffix = accepted[1:]
            if getattr(self, "raven_continuous_window_policy", "off") != "off":
                lane.raven_continuous_q1_nodes = tuple(accepted)
            if self.shallow_verify_consume:
                graph = self.request.runner.decode_cuda_graph_runner
                original_width = min(len(accepted), self.draft_q1_tree_depth)
                block_width = original_width
                if self._q1_block_width_policy is not None:
                    block_width = self._q1_block_width_policy.choose(
                        original_width, self.shallow_verify_min_tokens
                    )
                if self.raven_q1_block:
                    # The rest remains in prefetched_q1_suffix. Bonus nodes
                    # below are sliced from the new boundary, not the old one.
                    block_width = limit_target_block_width(
                        block_width, self.shallow_verify_min_tokens, self.raven_block_max_tokens,
                    )
                block_nodes = accepted[:block_width]
                lane.q1_block_original_width = original_width
                lane.q1_block_bonus_nodes = (
                    accepted[block_width:block_width + 2]
                    if self.shallow_verify_bonus_tree_cache else ()
                )
                # The selected q1 suffix is useful even when too short for
                # target verification. Do not snapshot a never-launchable
                # Raven block. index_select already owns fresh storage: an
                # additional clone only duplicates a GPU allocation/copy.
                if self.raven_q1_block and block_width < self.shallow_verify_min_tokens:
                    self.raven_block_snapshot_skipped_short += 1
                    lane.q1_block = None
                elif (self.raven_q1_block and getattr(self, 'ordinary_causal_active', False)
                        and getattr(self, 'raven_causal_block_policy', 'legacy') == 'frontier'
                        and lane.index + block_width + self.raven_block_tail_max_lanes < self.max_new_tokens):
                    # Even full block+bounded-tail acceptance leaves later
                    # ordinary work untouched. Admission cannot move the
                    # throughput frontier, so avoid its snapshot upfront.
                    lane.q1_block = None
                    self.raven_causal_block_counts['snapshot_skipped_interior'] += 1
                    self.raven_causal_block_counts['snapshot_skipped_rows'] += block_width
                elif (self.raven_q1_block and getattr(self, 'ordinary_causal_active', False)
                        and getattr(self, 'raven_causal_block_policy', 'legacy') == 'frontier'
                        and not self._pending_raven_q1_blocks
                        and cohort_snapshot_redundant(path_length=len(accepted),
                            births=cached_birth_budget(os.environ.get(
                                'LOOPAHEAD_RAVEN_ORDINARY_CAUSAL_BIRTHS', '6'),len(accepted)),
                            live_rows=len(lanes), maximum_rows=self.schedule.max_rows)):
                    # All q1 states/KV remain in the ordinary cache; skip only
                    # the independent target-block snapshot and its descriptor.
                    lane.q1_block = None
                    self.raven_causal_block_counts['snapshot_skipped_cohort'] += 1
                    self.raven_causal_block_counts['snapshot_skipped_rows'] += block_width
                else:
                    slots = torch.tensor(
                        [node.state for node in block_nodes], dtype=torch.long,
                        device=self.request.runner.device)
                    lane.q1_block = VerifiedQ1Block(
                        tuple(block_nodes),
                        graph.recurrent_hidden_bank.index_select(0, slots),
                        (graph.recurrent_injected_bank.index_select(0, slots)
                         if getattr(graph, "raven_q1_tree_parallel", False) else None))
                    if self.raven_q1_block:
                        self.raven_block_snapshot_rows += block_width
                if self._block_ledger is not None:
                    private_row = getattr(lane, "raven_private_row", None)
                    ledger_lane = private_row.logical if private_row is not None else lane
                    self._block_ledger.offer(
                        branch=ledger_lane.branch,
                        parent_branch=ledger_lane.parent_branch,
                        index=lane.index,
                        tokens=tuple(node.token for node in block_nodes),
                        tree_path_length=len(accepted),
                        tree_node_count=pending.tree.node_count,
                        cycle=self.metrics["pipeline_cycles"] + 1,
                    )
                    self._block_ledger.mark(
                        ledger_lane.branch,
                        tree_physical_branch=lane.branch,
                        tree_gpu_ms=pending.started.elapsed_time(pending.done),
                        tree_host_wait_ms=pending.host_wait_seconds * 1000,
                        status=(
                            "skipped_short" if (self.raven_q1_block
                                and block_width < self.shallow_verify_min_tokens)
                            else "skipped_frontier" if lane.q1_block is None
                            else "skipped_singleton" if len(block_nodes) < 2
                            else "offered"
                        ),
                    )
            lane.pending_q1_tree_max_accept = 0
            if self.draft_q2_tree_prefetch and len(accepted) > 1:
                q2_started = time.perf_counter()
                graph = self.request.runner.decode_cuda_graph_runner
                q1_slots = torch.tensor(
                    [node.state for node in accepted],
                    dtype=torch.long, device=self.request.runner.device,
                )
                q1_hidden = graph.recurrent_hidden_bank.index_select(0, q1_slots)
                path = DraftTree.from_chain([node.token for node in accepted])
                q2_verified = self.request.verify_q2_path(lane, path, q1_hidden)
                cached_q2 = tuple(
                    PrefetchedQ2Node(
                        token=node.token,
                        hidden=q2_verified.hidden[index].clone(),
                        prediction=q2_verified.predictions[index],
                        kv_slot=q2_verified.slots[index],
                    )
                    for index, node in enumerate(accepted)
                )
                lane.prefetched_q2 = cached_q2[0]
                lane.prefetched_q2_suffix = cached_q2[1:]
                self.q2_tree_calls += 1
                self.q2_tree_seconds += time.perf_counter() - q2_started

        self.metrics["pipeline_cycles"] += 1
        active_iter = iter(active_results)
        results: list[PipelineResult] = []
        for lane in lanes:
            if id(lane) in block_suspended_ids:
                lane.q1_block_suspended = True
                self.q1_block_suspended_lanes += 1
                results.append(PipelineResult(
                    state=lane.state if lane.state is not None else 0,
                    prediction=0,
                ))
                continue
            cached = lane.prefetched_q1
            q2_cached = lane.prefetched_q2
            if cached is None and id(lane) not in q2_cached_ids:
                results.append(next(active_iter))
            elif cached is not None:
                results.append(self._consume_cached_q1_result(lane))
            else:
                if q2_cached is None or q2_cached.token != lane.token or lane.state is None:
                    raise RuntimeError("cached q2 token/state differs from pipeline lane")
                graph = self.request.runner.decode_cuda_graph_runner
                graph.recurrent_hidden_bank[lane.state].copy_(q2_cached.hidden)
                proposed = q2_cached.prediction != lane.first_token
                results.append(PipelineResult(
                    state=lane.state,
                    prediction=q2_cached.prediction,
                    proposed=proposed,
                    proposal_action="argmax" if proposed else None,
                ))
                lane.prefetched_q2 = None
        if self.raven_q1_block:
            elapsed = time.perf_counter() - cycle_started
            old = self._raven_forward_cycle_seconds_ema
            self._raven_forward_cycle_seconds_ema = (
                elapsed if old <= 0.0 else 0.8 * old + 0.2 * elapsed
            )
        return results

    def _bonus_holds(self):
        task = getattr(self, '_deferred_q1_bonus', None)
        return (task.owner,) if task is not None else ()

    @torch.inference_mode()
    def join_ready_q1_bonus(self, lanes, parents):
        """Expose completed q1 inputs to THIS cycle's ordinary K-step batch.

        Called before runnable selection, so equal-stage prefix dependencies
        and child births use the normal pipeline planner. No q2 forward is
        launched here. 'ready' never waits for a pending event; 'wait' is an
        explicit alignment ablation whose dependency wait is measured.
        """
        policy = getattr(self, '_q1_tree_bonus_join_q2', 'off')
        task = getattr(self, '_deferred_q1_bonus', None)
        if policy == 'off' or task is None:
            return False
        counts = self._q1_tree_coverage
        counts['bonus_q2_join_checks'] += 1
        ancestry = {**self._branch_parents, **{row.branch: row.parent_branch for row in lanes}}
        lane = task.match(lanes, ancestry)
        if lane is None or not bonus_q2_join_eligible(lane, lanes, parents,
                self.schedule, task.pending.max_accept):
            counts['bonus_q2_join_dependency_holds'] += 1
            return False
        if policy == 'ready' and not task.pending.done.query():
            counts['bonus_q2_join_not_ready'] += 1
            return False
        started = time.perf_counter()
        pending = task.pending
        pending.deferred_bonus_consumer = True
        pending.future_root_lane = lane
        pending.future_root_context = tuple(lane.context)
        pending.bonus_prepared = True
        if getattr(self, '_tree_survival', None) is not None:
            self._tree_known_lanes.update((row.branch, row) for row in lanes)
            self._tree_cohort_evidence[id(pending)] = (lane, self._tree_root_evidence(lane))
        accepted = self.finish_prefetch_q1_tree((pending.tree, pending))
        if not accepted or accepted[0].token != lane.token or any(
                left.prediction != right.token for left, right in zip(accepted, accepted[1:])):
            raise RuntimeError('early bonus join lost its anchored greedy path')
        lane.pending_q1_tree_max_accept = 0
        lane.prefetched_q1, lane.state = accepted[0], accepted[0].state
        lane.prefetched_q1_suffix = accepted[1:]
        lane.q1_tree_path_length = len(accepted)
        self.materialize_prefetched_q1(lane)
        self.extend_q1_tree_overlay(lane, accepted[0])
        self._q1_tree_yield_gate.observe(lane.token, len(accepted))
        if self.draft_q1_tree_block_ready_gate:
            self._q1_tree_block_ready_gate.observe(lane.token,
                float(len(accepted) >= self.shallow_verify_min_tokens))
        # The shared publisher counts a deferred pass as a tree. Keep the
        # normalized model-work counters identical to late consumption.
        self.q1_tree_gpu_seconds += pending.started.elapsed_time(pending.done) / 1000
        self.q1_tree_gpu_model_seconds += pending.started.elapsed_time(pending.model_done) / 1000
        self.q1_tree_gpu_select_seconds += pending.model_done.elapsed_time(pending.done) / 1000
        if pending.phase_events is not None:
            e = pending.phase_events
            self.q1_tree_pre_gpu_seconds += e[0].elapsed_time(e[1]) / 1000
            self.q1_tree_recurrent_gpu_seconds += e[1].elapsed_time(e[2]) / 1000
            self.q1_tree_post_gpu_seconds += e[2].elapsed_time(e[3]) / 1000
        counts['bonus_deferred_consumed'] += 1
        counts['bonus_deferred_age_cycles'] += self.metrics['pipeline_cycles'] - task.launch_cycle
        self._record_deferred_bonus_cost(pending, len(accepted))
        counts['bonus_q2_join_calls'] += 1
        counts['bonus_q2_join_inputs'] += len(accepted)
        counts['bonus_q2_join_aligned_calls'] += any(row.branch == lane.parent_branch
            and row.stage == self.schedule.proposal_stage + 1 for row in lanes)
        counts['bonus_q2_join_finish_wait_seconds'] += pending.host_wait_seconds
        counts['bonus_q2_join_prepare_seconds'] += time.perf_counter() - started
        self._bonus_q2_join_branches.add(lane.branch)
        self._deferred_q1_bonus = None
        return True

    def _record_deferred_bonus_cost(self, pending, accepted, role_started=None, role_done=None):
        counts = self._q1_tree_coverage
        duration = pending.started.elapsed_time(pending.done) / 1000
        overlap = 0.
        if role_started is not None and role_done is not None:
            begin, end = (pending.ready.elapsed_time(event) for event in (pending.started, pending.done))
            rbegin, rend = (pending.ready.elapsed_time(event) for event in (role_started, role_done))
            overlap = max(0., min(end, rend) - max(begin, rbegin)) / 1000
        counts['bonus_probe_calls'] += 1
        counts['bonus_probe_rows'] += pending.graph_width
        counts['bonus_batch_accepted_inputs'] += accepted
        counts['bonus_probe_model_seconds'] += pending.started.elapsed_time(pending.model_done) / 1000
        if accepted:
            counts['bonus_deferred_consumed_model_seconds'] += pending.started.elapsed_time(pending.model_done) / 1000
        else:
            counts['bonus_deferred_discarded_rows'] += pending.graph_width
        counts['bonus_probe_total_seconds'] += duration
        counts['bonus_probe_host_wait_seconds'] += pending.host_wait_seconds
        counts['bonus_probe_core_launches'] += 1 if self._q1_tree_bonus_core_group else self.schedule.step_size
        counts['bonus_probe_overlap_seconds'] += overlap
        counts['bonus_probe_uncovered_seconds'] += max(0., duration - overlap)

    def _discard_deferred_bonus(self):
        task = getattr(self, '_deferred_q1_bonus', None)
        if task is None:
            return
        # Drain before allocator reuse. Finishing here transfers ownership to
        # the pinned ancestor ONLY; no lane state or automaton row is published.
        started = time.perf_counter()
        self.request.finish_q1_tail_bonus(task.pending)
        self._q1_tree_coverage['bonus_deferred_discard_wait_seconds'] += time.perf_counter() - started
        self._q1_tree_coverage['bonus_deferred_discarded'] += 1
        self._record_deferred_bonus_cost(task.pending, 0)
        self._deferred_q1_bonus = None

    def retain_branches(
        self,
        lanes: Sequence[PipelineLane],
        accepted_stage: int | None = None,
    ) -> None:
        """Release unused state slots and retain KV branches for the surviving lanes.

        lanes is the next cycle's list after pipeline.py has selected branches.
        accepted_stage is the accepted q1/q2 core iteration, or None. Its presence
        lets KV cleanup wait until the next forward(); its numerical value is
        not used here. State-slot ownership is updated immediately in either case.
        """
        native = getattr(self, '_native_q1_wavefront', None)
        if native is not None:
            native.retain(lanes)
        repair = getattr(self, '_ordinary_repair', None)
        if repair is not None:
            repair.retain(lanes)
        sibling_cache = getattr(self, '_q1_sibling_cache', None)
        if sibling_cache is not None:
            sibling_cache.expire(self.metrics['pipeline_cycles'])
            sibling_cache.retain(lanes)
            if not lanes:
                sibling_cache.close()
        if getattr(self, '_q1_state_reuse', None) is not None:
            self._q1_state_reuse.retain(lanes, self.metrics['pipeline_cycles'])
        critical = getattr(self, '_ouro_final_critical', None)
        if critical is not None:
            critical.retain(lanes)
        ordinary_two = getattr(self, "_ordinary_two", None)
        conflict = getattr(self, '_ordinary_conflict', None)
        if conflict is not None:
            conflict.retain(lanes)
            if not lanes:
                conflict.close()
        bonus_task = getattr(self, '_deferred_q1_bonus', None)
        if bonus_task is not None:
            parents = {**self._branch_parents, **{lane.branch: lane.parent_branch for lane in lanes}}
            if bonus_task.match(lanes, parents) is None:
                self._discard_deferred_bonus()
        if ordinary_two is not None:
            ordinary_two.retain(lanes)
        private_holds = self._raven_staircase.retain(lanes) if getattr(self, "_raven_staircase", None) else ()
        private_slots = tuple(self._raven_staircase.state_slots()) if getattr(self, "_raven_staircase", None) else ()
        self._state_slots.retain((
            *private_slots,
            *(slot for lane in lanes for slot in (
                *((lane.state,) if lane.state is not None else ()),
                *(node.state for node in lane.prefetched_q1_suffix),
                *(node.state for node in lane.q1_block_bonus_nodes),
            )),
        ))
        live_branches = {lane.branch for lane in lanes}
        if (getattr(self, '_tree_ancestor_policy', 'off') != 'off' or getattr(self, '_tree_survival', None) is not None
                or getattr(self, '_tree_root_policy', 'birth') != 'birth'):
            self._tree_known_lanes = {lane.branch: lane for lane in lanes}
        if not lanes and getattr(self, '_tree_survival', None) is not None:
            self._tree_survival.close()
        if not lanes and getattr(self, '_repair_anchor_survival', None) is not None:
            self._repair_anchor_survival.close()
        if not lanes and getattr(self, '_q1_frontier', None) is not None:
            self._q1_frontier.close(cycle=self.metrics['pipeline_cycles'])
        self._q1_block_launch_decisions = {
            branch: launch
            for branch, launch in self._q1_block_launch_decisions.items()
            if branch in live_branches
        }
        self._q1_block_reference_trace = {
            branch: trace for branch, trace in self._q1_block_reference_trace.items()
            if branch in live_branches
        }

        for branch, pending in tuple(self._pending_q1_block_prefix.items()):
            if branch not in live_branches:
                discard_started = (
                    time.perf_counter() if self._block_ledger is not None else None
                )
                self.request.discard_q1_block_prefix(pending)
                if self._block_ledger is not None:
                    assert discard_started is not None
                    self._block_ledger.capture_timeline(
                        branch, pending,
                        discard_wait_ms=(time.perf_counter() - discard_started) * 1000,
                    )
                    self._block_ledger.mark_if_open(
                        branch, status="discarded",
                        discard_cycle=self.metrics["pipeline_cycles"],
                        discard_reason="pruned_or_stopped_before_block_commit",
                    )
                del self._pending_q1_block_prefix[branch]
        for branch, pending in tuple(self._pending_raven_q1_blocks.items()):
            if branch not in live_branches:
                self.request.discard_raven_q1_block_prefix(pending)
                del self._pending_raven_q1_blocks[branch]
        if self._block_ledger is not None:
            for branch in self._block_ledger.rows:
                if branch not in live_branches:
                    self._block_ledger.mark_if_open(
                        branch, status="discarded",
                        discard_cycle=self.metrics["pipeline_cycles"],
                        discard_reason="pruned_before_block_launch",
                    )

        if accepted_stage is not None:
            # Save references to these lane objects, not copies of their fields.
            # The next forward() processes this cleanup before returning control
            # to pipeline.py, where those objects are updated for another cycle.
            self._deferred_lanes = tuple(lanes)
            return
        shadow_lanes = tuple(
            PipelineLane(
                stage=0, index=0, token=0,
                branch=pending.shadow_branch,
                parent_branch=pending.parent_branch,
            )
            for pending in self._pending_q1_block_prefix.values()
        ) + tuple(
            PipelineLane(
                stage=0, index=0, token=0,
                branch=shadow_branch,
                parent_branch=self.request.branch_manager._branch_nodes[
                    shadow_branch
                ].parent.branch_id,
            )
            for pending in self._pending_raven_q1_blocks.values()
            for shadow_branch in pending.shadow_branches
        )
        self.request.retain_branches((*lanes, *shadow_lanes, *private_holds, *self._bonus_holds()))

    def stats(self) -> dict[str, int | float]:
        """Return a copy of the work/acceptance counters, currently all integers.

        The wider value type allows generate_loopahead() to append a host timestamp
        to the returned dictionary without changing this executor's counters.
        """
        profiler = getattr(self, '_ordinary_profiler', None)
        if profiler is not None:
            profiler.stop()
            directory = Path(self._ordinary_profile_dir)
            directory.mkdir(parents=True, exist_ok=True)
            stem = f'ordinary_decode_{self.max_new_tokens}_{time.time_ns()}'
            profiler.export_chrome_trace(str(directory / (stem + '.json')))
            (directory / (stem + '.txt')).write_text(
                profiler.key_averages().table(sort_by='self_cuda_time_total', row_limit=40))
            self._ordinary_profiler = None
            self._ordinary_profile_dir = ''
        result = dict(self.metrics)
        result['q1_tree_stochastic'] = int(getattr(self, '_stochastic_q1_tree', False))
        if getattr(self, '_tree_cost_admission', None) is not None:
            result.update(self._tree_cost_admission.metrics())
        graph = getattr(getattr(self.request, 'runner', None), 'decode_cuda_graph_runner', None)
        grouped = getattr(graph, 'causal_group_attn_backend', None)
        if grouped is not None:
            result.update(grouped.loopahead_group_attention.metrics())
        joint_counts = getattr(graph, 'joint_group_attention_counts', None)
        if joint_counts is not None:
            names = ('metadata_batches', 'queries', 'prefix_groups', 'multi_groups',
                     'grouped_queries', 'native_packed_indices', 'packed_indices')
            result.update({'causal_group_attention_joint_' + key: value
                           for key, value in zip(names, joint_counts.cpu().tolist())})
        if getattr(self.request, 'q1_final_prefix_policy', None) is not None:
            result.update(self.request.q1_final_prefix_policy.metrics())
            checks = getattr(self.request, '_q1_final_prefix_checks', [])
            if checks:
                result['q1_final_prefix_check_records'] = json.dumps(checks)
        native = getattr(self, '_native_q1_wavefront', None)
        if native is not None:
            result.update(native.metrics())
        result.update(ordinary_causal_enabled=int(getattr(self, 'ordinary_causal_active', False)),
            ordinary_causal_block_pipeline_enabled=int(getattr(self, 'ordinary_causal_block_pipeline_enabled', True)),
            ordinary_causal_wide_arenas=int(getattr(self, 'ordinary_causal_wide', False)),
            ordinary_causal_ouro=int(getattr(self, 'ouro_causal_wide', False)),
            **{name: getattr(self, name, 0) for name in (
                'ordinary_causal_births', 'ordinary_causal_same_stage_rows',
                'ordinary_causal_extra_finals', 'ordinary_causal_batched_commits',
                'ordinary_causal_cached_birth_batches', 'ordinary_causal_max_cached_birth_width')})
        if getattr(self, '_ordinary_conflict', None) is not None:
            result.update(self._ordinary_conflict.metrics())
        if getattr(self, '_q1_sibling_audit', None) is not None:
            result.update(self._q1_sibling_audit.metrics())
        if getattr(self, '_q1_sibling_cache', None) is not None:
            result.update(self._q1_sibling_cache.metrics())
        if getattr(self, '_q1_state_reuse', None) is not None:
            result.update(self._q1_state_reuse.metrics())
            result['q1_state_reuse_shared_leases'] = sum(
                self.request.runner.decode_cuda_graph_runner.decode_slots.shared_refs.values())
        critical = getattr(self, '_ouro_final_critical', None)
        if critical is not None:
            result.update(critical.metrics())
        root_repairs = getattr(self, '_ouro_root_repairs', None)
        if root_repairs is not None:
            result.update(root_repairs.metrics())
        if getattr(self, '_q1_row_pruner', None) is not None:
            result.update(self._q1_row_pruner.metrics())
        if getattr(self, '_repair_coverage', None) is not None:
            result.update(self._repair_coverage.metrics())
        if getattr(self, '_ordinary_repair', None) is not None:
            result.update(self._ordinary_repair.metrics())
        if getattr(self, '_continuous_coverage', None) is not None:
            result.update(self._continuous_coverage.metrics(self.metrics['pipeline_cycles']))
        sizes = tuple(getattr(self, '_committed_cycle_sizes', {}).values())
        result.update(committed_group_cycles=len(sizes), committed_multi_token_cycles=sum(n > 1 for n in sizes),
            committed_extra_tokens=sum(max(0, n - 1) for n in sizes), committed_max_group=max(sizes, default=0),
            committed_q1_compared=getattr(self, '_committed_q1_compared', 0),
            committed_q1_matched=getattr(self, '_committed_q1_matched', 0))
        result.update({'q1_tree_root_' + key: value for key, value in
                       getattr(self, '_tree_root_counts', {}).items()})
        result.update({'q1_tree_anchor_' + key: value for key, value in
                       getattr(self, '_q1_anchor_counts', {}).items()})
        result['q1_tree_anchor_enabled'] = int(getattr(self, '_q1_tree_anchor_mode', 'off') != 'off')
        repair_ledger = getattr(self, '_repair_anchor_survival', None)
        if repair_ledger is not None:
            result.update({'q1_tree_anchor_repair_survival_' + key.removeprefix('q1_tree_survival_'): value
                           for key, value in repair_ledger.metrics().items()})
            result['q1_tree_anchor_repair_survival_unsettled'] = len(repair_ledger.active)
            if repair_ledger.records is not None:
                result['q1_tree_anchor_repair_survival_records'] = repair_ledger.records
        result.update({'q1_tree_coverage_' + key: value for key, value in
                       getattr(self, '_q1_tree_coverage', {}).items()})
        result.update(bonus_work_totals(getattr(self, 'q1_tree_calls', 0),
            getattr(self, 'q1_tree_target_rows', 0), getattr(self, 'q1_tree_gpu_model_seconds', 0.),
            getattr(self, '_q1_tree_coverage', {})))
        if getattr(self, 'tree_memory', None) is not None:
            from .q1_update_timing import UPDATE_TIMINGS
            for timing in UPDATE_TIMINGS:
                result['q1_tree_coverage_update_mode_' + timing] = int(
                    self.tree_memory.q1_update_timing == timing)
            result['q1_tree_coverage_update_timing_enabled'] = int(
                self.tree_memory.update_timing_ledger is not None)
            if self.tree_memory.update_timing_ledger is not None:
                result.update(self.tree_memory.update_timing_ledger.metrics())
            result['q1_tree_coverage_ngram_history_enabled'] = int(self.tree_memory.history_enabled)
            result['q1_tree_coverage_history_seed_patterns'] = self.tree_memory.history_seed_patterns
            result['q1_tree_coverage_history_commit_patterns'] = self.tree_memory.history_commit_patterns
            result['q1_tree_coverage_history_retrieval_calls'] = self.tree_memory.history_retrieval_calls
            result['q1_tree_coverage_history_disabled_root_fallbacks'] = self.tree_memory.history_disabled_root_fallbacks
            result['q1_tree_coverage_history_verified_contexts'] = len(self.tree_memory.verified_contexts)
            result['q1_tree_coverage_suffix_backoff_hits'] = self.tree_memory.suffix_backoff_hits
            result['q1_tree_coverage_suffix_backoff_conflicts'] = self.tree_memory.suffix_backoff_conflicts
            result['q1_tree_coverage_suffix_local_hits'] = self.tree_memory.suffix_local_hits
            result['q1_tree_coverage_suffix_longest_hits'] = self.tree_memory.suffix_longest_hits
            result['q1_tree_coverage_suffix_mixed_hits'] = self.tree_memory.suffix_mixed_hits
            result['q1_tree_coverage_suffix_cross_tier_committed_wins'] = self.tree_memory.suffix_cross_tier_committed_wins
            result['q1_tree_coverage_suffix_cross_tier_local_wins'] = self.tree_memory.suffix_cross_tier_local_wins
            result['q1_tree_coverage_suffix_cross_tier_blocked'] = self.tree_memory.suffix_cross_tier_blocked
            result['q1_tree_coverage_suffix_match_tokens'] = self.tree_memory.suffix_match_tokens
            result['q1_tree_coverage_history_rebuilds'] = self.tree_memory.history_rebuilds
            result['q1_tree_coverage_history_scanned_tokens'] = self.tree_memory.history_scanned_tokens
            result['q1_tree_coverage_history_tail_saved_tokens'] = self.tree_memory.history_tail_saved_tokens
            result['q1_tree_coverage_history_anchor_hits'] = self.tree_memory.history_anchor_hits
            result['q1_tree_coverage_history_anchor_misses'] = self.tree_memory.history_anchor_misses
            result['q1_tree_coverage_history_anchor_prefix_tokens'] = self.tree_memory.history_anchor_prefix_tokens
            if self.tree_memory.future_logits is not None:
                result.update(self.tree_memory.future_logits.metrics())
            if getattr(self.tree_memory, 'computed_logits', None) is not None:
                result.update(self.tree_memory.computed_logits.metrics())
            if getattr(self.tree_memory, 'context_witness', None) is not None:
                result.update(self.tree_memory.context_witness.metrics())
        result['q1_tree_metadata_builds'] = getattr(self.request, 'raven_tree_metadata_builds', 0)
        # Native LoopAhead also uses these graphs; do not hide its work behind
        # the q1-tree metrics gate or report a missing counter as zero work.
        for name in ('model_batches', 'graph_launches', 'fused_cycles'):
            result['ordinary_core_' + name] = getattr(self.request, 'ordinary_core_' + name, 0)
        result['joint_post_ordinary_calls'] = getattr(self.request, 'ordinary_post_calls', 0)
        for name in ('attempts', 'cycles', 'fallbacks', 'fallback_joint_tree', 'fallback_birth',
                     'fallback_width', 'fallback_dependency', 'graph_launches_saved',
                     'core_rows', 'post_rows', 'consumed_posts', 'prepared_birth_rows'):
            result['stable_wavefront_' + name] = getattr(self.request, 'stable_wavefront_' + name, 0)
        result['stable_wavefront_unconsumed'] = int(getattr(self.request, '_stable_post_pending', None) is not None)
        result['stable_wavefront_check_records'] = json.dumps(getattr(self.request, '_stable_check_records', []))
        for name in ('batches', 'calls', 'normal_rows', 'tree_rows', 'hidden_max_error', 'kv_max_error', 'checks',
                     'graph_launches', 'k_cycles', 'k_checks', 'k_hidden_max_error', 'k_kv_max_error',
                     'inline_pre_calls', 'inline_post_calls', 'packed_upload_calls', 'packed_upload_bytes'):
            result['joint_core_' + name] = getattr(self.request, 'joint_core_' + name, 0)
        graph = self.request.runner.decode_cuda_graph_runner
        joint = getattr(graph, 'ouro_joint_core', None) or getattr(graph, 'raven_joint_core', None)
        cost_probe = getattr(getattr(joint, 'cycle', None), 'cost_probe', None)
        if cost_probe is not None:
            cost_probe.flush()  # Diagnostic requests only; never a throughput arm.
        if getattr(joint, 'tile_ledger', False):
            result['joint_core_tile_m16_widths'] = json.dumps(sorted(joint.m16_widths))
            result['joint_core_tile_width_counts'] = json.dumps(
                getattr(self.request, 'joint_core_tile_width_counts', {}), sort_keys=True)
        result['joint_core_model_batches_saved'] = (result['joint_core_batches']
            if joint is not None and joint.mode == 'joined' else 0)
        for name in ('calls', 'normal_rows', 'tree_rows', 'graph_launches', 'model_batches_saved',
                     'checks', 'logits_max_error', 'kv_max_error', 'hidden_max_error',
                     'deferred_calls', 'fallback_calls'):
            result['joint_post_' + name] = getattr(self.request, 'joint_post_' + name, 0)
        for name in ('role_calls', 'role_rows', 'path_nodes', 'state_calls', 'state_rows', 'metadata_uploads'):
            result['q1_materialize_' + name] = getattr(self.request, 'q1_materialize_' + name, 0)
        if getattr(self, '_tree_survival', None) is not None:
            result.update(self._tree_survival.metrics())
            if self._tree_survival.records is not None:
                result['q1_tree_survival_records'] = self._tree_survival.records
        if getattr(self, '_q1_final_yield_budget', None) is not None:
            result.update(self._q1_final_yield_budget.metrics())
        if getattr(self, '_q1_frontier', None) is not None:
            result.update(self._q1_frontier.metrics())
        if getattr(self, '_q1_root_graft', None) is not None:
            result.update(self._q1_root_graft.metrics())
        final_admission = getattr(self, '_final_tree_admission', None)
        if final_admission is not None:
            result.update(final_admission.metrics())
        result.update({'q1_tree_ancestor_' + key: value for key, value in
                       getattr(self, '_tree_ancestor_counts', {}).items()})
        result.update({'raven_causal_block_' + name: value
                       for name, value in getattr(self, 'raven_causal_block_counts', {}).items()})
        result.update(
            decision_read_host_seconds=self.decision_read_host_seconds,
            decision_read_sync_wait_seconds=self.decision_read_sync_wait_seconds,
            decision_read_cpu_after_sync_seconds=self.decision_read_cpu_after_sync_seconds,
        )
        if self.draft_q1_graph_prefetch:
            result.update(
                q1_graph_prefetch_attempts=self.q1_graph_prefetch_attempts,
                q1_graph_prefetch_matches=self.q1_graph_prefetch_matches,
            )
        if self.draft_q1_tree:
            result.update(
                q1_tree_calls=self.q1_tree_calls,
                q1_tree_paths_ge_block_min=self.q1_tree_paths_ge_block_min,
                q1_tree_parent_q1_selected=self.q1_tree_parent_q1_selected,
                q1_tree_parent_q1_selected_long=self.q1_tree_parent_q1_selected_long,
                q1_tree_parent_gate_floor=(0 if self._q1_tree_parent_gate is None
                                          else self._q1_tree_parent_gate.floor),
                q1_tree_parent_gate_skipped=(0 if self._q1_tree_parent_gate is None
                                            else self._q1_tree_parent_gate.skipped),
                q1_tree_parent_gate_probes=(0 if self._q1_tree_parent_gate is None
                                           else self._q1_tree_parent_gate.probes),
                q1_tree_target_logits=int(self.draft_q1_tree_target_logits),
                ordinary_q1_topk_enabled=int(self.draft_ordinary_q1_topk),
                ordinary_q1_topk_rows=self.ordinary_q1_topk_rows,
                ordinary_q2_topk_enabled=int(self.draft_ordinary_q2_topk),
                ordinary_q2_overlay_descendant_rows=self.ordinary_q2_overlay_descendant_rows,
                ordinary_q2_topk_rows=self.ordinary_q2_topk_rows,
                ordinary_q2_topk_changed_rows=self.ordinary_q2_topk_changed_rows,
                q1_tree_nodes=self.q1_tree_nodes,
                q1_tree_target_rows=self.q1_tree_target_rows,
                q1_tree_accepted=self.q1_tree_accepted,
                q1_tree_accept_one=self.q1_tree_accept_one,
                q1_tree_accept_multi=self.q1_tree_accept_multi,
                q1_tree_seconds=self.q1_tree_seconds,
                q1_tree_skipped_no_history=self.q1_tree_skipped_no_history,
                q1_tree_skipped_low_support=self.q1_tree_skipped_low_support,
                q1_tree_min_history_support=self.draft_q1_tree_min_history_support,
                q1_tree_history_span=self.draft_q1_tree_history_span,
                q1_tree_history_chain=int(self.draft_q1_tree_history_chain),
                q1_tree_committed_logits_only=int(
                    self.draft_q1_tree_committed_logits_only
                ),
                q1_tree_branch_overlay_delay_cycles=(
                    self.draft_q1_tree_overlay_delay_cycles
                ),
                q1_tree_block_ready_gate=int(self.draft_q1_tree_block_ready_gate),
                q1_tree_skipped_block_ready=self.q1_tree_skipped_block_ready,
                q1_tree_skipped_low_yield=self.q1_tree_skipped_low_yield,
                q1_tree_warmup_tokens=self.draft_q1_tree_warmup_tokens,
                q1_tree_skipped_warmup=self.q1_tree_skipped_warmup,
                q1_tree_max_uncommitted_gap=self.draft_q1_tree_max_uncommitted_gap,
                q1_tree_skipped_prefix_gap=self.q1_tree_skipped_prefix_gap,
                q1_tree_yield_probes=self._q1_tree_yield_gate.probes,
                q1_tree_reused_rows=self.q1_tree_reused_rows,
                q1_tree_overlap_cycles=self.q1_tree_overlap_cycles,
                q1_tree_gpu_seconds=self.q1_tree_gpu_seconds,
                q1_tree_gpu_model_seconds=self.q1_tree_gpu_model_seconds,
                q1_tree_gpu_select_seconds=self.q1_tree_gpu_select_seconds,
                q1_tree_pre_gpu_seconds=self.q1_tree_pre_gpu_seconds,
                q1_tree_recurrent_gpu_seconds=self.q1_tree_recurrent_gpu_seconds,
                q1_tree_post_gpu_seconds=self.q1_tree_post_gpu_seconds,
                q1_tree_gpu_overlap_seconds=self.q1_tree_gpu_overlap_seconds,
                q1_tree_gpu_before_role_seconds=self.q1_tree_gpu_before_role_seconds,
                q1_tree_gpu_after_role_seconds=self.q1_tree_gpu_after_role_seconds,
                q1_tree_host_wait_seconds=self.q1_tree_host_wait_seconds,
                q1_tree_launch_host_seconds=self.q1_tree_launch_host_seconds,
                q1_tree_finish_host_seconds=self.q1_tree_finish_host_seconds,
                q1_tree_early_launches=self.q1_tree_early_launches,
                q1_tree_adaptive_budget=int(self._q1_tree_budget is not None),
                q1_tree_budget_probes=(
                    0 if self._q1_tree_budget is None else self._q1_tree_budget.probes
                ),
                q1_tree_budget_promotions=(
                    0 if self._q1_tree_budget is None else self._q1_tree_budget.promotions
                ),
                q1_tree_budget_demotions=(
                    0 if self._q1_tree_budget is None else self._q1_tree_budget.demotions
                ),
                q1_block_calls=self.q1_block_calls,
                q1_block_fused_root_final=int(
                    self.raven_fuse_q1_block_root_final
                ),
                q1_block_fused_root_final_calls=(
                    self.q1_block_fused_root_final_calls
                ),
                q1_block_loop_count=self.schedule.stages,
                q1_block_final_stage=self.schedule.stages - 1,
                q1_block_middle_graphs_per_block=self.schedule.stages - 3,
                q1_block_final_parent_inclusive=int(
                    self.shallow_verify_final_parent_inclusive
                ),
                q1_block_root_prefix_reuse=int(
                    self.shallow_verify_root_prefix_reuse
                ),
                q1_block_root_reused_rows=self.q1_block_root_reused_rows,
                q1_block_final_parent_prelaunch=int(
                    self.shallow_verify_final_parent_prelaunch
                ),
                q1_block_final_parent_replace=int(
                    self.shallow_verify_final_parent_replace
                ),
                q1_block_final_parent_split=int(
                    self.shallow_verify_final_parent_split
                ),
                q1_block_final_parent_split_serial=int(
                    self.shallow_verify_final_parent_split_serial
                ),
                q1_block_parent_async_readback=int(
                    self.shallow_verify_parent_async_readback
                ),
                q1_block_parent_decision_wait_seconds=(
                    self.q1_block_parent_decision_wait_seconds
                ),
                q1_block_final_parent_gpu_seconds=(
                    self.q1_block_final_parent_gpu_seconds
                ),
                q1_block_final_parent_lead_seconds=(
                    self.q1_block_final_parent_lead_seconds
                ),
                q1_block_ready_at_parent_selection=self.q1_block_ready_at_parent_selection,
                q1_block_pending_at_parent_selection=self.q1_block_pending_at_parent_selection,
                q1_block_final_full_accept_calls=self.q1_block_final_full_accept_calls,
                q1_block_bonus_attempts=self.q1_block_bonus_attempts,
                q1_block_bonus_full_accepts=self.q1_block_bonus_full_accepts,
                q1_block_bonus_token_matches=self.q1_block_bonus_token_matches,
                q1_block_bonus_promotions=self.q1_block_bonus_promotions,
                q1_block_bonus_deferred_for_wavefront=(
                    self.q1_block_bonus_deferred_for_wavefront
                ),
                q1_block_bonus_skipped_no_q1_parent=self.q1_block_bonus_skipped_no_q1_parent,
                q1_block_bonus_skipped_low_yield=self.q1_block_bonus_skipped_low_yield,
                q1_block_bonus_q2_advances=self.q1_block_bonus_q2_advances,
                q1_block_bonus_q2_promotions=self.q1_block_bonus_q2_promotions,
                q1_block_bonus_wavefront_attempts=self.q1_block_bonus_wavefront_attempts,
                q1_block_bonus_wavefront_promotions=self.q1_block_bonus_wavefront_promotions,
                q1_block_bonus_continuation_gpu_seconds=self.q1_block_bonus_continuation_gpu_seconds,
                q1_block_bonus_continuation_overlap_gpu_seconds=self.q1_block_bonus_continuation_overlap_gpu_seconds,
                q1_block_bonus_continuation_host_seconds=self.q1_block_bonus_continuation_host_seconds,
                q1_block_bonus_continuation_read_wait_seconds=self.q1_block_bonus_continuation_read_wait_seconds,
                q1_block_bonus_q2_early=int(self.shallow_verify_bonus_q2_early),
                q1_block_bonus_q2_early_calls=self.q1_block_bonus_q2_early_calls,
                q1_block_bonus_q2_early_gpu_seconds=self.q1_block_bonus_q2_early_gpu_seconds,
                q1_block_staggered=int(self.shallow_verify_staggered),
                q1_block_parallel_tail=int(self.shallow_verify_parallel_tail),
                q1_block_parallel_tail_calls=self.q1_block_parallel_tail_calls,
                q1_block_bonus_early_wavefront=int(
                    self.shallow_verify_bonus_early_wavefront
                ),
                q1_block_prepare_ahead=int(self.shallow_verify_prepare_ahead),
                q1_block_prepare_host_seconds=self.q1_block_prepare_host_seconds,
                q1_block_launch_host_seconds=self.q1_block_launch_host_seconds,
                q1_block_diagnostics_enabled=int(self.q1_block_diagnostics),
                q1_block_tokens=self.q1_block_tokens,
                q1_block_accepted=self.q1_block_accepted,
                q1_block_adaptive_width=int(
                    self._q1_block_width_policy is not None
                ),
                q1_block_adaptive_width_calls=(
                    self.q1_block_adaptive_width_calls
                ),
                q1_block_adaptive_rows_saved=(
                    self.q1_block_adaptive_rows_saved
                ),
                q1_block_adaptive_width_probes=(
                    0 if self._q1_block_width_policy is None
                    else self._q1_block_width_policy.probes
                ),
                q1_block_seconds=self.q1_block_seconds,
                q1_block_prefix_calls=self.q1_block_prefix_calls,
                q1_block_early_prefix_calls=self.q1_block_early_prefix_calls,
                q1_block_skipped_short_path=self.q1_block_skipped_short_path,
                q1_block_skipped_low_yield=self.q1_block_skipped_low_yield,
                q1_block_yield_probes=self._q1_block_yield_gate.probes,
                q1_block_prefix_gpu_seconds=self.q1_block_prefix_gpu_seconds,
                q1_block_stage1_gpu_seconds=self.q1_block_stage1_gpu_seconds,
                q1_block_stage2_gpu_seconds=self.q1_block_stage2_gpu_seconds,
                q1_block_stage3_gpu_seconds=self.q1_block_stage3_gpu_seconds,
                q1_block_overlap_gpu_seconds=self.q1_block_overlap_gpu_seconds,
                q1_block_two_cycle_overlap_gpu_seconds=self.q1_block_two_cycle_overlap_gpu_seconds,
                q1_block_between_cycles_gpu_seconds=self.q1_block_between_cycles_gpu_seconds,
                q1_block_before_role_gpu_seconds=self.q1_block_before_role_gpu_seconds,
                q1_block_after_role_gpu_seconds=self.q1_block_after_role_gpu_seconds,
                q1_block_host_wait_seconds=self.q1_block_host_wait_seconds,
                q1_block_fallbacks=self.q1_block_fallbacks,
                q1_block_root_stage1_max_error=self.q1_block_root_stage1_max_error,
                q1_block_root_stage1_nonfinite=self.q1_block_root_stage1_nonfinite,
                q1_block_input_max_error=self.q1_block_input_max_error,
                q1_block_stage3_probe_calls=self.q1_block_stage3_probe_calls,
                q1_block_stage3_probe_tokens=self.q1_block_stage3_probe_tokens,
                q1_block_stage3_compared=self.q1_block_stage3_compared,
                q1_block_stage3_token_matches=self.q1_block_stage3_token_matches,
                q1_block_stage3_token_mismatches=self.q1_block_stage3_token_mismatches,
                q1_block_commit_enabled=int(self.shallow_verify_commit),
                raven_block_wavefront_reuse_count=(
                    self.raven_block_wavefront_reuse_count
                ),
                raven_block_stage0_cache_reuse_count=self.raven_block_stage0_cache_reuse_count,
                raven_block_wavefront_reuse_stage_sum=(
                    self.raven_block_wavefront_reuse_stage_sum
                ),
                raven_block_wavefront_candidate_count=(
                    self.raven_block_wavefront_candidate_count
                ),
                raven_block_tail_attempts=self.raven_block_tail_attempts,
                raven_block_target_core_rows=self.raven_block_target_core_rows,
                raven_block_merged_tail_calls=self.raven_block_merged_tail_calls,
                raven_block_merged_tail_rows=self.raven_block_merged_tail_rows,
                raven_block_merged_tail_saved_launches=self.raven_block_merged_tail_saved_launches,
                raven_ordinary_causal_births=self.ordinary_causal_births,
                raven_ordinary_causal_same_stage_rows=self.ordinary_causal_same_stage_rows,
                raven_ordinary_causal_final_batches=self.ordinary_causal_final_batches,
                raven_ordinary_causal_extra_finals=self.ordinary_causal_extra_finals,
                raven_ordinary_causal_batched_commits=self.ordinary_causal_batched_commits,
                raven_ordinary_causal_target_bypasses=self.ordinary_causal_target_bypasses,
                **{'raven_ordinary_patch_' + key: value for key, value in self.ordinary_patch_counts.items()},
                raven_ordinary_causal_cached_birth_batches=self.ordinary_causal_cached_birth_batches,
                raven_ordinary_causal_deferred_cached_birth_rows=self.ordinary_causal_deferred_cached_birth_rows,
                raven_ordinary_causal_max_cached_birth_width=self.ordinary_causal_max_cached_birth_width,
                **{'raven_ordinary_coalesced_' + key: value for key, value in self.ordinary_coalesced_counts.items()},
                **(self._ordinary_wait_audit.metrics() if self._ordinary_wait_audit is not None else {}),
                raven_tree_cache_only=int(self.q1_tree_cache_only),
                raven_block_net_cycle_probe_interval=self.raven_block_net_cycle_probe_interval,
                raven_block_snapshot_rows=self.raven_block_snapshot_rows,
                raven_block_snapshot_skipped_short=self.raven_block_snapshot_skipped_short,
                **{"raven_continuous_window_" + key: value for key, value in self.raven_continuous_window_counts.items()},
                **(self._ordinary_final_reuse_audit.metrics(self.max_new_tokens)
                   if self._ordinary_final_reuse_audit is not None else {}),
                **(self._ordinary_two.metrics() if self._ordinary_two is not None else {}),
                decision_readback_batches=max(0, self.decisions.readback.calls - 1),
                **(self._raven_staircase.metrics() if self._raven_staircase is not None else {}),
                raven_block_target_core_launches=self.raven_block_target_core_launches,
                raven_block_target_post_rows=self.raven_block_target_post_rows,
                raven_block_cached_kv_slot_reads=self.raven_block_cached_kv_slot_reads,
                raven_block_cached_kv_readback_batches=self.raven_block_cached_kv_readback_batches,
                raven_block_tail_commits=self.raven_block_tail_commits,
                raven_block_tail_overlap_attempts=(
                    self.raven_block_tail_overlap_attempts
                ),
                raven_block_tail_overlap_queued=(
                    self.raven_block_tail_overlap_queued
                ),
                raven_block_tail_overlap_seconds=(
                    self.raven_block_tail_overlap_seconds
                ),
                raven_block_tail_frontier_attempts=(
                    self.raven_block_tail_frontier_attempts
                ),
                raven_block_tail_frontier_commits=(
                    self.raven_block_tail_frontier_commits
                ),
                raven_block_tail_frontier_stages=(
                    self.raven_block_tail_frontier_stages
                ),
                raven_block_net_cycle_gate=int(
                    self.raven_block_net_cycle_gate
                ),
                raven_block_net_cycle_gate_calls=(
                    self.raven_block_net_cycle_gate_calls
                ),
                raven_block_net_cycle_gate_skips=(
                    self.raven_block_net_cycle_gate_skips
                ),
                raven_block_net_cycle_gate_probes=(
                    self.raven_block_net_cycle_gate_probes
                ),
                raven_block_net_cycle_estimate_sum=(
                    self.raven_block_net_cycle_estimate_sum
                ),
                raven_block_net_cycle_remaining_sum=(
                    self.raven_block_net_cycle_remaining_sum
                ),
                raven_block_net_cycle_verify_sum=(
                    self.raven_block_net_cycle_verify_sum
                ),
                raven_block_net_cycle_stage_sum=(
                    self.raven_block_net_cycle_stage_sum
                ),
                q1_block_causal_verify=int(self.shallow_verify_causal_verify),
                q1_block_suspended_lanes=self.q1_block_suspended_lanes,
                q1_tree_topk_staged=self.tree_memory.staged_topk_rows,
                q1_topk_all_staged=(
                    self.tree_memory.staged_topk_rows + self.ordinary_q1_topk_rows
                    + self.ordinary_q2_topk_rows
                ),
                q1_tree_topk_promoted=self.tree_memory.promoted_topk_rows,
                q1_tree_topk_unpromoted=(
                    self.tree_memory.staged_topk_rows
                    + self.ordinary_q1_topk_rows
                    + self.ordinary_q2_topk_rows
                    - self.tree_memory.promoted_topk_rows
                    + self.q1_tree_target_only_promotions
                ),
                q1_tree_target_only_promotions=self.q1_tree_target_only_promotions,
                q1_tree_target_changed_rows=self.q1_tree_target_changed_rows,
                q1_tree_context_refill_nodes=self.q1_tree_context_refill_nodes,
                q1_tree_spine_added_nodes=self.q1_tree_spine_added_nodes,
                q1_tree_expansion_breadth=self.draft_q1_tree_expansion_breadth,
                q1_tree_spine_reserve=self.draft_q1_tree_spine_reserve,
                q1_tree_shape_calls=self.q1_tree_shape_calls,
                q1_tree_shape_initial_nodes=self.q1_tree_shape_initial_nodes,
                q1_tree_shape_main_spine_nodes=self.q1_tree_shape_main_spine_nodes,
                q1_tree_shape_non_spine_nodes=self.q1_tree_shape_non_spine_nodes,
                q1_tree_shape_branching_points=self.q1_tree_shape_branching_points,
                q1_tree_shape_leaf_nodes=self.q1_tree_shape_leaf_nodes,
                q1_tree_shape_max_depth=self.q1_tree_shape_max_depth,
                q1_tree_rebalance16=int(self.draft_q1_tree_rebalance16),
                q1_tree_context_cache_hits=self.q1_tree_context_cache_hits,
                q1_tree_branch_overlay_hits=self.q1_tree_branch_overlay_hits,
                q1_tree_branch_overlay_delayed_skips=(
                    self.tree_memory.branch_overlay_delayed_skips
                ),
                q1_tree_branch_overlay_no_committed_row_hits=(
                    self.tree_memory.branch_overlay_no_committed_row_hits
                ),
                q1_tree_branch_overlay_redundant_hits=(
                    self.tree_memory.branch_overlay_redundant_hits
                ),
                q1_tree_branch_overlay_conflicting_hits=(
                    self.tree_memory.branch_overlay_conflicting_hits
                ),
                q1_tree_branch_overlay_early_commit_hits=(
                    self.tree_memory.branch_overlay_early_commit_hits
                ),
                q1_tree_branch_overlay_early_commit_lead_cycles=(
                    self.tree_memory.branch_overlay_early_commit_lead_cycles
                ),
                q1_tree_context_cache_rows=self.tree_memory.context_cache_size,
                q1_tree_memory_online=int(self.tree_memory.online_updates),
                q1_tree_topk_online=int(
                    self.tree_memory.online_updates and self.tree_memory.promote_topk
                ),
                q1_tree_branch_logit_overlay=int(
                    self.draft_q1_tree
                    and self.tree_memory.online_updates
                    and self.tree_memory.promote_topk
                    and self.tree_memory.allow_branch_overlay
                ),
            )
            for source in self.q1_tree_candidate_nodes_by_source:
                result[f"q1_tree_candidate_nodes_{source}"] = (
                    self.q1_tree_candidate_nodes_by_source[source]
                )
                result[f"q1_tree_accepted_nodes_{source}"] = (
                    self.q1_tree_accepted_nodes_by_source[source]
                )
        if self.draft_q2_tree_prefetch:
            result.update(
                q2_tree_calls=self.q2_tree_calls,
                q2_tree_reused_rows=self.q2_tree_reused_rows,
                q2_tree_seconds=self.q2_tree_seconds,
            )
        if isinstance(self.decisions, TreeDecisionPolicy) and self.decisions.chain_depth:
            result.update(
                draft_chain_offered=self.decisions.chain_offered,
                draft_chain_selected=self.decisions.chain_selected,
                draft_chain_verified=self.decisions.chain_verified,
                draft_chain_accepted=self.decisions.chain_accepted,
                draft_chain_selected_override=self.decisions.chain_selected_override,
                draft_chain_verified_override=self.decisions.chain_verified_override,
                draft_chain_accepted_override=self.decisions.chain_accepted_override,
                draft_chain_override_native_would_accept=(
                    self.decisions.chain_override_native_would_accept
                ),
            )
            for source in ("history", "bonus"):
                for stage, counts in (
                    ("offered", self.decisions.chain_offered_by_source),
                    ("selected", self.decisions.chain_selected_by_source),
                    ("verified", self.decisions.chain_verified_by_source),
                    ("accepted", self.decisions.chain_accepted_by_source),
                ):
                    result[f"draft_chain_{stage}_{source}"] = counts[source]
                for stage, counts in self.decisions.chain_override_counts_by_source.items():
                    result[f"draft_chain_override_{stage}_{source}"] = counts[source]
            if self.decisions.chain_branches > 1:
                result.update(
                    draft_multi_alternates_offered=self.decisions.multi_alternates_offered,
                    draft_multi_alternates_verified=self.decisions.multi_alternates_verified,
                    draft_multi_alternates_accepted=self.decisions.multi_alternates_accepted,
                )
                for stage, counts in self.decisions.multi_alternates_by_source.items():
                    for source, count in counts.items():
                        result[f"draft_multi_alternates_{stage}_{source}"] = count
        return result


@torch.inference_mode()
def generate_loopahead(
    runner: ModelRunner,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    *,
    sampling: _SamplingOptions | None = None,
    generator: torch.Generator | None = None,
    draft_ngram: int | None = None,
    draft_max_breadth: int = 8,
    draft_chain_depth: int = 0,
    draft_q1_graph_prefetch: bool = False,
    draft_q1_tree_nodes: int = 0,
    draft_q1_tree_depth: int = 3,
    draft_q1_tree_min_mean_accepted: float = 2.0,
    draft_q1_tree_min_history_support: int = 1,
    draft_q1_tree_warmup_tokens: int = 0,
    draft_q1_tree_early_launch: bool = False,
    shallow_verify_consume: bool = False,
    shallow_verify_commit: bool = False,
    shallow_verify_bonus_prefetch: bool = False,
    shallow_verify_bonus_q2_overlap: bool = False,
    shallow_verify_bonus_wavefront: bool = False,
    shallow_verify_bonus_tree_cache: bool = False,
    shallow_verify_min_tokens: int | None = None,
    shallow_verify_min_acceptance_ratio: float = 0.75,
    draft_q1_tree_static_memory: bool = False,
    draft_q1_tree_history_only: bool = False,
    draft_q1_tree_committed_logits_only: bool = False,
    draft_q1_tree_adaptive_budget: bool = False,
    draft_q1_tree_target_logits: bool = False,
    draft_q2_tree_prefetch: bool = False,
    draft_chain_branches: int = 1,
    draft_chain_logit_gap: float = 1.0,
    draft_history_min_support: int = 1,
    draft_history_min_agreement: float = 0.0,
    draft_history_logit_gap: float | None = None,
    candidates_logit_gap: float | None = None,
    should_stop: Callable[[Sequence[int]], bool],
) -> tuple[list[int], dict[str, int | float]]:
    """Generate completion IDs for one prompt and return IDs plus timing/counters.

    runner is initialized for LoopAhead. prompt_ids excludes any completion tokens;
    max_new_tokens is a positive total completion budget including the first token.
    sampling=None means greedy; otherwise use the supplied filtering settings and
    optional CUDA generator. should_stop is called after the first token and each
    later commit with the full completion so far; True stops generation.

    Returned IDs exclude the prompt and uncommitted drafts. Statistics include
    integer work/acceptance counts and decode_tokens (excluding the first token).
    decode_started_at is a perf_counter timestamp taken after the first stopping
    callback; the server records the end separately. No end-to-end tok/s is
    computed here. Synchronize the model device before returning.
    """
    decode_started_at: float | None = None

    def timed_should_stop(output_ids: Sequence[int]) -> bool:
        """Run the caller's stopping/output callback and mark decode start once."""
        nonlocal decode_started_at
        stop = should_stop(output_ids)
        if decode_started_at is None:
            # The final endpoint decision has synchronized before this call.
            # Start after processing the first completion, matching baseline.
            decode_started_at = time.perf_counter()
        return stop

    executor = LoopAheadExecutor(
        runner,
        prompt_ids,
        max_new_tokens,
        sampling=sampling,
        generator=generator,
        draft_ngram=draft_ngram,
        draft_max_breadth=draft_max_breadth,
        draft_chain_depth=draft_chain_depth,
        draft_q1_graph_prefetch=draft_q1_graph_prefetch,
        draft_q1_tree_nodes=draft_q1_tree_nodes,
        draft_q1_tree_depth=draft_q1_tree_depth,
        draft_q1_tree_min_mean_accepted=draft_q1_tree_min_mean_accepted,
        draft_q1_tree_min_history_support=draft_q1_tree_min_history_support,
        draft_q1_tree_warmup_tokens=draft_q1_tree_warmup_tokens,
        draft_q1_tree_early_launch=draft_q1_tree_early_launch,
        shallow_verify_consume=shallow_verify_consume,
        shallow_verify_commit=shallow_verify_commit,
        shallow_verify_bonus_prefetch=shallow_verify_bonus_prefetch,
        shallow_verify_bonus_q2_overlap=shallow_verify_bonus_q2_overlap,
        shallow_verify_bonus_wavefront=shallow_verify_bonus_wavefront,
        shallow_verify_bonus_tree_cache=shallow_verify_bonus_tree_cache,
        shallow_verify_min_tokens=shallow_verify_min_tokens,
        shallow_verify_min_acceptance_ratio=shallow_verify_min_acceptance_ratio,
        draft_q1_tree_static_memory=draft_q1_tree_static_memory,
        draft_q1_tree_history_only=draft_q1_tree_history_only,
        draft_q1_tree_committed_logits_only=draft_q1_tree_committed_logits_only,
        draft_q1_tree_adaptive_budget=draft_q1_tree_adaptive_budget,
        draft_q1_tree_target_logits=draft_q1_tree_target_logits,
        draft_q2_tree_prefetch=draft_q2_tree_prefetch,
        draft_chain_branches=draft_chain_branches,
        draft_chain_logit_gap=draft_chain_logit_gap,
        draft_history_min_support=draft_history_min_support,
        draft_history_min_agreement=draft_history_min_agreement,
        draft_history_logit_gap=draft_history_logit_gap,
        candidates_logit_gap=candidates_logit_gap,
        should_stop=timed_should_stop,
    )
    torch.cuda.synchronize(runner.device)

    first_token = executor.first_token()
    output = [first_token]
    if timed_should_stop(output):
        executor.finish_without_pipeline()
    else:
        prompt_context = (
            tuple(prompt_ids[-(draft_ngram - 1) :]) if draft_ngram and draft_ngram > 1 else ()
        )
        output = continue_pipelined(
            first_token,
            max_new_tokens,
            executor,
            initial_context=prompt_context,
        )
    torch.cuda.synchronize(runner.device)

    stats = executor.stats()
    stats["decode_tokens"] = max(len(output) - 1, 0)
    if decode_started_at is not None:
        stats["decode_started_at"] = decode_started_at
    if executor._block_ledger is not None:
        try:
            ledger_path = executor._block_ledger.write(output, stats)
        except OSError:
            # An optional diagnostic must not turn a completed decode into a
            # failed request when the output directory is unavailable/full.
            logger.exception("q1 block pipeline ledger could not be written")
            stats["q1_block_ledger_write_error"] = 1
        else:
            logger.info("q1 block pipeline ledger saved to %s", ledger_path)
            stats["q1_block_ledger_write_error"] = 0
    return output, stats

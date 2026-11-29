"""Schedule token replicas and select branches without handling CUDA or KV data.

One cycle advances every live lane by K recurrent iterations. Readouts at q1,
optional q2, and final depth propose or commit the next token. The executor owns
tensor computation, sampling, and physical state/KV storage; this module owns
the logical tree and the ordered list of committed completion token IDs.
"""

import logging
import os
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

from .raven_block_policy import remaining_pipeline_cycles
from .ordinary_causal import causal_stage_ready, cached_birth_budget

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AlternateDraft:
    """Another q1 child, with the remaining tokens of its own chain."""

    token: int
    suffix: tuple[int, ...] = ()
    sources: tuple[str, ...] = ()
    source: str = ""


@dataclass(frozen=True)
class PrefetchedQ1Node:
    """One q1-verified token staged for its ordinary pipeline birth cycle."""

    token: int
    state: int
    prediction: int
    kv_slot: int
    q1_topk: tuple[int, ...] = ()  # Provisional until this node reaches final.
    # Raven reference verification may cache pre/core/post timelines together.
    role_kv_slots: tuple[tuple[str, int, int], ...] = ()
    coverage_cohort: tuple[int, int] | None = None
    coverage_root: bool | None = None
    native_tail: bool = False  # Real own-context q1, not an automaton guess.
    q1_read_bound: int | None = None  # Actual producer's FINAL-prefix read bound.
    proposal_state: Any = None  # Owned CUDA q1 probabilities; stochastic only.


@dataclass(frozen=True)
class VerifiedQ1Block:
    """A q1-verified causal path awaiting one block-level final check."""

    nodes: tuple[PrefetchedQ1Node, ...]
    hidden: Any  # Independent CUDA copy; state-bank rows may be reused.
    injected: Any = None  # Raven's per-token pre output survives every loop.


@dataclass(frozen=True)
class PrefetchedQ2Node:
    """One q2 state on q1's selected path, kept until its normal q2 cycle."""

    token: int
    hidden: Any  # Persistent CUDA tensor; q2 graph output is reused next replay.
    prediction: int
    kv_slot: int


@dataclass
class PipelineLane:
    """One input token progressing through repeated executions of the core.

    stage counts only core iterations: pre runs before iteration 0, and post
    reads out after q1/q2/final iterations without incrementing stage itself.
    If completion tokens are c0, c1, ..., a lane with index=1 processes c0
    to predict c1. The prompt is not included in this index.

    Tensor-valued sampling fields use Any to avoid importing torch solely
    for annotations. Hidden-state bank slots are ordinary integer indices.
    """

    stage: int  # Next zero-based recurrent iteration to execute, not a layer ID.
    index: int  # Zero-based completion index of the prediction, not the input token.
    token: int  # Input token being processed; prediction is the following token.
    state: int | None = None  # State-bank slot; None until the lane first runs.
    branch: int = 0  # Logical ID: 0 initially, then increasing IDs; no in-call reuse.
    parent_branch: int | None = None  # Branch whose readout created this replica.
    # Parent's last core iteration before the readout that created this lane:
    # K-1 for q1, K*X-1 for q2, S-1 for a final fallback; initial lane uses None.
    origin_stage: int | None = None
    first_token: int | None = None  # q1's candidate for the next token after token.
    # LoopAhead sampling: CUDA torch.Tensor [vocab_size], q1 probabilities;
    # None before q1 or in greedy mode. Not a hidden-state tensor.
    first_state: Any = None
    second_token: int | None = None  # Optional alternative q2 prediction.
    # LoopAhead sampling: CUDA torch.Tensor [vocab_size], q2 residual proposal
    # probabilities; None without a q2 proposal or in greedy mode.
    second_state: Any = None
    # Token history used only by the optional LOOPAHEAD early-bonus automaton.  It
    # is CPU metadata, bounded by the automaton n-gram at construction sites.
    context: tuple[int, ...] = ()
    # Unused suffix of a single LOOPAHEAD chain. Only the q1 child inherits it;
    # q2/final fallback starts a fresh lookup from its own context.
    chain_suffix: tuple[int, ...] = ()
    chain_suffix_sources: tuple[str, ...] = ()  # Aligned history/bonus provenance.
    chain_selected: bool = False  # Whether this lane's q1 proposal used a chain token.
    chain_source: str = ""  # Source of the selected q1 token, if any.
    chain_overrode_native: bool = False  # Whether it differed from q1 argmax.
    chain_native_token: int | None = None  # Counterfactual q1 argmax for final verification.
    q1_alternates: tuple[AlternateDraft, ...] = ()
    # Early top-2 inputs advance in normal graphs. Optional narrow tails are
    # bounded by repair span and still require ordinary ordered FINAL.
    q1_repair_dormant: bool = False
    q1_repair_offered: bool = False
    q1_repair_parked: bool = False  # Keep real q1 state/KV, not target progress.
    q1_repair_depth: int = 0  # Zero for an alternative root; >0 for its narrow tail.
    # Set ONLY after a checked transfer of a real own-context tree q1 row.
    # Allows its causal fork (not just the parent's argmax) in equal-K batches.
    q1_repair_computed_causal: bool = False
    # Tree verification may calculate several future q1 states at once, but
    # each token enters the LoopAhead wavefront only when its parent proposes it.
    prefetched_q1: PrefetchedQ1Node | None = None
    prefetched_q1_suffix: tuple[PrefetchedQ1Node, ...] = ()
    # Provisional contextual q1-logit rows inherited only along this branch.
    # Keys are bounded context suffixes; final commits promote rows globally.
    q1_tree_logit_overlay: tuple[tuple, ...] = ()
    q1_block: VerifiedQ1Block | None = None
    q1_block_original_width: int = 0
    # Keep the tree result after a block gate clears q1_block, so diagnostics
    # can distinguish an unselected parent from an unlaunched block.
    q1_tree_path_length: int = 0
    q1_block_suspended: bool = False
    q1_block_bonus_candidate: bool = False
    q1_block_bonus_tree_cached: bool = False
    q1_block_bonus_wavefront_child: bool = False
    q1_block_bonus_lane: Any = None
    q1_block_bonus_early_wavefront: bool = False
    q1_block_bonus_child: Any = None
    # Set only when a fully accepted Raven block advanced this exact lane to
    # final on a shadow KV branch. The pipeline consumes the prediction once.
    raven_block_tail_prediction: int | None = None
    raven_private_row: Any = None  # Quarantined physical KV/state, not committed.
    raven_continuous_window_base_width: int = 0
    raven_continuous_window_next_index: int | None = None
    # Metadata only: original state IDs may be recycled after cached q1 birth.
    # A continuous window snapshots current live states, never these IDs.
    raven_continuous_q1_nodes: tuple[PrefetchedQ1Node, ...] = ()
    # Optional q2 result computed for a block-end bonus while final block
    # verification is still in flight. Only promoted after final selection.
    q1_block_bonus_q2: Any = None
    pending_q1_tree_max_accept: int = 0
    # Metadata-only receipt for a live parent that has already completed q1.
    # The parent stays in the ordinary wavefront; only this fresh child's tree
    # rows run. No borrowed parent hidden state is installed on this lane.
    q1_expansion_anchor: Any = None
    # Only the uncached tail born from consuming a multi-input q1 path gets
    # this marker. It is not inherited by ordinary children or alternatives.
    q1_continuation_inputs: int = 0
    q1_tail_bridge_plan: Any = None  # CPU draft metadata, never hidden/KV.
    q1_tail_candidate_sources: tuple[str, ...] = ()
    q1_block_bonus_nodes: tuple[PrefetchedQ1Node, ...] = ()
    q1_topk: tuple[int, ...] = ()  # Branch-local q1 logits, never shared pre-final.
    q2_topk: tuple[int, ...] = ()  # Same-input deeper logits, never authoritative history.
    final_topk: tuple[int, ...] = ()  # Final endpoint top-k, populated only after readback.
    prefetched_q2: PrefetchedQ2Node | None = None
    prefetched_q2_suffix: tuple[PrefetchedQ2Node, ...] = ()


@dataclass(frozen=True)
class PipelineResult:
    """One lane result, including an optional next-token proposal."""

    state: int  # State-bank slot containing the updated hidden state.
    prediction: int  # Next-token ID at a readout; unused between readouts.
    proposed: bool = False  # Whether this readout offers a speculative child.
    # LoopAhead sampling: CUDA torch.Tensor [vocab_size] of proposal probabilities,
    # stored as first_state/second_state; None for greedy/non-proposal results.
    proposal_state: Any = None
    accepted_stage: int | None = None  # Accepted q1/q2 stage; None means neither.
    proposal_action: str | None = None  # q2 child kind: "residual" or "argmax".


class PipelineExecutor(Protocol):
    """Batched model execution and final speculative-sampling boundary."""

    schedule: "PipelineSchedule"

    def should_stop(self, output_ids: Sequence[int]) -> bool:
        """Return whether the committed completion IDs meet a stopping condition."""
        ...

    def forward(self, lanes: Sequence[PipelineLane]) -> Sequence[PipelineResult]:
        """Advance lanes by K iterations and return one result per lane, in order."""
        ...

    def retain_branches(
        self,
        lanes: Sequence[PipelineLane],
        accepted_stage: int | None = None,
    ) -> None:
        """Retain storage for live lanes, using the accepted q1/q2 stage if any.

        An empty sequence releases the request's remaining branches. Physical
        cleanup and any deferred retention are the executor's responsibility.
        """
        ...


def _inherit_q1_tree_overlay(
    executor: PipelineExecutor,
    parent: PipelineLane,
    child: PipelineLane,
    cached_q1: PrefetchedQ1Node | None = None,
) -> None:
    """Carry provisional q1 rows only down the selected speculative branch."""
    observe = getattr(executor, 'observe_tree_lane', None)
    if callable(observe):
        observe(parent)
        observe(child)
    child.q1_tree_logit_overlay = parent.q1_tree_logit_overlay
    extend = getattr(executor, "extend_q1_tree_overlay", None)
    if cached_q1 is not None and callable(extend):
        extend(child, cached_q1)


def _merge_q1_tree_overlay(target: PipelineLane, source: PipelineLane) -> None:
    """Carry exact-context provisional rows from a committed bonus branch.

    Overlay entries already contain their own context keys. Merging the rows
    preserves those keys; re-extending a cached node on a later continuation
    would incorrectly key its logits to that continuation's different context.
    """
    existing = list(target.q1_tree_logit_overlay)
    for entry in source.q1_tree_logit_overlay:
        if entry not in existing:
            existing.append(entry)
    target.q1_tree_logit_overlay = tuple(existing[-64:])


def _reuse_raven_q2_siblings(executor, following, parents, next_branch, limit):
    """Reuse cached q1 before selecting next ordinary batch, and birth its q1.

    Unlike merely returning a cached result next cycle, promotion now permits
    K..2K to join the already-existing ordinary batch on that next cycle.
    Keep q2 origin intact: only its parent's FINAL can select this branch.
    """
    reuse = getattr(executor, 'reuse_q2_sibling', None)
    if not callable(reuse):
        return next_branch
    reserve = min(8, executor.schedule.max_rows // 4)
    cache = getattr(executor, '_q1_sibling_cache', None)
    state_reuse = getattr(executor, '_q1_state_reuse', None)
    suffix = bool(getattr(cache, 'suffix', False) or getattr(cache, 'chain', False))
    promoted = set()
    # Newly born descendants may also have been verified by the same tree.
    # Only follow a parent actually promoted here; unrelated q1 lanes do not
    # become speculative cache consumers just because their tokens match.
    for lane in following:
        if (lane.stage != 0 or lane.state is not None or lane.prefetched_q1 is not None
                or lane.pending_q1_tree_max_accept
                or (state_reuse is None and lane.origin_stage != executor.schedule.second_stage
                    and not (suffix and lane.parent_branch in promoted
                             and lane.origin_stage == executor.schedule.proposal_stage))
                or len(following) + reserve + 1 >= executor.schedule.max_rows
                or any(child.parent_branch == lane.branch for child in following)):
            continue
        cached = reuse(lane, parents)
        if cached is None:
            continue
        lane.stage = executor.schedule.proposal_stage + 1
        lane.state, lane.first_token, lane.q1_topk = cached.state, cached.prediction, cached.q1_topk
        lane.pending_q1_tree_max_accept = 0
        lane.q1_tail_bridge_plan = None
        promoted.add(lane.branch)
        extend = getattr(executor, 'extend_q1_tree_overlay', None)
        if callable(extend):
            extend(lane, cached)
        if lane.index + 1 < limit:
            child = PipelineLane(0, lane.index + 1, cached.prediction, branch=next_branch,
                parent_branch=lane.branch, origin_stage=executor.schedule.proposal_stage,
                context=lane.context + (cached.prediction,))
            _inherit_q1_tree_overlay(executor, lane, child)
            parents[next_branch] = lane.branch
            following.append(child)
            next_branch += 1
    return next_branch


def _attach_ordinary_readout_cache(executor, parent, child):
    """Hand off a tree's real next-input q1 state without resetting a lane.

    A previously dormant owner may have completed a bonus-root tree. Restore
    must transfer its selected suffix, not birth the same input cold again.
    Leave stage-zero consumption to the shared cached-birth budget; this
    helper neither advances target stages nor changes speculative authority.
    """
    if (getattr(executor, '_q1_tree_anchor_mode', 'off') not in ('repair', 'repair_early')
            or parent.state is None or parent.stage < executor.schedule.step_size
            or parent.stage % executor.schedule.step_size
            or child.stage != 0 or child.state is not None or child.prefetched_q1 is not None
            or child.pending_q1_tree_max_accept
            or child.origin_stage != executor.schedule.proposal_stage
            or child.parent_branch != parent.branch or child.index != parent.index + 1
            or child.token != parent.first_token or child.context != parent.context + (child.token,)
            or not parent.prefetched_q1_suffix):
        return False
    node = parent.prefetched_q1_suffix[0]
    request = executor.request
    required = {('core', s) for s in range(executor.schedule.step_size)}
    if request.has_pre_attention:
        required.add(('pre', 0))
    if request.has_post_attention:
        required.add(('post', executor.schedule.proposal_stage))
    if (node.token != child.token or not node.q1_topk
            or {(r, s) for r, s, _ in node.role_kv_slots} != required):
        return False
    # materialize validates the parent's exact per-role cursor lengths and
    # installs only these precomputed slots. It does not replay parent q1.
    child.prefetched_q1, child.state = node, node.state
    executor.materialize_prefetched_q1(child)
    child.q1_repair_computed_causal = True
    child.prefetched_q1_suffix = parent.prefetched_q1_suffix[1:]
    parent.prefetched_q1_suffix = ()
    _inherit_q1_tree_overlay(executor, parent, child, node)
    executor._q1_anchor_counts['repair_suffix_handoffs'] += 1
    return True


def _birth_ordinary_repairs(executor, rows, parents, next_branch, limit, committed,
                            *, committed_context=None):
    policy = getattr(executor, '_ordinary_repair', None)
    if policy is None:
        return next_branch
    bind_frontier = getattr(policy, 'bind_frontier', None)
    if callable(bind_frontier):
        if committed_context is None:
            raise RuntimeError('ordinary boundary repair needs the complete committed context')
        bind_frontier(committed, committed_context)
    reserve = min(8, executor.schedule.max_rows // 4)
    cache = getattr(executor, '_q1_sibling_cache', None)
    selective = getattr(cache, 'scope', 'all') == 'repair'
    # Only a REAL computed q1 promotion can open another admission pass.
    # Its own saved readout may admit a bounded true tail before owner q2.
    for _ in range(policy.span if selective else 1):
        promoted = False
        for candidate in policy.candidates(rows, committed):
            parent = getattr(candidate, 'parent', candidate)
            if parent.index + 1 >= limit or len(rows) + reserve + 1 >= executor.schedule.max_rows:
                continue
            token = policy.offer(candidate, rows)
            if token is None:
                continue
            child = PipelineLane(0, parent.index + 1, token, branch=next_branch,
                parent_branch=parent.branch, origin_stage=executor.schedule.proposal_stage,
                context=parent.context + (token,), q1_repair_dormant=True,
                q1_repair_depth=parent.q1_repair_depth + 1 if parent.q1_repair_dormant else 0)
            _inherit_q1_tree_overlay(executor, parent, child)
            parents[next_branch] = parent.branch
            rows.append(child)
            policy.born(child)
            next_branch += 1
            if selective:
                cached_tail = (callable(getattr(executor, '_consume_cached_q1_result', None))
                               and _attach_ordinary_readout_cache(executor, parent, child))
                if cached_tail:
                    computed = child.prefetched_q1
                    executor._consume_cached_q1_result(child)
                    executor.q1_tree_reused_rows += 1
                else:
                    computed = executor.reuse_q2_sibling(child, parents)
                if computed is not None:
                    child.stage = executor.schedule.proposal_stage + 1
                    child.state, child.first_token, child.q1_topk = (
                        computed.state, computed.prediction, computed.q1_topk)
                    child.q1_repair_computed_causal = cached_tail or bool(getattr(cache, 'causal', False))
                    extend = getattr(executor, 'extend_q1_tree_overlay', None)
                    if callable(extend):
                        extend(child, computed)
                    policy.counts['computed_q1_promotions'] += 1
                    policy.counts['computed_q1_avoided_rows'] += executor.schedule.step_size
                    promoted = True
        if not promoted:
            break
    observe_budget = getattr(policy, 'observe_ordinary_budget', None)
    if callable(observe_budget):
        observe_budget(rows)
    return next_branch


def _restore_ordinary_readout_children(executor, parent, rows, parents, next_branch, limit,
                                     *, ready_rows=(), visited=None):
    """Activate real, already-saved readouts of a formerly dormant leaf."""
    if parent.index + 1 >= limit:
        return next_branch
    policy = getattr(executor, '_ordinary_repair', None)
    wavefront = getattr(policy, 'wavefront', None)
    if wavefront is not None:
        visited = set() if visited is None else visited
        if parent.branch in visited:
            return next_branch
        visited.add(parent.branch)
    else:
        # Preserve the measured legacy control exactly.
        ready_rows = ()
    for token, origin in ((parent.first_token, executor.schedule.proposal_stage),
                          (parent.second_token, executor.schedule.second_stage)):
        if token is None or origin is None:
            continue
        from .ordinary_repair import matching_child
        matches = matching_child(parent, token, (*rows, *ready_rows))
        if matches:
            if wavefront is not None:
                ready = {r.branch for r in ready_rows}
                child = max(matches, key=lambda r: (r.branch in ready, r.stage, -r.branch))
                if child.q1_repair_dormant:
                    child = policy.reuse(parent, token, [child], kind='readout',
                        cycle=executor.metrics['pipeline_cycles'])
                    child.origin_stage = origin
                _attach_ordinary_readout_cache(executor, parent, child)
                wavefront.follow(parent, child)
                wavefront.counts['restore_pending_rows' if child.branch in ready
                                 else 'restore_existing_rows'] += 1
                next_branch = _restore_ordinary_readout_children(executor, child,
                    rows, parents, next_branch, limit, ready_rows=ready_rows, visited=visited)
                continue
            if policy is not None and any(child.q1_repair_dormant for child in matches):
                child = policy.reuse(parent, token, matches, kind='readout',
                    cycle=executor.metrics['pipeline_cycles'])
                if child is not None:
                    # This is a real own-context readout of an activated
                    # ordinary parent, not authority to skip the child's FINAL.
                    child.origin_stage = origin
                    _attach_ordinary_readout_cache(executor, parent, child)
                    next_branch = _restore_ordinary_readout_children(executor,
                        child, rows, parents, next_branch, limit)
            continue
        if len({r.branch for r in (*rows, *ready_rows)}) + 1 >= executor.schedule.max_rows:
            break
        child = PipelineLane(0, parent.index + 1, token, branch=next_branch,
            parent_branch=parent.branch, origin_stage=origin,
            context=parent.context + (token,))
        _inherit_q1_tree_overlay(executor, parent, child)
        _attach_ordinary_readout_cache(executor, parent, child)
        parents[next_branch] = parent.branch
        rows.append(child)
        if wavefront is not None:
            wavefront.follow(parent, child)
            wavefront.counts['restore_cold_rows'] += 1
        next_branch += 1
    return next_branch


def _fill_raven_ordinary_q1_suffix(executor, following, parents, next_branch, limit):
    """Batch-birth cached q1 nodes; ordinary final remains authoritative."""
    policy = getattr(executor, '_ordinary_repair', None)
    wavefront = getattr(policy, 'wavefront', None)
    if wavefront is None or wavefront.mode != 'cached':
        return _fill_raven_ordinary_q1_suffix_single(executor, following, parents,
                                                   next_branch, limit)
    if not getattr(executor, 'ordinary_causal_active', False):
        return next_branch
    candidates = [r for r in following if r.stage == 0 and r.prefetched_q1 is not None]
    if not candidates:
        return next_branch
    from .ordinary_causal import ordinary_causal_option
    budget = cached_birth_budget(ordinary_causal_option('BIRTHS', '6'),
                                sum(1 + len(r.prefetched_q1_suffix) for r in candidates))
    if len(candidates) > 1:
        wavefront.counts['cached_multi_root_batches'] += 1
    candidates.sort(key=lambda r: (not wavefront.contains(r), r.index, r.branch))
    for current in candidates:
        if current.stage != 0 or current.prefetched_q1 is None:
            continue
        if budget <= 0:
            wavefront.counts['cached_budget_deferrals'] += 1
            continue
        before = executor.ordinary_causal_births
        next_branch = _fill_raven_ordinary_q1_suffix_single(executor, following, parents,
            next_branch, limit, current=current, max_births=budget, reuse_existing=True)
        budget -= executor.ordinary_causal_births - before
    return next_branch


def _fill_raven_ordinary_q1_suffix_single(executor, following, parents, next_branch, limit,
                                       *, current=None, max_births=None, reuse_existing=False):
    if not getattr(executor, 'ordinary_causal_active', False):
        return next_branch
    pending = getattr(executor, '_pending_raven_q1_blocks', {})
    reserve = min(8, executor.schedule.max_rows // 4)
    candidates = [item for item in following if item.stage == 0 and item.prefetched_q1 is not None]
    if current is None:
        if len(candidates) != 1:
            return next_branch
        current = candidates[0]
    # The main root may already have consumed its cache in executor.forward;
    # count that verified prefix too, not only rows promoted in this helper.
    cohort = current.prefetched_q1.coverage_cohort
    cached_root_index = cohort[1] if cohort is not None else current.index
    from .ordinary_causal import ordinary_causal_option
    budget = cached_birth_budget(ordinary_causal_option('BIRTHS', '6'),
                                 1+len(current.prefetched_q1_suffix))
    if max_births is not None:
        budget = min(budget, max_births)
    policy = getattr(executor, '_ordinary_repair', None)
    wavefront = getattr(policy, 'wavefront', None)
    ancestor = current.parent_branch
    while ancestor is not None:
        if ancestor in pending:
            return next_branch
        ancestor = parents.get(ancestor)
    count = 0
    while current.prefetched_q1 is not None and count < budget:
        if len(following) + reserve + 1 >= executor.schedule.max_rows:
            break
        cached = current.prefetched_q1
        if current.token != cached.token or current.state != cached.state:
            raise RuntimeError('ordinary causal cached q1 identity changed')
        current.stage = executor.schedule.proposal_stage + 1
        current.first_token, current.q1_topk = cached.prediction, cached.q1_topk
        if getattr(executor, '_stochastic_q1_tree', False) and cached.proposal_state is None:
            raise RuntimeError('causal-wide stochastic q1 lost proposal probabilities')
        current.first_state = cached.proposal_state
        executor.q1_tree_reused_rows += 1
        record_use = getattr(executor, 'record_tree_cache_use', None)
        if callable(record_use):
            record_use(current)
        current.prefetched_q1 = None
        count += 1
        if reuse_existing:
            wavefront.counts['cached_repair_rows' if wavefront.contains(current)
                             else 'cached_other_rows'] += 1
        if current.index + 1 >= limit:
            break
        child = None
        if reuse_existing:
            from .ordinary_repair import matching_child
            matches = matching_child(current, cached.prediction, following)
            if matches:
                child = max(matches, key=lambda r: (r.stage, r.prefetched_q1 is not None, -r.branch))
                if (child.stage != 0 or child.state is not None or child.prefetched_q1 is not None
                        or child.pending_q1_tree_max_accept):
                    # Never replace a live row's hidden/KV with a cache from
                    # another physical/numerical q1 prefix, even for equal IDs.
                    if child.q1_repair_dormant:
                        child = policy.reuse(current, cached.prediction, [child],
                            kind='readout', cycle=executor.metrics['pipeline_cycles'])
                        child.origin_stage = executor.schedule.proposal_stage
                    wavefront.follow(current, child)
                    wavefront.counts['cached_progress_preserved'] += 1
                    break
                if child.q1_repair_dormant:
                    child = policy.reuse(current, cached.prediction, [child],
                        kind='readout', cycle=executor.metrics['pipeline_cycles'])
                    child.origin_stage = executor.schedule.proposal_stage
        elif any(item.parent_branch == current.branch for item in following):
            break
        fresh = child is None
        if fresh:
            child = PipelineLane(0, current.index + 1, cached.prediction,
                branch=next_branch, parent_branch=current.branch,
                origin_stage=executor.schedule.proposal_stage,
                context=current.context + (cached.prediction,))
        successor = current.prefetched_q1_suffix[0] if current.prefetched_q1_suffix else None
        if successor is not None:
            if successor.token != child.token:
                raise RuntimeError('ordinary causal cached suffix disagrees with parent')
            child.prefetched_q1, child.state = successor, successor.state
            child.prefetched_q1_suffix = current.prefetched_q1_suffix[1:]
            current.prefetched_q1_suffix = ()
            if reuse_existing:
                child.origin_stage = executor.schedule.proposal_stage
                wavefront.counts['cached_grafts'] += int(not fresh)
            executor.materialize_prefetched_q1(child)
        _inherit_q1_tree_overlay(executor, current, child, successor)
        if fresh:
            parents[next_branch] = current.branch
            next_branch += 1
            following.append(child)
        if reuse_existing:
            wavefront.follow(current, child)
        current = child
    if count:
        verified_inputs = current.index - cached_root_index
        if verified_inputs >= 2 and current.stage == 0 and current.prefetched_q1 is None:
            current.q1_continuation_inputs = verified_inputs
        executor.ordinary_causal_births += count
        executor.ordinary_causal_cached_birth_batches = getattr(executor,
            'ordinary_causal_cached_birth_batches', 0)+1
        deferred = min(max(0,limit-current.index),
                       (1+len(current.prefetched_q1_suffix)) if current.prefetched_q1 is not None else 0)
        executor.ordinary_causal_deferred_cached_birth_rows = getattr(executor,
            'ordinary_causal_deferred_cached_birth_rows', 0)+deferred
        executor.ordinary_causal_max_cached_birth_width = max(count, getattr(executor,
            'ordinary_causal_max_cached_birth_width', 0))
        if (current.stage == 0 and current.prefetched_q1 is None
                and not any(item.pending_q1_tree_max_accept for item in following)
                and len(following) + reserve + 1 < executor.schedule.max_rows
                and executor.should_prefetch_q1_tree(current)):
            current.pending_q1_tree_max_accept = min(executor.draft_q1_tree_depth,
                limit - current.index, executor.schedule.max_rows - len(following) - reserve)
    return next_branch


def _fill_raven_private_q1_suffix(
    executor: PipelineExecutor, head: PipelineLane, following: list[PipelineLane],
    parents: dict[int, int | None], next_branch: int, max_new_tokens: int,
) -> int:
    """Birth already q1-verified suffix rows, without final authorization.

    An accelerated staircase needs its young tail too. Merely boosting all
    existing lanes leaves a hole before the next ordinary stage-zero birth.
    Reuse cached q1 states only; no new predictions or model work here.
    """
    cache = getattr(executor, "_raven_staircase", None)
    if cache is None or os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_FILL_Q1", "0") != "1":
        return next_branch
    parent = head
    births = 0
    for _ in range(int(os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_MAX_LANES", "32"))):
        children = [lane for lane in following if lane.parent_branch == parent.branch
                    and lane.index == parent.index + 1
                    and (lane.stage > 0 or lane.prefetched_q1 is not None)
                    and lane.context == parent.context + (lane.token,)]
        if not children:
            break
        parent = max(children, key=lambda lane: lane.stage)
        if parent.stage == 0:
            cached = parent.prefetched_q1
            if births >= cache.cycles:
                return next_branch
            parent.stage = executor.schedule.proposal_stage + 1
            parent.state = cache.view(parent).state
            parent.first_token, parent.q1_topk = cached.prediction, cached.q1_topk
            parent.prefetched_q1 = None
            births += 1
    for _ in range(cache.cycles - births):
        if (not parent.prefetched_q1_suffix or parent.index + 1 >= max_new_tokens
                or len(following) + 2 >= executor.schedule.max_rows):
            break
        cached = parent.prefetched_q1_suffix[0]
        if parent.first_token != cached.token:
            raise RuntimeError("private staircase cached q1 suffix changed its parent proposal")
        if any(lane.parent_branch == parent.branch and lane.token == cached.token for lane in following):
            break
        child = PipelineLane(
            stage=executor.schedule.proposal_stage + 1,
            index=parent.index + 1, token=cached.token, branch=next_branch,
            parent_branch=parent.branch, origin_stage=executor.schedule.proposal_stage,
            state=cached.state, first_token=cached.prediction, q1_topk=cached.q1_topk,
            context=parent.context + (cached.token,), prefetched_q1=cached,
            prefetched_q1_suffix=parent.prefetched_q1_suffix[1:],
        )
        executor.materialize_prefetched_q1(child)
        child.prefetched_q1 = None  # hidden already represents the q1 endpoint
        parent.prefetched_q1_suffix = ()
        _inherit_q1_tree_overlay(executor, parent, child, cached)
        parents[next_branch] = parent.branch
        following.append(child)
        next_branch += 1
        parent = child
        births += 1
    # Consuming q1 out of band also consumes its normal birth event. Preserve
    # the last row's native proposal as a stage-zero child, or the staircase
    # silently runs dry and has to wait for final to restart generation.
    if (births and parent.first_token is not None and parent.index + 1 < max_new_tokens
            and len(following) < executor.schedule.max_rows
            and not any(lane.parent_branch == parent.branch and lane.token == parent.first_token
                        for lane in following)):
        cached = parent.prefetched_q1_suffix[0] if parent.prefetched_q1_suffix else None
        child = PipelineLane(
            stage=0, index=parent.index + 1, token=parent.first_token, branch=next_branch,
            parent_branch=parent.branch, origin_stage=executor.schedule.proposal_stage,
            context=parent.context + (parent.first_token,),
        )
        _inherit_q1_tree_overlay(executor, parent, child, cached)
        if cached is not None:
            child.prefetched_q1, child.state = cached, cached.state
            child.prefetched_q1_suffix = parent.prefetched_q1_suffix[1:]
            parent.prefetched_q1_suffix = ()
            executor.materialize_prefetched_q1(child)
        elif (getattr(executor, "draft_q1_tree", False)
              and not any(lane.pending_q1_tree_max_accept for lane in following)
              and len(following) + 2 < executor.schedule.max_rows
              and executor.should_prefetch_q1_tree(child)):
            child.pending_q1_tree_max_accept = min(
                executor.draft_q1_tree_depth + (2 if executor.shallow_verify_bonus_tree_cache else 0),
                max_new_tokens - child.index, executor.schedule.max_rows - len(following) - 1,
            )
        parents[next_branch] = parent.branch
        following.append(child)
        next_branch += 1
    if births:
        cache.q1_births = getattr(cache, "q1_births", 0) + births
        if hasattr(executor, "q1_tree_reused_rows"):
            executor.q1_tree_reused_rows += births
    return next_branch


def _birth_raven_q2_children(executor, readouts, lanes, parents, next_branch, max_new_tokens):
    """Birth speculative q2 alternatives exactly once, with complete context.

    A readout does not commit either parent or child. Existing final-selection
    and private-role publication gates remain the only authorization boundary.
    """
    for parent in readouts:
        token = parent.second_token
        if token is None or parent.index + 1 >= max_new_tokens:
            continue
        context = parent.context + (token,)
        if any(lane.parent_branch == parent.branch and lane.index == parent.index + 1
               and lane.token == token and lane.context == context for lane in lanes):
            continue
        if len(lanes) >= executor.schedule.max_rows:
            raise RuntimeError("async q2 birth exceeded its reserved row capacity")
        child = PipelineLane(stage=0, index=parent.index + 1, token=token, branch=next_branch,
                             parent_branch=parent.branch, origin_stage=executor.schedule.second_stage,
                             context=context)
        _inherit_q1_tree_overlay(executor, parent, child)
        parents[next_branch] = parent.branch
        lanes.append(child)
        next_branch += 1
        cache = getattr(executor, "_raven_staircase", None)
        if cache is not None:
            cache.async_counts["q2_births"] += 1
    return next_branch


def _descends_from(
    branch: int | None,
    ancestor: int,
    parents: Mapping[int, int | None],
) -> bool:
    """Return whether branch equals ancestor or reaches it along parent IDs.

    parents is the scheduler's acyclic logical ancestry map. Missing parents
    terminate the walk; no request-pool or KV indices are involved.
    """
    while branch is not None and branch != ancestor:
        branch = parents.get(branch)
    return branch == ancestor


def _find_raven_block_continuation(
    executor: PipelineExecutor,
    lanes: Sequence[PipelineLane],
    *,
    index: int,
    token: int,
    context: tuple[int, ...],
    committed_parent_branch: int,
) -> PipelineLane | None:
    """Return the furthest exact staged lane whose role KV can be reparented."""
    if not getattr(executor, "raven_block_reuse_wavefront", False):
        return None
    can_reuse = getattr(executor, "can_reuse_raven_block_continuation", None)
    reparent = getattr(executor, "reparent_raven_block_continuation", None)
    candidates = sorted(
        (
            lane for lane in lanes
            if lane.index == index
            and lane.token == token
            and lane.context == context
            and (lane.stage > 0 or (
                os.environ.get("LOOPAHEAD_RAVEN_REUSE_STAGE0_CACHE", "0") == "1"
                and lane.stage == 0
                and lane.prefetched_q1 is not None
                and lane.prefetched_q1.token == lane.token
                and lane.prefetched_q1.state == lane.state
            ))
            and lane.state is not None
        ),
        key=lambda lane: lane.stage,
        reverse=True,
    )
    for candidate in candidates:
        if callable(can_reuse) and not can_reuse(
            candidate, committed_parent_branch
        ):
            continue
        if (
            candidate.parent_branch != committed_parent_branch
            and not callable(reparent)
        ):
            continue
        return candidate
    return None


def _attach_raven_block_continuation(
    executor: PipelineExecutor,
    lane: PipelineLane,
    committed_parent_branch: int,
    parents: dict[int, int | None],
) -> None:
    """Reparent a cursor-validated continuation to the committed block root."""
    if lane.parent_branch != committed_parent_branch:
        reparent = getattr(executor, "reparent_raven_block_continuation", None)
        if not callable(reparent):
            raise RuntimeError("Raven continuation cannot be reparented safely")
        reparent(lane, committed_parent_branch)
    parents[lane.branch] = committed_parent_branch


def _raven_continuation_finishes_no_later(
    schedule: "PipelineSchedule",
    ordinary: PipelineLane,
    cached_bonus: PipelineLane,
) -> bool:
    """Prefer the ordinary lane on ties; use a cache only if it finishes sooner."""
    ordinary_cycles = remaining_pipeline_cycles(
        schedule.stages, schedule.step_size, ordinary.stage
    )
    bonus_cycles = remaining_pipeline_cycles(
        schedule.stages, schedule.step_size, cached_bonus.stage
    )
    return ordinary_cycles <= bonus_cycles


def _block_path_suspension_ids(
    lanes: Sequence[PipelineLane],
    block_lane: PipelineLane,
    branch_parents: Mapping[int, int | None],
) -> set[int]:
    """Return live lanes replaced by the block's anchored token path.

    Index alignment alone is insufficient because q2 alternatives may share an
    index; require both ancestry and the exact block token at that offset.
    Return object IDs because PipelineLane is mutable and intentionally
    unhashable.
    """
    block = block_lane.q1_block
    if block is None or not block.nodes or block.nodes[0].token != block_lane.token:
        raise ValueError("q1 block path must be anchored at its lane")

    suspended: set[int] = set()
    for lane in lanes:
        offset = lane.index - block_lane.index
        if not 0 <= offset < len(block.nodes):
            continue
        if lane.token != block.nodes[offset].token:
            continue
        branch = lane.branch
        while branch is not None and branch != block_lane.branch:
            branch = branch_parents.get(branch)
        if branch == block_lane.branch:
            suspended.add(id(lane))
    return suspended


def _prune_ancestry(
    lanes: Sequence[PipelineLane],
    root: int,
    parents: Mapping[int, int | None],
) -> dict[int, int | None]:
    """Return live ancestor paths with the selected branch as their new root.

    lanes must all descend from root in parents; an escaped path raises
    RuntimeError. The input map and lanes are not modified.
    """
    live = {root}
    for lane in lanes:
        branch = lane.branch
        while branch != root:
            if branch is None or branch not in parents:
                raise RuntimeError("pipeline branch escaped the selected ancestry")
            live.add(branch)
            branch = parents[branch]
    return {
        branch: None if branch == root else parents[branch]
        for branch in live
    }


@dataclass(frozen=True)
class PipelineSchedule:
    """Validated LoopAhead schedule and every shape derived from S, K, and X."""

    stages: int  # S: total recurrent iterations per token, not transformer layers.
    step_size: int  # K: iterations per cycle; q1 reads out after the first K.
    second_step: int | None = None  # X: q2 reads out after K*X iterations.
    branch_width: int = 1  # Number of q1 children, including the native proposal.
    live_row_capacity: int | None = None  # Opt-in room for cached q1 cohorts.

    def __post_init__(self) -> None:
        """Reject invalid S/K/X combinations with ValueError after construction."""
        if not isinstance(self.stages, int) or self.stages <= 0:
            raise ValueError(f"stages S must be a positive integer, got {self.stages}")
        if (not isinstance(self.step_size, int) or not 1 <= self.step_size < self.stages or self.stages % self.step_size):
            raise ValueError(f"step_size K must be a positive divisor of S with K < S; got K={self.step_size}, S={self.stages}")
        if self.second_step is not None and (not isinstance(self.second_step, int) or not 1 < self.second_step < self.depth):
            raise ValueError(f"second_step X must satisfy 1 < X < S/K so K*X < S; got X={self.second_step}, S/K={self.depth}")
        if not isinstance(self.branch_width, int) or self.branch_width < 1:
            raise ValueError("q1 branch width must be a positive integer")
        if self.live_row_capacity is not None and (
                not isinstance(self.live_row_capacity,int)
                or self.live_row_capacity < sum(self.row_birth_sizes)):
            raise ValueError('live row capacity must cover the native birth bound')

    @property
    def depth(self) -> int:
        """Return S/K, the number of cycles needed for one lane to reach final."""
        return self.stages // self.step_size

    @property
    def proposal_stage(self) -> int:
        """Return q1's zero-based last recurrent iteration: K - 1."""
        return self.step_size - 1

    @property
    def second_stage(self) -> int | None:
        """Return q2's zero-based last iteration K*X - 1, or None if disabled."""
        if self.second_step is None:
            return None
        return self.step_size * self.second_step - 1

    @property
    def endpoint_kinds(self) -> dict[int, str]:
        """Map readout iteration indices to q1, optional q2, and final roles."""
        endpoints = {self.proposal_stage: "q1"}
        if self.second_stage is not None:
            endpoints[self.second_stage] = "q2"
        endpoints[self.stages - 1] = "final"
        return endpoints

    @property
    def endpoint_stages(self) -> tuple[int, ...]:
        """Return readout iteration indices in increasing depth order."""
        return tuple(sorted(self.endpoint_kinds))

    @property
    def row_birth_sizes(self) -> list[int]:
        """Return full-tree birth bounds for times 0 through depth - 1.

        Each entry counts new stage-zero lanes, not allocated request-pool
        rows. With q2 enabled, retain both q1 and q2 alternatives in the bound.
        """
        # At time t, every q1 lane can create branch_width children. A q2
        # proposal from X cycles earlier contributes another child.
        births = [1]
        for step in range(1, self.depth):
            births.append(
                self.branch_width * births[-1]
                + (
                    births[step - self.second_step]
                    if self.second_step is not None and step >= self.second_step
                    else 0
                )
            )
        return births

    @property
    def max_rows(self) -> int:
        """Return the live-lane capacity bound, not the request-pool capacity."""
        return self.live_row_capacity if self.live_row_capacity is not None else sum(self.row_birth_sizes)

    def request_pool_capacity(
        self,
        *,
        has_pre_attention: bool = True,
        has_post_attention: bool = True,
    ) -> int:
        """Return a sufficient physical request-row capacity, not an exact peak.

        Count timelines per role/depth, not physical attention layers. Defaults
        conservatively include both pre and post until the model is available.
        The bound includes allocation before deferred branch cleanup and the
        original prefill rows, which never join the reserved fork-row free list
        even after returning to SGLang's public pool.
        """
        births = self.row_birth_sizes
        # One extra cycle: forward allocates before flushing prior retention.
        births.append(
            self.branch_width * births[-1]
            + (
                births[self.depth - self.second_step]
                if self.second_step is not None
                else 0
            )
        )
        post_steps = [stage // self.step_size + 1 for stage in self.endpoint_stages]
        root_rows = (
            self.stages + int(has_pre_attention)
            + int(has_post_attention) * len(post_steps)
        )
        # At age a a branch has touched K*a core timelines, optional pre,
        # and the post endpoints reached so far. Include the delayed frontier
        # through b[D], plus one full logical root and the original prefill.
        native_capacity = 2 * root_rows + sum(
            births[self.depth + 1 - age]
            * (
                self.step_size * age + int(has_pre_attention)
                + int(has_post_attention) * sum(step <= age for step in post_steps)
            )
            for age in range(1, self.depth + 1)
        )
        # Cached same-stage cohorts are not described by binary native births.
        # Reserve every role for the full live frontier + deferred retention.
        return max(native_capacity,(2*self.max_rows+1)*root_rows) if (
            self.live_row_capacity is not None) else native_capacity

    def role_max_batch_sizes(self) -> dict[str, int]:
        """Return direct upper bounds for pre, recurrent, and post graphs."""
        births = self.row_birth_sizes
        # At the maximum-width frontier, a lane at pipeline step j was born
        # at time depth-1-j. Post runs at the q1, q2, and final steps.
        post_steps = {0, self.depth - 1}
        if self.second_step is not None:
            post_steps.add(self.second_step - 1)
        return {
            "pre": births[-1],
            "recurrent": self.max_rows,
            "post": sum(births[self.depth - 1 - step] for step in post_steps),
        }

    def role_batch_sizes(self) -> dict[str, list[int]]:
        """Capture every batch from one through each role's direct maximum."""
        return {
            role: list(range(1, maximum + 1))
            for role, maximum in self.role_max_batch_sizes().items()
        }


def continue_pipelined(
    first_token: int,
    max_new_tokens: int,
    executor: PipelineExecutor,
    *,
    initial_context: Sequence[int] = (),
) -> list[int]:
    """Return committed completion IDs, including the already chosen first token.

    first_token is the full-prompt prefill result; max_new_tokens is the total
    completion budget including it and must be positive. executor advances
    lanes, verifies proposals, checks stopping conditions, and manages storage.
    The returned list excludes the prompt and all uncommitted draft tokens.
    """
    if max_new_tokens <= 0:
        raise ValueError("a committed first token requires a positive budget")

    schedule = executor.schedule
    proposal_stage = schedule.proposal_stage
    second_stage = schedule.second_stage
    proposal_stages = {proposal_stage, second_stage} - {None}
    stride = schedule.step_size
    final_stage = schedule.stages - 1
    max_rows = schedule.max_rows
    committed = [first_token]
    if max_new_tokens == 1:
        # Prefill has already reserved the root request rows and KV slots.
        # There will be no decode cycle whose normal terminal retention would
        # release them, so close the request explicitly.
        executor.retain_branches(())
        return committed

    # Logical branch IDs are local to this generation call. Pruning removes
    # ancestry/storage but never recycles an ID; the next call starts at 0 again.
    next_branch = 1
    parents: dict[int, int | None] = {0: None}
    lanes = [
        PipelineLane(
            stage=0,
            index=1,
            token=first_token,
            context=tuple(initial_context) + (first_token,),
        )
    ]
    while len(committed) < max_new_tokens:
        join_bonus = getattr(executor, 'join_ready_q1_bonus', None)
        if callable(join_bonus) and join_bonus(tuple(lanes), parents):
            # Promote completed q1 states BEFORE selecting this cycle's
            # runnable rows. Their K..2K work belongs to the ordinary batch,
            # not an extra catch-up forward. This also births the normal child.
            next_branch = _fill_raven_ordinary_q1_suffix(
                executor, lanes, parents, next_branch, max_new_tokens)
            select_tree_root = getattr(executor, 'select_next_q1_tree_root', None)
            if callable(select_tree_root):
                select_tree_root(tuple(lanes), len(committed), tuple(initial_context) + tuple(committed))
        consume_private_q2 = getattr(executor, "consume_raven_private_q2", None)
        late_q2 = bool(getattr(getattr(executor, "_raven_staircase", None), "late_q2", False))
        if callable(consume_private_q2) and not late_q2:
            next_branch = _birth_raven_q2_children(
                executor, consume_private_q2(tuple(lanes)), lanes, parents, next_branch, max_new_tokens)
        # The legacy mapping requires an ancestor's role KV to exist before
        # replay. Causal-wide instead resolves matching same-stage ancestors
        # from the actual batch's reserved slots; each model layer stores the
        # batch K/V before attention. A parked or lagging producer still holds
        # descendants. The legacy one-cycle-separated wavefront is unchanged.
        stage_by_branch = {lane.branch: lane.stage for lane in lanes}
        causal_wide = bool(getattr(executor, 'ordinary_causal_active', False))
        by_branch = {lane.branch: lane for lane in lanes} if causal_wide else {}
        suspended_branches = set()
        if causal_wide:
            # A retained parked input is not a producer in this CUDA batch.
            # Its younger descendants can use completed roles, but equal-
            # stage descendants must wait rather than read absent role KV.
            suspended_branches.update(lane.branch for lane in lanes
                if lane.q1_repair_dormant and lane.q1_repair_parked)
            for branch in getattr(executor, '_pending_raven_q1_blocks', {}):
                root = by_branch.get(branch)
                if root is not None and root.q1_block is not None:
                    parked = _block_path_suspension_ids(lanes, root, parents)
                    parked.discard(id(root))
                    suspended_branches.update(item.branch for item in lanes if id(item) in parked)
        runnable: list[PipelineLane] = []
        held: list[PipelineLane] = []
        for lane in lanes:
            if lane.q1_repair_dormant and lane.q1_repair_parked:
                held.append(lane)
                executor._ordinary_repair.counts['parked_row_cycles'] += 1
                continue
            if causal_wide:
                (runnable if causal_stage_ready(lane, by_branch, parents, proposal_stage,
                                               suspended_branches) else held).append(lane)
                continue
            ancestor = parents.get(lane.branch)
            blocked = False
            while ancestor is not None:
                if ancestor in stage_by_branch and stage_by_branch[ancestor] <= lane.stage:
                    blocked = True
                    break
                ancestor = parents.get(ancestor)
            if blocked:
                held.append(lane)
            else:
                runnable.append(lane)
        conflict = getattr(executor, '_ordinary_conflict', None)
        if conflict is not None:
            plan = conflict.plan(lanes, parents,
                cycle=executor.metrics['pipeline_cycles'] + 1,
                already_held=tuple(lane.branch for lane in held),
                suspended=tuple(suspended_branches))
            if plan.held_branches:
                parked = set(plan.held_branches)
                held.extend(lane for lane in runnable if lane.branch in parked)
                runnable = [lane for lane in runnable if lane.branch not in parked]
        repair_policy = getattr(executor, '_ordinary_repair', None)
        probe_graph = getattr(getattr(getattr(executor,'request',None),'runner',None),'decode_cuda_graph_runner',None)
        probe_core = getattr(probe_graph,'raven_ordinary_core_k',None)
        if getattr(probe_core,'marginal_probe',None) is not None:
            executor.request._repair_margin_branches = {r.branch for r in runnable
                if r.q1_repair_dormant and not any(other.parent_branch == r.branch for other in runnable)}
        head_admission = getattr(repair_policy, 'head_admission', None)
        if head_admission is not None:
            # Exact actual ready NORMAL width. A future tree is built later
            # in executor.forward, so do not guess its physical graph width.
            # Joint batches remain fail-open until that layout is available.
            graph = getattr(getattr(executor, 'request', None), 'runner', None)
            graph = getattr(graph, 'decode_cuda_graph_runner', None)
            normal_k = getattr(graph, 'raven_ordinary_core_k', None)
            has_tree = any(r.pending_q1_tree_max_accept for r in runnable)
            supported = lambda width: (causal_wide and not has_tree and normal_k is not None
                                        and width in normal_k.shapes)
            prefix = max((len(r.context)-1 for r in runnable),default=0)
            runnable, deferred = repair_policy.filter_unstarted_batch(runnable,lanes,
                committed=len(committed),tree=0,prefix=prefix,supported=supported)
            held.extend(deferred)
        if not runnable:
            raise RuntimeError("pipeline has no causal-ready lanes")
        bonus_lane: PipelineLane | None = None
        bonus_child_lane: PipelineLane | None = None
        if getattr(executor, "shallow_verify_bonus_prefetch", False):
            early_bonus_wavefront = bool(
                getattr(executor, "shallow_verify_bonus_early_wavefront", False)
            )
            raven_cached_bonus_wavefront = bool(
                getattr(executor, "raven_q1_block", False)
                and getattr(executor, "shallow_verify_bonus_wavefront", False)
                and getattr(executor, "shallow_verify_bonus_tree_cache", False)
            )
            final_branches = {
                lane.branch for lane in runnable if lane.stage == final_stage
            }
            stored_raven_bonuses = [
                (lane, lane.q1_block_bonus_lane)
                for lane in lanes
                if lane.q1_block_bonus_lane is not None
            ]
            if len(stored_raven_bonuses) > 1:
                raise RuntimeError("more than one deferred Raven block bonus is live")
            late_block_candidates = [
                lane for lane in runnable
                if lane.q1_block is not None
                and (
                    (
                        raven_cached_bonus_wavefront
                        and lane.stage + stride - 1 == final_stage
                    )
                    or (
                        not raven_cached_bonus_wavefront
                        and lane.stage == final_stage - 1
                        and lane.parent_branch in final_branches
                    )
                )
                and len(lane.q1_block.nodes) >= getattr(
                    executor, "shallow_verify_min_tokens", 2
                )
            ]
            existing_bonus_lanes = [
                lane for lane in runnable
                if lane.q1_block_bonus_candidate
                and any(parent.branch == lane.parent_branch for parent in late_block_candidates)
            ]
            if len(existing_bonus_lanes) > 1:
                raise RuntimeError("more than one q1 block bonus lane is live")
            if stored_raven_bonuses:
                block_lane, bonus_lane = stored_raven_bonuses[0]
                bonus_child_lane = bonus_lane.q1_block_bonus_child
            elif existing_bonus_lanes:
                bonus_lane = existing_bonus_lanes[0]
                bonus_child_lane = bonus_lane.q1_block_bonus_child
                block_lane = next(
                    parent for parent in late_block_candidates
                    if parent.branch == bonus_lane.parent_branch
                )
            else:
                if raven_cached_bonus_wavefront:
                    block_candidates = late_block_candidates
                else:
                    candidate_stage = (
                        final_stage - 2 if early_bonus_wavefront else final_stage - 1
                    )
                    parent_stage = candidate_stage + 1
                    parent_branches = {
                        lane.branch for lane in runnable if lane.stage == parent_stage
                    }
                    block_candidates = [
                        lane for lane in runnable
                        if lane.q1_block is not None
                        and lane.stage == candidate_stage
                        and lane.parent_branch in parent_branches
                        and len(lane.q1_block.nodes) >= getattr(
                            executor, "shallow_verify_min_tokens", 2
                        )
                    ]
                if len(block_candidates) == 1:
                    block_lane = block_candidates[0]
                else:
                    block_lane = None
            if block_lane is not None and bonus_lane is None:
                block = block_lane.q1_block
                assert block is not None
                can_prefetch_bonus = getattr(
                    executor, "can_prefetch_q1_block_bonus", None
                )
                bonus_index = block_lane.index + len(block.nodes)
                cached_bonus_nodes = block_lane.q1_block_bonus_nodes
                raven_bonus_cache_ready = bool(
                    len(cached_bonus_nodes) >= 2
                    and cached_bonus_nodes[0].token == block.nodes[-1].prediction
                    and cached_bonus_nodes[0].prediction == cached_bonus_nodes[1].token
                )
                caps = schedule.role_max_batch_sizes()
                pre_rows = sum(lane.stage == 0 for lane in runnable)
                post_rows = sum(
                    lane.stage + stride - 1 in schedule.endpoint_stages
                    for lane in runnable
                )
                if (
                    bonus_index < max_new_tokens
                    and len(lanes) + 1 <= max_rows
                    and (
                        raven_cached_bonus_wavefront
                        or len(runnable) + 1 <= caps["recurrent"]
                    )
                    and (not raven_cached_bonus_wavefront or raven_bonus_cache_ready)
                    and (
                        not callable(can_prefetch_bonus)
                        or can_prefetch_bonus(block_lane)
                    )
                ):
                    bonus_token = block.nodes[-1].prediction
                    use_tree_cache = bool(
                        getattr(executor, "shallow_verify_bonus_tree_cache", False)
                        and len(cached_bonus_nodes) >= 2
                        and cached_bonus_nodes[0].token == bonus_token
                        and cached_bonus_nodes[0].prediction
                        == cached_bonus_nodes[1].token
                        and bonus_index + 1 < max_new_tokens
                        and (
                            raven_cached_bonus_wavefront
                            or len(lanes) + 2 <= max_rows
                        )
                    )
                    deferred_raven_bonus = bool(
                        raven_cached_bonus_wavefront and use_tree_cache
                    )
                    bonus_stage = (
                        0 if deferred_raven_bonus else 1 if use_tree_cache else 0
                    )
                    bonus_pre_rows = int(bonus_stage == 0)
                    bonus_post_rows = int(
                        bonus_stage + stride - 1 in schedule.endpoint_stages
                    )
                    if (
                        not deferred_raven_bonus
                        and (
                            len(runnable) + 1 > caps["recurrent"]
                            or pre_rows + bonus_pre_rows > caps["pre"]
                            or post_rows + bonus_post_rows > caps["post"]
                        )
                    ):
                        continue
                    bonus_lane = PipelineLane(
                        stage=bonus_stage,
                        index=bonus_index,
                        token=bonus_token,
                        state=(cached_bonus_nodes[0].state if use_tree_cache else None),
                        branch=next_branch,
                        parent_branch=block_lane.branch,
                        origin_stage=proposal_stage,
                        first_token=(
                            cached_bonus_nodes[0].prediction
                            if use_tree_cache else None
                        ),
                        prefetched_q1=(
                            cached_bonus_nodes[0] if deferred_raven_bonus else None
                        ),
                        q1_topk=(
                            cached_bonus_nodes[0].q1_topk
                            if deferred_raven_bonus else ()
                        ),
                        q1_block_bonus_tree_cached=use_tree_cache,
                        q1_block_bonus_early_wavefront=(
                            early_bonus_wavefront and not use_tree_cache
                        ),
                        q1_block_bonus_candidate=True,
                        context=(
                            block_lane.context
                            + tuple(node.token for node in block.nodes[1:])
                            + (bonus_token,)
                        ),
                    )
                    _inherit_q1_tree_overlay(
                        executor,
                        block_lane,
                        bonus_lane,
                        cached_bonus_nodes[0] if deferred_raven_bonus else None,
                    )
                    parents[next_branch] = block_lane.branch
                    next_branch += 1
                    if deferred_raven_bonus:
                        block_lane.q1_block_bonus_lane = bonus_lane
                    if not deferred_raven_bonus:
                        runnable.append(bonus_lane)
                    if (
                        getattr(executor, "shallow_verify_bonus_wavefront", False)
                        and bonus_index + 1 < max_new_tokens
                        and len(lanes) + 2 <= max_rows
                    ):
                        bonus_child_lane = PipelineLane(
                            # Treat the cached child as an ordinary stage-zero
                            # q1-prefetched lane. It consumes the cached q1
                            # result through the regular pipeline path, while
                            # the stage-zero birth preserves causal ancestry.
                            stage=0,
                            index=bonus_index + 1,
                            token=(
                                cached_bonus_nodes[1].token
                                if use_tree_cache else -1
                            ),
                            state=(
                                cached_bonus_nodes[1].state
                                if use_tree_cache else None
                            ),
                            branch=next_branch,
                            parent_branch=bonus_lane.branch,
                            origin_stage=proposal_stage,
                            first_token=(
                                cached_bonus_nodes[1].prediction
                                if use_tree_cache else None
                            ),
                            q1_topk=(
                                cached_bonus_nodes[1].q1_topk
                                if deferred_raven_bonus else ()
                            ),
                            prefetched_q1=(
                                cached_bonus_nodes[1] if use_tree_cache else None
                            ),
                            q1_block_bonus_wavefront_child=deferred_raven_bonus,
                            context=(
                                bonus_lane.context
                                + (cached_bonus_nodes[1].token,)
                                if use_tree_cache else ()
                            ),
                        )
                        if deferred_raven_bonus:
                            _inherit_q1_tree_overlay(
                                executor,
                                bonus_lane,
                                bonus_child_lane,
                                cached_bonus_nodes[1],
                            )
                        bonus_lane.q1_block_bonus_child = bonus_child_lane
                        parents[next_branch] = bonus_lane.branch
                        next_branch += 1
                    prepare_bonus = getattr(
                        executor, "prepare_q1_block_bonus", None
                    )
                    if callable(prepare_bonus) and not deferred_raven_bonus:
                        prepare_bonus(
                            block_lane, bonus_lane,
                            cached_bonus_nodes[:2] if use_tree_cache else (),
                        )
                    record_bonus_attempt = getattr(
                        executor, "record_q1_block_bonus_attempt", None
                    )
                    if callable(record_bonus_attempt):
                        record_bonus_attempt()
                    record_wavefront_attempt = getattr(
                        executor, "record_q1_block_bonus_wavefront_attempt", None
                    )
                    if deferred_raven_bonus and bonus_child_lane is not None:
                        if callable(record_wavefront_attempt):
                            record_wavefront_attempt()
        record_refill_cycle = getattr(executor, "record_raven_refill_cycle", None)
        if callable(record_refill_cycle):
            record_refill_cycle(lanes, runnable, parents)
        late_results = []
        late_lanes = []
        def service_late_q2():
            nonlocal next_branch
            before = len(lanes)
            next_branch = _birth_raven_q2_children(
                executor, consume_private_q2(tuple(lanes)), lanes, parents, next_branch, max_new_tokens)
            born = lanes[before:]
            # Births still execute pre + K cores + q1 in this SAME cycle.
            # Merely appending stage-zero births for next cycle loses lead.
            late_lanes.extend(born)
            late_results.extend(executor.forward_late_q2_births(born))
        previous_callback = getattr(executor, "_late_q2_callback", None)
        if late_q2:
            executor._late_q2_callback = service_late_q2
        try:
            if getattr(executor, "ordinary_two_cycle", False):
                executor._ordinary_window_no_holds = not held
            results = list(executor.forward(runnable))
        finally:
            if late_q2:
                executor._late_q2_callback = previous_callback
        runnable.extend(late_lanes)
        results.extend(late_results)
        if len(results) != len(runnable):
            raise ValueError("executor must return one result per lane")

        # Lanes to run next cycle: collect existing lanes that have not reached
        # final depth, append newly created lanes, then remove branches rejected
        # by final verification. All remaining lanes enter the next forward together.
        following: list[PipelineLane] = list(held)
        # New lanes starting at stage=0 with tokens proposed by this cycle's q1/q2.
        # Append them to following after processing all existing lane results.
        # This is list order, not a requirement to wait for existing lanes to finish.
        children: list[PipelineLane] = []
        # Multiple final lanes may be ready, but commit only the selected
        # ancestry in completion-index order.
        finals: list[tuple[PipelineLane, PipelineResult]] = []
        repair_restore_roots = []
        # K-1 if final verification accepts q1, or K*X-1 if it accepts q2:
        # the zero-based last core iteration before the accepted proposal's readout.
        # Pass this to branch retention to decide whether cleanup can be deferred.
        # Leave None without final verification, without acceptance, or at completion.
        accepted_stage: int | None = None
        prefetch_q1 = (
            getattr(executor, "prefetch_q1", None)
            if getattr(executor, "draft_q1_graph_prefetch", False)
            else None
        )
        prefetch_q1_tree = (
            getattr(executor, "launch_prefetch_q1_tree", None)
            if getattr(executor, "draft_q1_tree", False)
            else None
        )
        should_prefetch_q1_tree = getattr(executor, "should_prefetch_q1_tree", None)
        prefetched_this_cycle = False

        boundary = getattr(getattr(executor, '_ordinary_repair', None), 'boundary', None)
        # All results have completed before q2 processing. Use an immutable
        # completion receipt, not the partially updated Python lane order:
        # a later row may already have run K despite still displaying stage8.
        repair_completed_stages = ({lane.branch: lane.stage + stride for lane in runnable}
                                   if boundary is not None else None)
        for lane, result in zip(runnable, results):
            if lane is bonus_lane:
                if lane.q1_block_bonus_tree_cached:
                    lane.stage = second_stage + 1
                    lane.state = result.state
                    if result.proposed:
                        lane.second_token = result.prediction
                        lane.second_state = result.proposal_state
                elif lane.q1_block_bonus_early_wavefront and lane.stage == proposal_stage:
                    if not result.proposed:
                        raise RuntimeError("early q1 block bonus returned no q1 proposal")
                    lane.stage = proposal_stage + 1
                    lane.state = result.state
                    lane.first_token = result.prediction
                    lane.first_state = result.proposal_state
                    following.append(lane)
                    if bonus_child_lane is not None:
                        bonus_child_lane.token = result.prediction
                        bonus_child_lane.context = lane.context + (result.prediction,)
                        _inherit_q1_tree_overlay(executor, lane, bonus_child_lane)
                        children.append(bonus_child_lane)
                elif lane.q1_block_bonus_early_wavefront and lane.stage == second_stage:
                    lane.stage = second_stage + 1
                    lane.state = result.state
                    lane.q1_block_bonus_q2 = result
                    following.append(lane)
                    if result.proposed:
                        lane.second_token = result.prediction
                        lane.second_state = result.proposal_state
                else:
                    if not result.proposed:
                        raise RuntimeError("q1 block bonus prefetch returned no proposal")
                    lane.stage = proposal_stage + 1
                    lane.state = result.state
                    lane.first_token = result.prediction
                    lane.first_state = result.proposal_state
                    q2_result = lane.q1_block_bonus_q2
                    if q2_result is not None:
                        lane.stage = second_stage + 1
                        if q2_result.proposed:
                            lane.second_token = q2_result.prediction
                            lane.second_state = q2_result.proposal_state
                continue
            if lane is bonus_child_lane and bonus_lane is not None and bonus_lane.q1_block_bonus_early_wavefront:
                if lane.stage != 0 or not result.proposed:
                    raise RuntimeError("early block-bonus child did not complete q1")
                lane.stage = proposal_stage + 1
                lane.state = result.state
                lane.first_token = result.prediction
                lane.first_state = result.proposal_state
                continue
            if lane.q1_block_suspended:
                # A committed block will replace this lane's ordinary role
                # work. Keep it parked so a block fallback can resume exactly
                # at the skipped stage.
                lane.q1_block_suspended = False
                following.append(lane)
                continue
            end_stage = lane.stage + stride - 1
            if end_stage == final_stage:
                finals.append((lane, result))
                continue

            # Update the existing lane for the next cycle; do not create a copy.
            lane.stage = end_stage + 1
            lane.state = result.state
            continued = lane
            repair_policy = getattr(executor, '_ordinary_repair', None)
            if end_stage == second_stage and repair_policy is not None:
                gain_cycle = ({'cycle': executor.metrics['pipeline_cycles']}
                    if getattr(repair_policy, 'final_gain', None) is not None else {})
                if boundary is None:
                    repair_policy.observe_q2(lane, result.prediction, (*lanes, *children), **gain_cycle)
                else:
                    repair_policy.observe_q2(lane, result.prediction, (*lanes, *children),
                                             completed_stages=repair_completed_stages, **gain_cycle)
            if end_stage in proposal_stages and result.proposed:
                # Save this proposal on the parent lane for final verification.
                # A q2 proposal does not replace the saved q1 proposal or remove
                # its child branch; both remain until final verification selects
                # which branch to keep. Greedy proposes q2 only if its token
                # differs from q1; sampling may propose a token from a residual
                # distribution computed using the q1 and q2 probabilities.
                if end_stage == proposal_stage:
                    continued.first_token = result.prediction
                    continued.first_state = result.proposal_state
                elif result.proposal_action in ("residual", "argmax"):
                    continued.second_token = result.prediction
                    continued.second_state = result.proposal_state
                else:
                    raise RuntimeError("q2 proposal has no branch action")

                if (not lane.q1_repair_dormant and lane.index + 1 < max_new_tokens) and (
                        not causal_wide or len(lanes) + len(children) < max_rows):
                    # A cached Raven bonus child may already be advancing this
                    # exact q1 proposal. Reuse that lane instead of creating a
                    # duplicate stage-zero branch for the same input token.
                    precomputed_child = next(
                        (
                            candidate for candidate in lanes
                            if end_stage == proposal_stage
                            and candidate.q1_block_bonus_wavefront_child
                            and candidate.parent_branch == lane.branch
                            and candidate.index == lane.index + 1
                            and candidate.token == result.prediction
                            and candidate.context
                            == lane.context + (result.prediction,)
                            and candidate.state is not None
                        ),
                        None,
                    )
                    repair_policy = getattr(executor, '_ordinary_repair', None)
                    if precomputed_child is None and end_stage == second_stage and repair_policy is not None:
                        precomputed_child = repair_policy.reuse(lane, result.prediction,
                            (*lanes, *children), kind='q2', cycle=executor.metrics['pipeline_cycles'])
                        if precomputed_child is not None:
                            # This input was born one readout earlier, but q2
                            # has now selected its exact token/full prefix.
                            # Keep its real state and all already-written KV.
                            precomputed_child.origin_stage = end_stage
                            if repair_policy.wavefront is not None:
                                # Wait for this ordinary batch's q1/final
                                # readouts, not another model invocation.
                                repair_restore_roots.append(precomputed_child)
                            elif precomputed_child.first_token is not None:
                                # q2 may lie several K steps after q1. Its
                                # warmed leaf can have passed q1 already;
                                # consume that saved readout, do not lose it.
                                live_rows = [*lanes, *children]
                                before = len(live_rows)
                                next_branch = _restore_ordinary_readout_children(executor,
                                    precomputed_child, live_rows, parents, next_branch, max_new_tokens)
                                children.extend(live_rows[before:])
                    child_reused = precomputed_child is not None
                    # The proposal becomes a new input token at stage zero;
                    # its hidden state is initialized by the executor's pre role.
                    child = precomputed_child or PipelineLane(
                            stage=0,
                            index=lane.index + 1,
                            token=result.prediction,
                            branch=next_branch,
                            parent_branch=lane.branch,
                            origin_stage=end_stage,
                            context=lane.context + (result.prediction,),
                            chain_suffix=(
                                lane.chain_suffix if end_stage == proposal_stage else ()
                            ),
                            chain_suffix_sources=(
                                lane.chain_suffix_sources if end_stage == proposal_stage else ()
                            ),
                        )
                    if not child_reused:
                        _inherit_q1_tree_overlay(executor, lane, child)
                        children.append(child)
                        parents[next_branch] = lane.branch
                        next_branch += 1
                    cached_successor = (
                        lane.prefetched_q1_suffix[0]
                        if (
                            not child_reused
                            and end_stage == proposal_stage
                            and lane.prefetched_q1_suffix
                        )
                        else None
                    )
                    if cached_successor is not None:
                        if cached_successor.token != child.token:
                            raise RuntimeError("cached q1 successor disagrees with its parent")
                        child.prefetched_q1 = cached_successor
                        child.state = cached_successor.state
                        child.prefetched_q1_suffix = lane.prefetched_q1_suffix[1:]
                        lane.prefetched_q1_suffix = ()
                        _inherit_q1_tree_overlay(
                            executor, lane, child, cached_successor
                        )
                        materialize = getattr(executor, "materialize_prefetched_q1", None)
                        if not callable(materialize):
                            raise RuntimeError("q1 tree executor cannot install cached KV")
                        materialize(child)
                    cached_q2_successor = (
                        lane.prefetched_q2_suffix[0]
                        if (
                            not child_reused
                            and end_stage == proposal_stage
                            and lane.prefetched_q2_suffix
                        )
                        else None
                    )
                    if cached_q2_successor is not None:
                        if cached_q2_successor.token != child.token:
                            raise RuntimeError("cached q2 successor disagrees with q1 path")
                        child.prefetched_q2 = cached_q2_successor
                        child.prefetched_q2_suffix = lane.prefetched_q2_suffix[1:]
                        lane.prefetched_q2_suffix = ()
                        materialize_q2 = getattr(
                            executor, "materialize_prefetched_q2", None
                        )
                        if not callable(materialize_q2):
                            raise RuntimeError("q2 tree executor cannot install cached KV")
                        materialize_q2(child)
                    if (
                        end_stage == proposal_stage
                        and not child_reused
                        and cached_successor is None
                        and not prefetched_this_cycle
                        and callable(prefetch_q1_tree)
                        and (
                            not callable(should_prefetch_q1_tree)
                            or should_prefetch_q1_tree(child)
                        )
                        and (getattr(executor, 'q1_tree_cache_only', False)
                             or len(lanes) + len(children) + 2 < max_rows)
                    ):
                        max_accept = min(
                            getattr(executor, "draft_q1_tree_depth", 1)
                            + (
                                2
                                if getattr(
                                    executor,
                                    "shallow_verify_bonus_tree_cache",
                                    False,
                                ) else 0
                            ),
                            max_new_tokens - child.index,
                            (getattr(executor, 'draft_q1_tree_depth', 1)
                             + (2 if getattr(executor, 'shallow_verify_bonus_tree_cache', False) else 0)
                             if getattr(executor, 'q1_tree_cache_only', False)
                             else max_rows - len(lanes) - len(children) - 1),
                        )
                        prefetched_this_cycle = True
                        child.pending_q1_tree_max_accept = max_accept
                    elif (
                        end_stage == proposal_stage
                        and not child_reused
                        and not prefetched_this_cycle
                        and callable(prefetch_q1)
                        and len(lanes) + len(children) + 1 < max_rows
                    ):
                        prefetched = prefetch_q1(child)
                        if prefetched is not None:
                            prefetched_this_cycle = True
                            early_result, _draft_guess = prefetched
                            child.stage = proposal_stage + 1
                            child.state = early_result.state
                            child.first_token = early_result.prediction
                            child.first_state = early_result.proposal_state
                            # LOOPAHEAD only licenses the next q1 lookahead when
                            # this q1 readout actually verified its guess.
                            # A miss still keeps the already-computed child
                            # in the ordinary LoopAhead pipeline, but must not
                            # turn a native fallback into an LOOPAHEAD chain hit.
                            if (
                                early_result.proposed
                                and early_result.prediction == _draft_guess
                                and child.index + 1 < max_new_tokens
                            ):
                                grandchildren = PipelineLane(
                                    stage=0,
                                    index=child.index + 1,
                                    token=_draft_guess,
                                    branch=next_branch,
                                    parent_branch=child.branch,
                                    origin_stage=proposal_stage,
                                    context=child.context + (_draft_guess,),
                                    chain_suffix=child.chain_suffix,
                                    chain_suffix_sources=child.chain_suffix_sources,
                                )
                                _inherit_q1_tree_overlay(executor, child, grandchildren)
                                children.append(grandchildren)
                                parents[next_branch] = child.branch
                                next_branch += 1
                    if end_stage == proposal_stage:
                        for alternate in lane.q1_alternates:
                            if alternate.token == result.prediction:
                                continue
                            alternate_lane = PipelineLane(
                                    stage=0,
                                    index=lane.index + 1,
                                    token=alternate.token,
                                    branch=next_branch,
                                    parent_branch=lane.branch,
                                    origin_stage=end_stage,
                                    context=lane.context + (alternate.token,),
                                    chain_suffix=alternate.suffix,
                                    chain_suffix_sources=alternate.sources,
                                )
                            _inherit_q1_tree_overlay(executor, lane, alternate_lane)
                            children.append(alternate_lane)
                            parents[next_branch] = lane.branch
                            next_branch += 1
                    if repair_policy is not None and repair_policy.wavefront is not None:
                        repair_policy.wavefront.follow(lane, child)
            following.append(continued)
        following.extend(children)
        if repair_restore_roots:
            ready_rows = tuple(item[0] for item in finals)
            visited = set()
            for repair_root in repair_restore_roots:
                next_branch = _restore_ordinary_readout_children(executor, repair_root,
                    following, parents, next_branch, max_new_tokens,
                    ready_rows=ready_rows, visited=visited)
        if bonus_child_lane is not None and bonus_child_lane.state is None:
            # The block gate can decline the launch after the child ID was
            # reserved. No q1 work ran, so keep the ordinary fallback.
            bonus_child_lane = None

        # The selected chain may contain several already-computed final lanes.
        # Commit only the consecutive selected ancestry, never speculative
        # siblings merely because they happened to reach final in this cycle.
        final_gain = getattr(getattr(executor, '_ordinary_repair', None), 'final_gain', None)
        if final_gain is not None:
            final_gain.progress((*following, *(item[0] for item in finals)),
                final_ready={item[0].branch for item in finals},
                cycle=executor.metrics['pipeline_cycles'])
        final_reuse_audit = getattr(executor, "_ordinary_final_reuse_audit", None)
        if final_reuse_audit is not None:
            final_reuse_audit.observe(executor.metrics["pipeline_cycles"], finals, following,
                                     held, len(committed), tuple(initial_context) + tuple(committed))
        pending_finals = sorted(finals, key=lambda item: item[0].index)
        ordinary_finals_committed = 0
        while pending_finals:
            lane, result = pending_finals.pop(0)
            if lane.index != len(committed):
                raise RuntimeError("pipeline attempted to commit out of order")
            committed.append(result.prediction)
            ordinary_ledger = getattr(executor, '_block_ledger', None)
            if ordinary_ledger is not None:
                ordinary_ledger.ordinary_final(lane, result, executor.metrics['pipeline_cycles'])
            if causal_wide and ordinary_finals_committed:
                executor.ordinary_causal_batched_commits = getattr(
                    executor, 'ordinary_causal_batched_commits', 0) + 1
            ordinary_finals_committed += 1
            if final_reuse_audit is not None:
                final_reuse_audit.committed()
            record_final = getattr(executor, "record_committed_final", None)
            if callable(record_final):
                record_final(lane, result.prediction)
            if executor.should_stop(committed):
                executor.retain_branches(())
                return committed

            if lane.index + 1 < max_new_tokens:
                # Reuse the accepted proposal's progress only when both token
                # and originating readout match. Otherwise start a fresh lane.
                # Each parent creates at most one child at each readout, so
                # matching parent_branch and origin_stage identifies at most one.
                selected = next(
                    (
                        child
                        for child in (*following, *(item[0] for item in pending_finals))
                        if child.parent_branch == lane.branch
                        and child.token == result.prediction
                        and child.origin_stage == result.accepted_stage
                    ),
                    None,
                )
                choose_critical = (getattr(executor, 'select_critical_final_successor', None)
                    if getattr(executor, '_ouro_final_critical', None) is not None else None)
                if callable(choose_critical):
                    selected = choose_critical(lane, result, selected,
                        (*following, *(item[0] for item in pending_finals)),
                        {item[0].branch for item in pending_finals})
                repair_policy = getattr(executor, '_ordinary_repair', None)
                if selected is not None and selected.q1_repair_dormant and repair_policy is not None:
                    selected = repair_policy.reuse(lane, result.prediction, [selected],
                        kind='final', cycle=executor.metrics['pipeline_cycles'])
                    next_branch = _restore_ordinary_readout_children(executor,
                        selected, following, parents, next_branch, max_new_tokens,
                        ready_rows=tuple(item[0] for item in pending_finals))
                if selected is None and repair_policy is not None:
                    selected = repair_policy.reuse(lane, result.prediction,
                        (*following, *(item[0] for item in pending_finals)),
                        kind='final', cycle=executor.metrics['pipeline_cycles'])
                    if selected is not None:
                        selected.origin_stage = (result.accepted_stage
                            if result.accepted_stage is not None else final_stage)
                        # A dormant leaf kept the actual q1/q2 readouts but
                        # deliberately did not fork. Activate their normal
                        # children now; never guess their hidden/KV progress.
                        next_branch = _restore_ordinary_readout_children(executor,
                            selected, following, parents, next_branch, max_new_tokens,
                            ready_rows=tuple(item[0] for item in pending_finals))

                if selected is None:
                    selected = PipelineLane(
                        stage=0,
                        index=lane.index + 1,
                        token=result.prediction,
                        branch=next_branch,
                        parent_branch=lane.branch,
                        origin_stage=final_stage,
                        context=lane.context + (result.prediction,),
                    )
                    _inherit_q1_tree_overlay(executor, lane, selected)
                    parents[next_branch] = lane.branch
                    next_branch += 1
                    following.append(selected)

                accepted_stage = result.accepted_stage
                selected_branch = selected.branch
                if final_gain is not None:
                    final_gain.selected(lane, selected, cycle=executor.metrics['pipeline_cycles'],
                        final_ready=any(item[0] is selected for item in pending_finals))
                    head = getattr(executor._ordinary_repair,'head_admission',None)
                    if head is not None:
                        head.selected(lane,selected,cycle=executor.metrics['pipeline_cycles'])
                rejection = getattr(repair_policy, 'rejection', None)
                if rejection is not None:
                    rejection.selected(lane, selected,
                        (lane, *following, *(item[0] for item in pending_finals)),
                        final_ready={item[0].branch for item in pending_finals},
                        cycle=executor.metrics['pipeline_cycles'])
                repair_coverage = getattr(executor, '_repair_coverage', None)
                if repair_coverage is not None:
                    sibling_cache = getattr(executor, '_q1_sibling_cache', None)
                    repair_coverage.selected(lane, selected,
                        final_ready={item[0].branch for item in pending_finals},
                        cached=selected.branch in sibling_cache.receipts if sibling_cache is not None else False,
                        cycle=executor.metrics['pipeline_cycles'],
                        rows=(*following, *(item[0] for item in pending_finals)))
                record_wait_root = getattr(executor, 'record_ordinary_selected_root', None)
                if callable(record_wait_root):
                    record_wait_root(selected, any(item[0] is selected for item in pending_finals))
                record_critical = (getattr(executor, 'record_critical_final_successor', None)
                    if getattr(executor, '_ouro_final_critical', None) is not None else None)
                if callable(record_critical):
                    record_critical(lane, result, selected,
                        (*following, *(item[0] for item in pending_finals)),
                        {item[0].branch for item in pending_finals})
                record_block_parent = getattr(
                    executor, "record_q1_block_parent_decision", None
                )
                if callable(record_block_parent):
                    record_block_parent(lane, selected)
                publish_private = getattr(executor, "publish_raven_private_lane", None)
                if callable(publish_private):
                    publish_private(selected, lane.branch, result.prediction)
                advance_block_root = getattr(executor, "advance_raven_selected_block_root", None)
                if callable(advance_block_root):
                    advance_block_root(lane, selected, result.prediction)
                # Keep the selected continuation and its speculative descendants;
                # the executor later releases storage for discarded branches.
                following = [
                    child
                    for child in following
                    if _descends_from(child.branch, selected_branch, parents)
                ]
                pending_finals = [
                    item for item in pending_finals
                    if _descends_from(item[0].branch, selected_branch, parents)
                ]
                parents = _prune_ancestry(
                    [*following, *(item[0] for item in pending_finals)],
                    selected_branch, parents,
                )
                record_q1_tree_selection = getattr(
                    executor, "record_q1_tree_parent_selection", None
                )
                if callable(record_q1_tree_selection):
                    record_q1_tree_selection(
                        selected, result.accepted_stage == proposal_stage
                    )
                consume_block = getattr(executor, "consume_q1_block", None)
                raven_blocks = bool(getattr(executor, "raven_q1_block", False))
                block_lane = lane if raven_blocks else selected
                if (causal_wide and raven_blocks and block_lane.q1_block is not None
                        and any(item[0] is selected for item in pending_finals)):
                    # Same ordinary causal batch already produced this child's
                    # final. Keep the existing ordered final/rejection loop;
                    # never replay/overwrite it with a separate block verifier.
                    block_lane.q1_block = None
                    executor.ordinary_causal_target_bypasses += 1
                    if ordinary_ledger is not None:
                        ordinary_ledger.mark(block_lane.branch, status='ordinary_causal_final_reused',
                            ordinary_final_cycle=executor.metrics['pipeline_cycles'],
                            ordinary_ready_next_index=selected.index)
                if (
                    callable(consume_block)
                    and block_lane.q1_block is not None
                    and len(block_lane.q1_block.nodes) > 1
                    and (raven_blocks or result.accepted_stage == proposal_stage)
                ):
                    if raven_blocks:
                        authorize_consume = getattr(
                            executor,
                            "authorize_raven_q1_block_consume",
                            None,
                        )
                        if callable(authorize_consume):
                            authorize_consume(block_lane, tuple(following))
                        prepare_tail = getattr(
                            executor,
                            "prepare_raven_q1_block_tail_candidates",
                            None,
                        )
                        if callable(prepare_tail):
                            prepare_tail(block_lane, tuple(following))
                        nodes, accepted_count, next_token = consume_block(
                            block_lane, result.prediction
                        )
                    else:
                        nodes, accepted_count, next_token = consume_block(block_lane)
                    if accepted_count == 0:
                        # The block path detected invalid GPU output. Keep the
                        # already-running ordinary lane as the lossless path.
                        block_lane.q1_block_bonus_lane = None
                        if not any(item[0] is selected for item in pending_finals):
                            break
                        continue
                    if not 1 <= accepted_count <= len(nodes):
                        raise RuntimeError("q1 block returned an invalid accepted prefix")
                    # The parent's final prediction (nodes[0]) was committed
                    # above. Later verified nodes and the final correction/bonus
                    # token are authoritative outputs from this one block pass.
                    block_committed_start = len(committed)
                    block_parent_branch = lane.branch if raven_blocks else selected_branch
                    record_block_outcome = getattr(
                        executor, "record_q1_block_pipeline_outcome", None
                    )
                    first_block_offset = 2 if raven_blocks else 1
                    for offset in range(first_block_offset, accepted_count + 1):
                        token = nodes[offset].token if offset < accepted_count else next_token
                        input_node = nodes[offset - 1]
                        committed.append(token)
                        if callable(record_final):
                            record_final(
                                PipelineLane(
                                    stage=final_stage,
                                    index=len(committed) - 1,
                                    token=input_node.token,
                                    context=tuple(initial_context) + tuple(committed[:-1]),
                                    q1_topk=input_node.q1_topk,
                                ),
                                token,
                            )
                        if executor.should_stop(committed):
                            if callable(record_block_outcome):
                                record_block_outcome(
                                    block_lane,
                                    committed_after_parent=(
                                        len(committed) - block_committed_start
                                    ),
                                    continuation=None,
                                    bonus_promoted=False,
                                    bonus_attempted=bonus_lane is not None,
                                    stopped=True,
                                )
                            executor.retain_branches(())
                            return committed
                        if len(committed) == max_new_tokens:
                            break
                    if len(committed) < max_new_tokens:
                        full_accept = accepted_count == len(nodes)
                        token_match = bool(
                            full_accept
                            and bonus_lane is not None
                            and bonus_lane.parent_branch == block_parent_branch
                            and bonus_lane.token == next_token
                        )
                        promote_bonus = bool(
                            token_match
                            and bonus_lane is not None
                            and bonus_lane.index == len(committed)
                            and bonus_lane.state is not None
                            and bonus_lane.context
                            == tuple(initial_context) + tuple(committed)
                        )
                        continuation = None
                        bonus_deferred_for_wavefront = False
                        raven_tail_lane = None
                        raven_tail_prediction = None
                        if getattr(executor, "raven_q1_block", False):
                            raven_tail_lane = next((item for item in following if (
                                item.raven_block_tail_prediction is not None
                                and item.parent_branch == block_parent_branch
                                and item.index == len(committed)
                                and item.token == next_token
                                and item.context
                                == tuple(initial_context) + tuple(committed)
                            )), None)
                            if raven_tail_lane is not None:
                                # The staged ordinary successor won over a
                                # cached stage-zero bonus: it has already been
                                # advanced to final with exact block-prefix KV.
                                if bonus_lane is not None:
                                    promote_bonus = False
                                    bonus_deferred_for_wavefront = True
                                previous_tail_lane = None
                                active_tail_lane = raven_tail_lane
                                while (
                                    active_tail_lane is not None
                                    and len(committed) < max_new_tokens
                                ):
                                    tail_prediction = int(
                                        active_tail_lane.raven_block_tail_prediction
                                    )
                                    expected_parent = (
                                        block_parent_branch
                                        if previous_tail_lane is None
                                        else previous_tail_lane.branch
                                    )
                                    parents[active_tail_lane.branch] = expected_parent
                                    committed.append(tail_prediction)
                                    if callable(record_final):
                                        record_final(
                                            PipelineLane(
                                                stage=final_stage,
                                                index=len(committed) - 1,
                                                token=active_tail_lane.token,
                                                context=(
                                                    tuple(initial_context)
                                                    + tuple(committed[:-1])
                                                ),
                                                q1_topk=active_tail_lane.q1_topk,
                                            ),
                                            tail_prediction,
                                        )
                                    previous_tail_lane = active_tail_lane
                                    raven_tail_lane = active_tail_lane
                                    raven_tail_prediction = tail_prediction
                                    if executor.should_stop(committed):
                                        if callable(record_block_outcome):
                                            record_block_outcome(
                                                block_lane,
                                                committed_after_parent=(
                                                    len(committed) - block_committed_start
                                                ),
                                                continuation=None,
                                                bonus_promoted=False,
                                                bonus_attempted=bonus_lane is not None,
                                                stopped=True,
                                            )
                                        executor.retain_branches(())
                                        return committed
                                    expected_context = (
                                        tuple(initial_context) + tuple(committed)
                                    )
                                    active_tail_lane = next((item for item in following if (
                                        item.raven_block_tail_prediction is not None
                                        and item.parent_branch == previous_tail_lane.branch
                                        and item.index == len(committed)
                                        and item.token == tail_prediction
                                        and item.context == expected_context
                                    )), None)
                                if len(committed) >= max_new_tokens:
                                    if callable(record_block_outcome):
                                        record_block_outcome(
                                            block_lane,
                                            committed_after_parent=(
                                                len(committed) - block_committed_start
                                            ),
                                            continuation=None,
                                            bonus_promoted=False,
                                            bonus_attempted=bonus_lane is not None,
                                            stopped=True,
                                        )
                                    executor.retain_branches(())
                                    return committed
                            # A cached q1 bonus can be at stage zero while the
                            # ordinary wavefront already has the same exact
                            # continuation partway through its recurrent work.
                            continuation_parent = (
                                raven_tail_lane.branch
                                if raven_tail_lane is not None
                                else block_parent_branch
                            )
                            continuation_token = (
                                raven_tail_prediction
                                if raven_tail_prediction is not None
                                else next_token
                            )
                            continuation = _find_raven_block_continuation(
                                executor,
                                following,
                                index=len(committed),
                                token=continuation_token,
                                context=tuple(initial_context) + tuple(committed),
                                committed_parent_branch=continuation_parent,
                            )
                            if os.environ.get("LOOPAHEAD_RAVEN_Q1_BLOCK_TAIL_DEBUG") == "1":
                                expected_context = tuple(initial_context) + tuple(committed)
                                logger.warning(
                                    "raven_tail_frontier branch=%d parent=%s "
                                    "committed=%d expected_token=%d expected_ctx=%d "
                                    "selected=%s candidates=%s",
                                    block_lane.branch, continuation_parent,
                                    len(committed), continuation_token,
                                    len(expected_context),
                                    None if continuation is None else (
                                        continuation.branch, continuation.index,
                                        continuation.token, continuation.stage,
                                        continuation.parent_branch,
                                    ),
                                    [(
                                        item.branch, item.index, item.token,
                                        item.stage, item.parent_branch,
                                        len(item.context),
                                        item.context == expected_context,
                                        item.raven_block_tail_prediction,
                                    ) for item in following
                                     if len(committed) - 1 <= item.index <= len(committed) + 3],
                                )
                            if continuation is not None:
                                executor.raven_block_wavefront_candidate_count += 1
                                # On ties keep the already-running ordinary
                                # lane: selecting the cached lane would discard
                                # that progress without finishing any earlier.
                                if (
                                    promote_bonus
                                    and bonus_lane is not None
                                    and _raven_continuation_finishes_no_later(
                                        executor.schedule, continuation, bonus_lane
                                    )
                                ):
                                    promote_bonus = False
                                    bonus_deferred_for_wavefront = True
                        record_bonus_outcome = getattr(
                            executor, "record_q1_block_bonus_outcome", None
                        )
                        if bonus_lane is not None and callable(record_bonus_outcome):
                            record_bonus_outcome(
                                full_accept=full_accept,
                                token_match=token_match,
                                promoted=promote_bonus,
                                q2_promoted=(
                                    promote_bonus
                                    and bonus_lane.q1_block_bonus_q2 is not None
                                ),
                                wavefront_promoted=(
                                    promote_bonus and bonus_child_lane is not None
                                ),
                                deferred_for_wavefront=bonus_deferred_for_wavefront,
                            )
                        if promote_bonus:
                            continuation = bonus_lane
                            block_lane.q1_block_bonus_lane = None
                            parents[continuation.branch] = block_parent_branch
                            raven_cached_bonus = bool(
                                getattr(executor, "raven_q1_block", False)
                                and continuation.q1_block_bonus_tree_cached
                            )
                            if raven_cached_bonus:
                                materialize_bonus = getattr(
                                    executor, "materialize_prefetched_q1", None
                                )
                                if not callable(materialize_bonus):
                                    raise RuntimeError(
                                        "Raven bonus lane cannot install cached role KV"
                                    )
                                materialize_bonus(continuation)
                            if bonus_child_lane is not None:
                                if raven_cached_bonus:
                                    materialize_bonus(bonus_child_lane)
                                elif bonus_lane.q1_block_bonus_tree_cached:
                                    materialize_bonus_child = getattr(
                                        executor,
                                        "materialize_q1_block_bonus_child",
                                        None,
                                    )
                                    if not callable(materialize_bonus_child):
                                        raise RuntimeError(
                                            "cached bonus child cannot materialize q1 KV"
                                        )
                                    materialize_bonus_child(
                                        continuation, bonus_child_lane
                                    )
                                parents[bonus_child_lane.branch] = continuation.branch
                        else:
                            block_lane.q1_block_bonus_lane = None
                            if getattr(executor, "raven_q1_block", False):
                                if continuation is not None:
                                    _attach_raven_block_continuation(
                                        executor,
                                        continuation,
                                        continuation_parent,
                                        parents,
                                    )
                                    if raven_tail_lane is not None:
                                        parents[raven_tail_lane.branch] = block_parent_branch
                                    executor.raven_block_wavefront_reuse_count += 1
                                    if continuation.stage == 0 and continuation.prefetched_q1 is not None:
                                        executor.raven_block_stage0_cache_reuse_count = (
                                            getattr(executor, "raven_block_stage0_cache_reuse_count", 0) + 1
                                        )
                                    executor.raven_block_wavefront_reuse_stage_sum += (
                                        continuation.stage
                                    )
                                    if bonus_deferred_for_wavefront and bonus_lane is not None:
                                        # The cached logits belong to the bonus
                                        # lane's exact context. Carry the keyed
                                        # overlay forward without re-keying it
                                        # to a later wavefront token.
                                        _merge_q1_tree_overlay(
                                            continuation, bonus_lane
                                        )
                            if continuation is None:
                                continuation = PipelineLane(
                                    stage=0,
                                    index=len(committed),
                                    token=(
                                        raven_tail_prediction
                                        if raven_tail_prediction is not None
                                        else next_token
                                    ),
                                    branch=next_branch,
                                    parent_branch=(
                                        continuation_parent
                                        if raven_tail_lane is not None
                                        else block_parent_branch
                                    ),
                                    origin_stage=final_stage,
                                    context=tuple(initial_context) + tuple(committed),
                                )
                                overlay_parent = (
                                    raven_tail_lane
                                    if raven_tail_lane is not None
                                    else block_lane
                                )
                                _inherit_q1_tree_overlay(
                                    executor, overlay_parent, continuation
                                )
                                if bonus_deferred_for_wavefront and bonus_lane is not None:
                                    _merge_q1_tree_overlay(continuation, bonus_lane)
                                parents[next_branch] = (
                                    continuation_parent
                                    if raven_tail_lane is not None
                                    else block_parent_branch
                                )
                                next_branch += 1
                        if (
                            getattr(executor, "raven_block_reuse_subtree", False)
                            and continuation.index == len(committed)
                            and (continuation.stage > 0 or (
                                continuation.stage == 0
                                and continuation.prefetched_q1 is not None
                                and os.environ.get("LOOPAHEAD_RAVEN_REUSE_STAGE0_CACHE", "0") == "1"
                            ))
                        ):
                            expected_context = tuple(initial_context) + tuple(committed)
                            following = [
                                child for child in following
                                if child.index >= continuation.index
                                and _descends_from(
                                    child.branch, continuation.branch, parents
                                )
                                and child.context[:len(expected_context)]
                                == expected_context
                            ]
                        else:
                            following = [continuation]
                        if (
                            os.environ.get("LOOPAHEAD_RAVEN_Q1_BLOCK_TAIL_DEBUG") == "1"
                            and raven_tail_lane is not None
                        ):
                            logger.warning(
                                "raven_tail_frontier_retained tail=%s continuation=%s "
                                "subtree=%s lanes=%s",
                                (raven_tail_lane.branch, raven_tail_lane.index,
                                 raven_tail_lane.token, raven_tail_lane.stage),
                                (continuation.branch, continuation.index,
                                 continuation.token, continuation.stage),
                                getattr(executor, "raven_block_reuse_subtree", False),
                                [(item.branch, item.index, item.token, item.stage,
                                  item.parent_branch, len(item.context), item.context[-4:])
                                 for item in following],
                            )
                        if (
                            promote_bonus
                            and continuation.first_token is not None
                            and continuation.index + 1 < max_new_tokens
                        ):
                            child = bonus_child_lane
                            if child is None:
                                child = PipelineLane(
                                    stage=0,
                                    index=continuation.index + 1,
                                    token=continuation.first_token,
                                    branch=next_branch,
                                    parent_branch=continuation.branch,
                                    origin_stage=proposal_stage,
                                    context=continuation.context
                                    + (continuation.first_token,),
                                )
                                _inherit_q1_tree_overlay(executor, continuation, child)
                                parents[next_branch] = continuation.branch
                                next_branch += 1
                            following.append(child)
                            if (
                                child.first_token is not None
                                and child.index + 1 < max_new_tokens
                                and not (
                                    getattr(
                                        executor,
                                        "shallow_verify_bonus_tree_cache",
                                        False,
                                    )
                                    and child.q1_block_bonus_tree_cached
                                )
                            ):
                                grandchild = PipelineLane(
                                    stage=0,
                                    index=child.index + 1,
                                    token=child.first_token,
                                    branch=next_branch,
                                    parent_branch=child.branch,
                                    origin_stage=proposal_stage,
                                    context=child.context + (child.first_token,),
                                )
                                _inherit_q1_tree_overlay(executor, child, grandchild)
                                parents[next_branch] = child.branch
                                following.append(grandchild)
                                next_branch += 1
                        if (
                            promote_bonus
                            and continuation.second_token is not None
                            and continuation.index + 1 < max_new_tokens
                        ):
                            q2_child = PipelineLane(
                                stage=0,
                                index=continuation.index + 1,
                                token=continuation.second_token,
                                branch=next_branch,
                                parent_branch=continuation.branch,
                                origin_stage=second_stage,
                                context=continuation.context
                                + (continuation.second_token,),
                            )
                            _inherit_q1_tree_overlay(
                                executor, continuation, q2_child
                            )
                            parents[next_branch] = continuation.branch
                            following.append(q2_child)
                            next_branch += 1
                        ancestry_root = (
                            continuation.branch if raven_blocks else selected_branch
                        )
                        parents = _prune_ancestry(following, ancestry_root, parents)
                        prepare_staircase = getattr(executor, "prepare_raven_private_staircase", None)
                        if callable(prepare_staircase):
                            next_branch = _fill_raven_private_q1_suffix(
                                executor, continuation, following, parents, next_branch, max_new_tokens,
                            )
                            crossed_q2 = prepare_staircase(block_lane, continuation, following) or ()
                            for private_parent in crossed_q2:
                                token = private_parent.second_token
                                if token is None or private_parent.index + 1 >= max_new_tokens:
                                    continue
                                if any(item.parent_branch == private_parent.branch and item.token == token
                                       for item in following):
                                    continue
                                child = PipelineLane(
                                    stage=0, index=private_parent.index + 1,
                                    token=token, branch=next_branch,
                                    parent_branch=private_parent.branch, origin_stage=second_stage,
                                    context=private_parent.context + (token,),
                                )
                                _inherit_q1_tree_overlay(executor, private_parent, child)
                                parents[next_branch] = private_parent.branch
                                following.append(child)
                                next_branch += 1
                        record_refill_frontier = getattr(
                            executor, "record_raven_refill_frontier", None,
                        )
                        if callable(record_refill_frontier):
                            record_refill_frontier(block_lane, continuation, following)
                        if callable(record_block_outcome):
                            record_block_outcome(
                                block_lane,
                                committed_after_parent=(
                                    len(committed) - block_committed_start
                                ),
                                continuation=continuation,
                                bonus_promoted=promote_bonus,
                                bonus_attempted=bonus_lane is not None,
                                bonus_token_match=token_match,
                                bonus_deferred_for_wavefront=bonus_deferred_for_wavefront,
                            )
                    else:
                        if callable(record_block_outcome):
                            record_block_outcome(
                                block_lane,
                                committed_after_parent=(
                                    len(committed) - block_committed_start
                                ),
                                continuation=None,
                                bonus_promoted=False,
                                bonus_attempted=bonus_lane is not None,
                                stopped=True,
                            )
                        executor.retain_branches(())
                        return committed
                    pending_finals = []
                    accepted_stage = final_stage
                    break
                if not any(item[0] is selected for item in pending_finals):
                    break
            else:
                following = []
                break

        next_branch = _reuse_raven_q2_siblings(executor, following, parents, next_branch, max_new_tokens)
        next_branch = _fill_raven_ordinary_q1_suffix(executor, following, parents, next_branch, max_new_tokens)
        next_branch = _birth_ordinary_repairs(executor, following, parents, next_branch,
            max_new_tokens, len(committed),
            committed_context=tuple(initial_context) + tuple(committed))
        select_tree_root = getattr(executor, 'select_next_q1_tree_root', None)
        if callable(select_tree_root) and len(committed) < max_new_tokens:
            select_tree_root(tuple(following), len(committed), tuple(initial_context) + tuple(committed))

        # Defer Raven block takeover until this cycle's final decisions and any
        # already-running block commit have fixed the next live token. Otherwise
        # we can spend tree work on a candidate that the current block skips.
        prelaunch_raven_block = getattr(executor, "prelaunch_raven_q1_block", None)
        if (
            len(committed) < max_new_tokens
            and getattr(executor, "raven_q1_block", False)
            and callable(prelaunch_raven_block)
        ):
            final_start = schedule.stages - schedule.step_size
            expected_context = tuple(initial_context) + tuple(committed)
            next_roots = [
                lane for lane in following
                if lane.index == len(committed)
                and lane.context == expected_context
                and lane.q1_block is not None
                and lane.stage == final_start
            ]
            if next_roots:
                # Equivalent token paths can survive through q1/q2 ancestry;
                # preserve the ordinary wavefront's deterministic lane order.
                root = next_roots[0]
                prelaunch_raven_block(root, tuple(following))

        if len(following) > max_rows:
            raise RuntimeError("speculative tree exceeded branch row limit")
        lanes = following
        roll_private = getattr(executor, "roll_raven_private_targets", None)
        if callable(roll_private) and lanes:
            # All final/block decisions and rejection pruning have settled.
            # Budget refresh cannot license computation or commit a token.
            roll_private(tuple(lanes), len(committed), tuple(initial_context) + tuple(committed))
        prelaunch_private = getattr(executor, "prelaunch_raven_private_step", None)
        if callable(prelaunch_private):
            prelaunch_private(tuple(lanes))
        prelaunch_tree = getattr(executor, "prelaunch_q1_tree_for_next_cycle", None)
        if callable(prelaunch_tree):
            # Final branch selection is complete; start the surviving q1 tree
            # while retention and next-cycle scheduling run on the host.
            prelaunch_tree(tuple(lanes))
        executor.retain_branches(tuple(lanes), accepted_stage)
        if not lanes and len(committed) < max_new_tokens:
            raise RuntimeError("pipeline drained before generation completed")

    return committed

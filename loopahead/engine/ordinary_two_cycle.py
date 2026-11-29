"""Queue one ordinary wavefront ahead on a known q1-cache birth frontier.

No TARGET_VERIFY, state copy, private lane, guessed final, or guessed q2 birth.
GPU rows remain speculative until the original pipeline selects their parents.
Unknown q2 births execute normally when the next logical cycle consumes cache.
"""
from collections import Counter
from dataclasses import dataclass, replace

from .pipeline import PipelineLane, PipelineResult


def lane_identity(lane):
    return (lane.branch, lane.parent_branch, lane.index, lane.token,
            lane.stage, lane.state, lane.context)


def plan_second_wavefront(lanes, stages, stride, limit):
    """Plan without consuming a cache node or mutating a logical lane.

    Require one cached q1 birth with a cached successor, no unknown first-cycle
    q1 or initial state, and a pure q1 ancestry. This preserves tree launch and
    automaton-update timing; unsupported frontiers use the normal one-cycle path.
    """
    if stages <= 0 or stride <= 0 or stages % stride:
        raise ValueError('invalid two-cycle schedule')
    cached = [lane for lane in lanes if lane.stage == 0 and lane.prefetched_q1 is not None]
    if len(cached) != 1 or not cached[0].prefetched_q1_suffix:
        return None
    if any(lane.pending_q1_tree_max_accept or lane.prefetched_q2 is not None
           or (lane.stage == 0 and lane is not cached[0])
           or lane.state is None or lane.second_token is not None for lane in lanes):
        return None
    by_branch = {lane.branch: lane for lane in lanes}
    for lane in lanes:
        parent = by_branch.get(lane.parent_branch)
        if parent is not None and (parent.index + 1 != lane.index
                or lane.context != parent.context + (lane.token,)
                or parent.first_token != lane.token
                or lane.origin_stage != stride - 1 or parent.stage <= lane.stage):
            return None
    birth = cached[0]
    node = birth.prefetched_q1
    child_node = birth.prefetched_q1_suffix[0]
    if node.token != birth.token or node.prediction != child_node.token or birth.index + 1 >= limit:
        return None
    following = []
    for lane in lanes:
        if lane.stage + stride == stages:
            continue
        following.append(replace(lane, stage=lane.stage + stride, prefetched_q1=None,
            first_token=node.prediction if lane is birth else lane.first_token))
    # No physical branch is created for this placeholder. It contributes only
    # the q1 node already cached by the tree; pipeline.py creates its real ID.
    following.append(PipelineLane(stage=0, index=birth.index + 1, token=child_node.token,
        branch=-1, parent_branch=birth.branch, state=child_node.state,
        origin_stage=stride - 1, context=birth.context + (child_node.token,),
        prefetched_q1=child_node))
    live = {lane.branch: lane.stage for lane in following}
    if any(lane.parent_branch in live and live[lane.parent_branch] <= lane.stage for lane in following):
        return None
    return tuple(following)


@dataclass
class PendingOrdinaryRow:
    lane: PipelineLane
    endpoint: str | None
    row: int | None
    cached_q1: object = None

    def matches(self, actual):
        if self.cached_q1 is not None:
            return (actual.parent_branch, actual.index, actual.token, actual.stage,
                    actual.state, actual.context, actual.origin_stage) == (
                    self.lane.parent_branch, self.lane.index, self.lane.token, 0,
                    self.lane.state, self.lane.context, self.lane.origin_stage
                    ) and actual.prefetched_q1 is self.cached_q1
        return lane_identity(actual) == lane_identity(self.lane)


class OrdinaryTwoCycleWindow:
    def __init__(self, executor):
        self.executor = executor
        self.pending = []
        self.batch = None
        self.consuming = False
        self.counts = Counter()

    def queue_second(self, lanes, first_batch):
        ex = self.executor
        if self.consuming or self.pending or not getattr(ex, '_ordinary_window_no_holds', False):
            return False
        following = plan_second_wavefront(lanes, ex.schedule.stages,
                                          ex.schedule.step_size, ex.max_new_tokens)
        if following is None:
            self.counts['guard_fallbacks'] += 1
            return False
        active = [lane for lane in following if lane.prefetched_q1 is None]
        endpoints = {row: ex.endpoint_kind[lane.stage + ex.schedule.step_size - 1]
                     for row, lane in enumerate(active)
                     if lane.stage + ex.schedule.step_size - 1 in ex.endpoint_kind}
        if not endpoints or len(following) > ex.schedule.max_rows:
            self.counts['guard_fallbacks'] += 1
            return False
        # Keep call-order staging distinct across both cycles. Ordinary graphs
        # share a stream; their device inputs/scratch are not concurrently used.
        cycle = ex._prepare_cycle(active, begin=False)
        if hasattr(ex.request, 'recurrent_cycle'):
            forward = ex.request.recurrent_cycle(cycle.start_stages, cycle.token_ids,
                cycle.branch_ids, cycle.parent_branch_ids, cycle.state_slots, ex.schedule.step_size)
        else:
            forward = None
            for offset in range(ex.schedule.step_size):
                forward = ex.request.recurrent([stage + offset for stage in cycle.start_stages],
                    cycle.token_ids, cycle.branch_ids, cycle.parent_branch_ids, cycle.state_slots)
        output = ex.request.post(forward, list(endpoints),
            [cycle.end_stages[row] for row in endpoints],
            [cycle.branch_ids[row] for row in endpoints],
            [cycle.parent_branch_ids[row] for row in endpoints], state_slots=cycle.state_slots)
        batch = ex.decisions.queue(output, endpoints, active)
        batch.endpoint_rows = tuple(endpoints)
        first_batch.peer = batch
        self.batch = batch
        self.pending = [PendingOrdinaryRow(lane, endpoints.get(row), row)
                        for row, lane in enumerate(active)] + [
            PendingOrdinaryRow(lane, 'q1', None, lane.prefetched_q1)
            for lane in following if lane.prefetched_q1 is not None]
        ex.metrics['recurrent_rows'] += len(active) * ex.schedule.step_size
        ex.metrics['post_rows'] += len(endpoints)
        self.counts['windows'] += 1
        self.counts['queued_core_rows'] += len(active) * ex.schedule.step_size
        self.counts['queued_post_rows'] += len(endpoints)
        self.counts['readbacks_saved'] += 1
        return True

    def consume(self, lanes):
        if not self.pending:
            return None
        if getattr(self.executor, '_ordinary_window_no_holds', True) is False:
            raise RuntimeError('queued ordinary wavefront unexpectedly became causally held')
        if self.batch.decoded is None:
            raise RuntimeError('second ordinary cycle consumed before combined readback')
        found = {}
        for i, lane in enumerate(lanes):
            entry = next((item for item in self.pending if item.matches(lane)), None)
            if entry is not None:
                found[i] = entry
        # A state/KV row was already advanced; silently recomputing it would
        # duplicate its timeline position. Identity mismatch is a hard error.
        live_branches = {lane.branch for lane in lanes}
        matched_ids = {id(entry) for entry in found.values()}
        if any(entry.cached_q1 is None and entry.lane.branch in live_branches
               and id(entry) not in matched_ids for entry in self.pending):
            raise RuntimeError('ordinary two-cycle live row identity changed')
        self.counts['discarded_rows'] += len(self.pending) - len(found)
        self.pending = []
        if not found:
            self.batch = None
            return None
        ex = self.executor
        results = {}
        for i, entry in found.items():
            lane = lanes[i]
            previous = ex._branch_parents.setdefault(lane.branch, lane.parent_branch)
            if previous != lane.parent_branch:
                raise RuntimeError('ordinary two-cycle parent changed')
            if entry.cached_q1 is not None:
                node = entry.cached_q1
                lane.q1_topk = node.q1_topk
                lane.prefetched_q1 = None
                ex.q1_tree_reused_rows += 1
                record_use = getattr(ex, 'record_tree_cache_use', None)
                if callable(record_use):
                    record_use(lane)
                results[i] = PipelineResult(node.state, node.prediction, proposed=True)
            else:
                choice = None
                # Endpoint rows are stored in original queued order, including
                # branches pruned after first final. Do not compact by survivors.
                if entry.endpoint is not None:
                    original = getattr(self.batch, 'endpoint_rows', ())
                    choice = self.batch.decoded[original.index(entry.row)]
                record_topk = getattr(ex, '_record_endpoint_topk', None)
                if entry.endpoint is not None and callable(record_topk):
                    record_topk(lane, entry.endpoint, choice, descendants=lanes)
                elif entry.endpoint == 'final' and getattr(ex, 'draft_q1_tree_target_logits', False):
                    lane.final_topk = tuple(choice[1:])
                results[i] = ex._make_pipeline_result(lane, lane.state, entry.endpoint, choice, None)
        missing = [i for i in range(len(lanes)) if i not in found]
        self.consuming = True
        try:
            if missing:
                residual = ex._forward_runtime([lanes[i] for i in missing])
                results.update(zip(missing, residual, strict=True))
                self.counts['partial_cycles'] += 1
            else:
                ex._flush_deferred_retention(lanes)
                ex.metrics['pipeline_cycles'] += 1
                self.counts['complete_cycles'] += 1
        finally:
            self.consuming = False
            self.batch = None
        self.counts['reused_rows'] += len(found)
        return [results[i] for i in range(len(lanes))]

    def retain(self, lanes):
        retained = [entry for entry in self.pending if any(entry.matches(lane) for lane in lanes)]
        matched = {id(entry) for entry in retained}
        live = {lane.branch for lane in lanes}
        if any(entry.cached_q1 is None and entry.lane.branch in live
               and id(entry) not in matched for entry in self.pending):
            raise RuntimeError('ordinary two-cycle live identity changed during retention')
        self.counts['discarded_rows'] += len(self.pending) - len(retained)
        self.pending = retained
        if not retained:
            self.batch = None

    def metrics(self):
        names = ('windows', 'guard_fallbacks', 'queued_core_rows', 'queued_post_rows',
                 'readbacks_saved', 'reused_rows', 'discarded_rows', 'partial_cycles', 'complete_cycles')
        return {'raven_ordinary_two_' + name: self.counts[name] for name in names}

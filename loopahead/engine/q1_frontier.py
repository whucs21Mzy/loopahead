"""Read-only, pre-verification counterfactuals aligned to the live q1 miss.

The candidate trees are CPU metadata, never extra target forwards. An edge
recovered in a shadow tree is an opportunity, NOT a measured saved cycle.
Only ordered FINAL commits settle ancestry and actual future-input use.
"""
from collections import Counter
from dataclasses import dataclass, field


class ReadOnlyWitnessMemory:
    """No LRU/counter/receipt updates while replaying the proposal builder."""
    def __init__(self, memory, policy):
        self.memory, self.policy = memory, policy

    def lookup_topk_evidence(self, context, branch_overlay=(), *, current_cycle=None,
                             record_lookup=True):
        baseline = self.memory._lookup_topk_base(context, branch_overlay,
            current_cycle=current_cycle, record_lookup=False, _evidence=True)
        if self.policy == 'baseline':
            return baseline
        return self.memory.context_witness.choose(context, baseline,
            cycle=current_cycle, record=False, mode=self.policy)

    def lookup_topk(self, context, branch_overlay=(), *, current_cycle=None,
                    record_lookup=True):
        result = self.lookup_topk_evidence(context, branch_overlay, current_cycle=current_cycle)
        return result.row, result.source


@dataclass(frozen=True, slots=True)
class FrozenProposalTree:
    tokens: tuple
    parents: tuple
    children: tuple
    draft_rows: tuple
    row_sources: tuple
    graph_width: int
    already_computed: tuple

    @classmethod
    def capture(cls, tree, width, *, context=(), computed=None):
        parents = [None] * tree.node_count
        for path in tree.paths:
            for parent, child in zip(path, path[1:]):
                if parents[child] is not None and parents[child] != parent:
                    raise ValueError('frontier tree has conflicting ancestry')
                parents[child] = parent
        if width < tree.node_count or any(parent is None for parent in parents[1:]):
            raise ValueError('frontier tree width/ancestry mismatch')
        children = [[] for _ in parents]
        contexts = [tuple(context)]
        for node, parent in enumerate(parents[1:], 1):
            if parent >= node:
                raise ValueError('frontier tree is not topologically ordered')
            if any(tree.tokens[child] == tree.tokens[node] for child in children[parent]):
                raise ValueError('frontier tree has duplicate sibling tokens')
            children[parent].append(node)
            contexts.append(contexts[parent] + (tree.tokens[node],))
        return cls(tuple(tree.tokens), tuple(parents), tuple(tuple(c) for c in children),
            tuple(tree.draft_topk) if tree.draft_topk else ((),) * tree.node_count,
            tuple(tree.draft_topk_sources) if tree.draft_topk_sources else (None,) * tree.node_count,
            width, tuple(bool(computed(ctx)) if computed else False for ctx in contexts))

    def child(self, node, token):
        return next((child for child in self.children[node] if self.tokens[child] == token), None)

    def walk(self, tokens):
        if not tokens or self.tokens[0] != tokens[0]:
            raise ValueError('frontier counterfactual root changed')
        result = [0]
        for token in tokens[1:]:
            node = self.child(result[-1], token)
            if node is None:
                break
            result.append(node)
        return tuple(result)


@dataclass
class FrontierCohort:
    ident: int
    branch: int
    index: int
    context: tuple
    cycle: int
    max_accept: int
    budget: int
    tree: FrozenProposalTree
    alternatives: dict
    tokens: tuple = ()
    next_token: int | None = None
    stop: str | None = None
    selected_cycle: int | None = None
    reused: set = field(default_factory=set)


class Q1FrontierLedger:
    POLICIES = ('context', 'mix', 'repair')

    def __init__(self, *, keep_records=True, max_active=256, max_records=4096):
        if min(max_active, max_records) < 1:
            raise ValueError('frontier ledger capacities must be positive')
        self.active, self.counts = {}, Counter()
        self.records = [] if keep_records else None
        self.max_active, self.max_records = max_active, max_records
        self.context_origin = None
        self.committed_context = ()
        self.committed_index = None
        self.gains = {policy: set() for policy in self.POLICIES}
        self.losses = {policy: set() for policy in self.POLICIES}

    def _identity(self, context, index):
        context = tuple(context)
        if not context or index < 1:
            raise ValueError('invalid frontier input identity')
        origin = index - len(context)
        if self.context_origin is not None and self.context_origin != origin:
            raise ValueError('frontier retained-context origin changed')
        self.context_origin = origin
        return context

    def launch(self, lane, tree, alternatives, *, cycle, max_accept, budget):
        context = self._identity(lane.context, lane.index)
        if (tree.tokens[0] != lane.token or context[-1] != lane.token
                or max_accept < 1 or len(tree.tokens) > budget
                or set(alternatives) != set(self.POLICIES)):
            raise ValueError('invalid frontier launch')
        for variant in alternatives.values():
            if variant.tokens[0] != lane.token or len(variant.tokens) > budget:
                raise ValueError('counterfactual exceeds the original root/budget')
        if len(self.active) >= self.max_active:
            raise RuntimeError('frontier ledger active capacity exhausted')
        ident = self.counts['calls']
        self.counts['calls'] += 1
        self.active[ident] = FrontierCohort(ident, lane.branch, lane.index, context,
            cycle, max_accept, budget, tree, dict(alternatives))
        return ident

    def selected(self, ident, tokens, next_token, *, cycle):
        row = self.active[ident]
        if row.tokens or cycle < row.cycle:
            raise ValueError('duplicate or time-reversed frontier selection')
        tokens = tuple(tokens)
        nodes = row.tree.walk(tokens)
        if len(nodes) != len(tokens) or len(tokens) > row.max_accept:
            raise ValueError('frontier selection is not an actual tree path')
        tail = nodes[-1]
        if len(tokens) >= row.max_accept:
            stop = 'accept_limit'
        elif not row.tree.children[tail]:
            stop = 'candidate_leaf'
        elif row.tree.child(tail, next_token) is not None:
            raise ValueError('frontier stopped before an available q1 child')
        else:
            stop = 'q1_miss'
        row.tokens, row.next_token = tokens, int(next_token)
        row.stop, row.selected_cycle = stop, cycle
        self.counts['selected'] += 1
        self.counts['stop_' + stop] += 1
        # Handles a delayed readback whose ancestors have already settled.
        self._advance(row, cycle)

    def cache_used(self, lane):
        owner = getattr(getattr(lane, 'prefetched_q1', None), 'coverage_cohort', None)
        if owner is None:
            self.counts['cache_use_missing_owner'] += 1
            return
        for row in self.active.values():
            offset = lane.index - row.index
            if (owner == (row.branch, row.index) and 0 <= offset < len(row.tokens)
                    and tuple(lane.context) == row.context + row.tokens[1:offset + 1]):
                row.reused.add(offset)

    def committed(self, lane, token, *, cycle):
        context = self._identity(lane.context, lane.index)
        if self.committed_index is not None and (
                lane.index != self.committed_index + 1 or context != self.committed_context):
            raise ValueError('frontier FINAL commits are not ordered full-prefix inputs')
        self.committed_context = context + (int(token),)
        self.committed_index = lane.index
        for row in tuple(self.active.values()):
            if row.tokens:
                self._advance(row, cycle)

    def _advance(self, row, cycle, *, closing=False):
        if not row.tokens:
            if closing:
                self._finish(row, 'unselected', 0, cycle)
            return
        expected = row.context + row.tokens[1:]
        actual = self.committed_context
        mismatch = next((i for i, (left, right) in enumerate(zip(expected, actual))
                         if left != right), None)
        root_length, length = len(row.context), len(row.tokens)
        if mismatch is not None:
            final_inputs = max(0, min(length, mismatch - root_length + 1))
            self._finish(row, 'ancestor_lost' if mismatch < root_length else 'prefix_rejected',
                         final_inputs, cycle, reject_depth=mismatch - root_length + 1)
            return
        final_inputs = max(0, min(length, len(actual) - root_length))
        if final_inputs < length:
            if closing:
                self._finish(row, 'censored_prefix', final_inputs, cycle)
            return
        bonus = actual[root_length + length - 1]
        if row.stop != 'q1_miss':
            self._finish(row, 'shape_censored', final_inputs, cycle)
        elif bonus != row.next_token:
            self._finish(row, 'bonus_rejected', final_inputs, cycle, reject_depth=length)
        elif len(actual) > root_length + length:
            # The bonus INPUT itself reached FINAL. Just predicting EOS or a
            # length-limited last output token cannot save a future q1 input.
            self._finish(row, 'live_frontier', final_inputs, cycle)
        elif closing:
            self._finish(row, 'censored_frontier', final_inputs, cycle)

    def _finish(self, row, outcome, final_inputs, cycle, *, reject_depth=None):
        length = len(row.tokens)
        tail = row.tree.walk(row.tokens)[-1] if row.tokens else None
        original_row = row.tree.draft_rows[tail] if tail is not None else ()
        self.counts['finished'] += 1
        self.counts['outcome_' + outcome] += 1
        if row.stop == 'q1_miss':
            self.counts['q1_miss_' + outcome] += 1
        if outcome == 'live_frontier':
            self.counts['live_depth_' + str(length)] += 1
            self.counts['baseline_live_row_top3_hit'] += row.next_token in original_row[:3]
            self.counts['baseline_live_row_topk_hit'] += row.next_token in original_row
        cached_final = {offset for offset in row.reused if 0 < offset < final_inputs}
        self.counts['cached_final_nonroot_inputs'] += len(cached_final)
        reports = {}
        for policy, tree in row.alternatives.items():
            nodes = tree.walk(row.tokens) if row.tokens else ()
            kept = len(nodes)
            lost = sorted(offset for offset in cached_final if offset >= kept)
            self.losses[policy].update(row.index + offset for offset in lost)
            self.counts[policy + '_lost_cached_final_inputs'] += len(lost)
            self.counts[policy + '_cuts_final_prefix'] += bool(lost)
            intact = kept == length and bool(length)
            child = tree.child(nodes[-1], row.next_token) if intact else None
            candidate_row = tree.draft_rows[nodes[-1]] if intact else ()
            cached_rank = (candidate_row.index(row.next_token) + 1
                           if row.next_token in candidate_row else 0) if candidate_row else None
            allocated = intact and child is not None and length < row.max_accept
            same_width = tree.graph_width <= row.tree.graph_width
            already = child is not None and tree.already_computed[child]
            eligible = outcome == 'live_frontier' and allocated and same_width and not already
            if row.stop == 'q1_miss':
                self.counts[policy + '_raw_allocated_miss_edge'] += allocated
            if outcome == 'live_frontier':
                prefix = policy + '_live_'
                self.counts[prefix + 'frontiers'] += 1
                self.counts[prefix + 'prefix_cut'] += not intact
                self.counts[prefix + 'row_top3_hit'] += cached_rank is not None and 0 < cached_rank <= 3
                self.counts[prefix + 'row_topk_hit'] += cached_rank is not None and cached_rank > 0
                self.counts[prefix + 'allocated'] += allocated
                self.counts[prefix + 'needs_wider_graph'] += allocated and not same_width
                self.counts[prefix + 'already_computed'] += allocated and already
                self.counts[prefix + 'eligible_opportunity'] += eligible
                if eligible:
                    self.gains[policy].add(row.index + length)
            reports[policy] = dict(kept_known_inputs=kept, cuts_final_prefix=bool(lost),
                lost_cached_final_offsets=lost, frontier_parent_present=intact,
                frontier_token_in_row_rank=cached_rank, frontier_draft_row=list(candidate_row),
                frontier_row_source=tree.row_sources[nodes[-1]] if intact else None,
                frontier_child_allocated=allocated, graph_width=tree.graph_width,
                fits_original_graph=same_width, already_computed_at_launch=bool(already),
                tokens=list(tree.tokens), parents=list(tree.parents),
                eligible_opportunity=eligible)
        if self.records is not None:
            if len(self.records) < self.max_records:
                self.records.append(dict(cohort_id=row.ident, branch=row.branch,
                    root_input_index=row.index, root_context=list(row.context),
                    launch_cycle=row.cycle, selected_cycle=row.selected_cycle, settled_cycle=cycle,
                    node_budget=row.budget, graph_width=row.tree.graph_width,
                    max_accept=row.max_accept, path_tokens=list(row.tokens), next_token=row.next_token,
                    stop_reason=row.stop, outcome=outcome, first_final_reject_depth=reject_depth,
                    final_inputs=final_inputs, final_cached_nonroot_offsets=sorted(cached_final),
                    frontier_depth=length if row.stop == 'q1_miss' else None,
                    frontier_input_index=row.index + length if row.stop == 'q1_miss' else None,
                    baseline_frontier_row=list(original_row),
                    baseline_frontier_source=row.tree.row_sources[tail] if tail is not None else None,
                    baseline_tokens=list(row.tree.tokens), baseline_parents=list(row.tree.parents),
                    variants=reports))
            else:
                self.counts['records_dropped'] += 1
        del self.active[row.ident]

    def close(self, *, cycle):
        for row in tuple(self.active.values()):
            self._advance(row, cycle, closing=True)

    def metrics(self):
        values = dict(self.counts, pending=len(self.active))
        for policy in self.POLICIES:
            values[policy + '_unique_opportunity_inputs'] = len(self.gains[policy])
            values[policy + '_unique_at_risk_final_inputs'] = len(self.losses[policy])
        result = {'q1_tree_coverage_frontier_' + key: value for key, value in values.items()}
        if self.records is not None:
            result['q1_tree_coverage_frontier_records'] = self.records
        return result

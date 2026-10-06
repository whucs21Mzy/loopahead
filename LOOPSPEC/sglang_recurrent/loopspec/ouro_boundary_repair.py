"""Bounded own-context repair inputs at the authoritative Ouro frontier.

This is a proposal scheduler, not a verifier. A root must match the complete
committed generation prefix in this request. Its optional one-input tail is
an actual q1 readout of an independently advanced repair head. Both run in
ordinary causal batches; only ordered parent FINAL can activate/commit them.
No independent forward, speculative KV publication or q2 conflict parking.
"""
from sglang_recurrent.loopspec.ordinary_repair import OrdinaryRepairPolicy
from sglang_recurrent.loopspec.ordinary_rejection import q1_suffix_cost


class OuroBoundaryRepairPolicy(OrdinaryRepairPolicy):
    def __init__(self, *, stages, step_size, second_loop, mode='heads', min_gain=.0125,
                 scope='frontier'):
        if mode not in ('audit', 'heads', 'tails'):
            raise ValueError('Ouro boundary repair must be audit/heads/tails')
        if scope not in ('frontier', 'costly'):
            raise ValueError('Ouro boundary repair scope must be frontier/costly')
        self.scope = scope
        self.boundary_mode = mode
        tails = mode in ('audit', 'tails')
        super().__init__(step_size=step_size, stages=stages, second_loop=second_loop,
            mode='top2_critical', span=2 if tails else 1,
            max_leaves=2 if tails else 1, min_gain=min_gain,
            continuation='keep', early_successors='off')
        self.frontier_index = None
        self.frontier_context = ()
        self._source_offers, self._source_receipts = {}, {}

    def bind_frontier(self, index, context):
        context = tuple(map(int, context))
        if index < 1 or len(context) < index:
            raise ValueError('Ouro repair frontier needs complete committed generation inputs')
        if self.frontier_index is not None:
            if index < self.frontier_index:
                raise RuntimeError('Ouro repair frontier cannot move backwards')
            if (index == self.frontier_index and context != self.frontier_context
                    or index > self.frontier_index and context[:len(self.frontier_context)] != self.frontier_context):
                raise RuntimeError('Ouro repair frontier changed its authoritative prefix')
        self.frontier_index, self.frontier_context = index, context

    def _frontier_kind(self, lane, rows):
        if (lane.state is None or lane.first_token is None
                or lane.stage < self.step or lane.stage >= self.critical.stages
                or lane.stage % self.step or not lane.context or lane.context[-1] != lane.token):
            return None
        if (not lane.q1_repair_dormant and lane.index == self.frontier_index
                and tuple(lane.context) == self.frontier_context):
            return 'tree_tail' if lane.q1_continuation_inputs >= 2 else 'frontier'
        if self.boundary_mode == 'heads' or not lane.q1_repair_dormant:
            return None
        if (lane.q1_repair_depth != 0 or self.receipts.get(lane.branch) != (
                lane.index, lane.token, lane.context)):
            return None
        owner = next((row for row in rows if row.branch == lane.parent_branch), None)
        if (owner is None or owner.index != self.frontier_index
                or tuple(owner.context) != self.frontier_context
                or lane.index != owner.index+1
                or lane.context != owner.context+(lane.token,)
                or owner.first_token is None or lane.token == owner.first_token
                or lane.token not in owner.q1_topk[:2]):
            return None
        return 'own_q1_tail'

    def candidates(self, rows, committed):
        if self.frontier_index != committed:
            raise RuntimeError('Ouro repair admission needs this cycle\'s authoritative frontier')
        eligible = []
        # Estimate against ALL rows, not just eligible roots: a live exact
        # successor or required ancestor may be outside the admission set.
        for row in rows:
            kind = self._frontier_kind(row, rows)
            if kind is None:
                self.counts['boundary_scope_skips'] += 1
                continue
            if self.scope == 'costly' and kind == 'frontier':
                length, work = q1_suffix_cost(row, rows, self.critical.stages)
                if length < 2 or work < 2*self.step:
                    self.counts['boundary_low_loss_skips'] += 1
                    continue
            eligible.append(row)
        # Scope BEFORE estimating, but keep the entire live set as dependency
        # evidence. This avoids auditing every non-consumer on the hot path.
        selected = super()._critical_candidates(rows, committed, admission_rows=eligible)
        for row in selected:
            kind = self._frontier_kind(row, rows)
            self.counts['boundary_' + kind + '_candidates'] += 1
        return selected

    def offer(self, parent, rows):
        kind = self._frontier_kind(parent, rows)
        if kind is None:
            raise RuntimeError('Ouro repair proposal left its complete-context frontier')
        if self.boundary_mode == 'audit':
            self.counts['boundary_audit_offers'] += 1
            return None
        token = super().offer(parent, rows)
        if token is not None:
            self.counts['boundary_' + kind + '_offers'] += 1
            self._source_offers[parent.branch] = kind
        return token

    def born(self, lane):
        super().born(lane)
        kind = self._source_offers.pop(lane.parent_branch, None)
        if kind is not None:
            self._source_receipts[lane.branch] = (kind, lane.index, lane.token, tuple(lane.context))
            self.counts['boundary_' + kind + '_births'] += 1

    def committed(self, lane, token=None, *, cycle=None):
        source = self._source_receipts.pop(lane.branch, None)
        if source is not None:
            kind, index, input_token, context = source
            if (index, input_token, context) != (lane.index, lane.token, tuple(lane.context)):
                raise RuntimeError('Ouro boundary source changed its full input before FINAL')
            self.counts['boundary_' + kind + '_final_used'] += 1
        super().committed(lane, token, cycle=cycle)

    def retain(self, rows):
        super().retain(rows)
        alive = {row.branch for row in rows}
        for branch in tuple(self._source_receipts):
            if branch not in alive:
                kind, *_ = self._source_receipts.pop(branch)
                self.counts['boundary_' + kind + '_pruned'] += 1
        for branch in tuple(self._source_offers):
            if branch not in alive:
                del self._source_offers[branch]
        if not rows:
            self.frontier_index, self.frontier_context = None, ()

    def metrics(self):
        return {**super().metrics(),
            'ordinary_repair_boundary_mode': ('audit', 'heads', 'tails').index(self.boundary_mode),
            'ordinary_repair_boundary_source_unsettled': len(self._source_receipts),
            'ordinary_repair_boundary_frontier_active': self.frontier_index is not None}

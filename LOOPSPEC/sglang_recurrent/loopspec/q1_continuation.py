"""A bounded native-q1 continuation prefix, never final-token authority.

Every appended input has actually completed q1 under this whole prefix. Only
its native prediction unlocks the next input. This CPU receipt neither owns
hidden/KV nor changes the live ordinary owner's stage or logical cursors.
"""
from collections import Counter
from dataclasses import dataclass, replace


def continuation_main_budget(total, steps, graph_width):
    """Cap REAL captured rows across main + singleton tails, not just nodes."""
    if total < 1 or steps not in (0, 1, 2):
        raise ValueError('native continuation requires a positive budget and 0/1/2 steps')
    if not steps:
        return total
    for budget in range(total - steps, 0, -1):
        if graph_width(budget) + steps <= total:
            return budget
    raise ValueError('captured rows cannot fit main tree plus native tail reservation')


@dataclass(frozen=True, slots=True)
class Q1ContinuationPrefix:
    root_context: tuple[int, ...]
    root_index: int
    tokens: tuple[int, ...]
    next_token: int
    role_kv_slots: tuple

    @property
    def path(self):
        # Existing tail launch consumes only path + per-role ownership, never
        # guesses hidden state for an unseen input or rewinds an ordinary lane.
        return self

    @property
    def next_context(self):
        return self.root_context + self.tokens[1:] + (self.next_token,)

    @classmethod
    def from_verified(cls, root, verified):
        tokens = tuple(verified.path.tokens)
        if not tokens or not root.context or tokens[0] != root.token or root.context[-1] != root.token:
            raise ValueError('native continuation root identity/context mismatch')
        roles = tuple(verified.role_kv_slots)
        cls._validate_roles(tokens, roles)
        return cls(tuple(root.context), root.index, tokens, int(verified.path.next_token), roles)

    @staticmethod
    def _validate_roles(tokens, roles):
        if len(tokens) != len(roles) or not roles or not roles[0]:
            raise ValueError('native continuation lacks computed per-input role KV')
        keys = tuple((role, stage) for role, stage, _ in roles[0])
        if len(set(keys)) != len(keys) or any(
                tuple((role, stage) for role, stage, _ in row) != keys for row in roles):
            raise ValueError('native continuation role intervals disagree')
        slots = [slot for row in roles for _, _, slot in row]
        if len(set(slots)) != len(slots):
            raise ValueError('native continuation physical role slots alias')

    def append(self, verified):
        # Unlike an automaton chain, this one new input is exactly the actual
        # native q1 edge from the preceding completed input. top-k tie order
        # is irrelevant. Its own prediction has just been computed, too.
        if tuple(verified.path.tokens) != (self.next_token,):
            raise ValueError('native continuation did not compute its actual next input')
        roles = self.role_kv_slots + tuple(verified.role_kv_slots)
        tokens = self.tokens + tuple(verified.path.tokens)
        self._validate_roles(tokens, roles)
        return replace(self, tokens=tokens, next_token=int(verified.path.next_token), role_kv_slots=roles)


class NativeQ1WavefrontAudit:
    """CPU receipts for real cached inputs, not q1-only final authority.

    Register at ordinary cache consumption, then inspect only already-live
    lane metadata. No hidden/KV reads, events, or extra model work. A native
    input may lose its branch normally, but must never silently rewind K
    completed iterations or replace its owned state before final consumption.
    """

    def __init__(self, S, K):
        if not 0 < K <= S or S % K:
            raise ValueError('native wavefront requires complete K-step cycles')
        self.S, self.K = S, K
        self.live, self.counts = {}, Counter()

    def born(self, lane, cached):
        if (lane.branch in self.live or cached.token != lane.token
                or lane.state != cached.state or lane.stage not in (0, self.K)):
            raise RuntimeError('native q1 birth changed input/state/progress')
        if not lane.context or lane.context[-1] != lane.token:
            raise RuntimeError('native q1 birth lacks its full input context')
        self.live[lane.branch] = dict(index=lane.index, context=tuple(lane.context),
            state=cached.state, stage=self.K, observed=False)
        self.counts['births'] += 1

    def _validate(self, lane, receipt):
        if (lane.index != receipt['index'] or tuple(lane.context) != receipt['context']
                or lane.state != receipt['state'] or lane.stage < receipt['stage']
                or lane.stage > self.S or lane.stage % self.K):
            raise RuntimeError('native q1 ordinary wavefront identity/progress regressed')

    def observe(self, lanes):
        by_branch = {lane.branch: lane for lane in lanes}
        for lane in lanes:
            receipt = self.live.get(lane.branch)
            if receipt is None:
                continue
            self._validate(lane, receipt)
            if not receipt['observed']:
                self.counts['first_remaining_rows'] += 1
                parent = by_branch.get(lane.parent_branch)
                self.counts['first_remaining_aligned'] += bool(parent is not None
                    and parent.stage == lane.stage and parent.index + 1 == lane.index
                    and tuple(parent.context) == tuple(lane.context[:-1]))
            receipt.update(stage=lane.stage, observed=True)
            self.counts['ordinary_row_cycles'] += 1

    def committed(self, lane):
        receipt = self.live.get(lane.branch)
        if receipt is None:
            return
        self._validate(lane, receipt)
        # pipeline.py keeps the input lane at the start of its last cycle;
        # the actual ordinary result supplies the completed final readout.
        if lane.stage + self.K != self.S or not receipt['observed']:
            raise RuntimeError('native q1 final consumed without full ordinary verification')
        del self.live[lane.branch]
        self.counts['final_used'] += 1

    def retain(self, lanes):
        branches = {lane.branch for lane in lanes}
        removed = set(self.live) - branches
        for branch in removed:
            del self.live[branch]
        self.counts['pruned_or_stopped'] += len(removed)

    def metrics(self):
        if self.counts['births'] != self.counts['final_used'] + self.counts['pruned_or_stopped'] + len(self.live):
            raise RuntimeError('native q1 wavefront receipts do not conserve')
        return {'q1_tree_coverage_native_wavefront_' + key: value for key, value in
            {**self.counts, 'pending': len(self.live)}.items()}

"""Exact-context repair frontiers, not a prediction of future FINAL tokens.

Only existing q1 readouts mark tree roots/tails. Scheduling may prioritise
these inputs, or preserve an already phase-aligned computed alternative past
q2. Every role still executes normally and ordered FINAL remains authority.
"""
from collections import Counter, OrderedDict


class RepairBoundary:
    def __init__(self, mode, *, maximum=256, q2_support=0):
        if mode not in ('frontier', 'aligned', 'both') or maximum < 1:
            raise ValueError('repair boundary requires frontier/aligned/both and positive capacity')
        self.mode, self.maximum = mode, maximum
        if q2_support not in (0,2,4):
            raise ValueError('boundary q2 support must be 0/2/4')
        self.q2_support=q2_support
        self.rows, self.preserved, self.counts = OrderedDict(), {}, Counter()

    def observe_tree(self, root, path):
        tokens = tuple(path.tokens)
        if not tokens or tokens[0] != root.token or root.context[-1] != root.token:
            raise ValueError('repair boundary tree input mismatch')
        for offset in dict.fromkeys((0, len(tokens) - 1)):
            context = tuple(root.context) + tokens[1:offset + 1]
            roles = {'root'} if offset == 0 else set()
            if offset == len(tokens) - 1:
                roles.add('tail')
            previous = self.rows.get(context)
            if previous is not None and previous[0] != root.index + offset:
                raise ValueError('repair boundary absolute input identity changed')
            if previous is not None:
                roles.update(previous[1])
            self.rows[context] = (root.index + offset, frozenset(roles))
            self.rows.move_to_end(context)
            self.counts['published'] += 1
        while len(self.rows) > self.maximum:
            self.rows.popitem(last=False)
            self.counts['evicted'] += 1

    def roles(self, parent):
        row = self.rows.get(tuple(parent.context))
        if row is not None and row[0] != parent.index:
            raise RuntimeError('repair boundary full input changed')
        return frozenset() if row is None else row[1]

    def eligible(self, parent, *, continuation, committed):
        # The next canonical input is independently useful even if its q1
        # came from a normal graph, not a tree. Other speculative inputs earn
        # a slot only at an observed root/tail or as a bounded real-readout tail.
        if self.mode == 'aligned':
            return True
        return continuation or parent.index == committed or bool(self.roles(parent))

    def aligned_ancestor(self, lane, rows, *, step):
        """Real own-q1 descendants of a retained computed head, not ID guesses."""
        by_branch = {row.branch: row for row in rows}
        current, seen = lane, set()
        while current is not None:
            if current.branch in seen:
                raise RuntimeError('aligned tail ancestry cycle')
            seen.add(current.branch)
            if (current.q1_repair_parked or current.stage < step
                    or current.first_token is None or current.state is None):
                return False
            identity = self.preserved.get(current.branch)
            if identity is not None:
                if identity != (current.index, current.token, tuple(current.context)):
                    raise RuntimeError('aligned tail ancestor full input changed')
                return bool(current.q1_repair_computed_causal)
            owner = by_branch.get(current.parent_branch)
            if owner is None or (current.index != owner.index + 1
                    or current.context != owner.context + (current.token,)):
                return False
            current = owner
        return False

    def keep_aligned(self, parent, child, *, stages, completed_stage=None):
        if self.mode == 'frontier' or not self.roles(parent):
            return False
        self.counts['aligned_considered'] += 1
        if self.q2_support:
            row=tuple(parent.q2_topk)
            if child.token not in row[:self.q2_support]:
                self.counts['q2_support_skipped'] += 1
                self.counts['q2_support_missing'] += not row
                return False
            self.counts['q2_supported'] += 1
        # This flag is set only after the existing per-role, full-context KV
        # transfer has succeeded. A ranked token ID is insufficient evidence.
        progress = child.stage if completed_stage is None else completed_stage
        if (not child.q1_repair_computed_causal or child.state is None
                or child.first_token is None or not parent.stage <= progress <= stages
                or child.token not in parent.q1_topk[:2]
                or child.parent_branch != parent.branch or child.index != parent.index + 1
                or child.context != parent.context + (child.token,)):
            self.counts['aligned_unready'] += 1
            return False
        identity = child.index, child.token, tuple(child.context)
        is_new = child.branch not in self.preserved
        previous = self.preserved.setdefault(child.branch, identity)
        if previous != identity:
            raise RuntimeError('preserved boundary repair changed input')
        self.counts['aligned_preserved'] += is_new
        return True

    def committed(self, lane, token):
        if self.roles(lane):
            self.counts['canonical_positions'] += 1
            mismatch = lane.first_token is not None and lane.first_token != token
            self.counts['canonical_rejections'] += mismatch
            self.counts['canonical_top2_hits'] += mismatch and token in lane.q1_topk[:2]
        receipt = self.preserved.pop(lane.branch, None)
        if receipt is not None:
            if receipt != (lane.index, lane.token, tuple(lane.context)):
                raise RuntimeError('preserved boundary repair changed before FINAL')
            self.counts['aligned_final_used'] += 1
        committed = tuple(lane.context) + (int(token),)
        stale = [ctx for ctx in self.rows if len(ctx) < len(committed)
                 or ctx[:len(committed)] != committed]
        for ctx in stale:
            del self.rows[ctx]
        self.counts['pruned'] += len(stale)

    def retain(self, rows):
        alive = {row.branch for row in rows}
        for branch in tuple(self.preserved):
            if branch not in alive:
                del self.preserved[branch]
                self.counts['aligned_pruned'] += 1
        if not rows:
            self.rows.clear()

    def metrics(self):
        names = ('published', 'evicted', 'pruned', 'frontier_skipped', 'frontier_candidates',
                 'canonical_positions', 'canonical_rejections', 'canonical_top2_hits',
                 'aligned_considered', 'aligned_unready', 'aligned_preserved',
                 'aligned_final_used', 'aligned_pruned')
        names += ('q2_supported','q2_support_skipped','q2_support_missing')
        return {**{'ordinary_repair_boundary_' + key: self.counts[key] for key in names},
                'ordinary_repair_boundary_pending': len(self.rows),
                'ordinary_repair_boundary_unsettled': len(self.preserved)}

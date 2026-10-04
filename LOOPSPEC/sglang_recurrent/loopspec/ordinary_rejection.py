"""Logical block rejection costs; no tensor access or speculative authority.

Stage sums count already-computed row iterations, not GPU time. Ordered
FINAL selection is the only place an actual rejection/lost suffix is charged.
"""
from collections import Counter


def q1_suffix_cost(parent, rows, stages):
    """Longest live own-q1 chain that a correction at this position would cut."""
    by_parent = {}
    for row in rows:
        if not row.q1_repair_dormant:
            by_parent.setdefault(row.parent_branch, []).append(row)
    stack = [(parent, 0, 0, frozenset((parent.branch,)))]
    best = (0, 0)
    while stack:
        owner, length, work, seen = stack.pop()
        best = max(best, (length, work))
        if owner.first_token is None:
            continue
        for row in by_parent.get(owner.branch, ()):
            if (row.branch not in seen and row.index == owner.index + 1
                    and row.token == owner.first_token
                    and row.context == owner.context + (row.token,)):
                stack.append((row, length + 1, work + min(stages, row.stage),
                              seen | {row.branch}))
    return best


class RejectionAccounting:
    def __init__(self, stages):
        self.stages = stages
        self.counts = Counter()
        self.pending = {}

    def committed(self, lane, cycle):
        old = self.pending.pop(lane.branch, None)
        if old is None:
            return
        index, context, start, rejection = old
        if (index, context) != (lane.index, lane.context):
            raise RuntimeError('rejection continuation full input changed')
        if cycle is not None:
            if cycle < start:
                raise RuntimeError('rejection continuation cycle went backwards')
            self.counts['selected_wait_cycles'] += cycle - start
            self.counts['rejected_selected_wait_cycles'] += rejection * (cycle - start)
        self.counts['selected_finalized'] += 1
        self.counts['rejected_selected_finalized'] += rejection

    def selected(self, parent, selected, rows, *, final_ready, cycle):
        if (selected.index != parent.index + 1
                or selected.context != parent.context + (selected.token,)):
            raise RuntimeError('rejection selection full prefix mismatch')
        rejection = parent.first_token is not None and parent.first_token != selected.token
        c = self.counts
        c['selected_events'] += 1
        c['q1_rejection_events'] += rejection
        stage = self.stages if selected.branch in final_ready else selected.stage
        c['selected_stage_' + str(stage)] += 1
        if rejection:
            c['rejected_selected_stage_' + str(stage)] += 1
        self.pending[selected.branch] = (selected.index, selected.context, cycle, rejection)
        if not rejection:
            return
        # Ancestor closure, not token/index equality: cousins can share IDs
        # while their upstream full-prefix role KV is different.
        by_branch = {row.branch: row for row in rows}
        def descends(row, branch):
            seen = set()
            while row is not None:
                if row.branch == branch:
                    return True
                if row.branch in seen:
                    raise RuntimeError('cyclic rejection ancestry')
                seen.add(row.branch)
                row = by_branch.get(row.parent_branch)
            return False
        discarded = [row for row in rows if descends(row, parent.branch)
                     and not descends(row, selected.branch)]
        # parent has already finalized and is not a discarded successor.
        discarded = [row for row in discarded if row.branch != parent.branch]
        ordinary = [row for row in discarded if not row.q1_repair_dormant]
        c['discarded_rows'] += len(discarded)
        c['discarded_ordinary_rows'] += len(ordinary)
        c['discarded_repair_rows'] += len(discarded) - len(ordinary)
        c['discarded_row_iterations'] += sum(self.stages if row.branch in final_ready
            else min(self.stages, row.stage) for row in discarded)
        c['discarded_final_ready_rows'] += sum(row.branch in final_ready for row in discarded)
        c['multirow_rejections'] += len(ordinary) >= 2
        length, work = q1_suffix_cost(parent, rows, self.stages)
        c['rejected_q1_suffix_rows'] += length
        c['rejected_q1_suffix_row_iterations'] += work

    def retain(self, rows):
        alive = {row.branch for row in rows}
        for branch in tuple(self.pending):
            if branch not in alive:
                del self.pending[branch]
                self.counts['selected_censored'] += 1

    def metrics(self):
        required = ('selected_events', 'q1_rejection_events', 'selected_finalized',
            'selected_censored', 'selected_wait_cycles', 'rejected_selected_wait_cycles',
            'rejected_selected_finalized', 'discarded_rows', 'discarded_ordinary_rows',
            'discarded_repair_rows', 'discarded_row_iterations', 'discarded_final_ready_rows',
            'multirow_rejections', 'rejected_q1_suffix_rows', 'rejected_q1_suffix_row_iterations')
        return {**{'ordinary_repair_rejection_' + k: v
            for k, v in {**dict.fromkeys(required, 0), **self.counts}.items()},
            'ordinary_repair_rejection_unsettled': len(self.pending)}

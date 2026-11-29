"""Exact-prefix lifecycle for q2-selected repair inputs and their readouts.

q2 selection only admits speculative work; ordered FINAL remains authority.
Receipts carry no tensors/slots and never reset a live stage or hidden state.
"""
from collections import Counter


class RepairWavefront:
    def __init__(self, mode):
        if mode not in ('keep', 'cached'):
            raise ValueError('repair continuation must be off/keep/cached')
        self.mode, self.rows, self.counts = mode, {}, Counter()

    @staticmethod
    def identity(lane):
        return lane.index, lane.token, tuple(lane.context)

    def contains(self, lane):
        identity = self.rows.get(lane.branch)
        if identity is not None and identity != self.identity(lane):
            raise RuntimeError('repair wavefront full input changed')
        return identity is not None

    def selected(self, parent, child, *, kind):
        if (child.parent_branch != parent.branch or child.index != parent.index + 1
                or child.context != parent.context + (child.token,)):
            raise RuntimeError('repair wavefront selection prefix changed')
        if kind in ('q2', 'final'):
            if self.contains(child):
                return
            self.rows[child.branch] = self.identity(child)
            self.counts[kind + '_roots'] += 1
        elif self.contains(parent):
            self.follow(parent, child)

    def follow(self, parent, child):
        if not self.contains(parent):
            return
        if (child.parent_branch != parent.branch or child.index != parent.index + 1
                or child.context != parent.context + (child.token,)
                or child.token not in (parent.first_token, parent.second_token)):
            raise RuntimeError('repair wavefront successor lacks a real own-context readout')
        if child.branch not in self.rows:
            self.rows[child.branch] = self.identity(child)
            self.counts['followed_rows'] += 1
            self.counts['followed_stage_' + str(child.stage)] += 1
        else:
            self.contains(child)

    def committed(self, lane):
        if self.contains(lane):
            del self.rows[lane.branch]
            self.counts['final_used'] += 1

    def retain(self, rows):
        alive = {r.branch for r in rows}
        for branch in tuple(self.rows):
            if branch not in alive:
                del self.rows[branch]
                self.counts['pruned_or_censored'] += 1

    def metrics(self):
        required = ('q2_roots', 'final_roots', 'followed_rows', 'final_used',
            'pruned_or_censored', 'restore_pending_rows', 'restore_existing_rows',
            'restore_cold_rows', 'cached_grafts', 'cached_progress_preserved',
            'cached_multi_root_batches', 'cached_repair_rows', 'cached_other_rows',
            'cached_budget_deferrals')
        return {**{'ordinary_repair_wavefront_' + k: v for k,v in
            {**dict.fromkeys(required, 0), **self.counts}.items()},
            'ordinary_repair_wavefront_unsettled': len(self.rows)}

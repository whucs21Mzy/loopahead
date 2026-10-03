"""Bounded catch-up of an existing q1 cohort using ordinary core graphs.

Plans contain real missing iterations, never private states or final receipts.
Do not cross a readout: the enclosing ordinary batch handles q2/final normally.
"""
from collections import Counter
import json
from pathlib import Path
from uuid import uuid4


class CommittedWaitAudit:
    """Only ordered, final-authorized roots; speculative finals never count.

    The no-patch wait is a schedule estimate, NOT an observed counterfactual.
    Use matched A/B total cycles/TPS to validate any global benefit.
    """
    def __init__(self, stages, step_size, directory=None):
        self.stages, self.step = stages, step_size
        self.directory, self.saved = directory, False
        self.counts, self.samples, self.root = Counter(), [], None
        self.pending = {}

    def selected(self, lane, cycle, final_ready=False):
        prior = self.pending.pop(lane.branch, None)
        steps = prior[1] if prior is not None and prior[0] == (lane.index, lane.token, lane.context) else 0
        self.root = dict(branch=lane.branch, index=lane.index, token=lane.token,
                         context=lane.context, start_cycle=cycle, start_stage=lane.stage,
                         estimated_wait=(0 if final_ready else (self.stages-lane.stage+self.step-1)//self.step)+steps//self.step,
                         patch_steps=steps)

    def patched(self, rows, steps):
        for row in rows:
            if self.root is not None and row.branch == self.root['branch'] and row.context == self.root['context']:
                self.root['patch_steps'] += steps
                continue
            identity = row.index, row.token, row.context
            old = self.pending.get(row.branch)
            self.pending[row.branch] = (identity, steps + (old[1] if old is not None and old[0] == identity else 0))

    def committed(self, lane, cycle, core_replays=None):
        root = self.root
        if root is None or (lane.branch, lane.index, lane.token, lane.context) != (
                root['branch'], root['index'], root['token'], root['context']):
            return
        wait = cycle - root['start_cycle']
        prefix = lane.index+1  # index is the predicted output's zero-based ID.
        if prefix in (64,128,256,512):
            self.counts[f'prefix{prefix}_cycle'] = cycle
            if core_replays is not None:
                self.counts[f'prefix{prefix}_core_replays'] = core_replays
        self.counts['roots'] += 1
        self.counts['wait_cycles'] += wait
        self.counts['estimated_wait_cycles'] += root['estimated_wait']
        if root['patch_steps']:
            self.counts['patched_roots'] += 1
            self.counts['patched_wait_cycles'] += wait
            self.counts['patched_estimated_wait_cycles'] += root['estimated_wait']
            self.counts['patched_core_steps'] += root['patch_steps']
        if len(self.samples) < 256:
            self.samples.append({**root, 'final_cycle': cycle, 'actual_wait': wait})
        self.root = None

    def metrics(self):
        if self.directory and not self.saved:
            directory = Path(self.directory)
            directory.mkdir(parents=True, exist_ok=True)
            (directory / (uuid4().hex+'.json')).write_text(json.dumps({
                'stages': self.stages, 'step_size': self.step,
                'counts': dict(self.counts), 'samples': self.samples}, indent=2)+'\n')
            self.saved = True
        keys = (
            'roots', 'wait_cycles', 'estimated_wait_cycles', 'patched_roots',
            'patched_wait_cycles', 'patched_estimated_wait_cycles', 'patched_core_steps')
        keys += tuple(f'prefix{prefix}_{kind}' for prefix in (64,128,256,512)
                      for kind in ('cycle','core_replays'))
        return {'raven_ordinary_wait_'+key: self.counts[key] for key in keys}

def ordinary_patch_plan(lanes, *, stages, step_size, proposal_stage, endpoints,
                        batches, maximum_rows, window, policy='final', committed_parent=None):
    if min(step_size, maximum_rows, window) < 1 or batches < 0:
        raise ValueError('invalid ordinary patch budget')
    if policy not in ('bounded', 'final', 'frontier', 'wide', 'critical', 'window'):
        raise ValueError('invalid ordinary patch policy')
    by_branch = {row.branch: row for row in lanes}
    progress = {row.branch: row.stage for row in lanes}
    if len(by_branch) != len(lanes):
        raise ValueError('duplicate ordinary patch branch')
    result = []
    final_start = stages - step_size

    def parent_progress(row):
        parent = by_branch.get(row.parent_branch)
        if parent is not None:
            if (parent.state is None or parent.first_token != row.token
                    or row.index != parent.index + 1
                    or row.context != parent.context + (row.token,)):
                return None
            return progress[parent.branch]
        if policy in ('frontier', 'wide') and committed_parent is not None:
            branch, index, token, context = committed_parent
            if (row.parent_branch == branch and row.index == index
                    and row.token == token and row.context == context):
                # Actual final authorization, not a guessed q1 parent. Only
                # metadata: its real role-KV must pass the execution gate.
                return stages
        return None

    def eligible(row):
        stage = progress[row.branch]
        parent_stage = parent_progress(row)
        return (parent_stage is not None and row.state is not None
                and row.origin_stage == proposal_stage and stage > proposal_stage
                and not row.pending_q1_tree_max_accept and row.prefetched_q1 is None
                and parent_stage >= final_start - window * step_size
                and stage + step_size <= parent_stage
                and stage + step_size <= final_start
                and not any(stage <= point < stage + step_size for point in endpoints))

    def cohort(head):
        stage = progress[head.branch]
        selected = [head]
        for parent in selected:
            children = [row for row in lanes if progress[row.branch] == stage
                        and row.parent_branch == parent.branch
                        and row.state is not None and row.prefetched_q1 is None
                        and not row.pending_q1_tree_max_accept
                        and row.origin_stage == proposal_stage
                        and row.index == parent.index + 1 and parent.first_token == row.token
                        and row.context == parent.context + (row.token,)]
            if len(children) != 1 or len(selected) >= maximum_rows:
                break
            selected.append(children[0])
        return tuple(selected)

    if policy == 'window':
        # Anchor in a real final receipt, then follow ONLY exact q1 ancestry.
        # The lowest-progress cohort determines the known prefix deadline;
        # speeding an already-leading root would merely transfer its debt.
        if committed_parent is None or not batches:
            return ()
        roots = [row for row in lanes if (row.parent_branch, row.index, row.token, row.context) == committed_parent]
        if len(roots) != 1:
            return ()
        path = []
        current = roots[0]
        while len(path) < maximum_rows:
            if (current.state is None or current.stage <= proposal_stage
                    or current.prefetched_q1 is not None or current.pending_q1_tree_max_accept):
                break
            path.append(current)
            children = [row for row in lanes if row.parent_branch == current.branch
                        and row.index == current.index+1 and row.token == current.first_token
                        and row.context == current.context+(row.token,)
                        and row.origin_stage == proposal_stage]
            if len(children) != 1:
                break
            current = children[0]
        if not path:
            return ()
        head = min(path, key=lambda row: (row.stage, row.index))
        path_branches = {row.branch for row in path}
        group = tuple(row for row in cohort(head) if row.branch in path_branches)
        if len(group) < 3:
            return ()
        parent = by_branch.get(head.parent_branch)
        parent_stage = stages if head is roots[0] else None if parent is None else parent.stage
        if parent_stage is None:
            return ()
        barrier = min((point//step_size*step_size for point in endpoints if point >= head.stage), default=final_start)
        count = min(batches, (min(barrier, parent_stage)-head.stage)//step_size)
        if count < 2:
            return ()
        chosen = {row.branch for row in group}
        before = max((stages-row.stage+step_size-1)//step_size for row in path)
        after = max((stages-row.stage-count*step_size*(row.branch in chosen)+step_size-1)//step_size for row in path)
        if after >= before:
            return ()
        return tuple((group, head.stage+offset*step_size) for offset in range(count))

    if policy == 'critical':
        # Only the NEXT real committed input is certain to contribute an
        # output. Advancing a guessed interior branch is not a wait saving.
        if committed_parent is None or not batches:
            return ()
        branch, index, token, context = committed_parent
        heads = [row for row in lanes if (row.parent_branch, row.index, row.token, row.context)
                 == (branch, index, token, context)]
        if len(heads) != 1:
            return ()
        head = heads[0]
        if (head.state is None or head.stage <= proposal_stage
                or head.stage >= final_start or head.prefetched_q1 is not None
                or head.pending_q1_tree_max_accept):
            return ()
        group = cohort(head)
        # A q2 correction often leaves ONE final-authorized root. It is real
        # committed-path work even without a q1 suffix; measure any downstream
        # debt separately rather than excluding the only remaining long wait.
        if any(equal_cohort_child(group[-1], row, proposal_stage) for row in lanes):
            return ()
        barrier = min((point // step_size * step_size for point in endpoints
                       if point >= head.stage), default=final_start)
        count = min(batches, (barrier - head.stage) // step_size)
        if count < 2:  # Already-final roots / one-step chases have no fusion gain.
            return ()
        return tuple((group, head.stage + offset * step_size) for offset in range(count))

    if policy in ('final', 'frontier'):
        # One complete join, not repeated one-row chasing. Only this cycle's
        # actual final producer can absorb the newly aligned cohort. There is
        # no target-state publication and no deferred q2 result to hide here.
        heads = sorted((row for row in lanes if eligible(row)
                        and parent_progress(row) >= final_start
                        and final_start - row.stage <= batches * step_size
                        and (final_start - row.stage) % step_size == 0
                        and not any(row.stage <= point < final_start for point in endpoints)),
                       key=lambda row: row.index)
        for head in heads:
            group = cohort(head)
            if len(group) >= 3:
                return tuple((group, stage) for stage in range(head.stage, final_start, step_size))
        return ()

    if policy == 'wide':
        # Pack independent already-ready roles and same-stage causal cohorts
        # into ONE heterogeneous ordinary core pass, not one pass per cohort.
        # Each row consumes its own real prior hidden; no stage is skipped.
        for _ in range(batches):
            selected, seen = [], set()
            for head in sorted((row for row in lanes if eligible(row)), key=lambda row: row.index):
                if head.branch in seen:
                    continue
                for row in cohort(head):
                    if row.branch not in seen and len(selected) < maximum_rows:
                        selected.append(row)
                        seen.add(row.branch)
                if len(selected) >= maximum_rows:
                    break
            if not selected:
                break
            result.append((tuple(selected), tuple(progress[row.branch] for row in selected)))
            for row in selected:
                progress[row.branch] += step_size
        return tuple(result)

    for _ in range(batches):
        heads = sorted((row for row in lanes if eligible(row)), key=lambda row: row.index)
        if not heads:
            break
        head = heads[0]
        stage = progress[head.branch]
        selected = cohort(head)
        # Only one exact q1 cohort. No new lane births, q2 alternatives or
        # unrelated branches are silently swept into the catch-up work.
        result.append((selected, stage))
        for row in selected:
            progress[row.branch] += step_size
    return tuple(result)


def equal_cohort_child(parent, child, proposal_stage):
    return (child.stage == parent.stage and child.state is not None
            and child.parent_branch == parent.branch and child.index == parent.index + 1
            and child.origin_stage == proposal_stage and child.token == parent.first_token
            and child.context == parent.context + (child.token,)
            and child.prefetched_q1 is None and not child.pending_q1_tree_max_accept)


def ordinary_patch_kv_ready(rows, stage, manager, *, step_size, prefill_len,
                           committed_parent=None):
    """Every external parent role must already contain its actual input KV.

    Same-batch parents use the existing native causal mapping; external parents
    must have finished their graph upload. No cursor allocation or mutation.
    """
    sources = [stage] * len(rows) if isinstance(stage, int) else list(stage)
    if len(sources) != len(rows):
        raise ValueError('ordinary patch source row mismatch')
    producers = {row.branch:source for row,source in zip(rows,sources)}
    return all(ordinary_patch_row_kv_ready(row, source, producers, manager,
               step_size=step_size, prefill_len=prefill_len,
               committed_parent=committed_parent) for row, source in zip(rows, sources))


def ordinary_patch_row_kv_ready(row, source, producers, manager, *, step_size,
                                prefill_len, committed_parent=None):
    parent = manager._branch_nodes.get(row.parent_branch)
    for offset, point in enumerate(range(source, source + step_size)):
        producer_start = producers.get(row.parent_branch)
        if producer_start is not None and 0 <= point - producer_start <= offset:
            # Same-pass virtual producer, or a role already executed in
            # an EARLIER K offset. Never license a future-offset producer.
            continue
        if parent is None:
            # Retention may move the committed parent's uncomputed roles
            # into its sole child and detach the physical node. Require
            # BOTH exact final authorization AND a real inherited cursor.
            node = manager._branch_nodes.get(row.branch)
            receipt = (row.parent_branch, row.index, row.token, row.context)
            cursor = None if node is None else node.core_cursors.get(point)
            if (receipt != committed_parent or node is None or node.parent is not None
                    or cursor is None or cursor.seq_len != prefill_len + row.index
                    or cursor.pending_parent_req_pool_idx is not None):
                return False
            continue
        cursor = parent.core_cursors.get(point)
        if (cursor is None or cursor.seq_len != prefill_len + row.index
                or cursor.pending_parent_req_pool_idx is not None):
            return False
    return True

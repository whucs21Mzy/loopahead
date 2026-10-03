"""Readout-bounded broad ordinary passes, not independent target/patch work.

An endpoint freezes a row until its ordinary readout is consumed. Additional
passes may contain heterogeneous roles, but every parent KV must be ready or
produced by an exact q1 ancestor in the SAME native batch. No state is guessed.
"""
from .ordinary_patch import ordinary_patch_row_kv_ready


def coalesced_ready_rows(lanes, progress, completed, *, manager, step_size,
                         prefill_len, proposal_stage, committed_parent):
    if len(lanes) != len(progress) or len({row.branch for row in lanes}) != len(lanes):
        raise ValueError('invalid coalesced ordinary rows')
    selected = {i for i, row in enumerate(lanes) if i not in completed
                and row.state is not None and row.prefetched_q1 is None
                and not row.pending_q1_tree_max_accept}
    # Removing an unavailable parent can invalidate all of its same-role
    # descendants. Recompute to a fixed point; never silently allocate KV.
    while selected:
        producers = {lanes[i].branch: progress[i] for i in selected}
        indices = {lanes[i].branch: i for i in selected}
        rejected = set()
        for i in selected:
            row = lanes[i]
            parent_i = indices.get(row.parent_branch)
            if parent_i is not None and progress[parent_i] == progress[i]:
                parent = lanes[parent_i]
                if (row.origin_stage != proposal_stage or row.index != parent.index+1
                        or row.token != parent.first_token
                        or row.context != parent.context+(row.token,)):
                    rejected.add(i)
                    continue
            if not ordinary_patch_row_kv_ready(row, progress[i], producers, manager,
                    step_size=step_size, prefill_len=prefill_len,
                    committed_parent=committed_parent):
                rejected.add(i)
        if not rejected:
            break
        selected -= rejected
    return tuple(sorted(selected))

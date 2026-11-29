"""Throughput admission against the actual ordinary causal frontier.

Hints only: no hidden/KV mutation, final authorization or invented progress.
Interior prefix acceleration cannot outrun an unchanged later frontier. Keep
the ordinary cohort instead; allow proven output-tail opportunities separately.
"""
from .raven_block_policy import remaining_pipeline_cycles


def cohort_snapshot_redundant(*, path_length, births, live_rows, maximum_rows):
    if births < 1 or path_length < 2:
        return False
    reserve = min(8, maximum_rows // 4)
    # Conservatively allow another child per row in the current batch. When
    # this bound fails, retain the original q1 snapshot and evaluate later.
    return (path_length - 1 <= births
            and 2 * live_rows + path_length + reserve + 2 < maximum_rows)


def frontier_block_plan(lane, lanes, *, stages, step_size, proposal_stage,
                        second_stage, limit, tail_budget, verification_seconds=0.0,
                        cycle_seconds=0.0):
    """A conservative completion-deadline gate, not a token-count benefit.

Full-acceptance is optimistic; all real role-KV/token checks remain elsewhere.
Early body submissions may improve token latency, but with unchanged later
work they are not admitted as end-to-end throughput optimizations.
"""
    remaining_pipeline_cycles(stages, step_size, min(lane.stage, stages))
    result = {'allow': False, 'reason': 'missing_live_path', 'index': lane.index,
              'root_stage': lane.stage, 'saved_cycles': 0.0}
    block = lane.q1_block
    if block is None or limit <= lane.index or tail_budget < 0:
        return result
    nodes = block.nodes
    if not nodes or nodes[0].token != lane.token:
        return result
    path = [lane]

    def child(parent, token):
        return max((row for row in lanes if row.parent_branch == parent.branch
                    and row.index == parent.index + 1 and row.token == token
                    and row.context == parent.context + (token,) and row.state is not None
                    and proposal_stage < row.stage <= min(parent.stage, stages)
                    and (row.stage < parent.stage or row.origin_stage == proposal_stage)),
                   key=lambda row: row.stage, default=None)

    for node in nodes[1:]:
        if path[-1].first_token != node.token:
            return result
        row = child(path[-1], node.token)
        if row is None:
            return result
        path.append(row)
    # Capture only the real staged tail that existing role-KV validation can
    # advance. Missing q2/post or an unknown proposal cannot license a tail.
    token = nodes[-1].prediction
    for _ in range(tail_budget):
        if path[-1].index >= limit - 1:
            break
        row = child(path[-1], token)
        if row is None or row.stage <= second_stage + 1:
            break
        path.append(row)
        if row.first_token is None:
            break
        token = row.first_token
    result.update(path_indices=[row.index for row in path],
                  source_stages=[row.stage for row in path],
                  tail_rows=max(0, len(path) - len(nodes)))
    if path[-1].index < limit - 1:
        preserved = child(path[-1], path[-1].first_token) if path[-1].first_token is not None else None
        result.update(reason='unchanged_frontier',
                      preserved_index=path[-1].index + 1,
                      preserved_stage=preserved.stage if preserved is not None else None)
        return result
    relevant = [row for row in path if row.index < limit]
    deadline = max(remaining_pipeline_cycles(stages, step_size, row.stage) for row in relevant)
    root_wait = remaining_pipeline_cycles(stages, step_size, lane.stage)
    # Before calibration use a conservative one-cycle launch/verification
    # allowance, rather than silently treating unknown target work as free.
    verify = verification_seconds / cycle_seconds if cycle_seconds > 0 and verification_seconds > 0 else 1.0
    saved = deadline - root_wait - verify
    result.update(allow=saved > 0.25,
                  reason='tail_deadline' if saved > 0.25 else 'no_tail_lead',
                  ordinary_deadline_cycles=deadline, root_wait_cycles=root_wait,
                  verification_cycles=verify, saved_cycles=saved)
    return result


def terminal_tail_receipt(lane, nodes, accepted, next_token, tail_lanes, predictions,
                          *, limit, prefill_len, stages, endpoints, progress, records):
    """Return an exactly final-authorized terminal prefix, never a resume state.

    Private causal forwards already computed these roles. Check every newly
    computed role's absolute position/ownership without publishing its KV.
    A nonterminal or rejected prefix must use the original publication path.
    """
    needed = limit - (lane.index + accepted)
    if needed <= 0:
        return ()
    if accepted != len(nodes) or needed > len(tail_lanes) or len(predictions) != len(tail_lanes):
        return None
    context = lane.context + tuple(node.token for node in nodes[1:]) + (next_token,)
    parent = None
    token = next_token
    receipt = []
    for row, candidate in enumerate(tail_lanes[:needed]):
        if (candidate.index != lane.index + len(nodes) + row or candidate.token != token
                or candidate.context != context or candidate.state is None
                or (parent is not None and candidate.parent_branch != parent.branch)
                or row >= len(progress) or not 0 <= progress[row] < stages):
            return None
        required = {('core', stage) for stage in range(progress[row], stages)}
        required.update(('post', stage) for stage in endpoints if progress[row] <= stage < stages)
        covered = set()
        position = prefill_len + candidate.index
        for role, stage, _, shadow, prefix, slots, start in records:
            if row < start or (role, stage) not in required:
                continue
            offset = row - start
            if (shadow is None or offset >= len(slots) or prefix + offset != position
                    or shadow.seq_len <= position or slots[offset] not in shadow.owned_kv_slots):
                return None
            covered.add((role, stage))
        if covered != required:
            return None
        prediction = int(predictions[row])
        receipt.append((candidate, prediction))
        parent, token = candidate, prediction
        context = candidate.context + (prediction,)
    return tuple(receipt)

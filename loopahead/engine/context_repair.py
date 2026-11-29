"""CPU-only, context-supported repair bundles; never authorize token/KV reuse.

The memory stores ranked token IDs, not calibrated probabilities. Eligibility
uses an actual cached/history continuation under each candidate's context.
Only protected-spine parents may open repairs; each repair itself stays narrow.
"""
from dataclasses import dataclass

from .q1_evidence import Q1TopKEvidence


@dataclass(frozen=True, slots=True)
class RepairStep:
    token: int
    row: tuple[int, ...] | None
    source: str | None


@dataclass(frozen=True, slots=True)
class ContextRepair:
    parent: object
    context: tuple[int, ...]
    rank: int | None
    steps: tuple[RepairStep, ...]


def allocate_context_repairs(spine, selected, lookup, choose_history, *, budget,
        max_depth, breadth, shallow_depth=2, span=3, min_tail=2):
    """Protect the spine, allocate short bundles, then extend chosen tails.

    `lookup` is the builder's cycle-aware, memoized proposal lookup. No model
    readout or mutable memory update occurs here. A third candidate needs
    `min_tail` further evidence-backed input tokens. Zero is an ungated
    allocation control, not the serving default. Never split an initial
    bundle just to squeeze an otherwise unsupported third sibling in.
    """
    if (budget < len(selected) or max_depth < 1 or not 1 <= breadth <= 3
            or shallow_depth < 1 or span < 1 or not 0 <= min_tail < span):
        raise ValueError('invalid context repair depth/budget/span/continuation gate')
    counts = dict(repair_contexts=0, repair_candidates=0, repair_bundles=0,
        repair_tail_nodes=0, repair_third_considered=0, repair_third_eligible=0,
        repair_third_short=0, repair_third_budget_skipped=0, repair_third_opened=0)
    candidates = []
    for parent, context in spine:
        if parent.depth >= shallow_depth or parent.depth + 1 >= max_depth:
            continue
        counts['repair_contexts'] += 1
        row, source = lookup(context)
        if row:
            ranked = [(token, rank) for rank, token in enumerate(dict.fromkeys(
                int(t) for t in row if int(t) >= 0), 1)][:breadth]
        else:
            # Unknown-rank historical repairs cannot unlock a third slot.
            children = list(parent.children.values())
            children.sort(key=lambda child: id(child) not in selected)
            ranked = [(child.token, None) for child in children[:min(breadth, 2)]]
        for token, rank in ranked:
            child = parent.children.get(token)
            if child is not None and id(child) in selected:
                continue
            counts['repair_candidates'] += 1
            steps = [RepairStep(token, tuple(row) if row else None, source)]
            current, ctx = child, context + (token,)
            depth = parent.depth + 1
            while depth + 1 < max_depth:
                next_row, next_source = lookup(ctx)
                if next_row:
                    next_token = int(next_row[0])
                    if next_token < 0:
                        break
                    next_child = current.children.get(next_token) if current is not None else None
                else:
                    next_child = choose_history(current) if current is not None else None
                    if next_child is None:
                        break
                    next_token = next_child.token
                steps.append(RepairStep(next_token,
                    tuple(next_row) if next_row else None, next_source))
                current, ctx, depth = next_child, ctx + (next_token,), depth + 1
            if rank == 3:
                counts['repair_third_considered'] += 1
                if len(steps) - 1 < min_tail:
                    counts['repair_third_short'] += 1
                    continue
                counts['repair_third_eligible'] += 1
            candidates.append(ContextRepair(parent, context, rank, tuple(steps)))
    # q1 rank is an ordering heuristic, not a probability. Within each rank,
    # prefer a usable bundle over a singleton, then the earliest repair point.
    candidates.sort(key=lambda plan: (plan.rank if plan.rank is not None else 2,
        -min(span, len(plan.steps)), plan.parent.depth))
    available = budget - len(selected)
    chosen = []
    for plan in candidates:
        initial = min(span, len(plan.steps))
        if initial > available:
            if plan.rank == 3:
                counts['repair_third_budget_skipped'] += 1
            continue
        chosen.append([plan, initial])
        available -= initial
        counts['repair_bundles'] += 1
        counts['repair_third_opened'] += int(plan.rank == 3)
    # Finish the already-admitted narrow chains before any further forks.
    while available:
        advanced = False
        for entry in chosen:
            if entry[1] < len(entry[0].steps):
                entry[1] += 1
                available -= 1
                advanced = True
                if not available:
                    break
        if not advanced:
            break
    result = [ContextRepair(plan.parent, plan.context, plan.rank, plan.steps[:length])
              for plan, length in chosen]
    counts['repair_tail_nodes'] = sum(len(plan.steps) - 1 for plan in result)
    return result, counts


def allocate_root_coverage(root, context, lookup, choose_history, *, budget,
                           max_depth, breadth=3, weak_tail="all"):
    """Reserve root children BEFORE narrow tails, using provenance not scores.

    ``lookup`` returns Q1TopKEvidence under each COMPLETE candidate context.
    Root alternatives do not need their own continuation to earn one slot.
    Tails prefer actual-context rows over lexical aliases; the ``context``
    ablation forbids single-token (or unknown) suffix tails. History remains
    a distinct proposal source. All retained nodes still require real q1 and
    ordinary remaining-loop verification; this never publishes model state.
    """
    if budget < 1 or max_depth < 1 or not 1 <= breadth <= 3 or weak_tail not in {'all', 'context'}:
        raise ValueError('invalid root coverage budget/depth/breadth/tail policy')
    counts = dict(root_cover_rank2_available=0, root_cover_rank3_available=0,
        root_cover_rank2_selected=0, root_cover_rank3_selected=0,
        root_cover_budget_skipped=0, root_cover_tail_nodes=0,
        root_cover_weak_tail_blocked=0, root_cover_history_tail_nodes=0)
    if max_depth == 1:
        return [], counts
    evidence = lookup(context)
    if evidence.row:
        ranked = [(token, rank) for rank, token in enumerate(dict.fromkeys(
            int(t) for t in evidence.row if int(t) >= 0), 1)][:breadth]
    else:
        children = list(root.children.values())
        preferred = choose_history(root) if children else None
        children.sort(key=lambda node: node is not preferred)
        ranked = [(node.token, None) for node in children[:min(breadth, 2)]]
    chosen, frontier = [], []
    remaining = budget - 1
    for token, rank in ranked:
        if rank in (2, 3):
            counts[f'root_cover_rank{rank}_available'] += 1
        if not remaining:
            counts['root_cover_budget_skipped'] += 1
            continue
        chosen.append([rank, [RepairStep(token, evidence.row, evidence.source)]])
        remaining -= 1
        if rank in (2, 3):
            counts[f'root_cover_rank{rank}_selected'] += 1
        counts['root_cover_root_' + evidence.kind + '_nodes'] = counts.get(
            'root_cover_root_' + evidence.kind + '_nodes', 0) + 1

    def offer(index, current, ctx, depth):
        if depth + 1 >= max_depth:
            return
        row = lookup(ctx)
        if row.row:
            token = int(row.row[0])
            if token < 0:
                return
            if weak_tail == 'context' and (row.kind == 'suffix_one'
                    or row.scope == 'suffix' and row.matched_tokens < 2):
                counts['root_cover_weak_tail_blocked'] += 1
                return
            child = current.children.get(token) if current is not None else None
            step = RepairStep(token, row.row, row.source)
        else:
            child = choose_history(current) if current is not None and current.children else None
            if child is None:
                return
            row = Q1TopKEvidence(None, 'history', scope='history')
            step = RepairStep(child.token, None, None)
        # Cached rank is an ordering heuristic, NOT calibrated confidence.
        rank = chosen[index][0] or 2
        frontier.append(((row.priority, rank, depth, index), index, step, row,
                         child, ctx + (step.token,), depth + 1))

    if remaining:
        for index, (_, steps) in enumerate(chosen):
            token = steps[0].token
            offer(index, root.children.get(token), context + (token,), root.depth + 1)
    while remaining and frontier:
        best = min(range(len(frontier)), key=lambda i: frontier[i][0])
        _, index, step, row, child, ctx, depth = frontier.pop(best)
        chosen[index][1].append(step)
        remaining -= 1
        counts['root_cover_tail_nodes'] += 1
        key = 'root_cover_tail_' + row.kind + '_nodes'
        counts[key] = counts.get(key, 0) + 1
        depth_key = f'root_cover_depth{depth}_' + row.kind + '_nodes'
        counts[depth_key] = counts.get(depth_key, 0) + 1
        if remaining:
            offer(index, child, ctx, depth)
    return [ContextRepair(root, context, rank, tuple(steps)) for rank, steps in chosen], counts

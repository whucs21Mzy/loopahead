"""Opt-in CPU census of the FIRST canonical q1 rejection of each tree.

Tree cohorts can overlap, so cohort hits are not unique tokens saved. Separate
canonical and selected-wait counters count ordered FINAL events only. Snapshot
metadata never authorizes reuse; the ordinary role/KV checks remain mandatory.
No tensors, additional readbacks, model work or hot-path synchronization.
"""
from collections import Counter
from dataclasses import dataclass


@dataclass
class _Cohort:
    branch: int
    index: int
    context: tuple
    tokens: tuple
    predictions: tuple
    topk: tuple
    children: tuple
    retained: tuple
    cycle: int
    draft_topk: tuple = ()
    draft_sources: tuple = ()
    repair_children: tuple = ()
    next_offset: int = 0


class FirstRejectionCoverage:
    def __init__(self, *, stages, capacity=256, keep_records=False):
        if stages < 1 or capacity < 1:
            raise ValueError('invalid first-rejection ledger bounds')
        self.stages, self.capacity = stages, capacity
        self.counts = Counter()
        self.active, self.pending, self.selected_waits = [], {}, {}
        self.records = [] if keep_records else None

    def register(self, root, tree, path, topk, *, retained=(), cycle):
        nodes, tokens = tuple(path.node_indices), tuple(path.tokens)
        if (not nodes or nodes[0] != 0 or root.token != tree.tokens[0]
                or not root.context or root.context[-1] != root.token
                or tokens != tuple(tree.tokens[n] for n in nodes)
                or len(topk) != len(nodes)
                or not any(tuple(p[:len(nodes)]) == nodes for p in tree.paths)):
            raise ValueError('invalid first-rejection tree/readout alignment')
        edges = {}
        for route in tree.paths:
            for parent, child in zip(route, route[1:]):
                if child in edges and edges[child] != parent:
                    raise ValueError('first-rejection node has conflicting parents')
                edges[child] = parent
        retained_inputs = {(index, tuple(context), tree.tokens[node])
                           for index, context, node in retained}
        contexts = [tuple(root.context) + tokens[1:i + 1] for i in range(len(nodes))]
        children = tuple(frozenset(tree.tokens[child] for child, parent in edges.items()
                                  if parent == node) for node in nodes)
        kept = tuple(frozenset(token for index, context, token in retained_inputs
                              if (index, context) == (root.index + i, contexts[i]))
                     for i in range(len(nodes)))
        self.active.append(_Cohort(root.branch, root.index, tuple(root.context), tokens,
            tokens[1:] + (int(path.next_token),), tuple(tuple(t) for t in topk),
            children, kept, cycle,
            tuple(tree.draft_topk[n] for n in nodes) if getattr(tree, 'draft_topk', ()) else (),
            tuple(tree.draft_topk_sources[n] for n in nodes) if getattr(tree, 'draft_topk_sources', ()) else (),
            tuple({tree.tokens[head]: tuple(tree.tokens[child] for child, owner in edges.items()
                    if owner == head) for head, owner in edges.items() if owner == node}
                    for node in nodes)))
        self.counts['trees'] += 1
        if len(self.active) > self.capacity:
            self.active.pop(0)
            self.counts['evicted'] += 1

    def committed(self, lane, token, *, q2=None, cycle):
        token, context = int(token), tuple(lane.context)
        c = self.counts
        c['canonical_positions'] += 1
        c['canonical_q1_rejections'] += lane.first_token is not None and lane.first_token != token
        if lane.first_token is not None and lane.first_token != token:
            c['canonical_top2_hits'] += token in lane.q1_topk[:2]
            c['canonical_topk_hits'] += token in lane.q1_topk
            c['canonical_q2_hits'] += q2 is not None and q2 == token
        wait = self.selected_waits.pop(lane.branch, None)
        if wait is not None:
            identity, started = wait
            if identity != (lane.index, lane.token, context) or cycle < started:
                raise RuntimeError('first-rejection continuation identity/time changed')
            c['selected_finalized'] += 1
            c['selected_wait_cycles'] += cycle - started
        following = []
        actual = context + (token,)
        for row in self.active:
            offset = lane.index - row.index
            prefix = min(len(actual), len(row.context))
            if actual[:prefix] != row.context[:prefix]:
                c['ancestor_lost'] += 1
                continue
            if offset < 0:
                following.append(row)
                continue
            expected = row.context + row.tokens[1:offset + 1]
            if offset != row.next_offset or context != expected:
                raise RuntimeError('first-rejection canonical cohort skipped an input')
            if token != row.predictions[offset]:
                top2 = token in row.topk[offset][:2]
                covered = token in row.children[offset]
                retained = token in row.retained[offset]
                c['first_rejections'] += 1
                c[f'first_depth_{offset + 1}'] += 1
                c['top2_covered'] += top2
                c['tree_covered'] += covered
                c['retained_covered'] += retained
                c['top2_not_in_tree'] += top2 and not covered
                if top2 and not covered:
                    draft = row.draft_topk[offset] if row.draft_topk else ()
                    source = row.draft_sources[offset] if row.draft_sources else None
                    known = token in draft
                    kind = ('unknown' if not row.draft_topk else 'present' if known else 'absent')
                    c['missing_top2_prebuild_' + kind] += 1
                    c['missing_top2_prebuild_exact'] += known and source in ('computed', 'future')
                c['tree_not_retained'] += covered and not retained
                c['tail_bonus_rejections'] += offset == len(row.tokens) - 1
                key = (lane.index, context, token)
                # Multiple trees may refer to ONE ordered rejection event.
                self.pending.setdefault(key, []).append((row, offset, covered, retained))
                continue
            row.next_offset += 1
            if row.next_offset == len(row.tokens):
                c['no_rejection'] += 1
            else:
                following.append(row)
        self.active = following

    def selected(self, parent, selected, *, final_ready, cached, cycle, rows=()):
        if (selected.index != parent.index + 1
                or tuple(selected.context) != tuple(parent.context) + (selected.token,)):
            raise RuntimeError('first-rejection selected prefix changed')
        c = self.counts
        stage = self.stages if selected.branch in final_ready else selected.stage
        if parent.first_token is not None and parent.first_token != selected.token:
            c['selected_events'] += 1
            c[f'selected_stage_{stage}'] += 1
            c['selected_cached'] += bool(cached)
            self.selected_waits[selected.branch] = (
                (selected.index, selected.token, tuple(selected.context)), cycle)
        key = (parent.index, tuple(parent.context), selected.token)
        for row, offset, covered, retained in self.pending.pop(key, ()):
            c['first_selected'] += 1
            c['covered_selected_cached'] += covered and bool(cached)
            c['retained_selected_cached'] += retained and bool(cached)
            c[f'first_selected_stage_{stage}'] += 1
            c['cohort_q1_prediction_changed'] += parent.first_token != row.predictions[offset]
            repair_tails = row.repair_children[offset].get(selected.token, ())
            if covered and cached and selected.first_token is not None:
                c['computed_head_own_q1_known'] += 1
                present = selected.first_token in repair_tails
                c['computed_head_own_q1_tail_in_tree'] += present
                c['computed_head_own_q1_tail_missing'] += not present
            if self.records is not None:
                self.records.append(dict(root_branch=row.branch, root_index=row.index,
                    root_context=list(row.context), first_reject_depth=offset + 1,
                    parent_index=parent.index, parent_context=list(parent.context),
                    q1_prediction=row.predictions[offset], final_token=selected.token,
                    ordinary_q1_prediction=parent.first_token,
                    q1_topk=list(row.topk[offset]), tree_children=sorted(row.children[offset]),
                    q2_topk=list(parent.q2_topk),
                    prebuild_topk=list(row.draft_topk[offset]) if row.draft_topk else [],
                    prebuild_source=row.draft_sources[offset] if row.draft_sources else None,
                    retained_children=sorted(row.retained[offset]), selected_stage=stage,
                    selected_own_q1=selected.first_token,
                    selected_own_q2=selected.second_token,
                    repair_tail_tree_tokens=list(repair_tails),
                    successor_rows=[dict(index=child.index, token=child.token,
                        stage=self.stages if child.branch in final_ready else child.stage,
                        own_q1=child.first_token, own_q2=child.second_token,
                        parked=child.q1_repair_parked, dormant=child.q1_repair_dormant)
                        for child in rows if child.parent_branch == selected.branch
                        and child.index == selected.index + 1
                        and tuple(child.context) == tuple(selected.context) + (child.token,)],
                    grandchild_rows=[dict(index=child.index, token=child.token,
                        stage=self.stages if child.branch in final_ready else child.stage,
                        own_q1=child.first_token, own_q2=child.second_token,
                        parked=child.q1_repair_parked, dormant=child.q1_repair_dormant)
                        for owner in rows if owner.parent_branch == selected.branch
                        and owner.index == selected.index + 1
                        and tuple(owner.context) == tuple(selected.context) + (owner.token,)
                        for child in rows if child.parent_branch == owner.branch
                        and child.index == owner.index + 1
                        and tuple(child.context) == tuple(owner.context) + (child.token,)],
                    selected_cached=bool(cached), tree_cycle=row.cycle, selected_cycle=cycle))
                if len(self.records) > self.capacity:
                    self.records.pop(0)
                    c['records_evicted'] += 1

    def retain(self, rows):
        alive = {row.branch for row in rows}
        for branch in tuple(self.selected_waits):
            if branch not in alive:
                del self.selected_waits[branch]
                self.counts['selected_censored'] += 1
        if not rows:
            self.counts['censored'] += len(self.active)
            self.counts['selection_censored'] += sum(len(v) for v in self.pending.values())
            self.active.clear()
            self.pending.clear()

    def metrics(self):
        required = ('trees', 'first_rejections', 'ancestor_lost', 'no_rejection', 'censored',
            'evicted', 'canonical_positions', 'canonical_q1_rejections', 'canonical_top2_hits',
            'canonical_topk_hits', 'canonical_q2_hits', 'top2_covered', 'tree_covered',
            'retained_covered', 'top2_not_in_tree', 'tree_not_retained', 'tail_bonus_rejections',
            'first_selected', 'covered_selected_cached', 'retained_selected_cached',
            'selected_events', 'selected_cached', 'selected_finalized', 'selected_censored',
            'selected_wait_cycles', 'selection_censored')
        result = {'q1_repair_coverage_' + key: value
                  for key, value in {**dict.fromkeys(required, 0), **self.counts}.items()}
        result.update(q1_repair_coverage_unsettled=len(self.active),
            q1_repair_coverage_unselected=sum(len(v) for v in self.pending.values()),
            q1_repair_coverage_wait_unsettled=len(self.selected_waits))
        if self.records is not None:
            result['q1_repair_coverage_records'] = list(self.records)
        return result

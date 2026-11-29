"""CPU-only ancestry admission and exact-context tree conversion accounting.

q2 corroboration is a heuristic, never a token/KV authorization. Final commits
alone settle cohorts. Pruned branches and EOS-censored suffixes are different.
No tensor access, stream wait, or model forward is performed here.
"""
from dataclasses import dataclass
from .tree_structure import TreeStructureAccounting


def ancestor_evidence(root, lanes, second_stage, *, committed_length=None,
                      proposal_stage=None):
    """Inspect only already-read greedy q2 results on exact logical edges.

    A missing ancestor is unknown (often already committed), not rejected.
    In stochastic mode, supplying proposal_stage ranks by the actual sampled
    q1 proposal: q2 is a residual alternative, not corroboration. This is only
    work ordering; the final p/q rejection policy remains authoritative.
    second_token is absent when greedy q2 agrees with first_token. stage is
    the NEXT iteration, so an endpoint is known only after stage > endpoint.
    """
    agreeing = conflicting = unknown = 0
    committed_edges = 0
    child = root
    seen = {root.branch}
    while child.parent_branch is not None:
        # A committed block can legitimately reparent its bonus to an older
        # physical branch, skipping several already-finalized token indices.
        # Caller checked the full canonical input prefix. Stop at that known
        # boundary; do not demand an immediate speculative-parent edge there.
        if committed_length is not None and child.index <= committed_length:
            committed_edges += 1
            break
        parent = lanes.get(child.parent_branch)
        if parent is None:
            break
        if parent.branch in seen:
            raise RuntimeError("cyclic tree ancestry")
        seen.add(parent.branch)
        if (child.index != parent.index + 1
                or child.context != parent.context + (child.token,)):
            # A private block bonus is intentionally attached to the physical
            # block root, not its immediate logical predecessor. Before final
            # commits reach this bonus, do not launch a nested ordinary-root
            # tree from it or its descendants. Keep the existing wavefront;
            # this is an admission dependency, not a rejected token or bad KV.
            jump = child.index - parent.index
            if (getattr(child, 'q1_block_bonus_candidate', False) and jump > 1
                    and len(child.context) - len(parent.context) == jump
                    and child.context[:len(parent.context)] == parent.context):
                result = dict(agreeing=agreeing, conflicting=conflicting,
                              unknown=unknown, pending_block_edges=1)
                if committed_length is not None:
                    result['committed_edges'] = committed_edges
                return result
            raise RuntimeError("tree admission ancestry/context mismatch")
        endpoint = second_stage if proposal_stage is None else proposal_stage
        if endpoint is not None and parent.stage > endpoint and parent.first_token is not None:
            prediction = (parent.second_token if proposal_stage is None
                          and parent.second_token is not None else parent.first_token)
            agreeing += child.token == prediction
            conflicting += child.token != prediction
        else:
            unknown += 1
        child = parent
    result = dict(agreeing=agreeing, conflicting=conflicting, unknown=unknown)
    if committed_length is not None:
        result['committed_edges'] = committed_edges
    return result


def root_candidate_score(lane, lanes, *, second_stage, proposal_stage,
                         final_stage, committed_length, committed_context, policy,
                         stochastic_proposals=False):
    """Rank real uncomputed roots after final pruning, without inventing state.

    Root origin is NOT the tree verifier depth: every candidate still gets q1
    verification. q1_frontier preserves exclusively q1-born roots; reliable
    also considers real q2/final children. Already-computed lanes are never
    reset to stage0 and their progress is never overwritten by another tree.
    """
    if (lane.stage != 0 or lane.state is not None or lane.prefetched_q1 is not None
            or lane.pending_q1_tree_max_accept or not lane.context
            or lane.context[-1] != lane.token or lane.index < committed_length):
        return None
    known = min(len(committed_context), len(lane.context))
    if lane.context[:known] != tuple(committed_context)[:known]:
        return None
    if policy == 'q1_frontier' and lane.origin_stage != proposal_stage:
        return None
    if policy == 'q2_frontier' and (second_stage is None or lane.origin_stage != second_stage):
        return None
    if policy == 'committed' and lane.index != committed_length:
        return None
    if lane.origin_stage not in (proposal_stage, second_stage, final_stage):
        return None
    evidence = ancestor_evidence(lane, lanes, second_stage,
                                 committed_length=committed_length,
                                 proposal_stage=proposal_stage if stochastic_proposals else None)
    if evidence.get('pending_block_edges'):
        return None
    score = (lane.index != committed_length, evidence['conflicting'],
             evidence['unknown'], lane.index - committed_length,
             -evidence['agreeing'], lane.branch)
    return score, evidence


@dataclass
class TreeCohort:
    branch: int
    context: tuple[int, ...]
    tokens: tuple[int, ...]
    width: int
    evidence: dict
    next_token: int | None = None
    root_selected: bool = False
    final_nodes: int = 0
    reused: set | None = None
    final_reused: int = 0
    outcome: str = "pending"
    structure: dict | None = None


class TreeSurvivalLedger:
    """Bounded active cohorts; completed summaries can be kept for reports.

    final_nodes counts tree INPUT nodes whose own final readout was committed,
    not newly predicted tokens. final_reused requires actual cached-q1 use too.
    A selected root can still have an uncommitted suffix at EOS. Full-context
    comparison prevents identical tokens on different ancestors being merged.
    """
    def __init__(self, keep_records=False, collect_structure=False, on_settled=None):
        self.active = []
        self.records = [] if keep_records else None
        self.structure = TreeStructureAccounting() if collect_structure else None
        self.on_settled = on_settled
        self.counts = dict(calls=0, root_selected=0, ancestor_lost=0, suffix_lost=0,
                           complete=0, censored=0, path_nodes=0, final_nodes=0,
                           cache_used_nodes=0, final_cache_used_nodes=0,
                           final_predictions_compared=0, final_predictions_matched=0,
                           bonus_predictions_compared=0, bonus_predictions_matched=0)
        for prefix in ('local', 'final'):
            self.counts.update({prefix + '_len_' + band: 0 for band in ('0', '1', '2_3', '4_7', 'ge8')})
        self.counts.update(final_nonroot_nodes=0, final_chains_ge3=0)

    def _count_length(self, prefix, length):
        band = '0' if length == 0 else '1' if length == 1 else '2_3' if length < 4 else '4_7' if length < 8 else 'ge8'
        self.counts[prefix + '_len_' + band] += 1

    def add(self, lane, tokens, width, evidence, *, next_token=None, selections=()):
        tokens = tuple(tokens)
        if not tokens or tokens[0] != lane.token or not lane.context or lane.context[-1] != lane.token:
            raise RuntimeError("tree cohort root mismatch")
        self.active.append(TreeCohort(lane.branch, lane.context, tokens, width, evidence,
                                      next_token=next_token, reused=set(),
                                      structure=self.structure.add(selections, tokens) if self.structure else None))
        self.counts['calls'] += 1
        self.counts['path_nodes'] += len(tokens)
        self._count_length('local', len(tokens))

    @staticmethod
    def path_context(row, offset):
        return row.context + row.tokens[1:offset + 1]

    def cache_used(self, lane):
        for row in self.active:
            graft = row.evidence.get('root_graft')
            if graft is not None and getattr(lane.prefetched_q1, 'coverage_cohort', None) != (
                    row.branch, graft['root_index']):
                continue
            offset = len(lane.context) - len(row.context)
            if (0 <= offset < len(row.tokens) and offset not in row.reused
                    and lane.context == self.path_context(row, offset)):
                row.reused.add(offset)
                self.counts['cache_used_nodes'] += 1
                if row.structure is not None:
                    self.structure.cache_used(row.structure, offset)

    def _finish(self, row, outcome, *, actual=None):
        row.outcome = outcome
        if self.on_settled is not None:
            self.on_settled(row)
        graft = row.evidence.get('root_graft')
        if graft is not None:
            used = (len(row.tokens) > 1 and row.tokens[1] == graft['token']
                    and row.final_nodes > 1 and 1 in row.reused)
            for key, value in (('finished', 1), ('added_cached_final_inputs', used),
                               ('novel_cached_final_inputs', used and graft['new_q1_evidence'])):
                metric = 'root_graft_' + key
                self.counts[metric] = self.counts.get(metric, 0) + value
        self.counts[outcome] += 1
        self._count_length('final', row.final_nodes)
        self.counts['final_nonroot_nodes'] += max(0, row.final_nodes - 1)
        self.counts['final_chains_ge3'] += row.final_nodes >= 3
        if row.structure is not None:
            self.structure.finish(row.structure, outcome, row.final_nodes,
                                  root_context=row.context, actual=actual)
        if self.records is not None:
            self.records.append(dict(branch=row.branch, root_context=list(row.context),
                path_tokens=list(row.tokens), graph_width=row.width, evidence=row.evidence,
                next_token=row.next_token,
                root_selected=row.root_selected, final_nodes=row.final_nodes,
                cache_used_offsets=sorted(row.reused), final_cache_used_nodes=row.final_reused,
                outcome=outcome, **({'structure': row.structure} if row.structure is not None else {})))

    def committed(self, lane, token):
        actual = lane.context + (int(token),)
        following = []
        for row in self.active:
            expected = self.path_context(row, len(row.tokens) - 1)
            input_length = min(len(lane.context), len(expected))
            input_matches = lane.context[:input_length] == expected[:input_length]
            if input_matches and not row.root_selected and len(lane.context) >= len(row.context):
                row.root_selected = True
                self.counts['root_selected'] += 1
            offset = len(lane.context) - len(row.context)
            if (input_matches and 0 <= offset < len(row.tokens) and offset == row.final_nodes
                    and lane.context == self.path_context(row, offset)):
                row.final_nodes += 1
                self.counts['final_nodes'] += 1
                prediction = row.tokens[offset + 1] if offset + 1 < len(row.tokens) else row.next_token
                if prediction is not None:
                    self.counts['final_predictions_compared'] += 1
                    self.counts['final_predictions_matched'] += int(token) == prediction
                    if offset == len(row.tokens) - 1:
                        self.counts['bonus_predictions_compared'] += 1
                        self.counts['bonus_predictions_matched'] += int(token) == prediction
                if offset in row.reused:
                    row.final_reused += 1
                    self.counts['final_cache_used_nodes'] += 1
                if row.structure is not None:
                    self.structure.final(row.structure, offset, reused=offset in row.reused,
                                         prediction=prediction, token=int(token))
            if row.final_nodes == len(row.tokens):
                self._finish(row, 'complete')
                continue
            length = min(len(actual), len(expected))
            if actual[:length] != expected[:length]:
                self._finish(row, 'suffix_lost' if row.root_selected else 'ancestor_lost', actual=actual)
                continue
            if not row.root_selected and len(actual) >= len(row.context):
                row.root_selected = True
                self.counts['root_selected'] += 1
            following.append(row)
        self.active = following

    def close(self):
        for row in self.active:
            self._finish(row, 'censored')
        self.active = []

    def metrics(self):
        metrics = {'q1_tree_survival_' + k: v for k, v in self.counts.items()}
        if self.structure is not None:
            metrics.update(self.structure.metrics())
        return metrics


def capture_tree_widths(max_nodes, configured, adaptive=False):
    """Separate semantic tree budget from captured padded-row buckets."""
    if configured:
        widths = sorted(set(int(item) for item in configured.split(',')))
        if not widths or widths[0] < 1 or widths[-1] != max_nodes:
            raise ValueError("tree capture widths must be positive and cover the maximum node budget")
        return widths
    widths = [max_nodes]
    if adaptive:
        widths = [min(8, max_nodes)]
        while widths[-1] < max_nodes:
            widths.append(min(max_nodes, widths[-1] * 2))
    return widths

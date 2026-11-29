"""Opt-in CPU tree diagnostics; consumes metadata and the existing readback.

Depth 0 is the mandatory input root, not a newly guessed/committed token.
Cached q1 rank is the builder's evidence rank, NOT the current verifier's
top-k rank. A leaf or acceptance cap is censoring, not a q1 rejection.
"""
from collections import Counter


def describe_tree_selection(tree, path, max_accept, *, segment='main', depth_offset=0):
    """No logits readback: identify the greedy stop from topology + bonus."""
    parents = {0: None}
    for route in tree.paths:
        for parent, child in zip(route, route[1:]):
            if child in parents and parents[child] != parent:
                raise ValueError('tree diagnostic node has conflicting parents')
            parents[child] = parent
    if set(parents) != set(range(tree.node_count)):
        raise ValueError('tree diagnostic contains an unreachable node')
    selected = tuple(path.node_indices)
    if (not selected or selected[0] != 0 or len(selected) > max_accept
            or tuple(tree.tokens[node] for node in selected) != tuple(path.tokens)
            or any(parents[child] != parent for parent, child in zip(selected, selected[1:]))):
        raise ValueError('tree diagnostic selection is not a causal input path')
    children = {node: [] for node in parents}
    for child, parent in parents.items():
        if parent is not None:
            children[parent].append(child)
    for siblings in children.values():
        siblings.sort()  # serialized sibling order, never called logits rank
    tail = selected[-1]
    cached_row = tree.draft_topk[tail] if tree.draft_topk else ()
    cached_source = tree.draft_topk_sources[tail] if tree.draft_topk_sources else None
    next_rank = ((cached_row.index(path.next_token) + 1 if path.next_token in cached_row else 0)
                 if cached_row else None)
    if len(selected) >= max_accept:
        stop = 'accept_limit'
    elif not children[tail]:
        stop = 'candidate_leaf'
    elif any(tree.tokens[node] == path.next_token for node in children[tail]):
        raise ValueError('tree diagnostic stopped before an available greedy child')
    else:
        stop = 'q1_miss'
    nodes = []
    for node in range(tree.node_count):
        parent = parents[node]
        # Children of a cap-stopped tail were not tested by the selector.
        reachable = parent is None or (parent in selected
            and not (parent == tail and stop == 'accept_limit'))
        rank = tree.cached_q1_ranks[node] if tree.cached_q1_ranks else None
        nodes.append(dict(segment=segment, node_index=node, token=tree.tokens[node],
            depth=depth_offset + tree.depths[node], parent_node_index=parent,
            source=tree.sources[node] if tree.sources else 'history',
            sibling_rank=None if parent is None else children[parent].index(node) + 1,
            cached_q1_rank=rank,
            rank_source=tree.rank_sources[node] if tree.rank_sources else None,
            selected=node in selected, reachable=reachable))
    return dict(segment=segment, depth_offset=depth_offset, max_accept=max_accept,
        candidate_nodes=nodes, selected_node_indices=list(selected),
        accepted_input_count=len(selected), next_token=int(path.next_token),
        stop_reason=stop, tail_child_count=len(children[tail]),
        tail_cached_topk=list(cached_row), next_token_cached_rank=next_rank,
        next_token_cached_source=cached_source,
        first_q1_miss_depth=depth_offset + tree.depths[tail] + 1 if stop == 'q1_miss' else None)


def cached_rank_label(node):
    if node['parent_node_index'] is None:
        return 'root'
    rank = node['cached_q1_rank']
    return 'unknown' if rank is None else 'outside' if rank == 0 else str(rank)


def sibling_rank_label(node):
    rank = node['sibling_rank']
    return 'root' if rank is None else str(rank)


class TreeStructureAccounting:
    """Cohort attribution, not unique token savings (trees can overlap)."""
    def __init__(self):
        self.counts = Counter(dict(calls=0, selection_calls=0,
            **{phase + '_nodes': 0 for phase in ('candidate', 'reachable', 'selected',
                'cache_used', 'final', 'final_cache_used', 'final_prediction_compared', 'final_prediction_matched')}))

    def _node(self, node, phase):
        depth, rank = node['depth'], cached_rank_label(node)
        for key in (phase + '_nodes', f'depth_{depth}_{phase}',
                f'cached_rank_{rank}_{phase}',
                f'sibling_rank_{sibling_rank_label(node)}_{phase}',
                f'depth_{depth}_cached_rank_{rank}_{phase}'):
            self.counts[key] += 1

    def add(self, selections, tokens):
        if not selections:
            raise ValueError('structure accounting requires selection metadata')
        accepted = []
        for selection in selections:
            by_id = {node['node_index']: node for node in selection['candidate_nodes']}
            self.counts['selection_calls'] += 1
            self.counts['q1_stop_' + selection['stop_reason']] += 1
            miss = selection['first_q1_miss_depth']
            if miss is not None:
                self.counts[f'q1_first_miss_depth_{miss}'] += 1
                rank = selection.get('next_token_cached_rank')
                label = 'unknown' if rank is None else 'outside' if rank == 0 else str(rank)
                self.counts[f'q1_first_miss_cached_rank_{label}'] += 1
                self.counts[f'q1_miss_at_depth_{miss}_cached_rank_{label}'] += 1
                # The snapshot predates the current verifier's logits. A
                # known positive rank means a cached proposal was omitted,
                # not that the verifier just inserted its own answer.
                category = 'no_row' if rank is None else 'outside_cache' if rank == 0 else 'in_cache'
                self.counts['q1_miss_' + category] += 1
            for node in by_id.values():
                self._node(node, 'candidate')
                if node['reachable']:
                    self._node(node, 'reachable')
            for node_index in selection['selected_node_indices']:
                accepted.append(by_id[node_index])
        if (tuple(node['token'] for node in accepted) != tuple(tokens)
                or [node['depth'] for node in accepted] != list(range(len(tokens)))):
            raise ValueError('structure segments do not match the complete accepted path')
        self.counts['calls'] += 1
        self.counts[f'local_exact_len_{len(tokens)}'] += 1
        for node in accepted:
            self._node(node, 'selected')
        return dict(schema_version=1, selections=list(selections), accepted_nodes=accepted,
            first_final_reject_depth=None, first_final_reject_absolute_index=None,
            first_final_prediction_mismatch_depth=None)

    def cache_used(self, structure, offset):
        self._node(structure['accepted_nodes'][offset], 'cache_used')

    def final(self, structure, offset, *, reused, prediction, token):
        node = structure['accepted_nodes'][offset]
        self._node(node, 'final')
        if reused:
            self._node(node, 'final_cache_used')
        if prediction is not None:
            self._node(node, 'final_prediction_compared')
            if prediction == token:
                self._node(node, 'final_prediction_matched')
            elif structure['first_final_prediction_mismatch_depth'] is None:
                structure['first_final_prediction_mismatch_depth'] = offset + 1
                self.counts[f'final_first_prediction_mismatch_depth_{offset + 1}'] += 1

    def finish(self, structure, outcome, final_nodes, *, root_context, actual=None):
        self.counts['outcome_' + outcome] += 1
        self.counts[f'final_exact_len_{final_nodes}'] += 1
        if actual is not None:
            expected = tuple(root_context) + tuple(node['token'] for node in structure['accepted_nodes'][1:])
            mismatch = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b), None)
            if mismatch is None:
                raise ValueError('final rejection lacks a mismatched prefix')
            depth = mismatch - (len(root_context) - 1)
            structure['first_final_reject_depth'] = depth
            structure['first_final_reject_absolute_index'] = mismatch
            self.counts[f'final_first_reject_depth_{depth}'] += 1
        structure['final_realized_nodes'] = [
            dict(segment=node['segment'], node_index=node['node_index'], depth=node['depth'])
            for node in structure['accepted_nodes'][:final_nodes]]
        structure['final_realized_input_count'] = final_nodes
        structure['final_realized_nonroot_count'] = max(0, final_nodes - 1)

    def metrics(self):
        return {'q1_tree_survival_structure_' + key: value for key, value in self.counts.items()}

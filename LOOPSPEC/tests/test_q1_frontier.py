from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.echo_tree import EchoQ1Tree, refill_tree_with_context_logits
from sglang_recurrent.loopspec.q1_frontier import FrozenProposalTree, Q1FrontierLedger, ReadOnlyWitnessMemory
from test_q1_computed import executor


def tree(paths, *, width=8, computed=None):
    prefixes = sorted({tuple(path[:n]) for path in paths for n in range(1, len(path) + 1)}, key=lambda p: (len(p), p))
    nodes = {p: i for i, p in enumerate(prefixes)}
    raw = NS(tokens=tuple(p[-1] for p in prefixes), node_count=len(prefixes),
        paths=tuple(tuple(nodes[tuple(p[:n])] for n in range(1, len(p) + 1)) for p in paths),
        draft_topk=tuple(tuple(q[-1] for q in prefixes if q[:-1] == p) for p in prefixes),
        draft_topk_sources=('test',) * len(prefixes))
    return FrozenProposalTree.capture(raw, width, context=(10, 20, 30), computed=computed)


def lane(context=(10, 20, 30), branch=1, cohort=(1, 3)):
    return NS(context=context, index=len(context), token=context[-1], branch=branch,
        prefetched_q1=NS(coverage_cohort=cohort))


def setup(*, baseline=None, alternative=None, limit=6, **kwargs):
    ledger = Q1FrontierLedger(**kwargs)
    baseline = baseline or tree([(30, 40, 60), (30, 50)])
    alternative = alternative or tree([(30, 40, 42), (30, 50)])
    ident = ledger.launch(lane(), baseline, {p: alternative for p in ledger.POLICIES},
        cycle=1, max_accept=limit, budget=8)
    return ledger, ident


def commit(ledger, context, token, cycle=5):
    ledger.committed(lane(context), token, cycle=cycle)


def test_only_first_live_miss_counts_after_bonus_input_itself_reaches_final():
    m, ident = setup()
    m.selected(ident, (30, 40), 42, cycle=2)
    m.cache_used(lane((10, 20, 30, 40)))
    commit(m, (10, 20, 30), 40)
    commit(m, (10, 20, 30, 40), 42)
    assert not m.records and not m.gains['repair']
    commit(m, (10, 20, 30, 40, 42), 70)
    r = m.records[0]
    assert r['outcome'] == 'live_frontier' and r['frontier_depth'] == 2
    assert r['final_cached_nonroot_offsets'] == [1]
    assert r['variants']['repair']['eligible_opportunity']
    assert m.gains['repair'] == {5}
    assert m.counts['calls'] == m.counts['finished'] == 1


@pytest.mark.parametrize('case,outcome', [
    ('ancestor', 'ancestor_lost'), ('prefix', 'prefix_rejected'),
    ('bonus', 'bonus_rejected'), ('eos_or_limit', 'censored_frontier'),
    ('early_stop', 'censored_prefix')])
def test_wrong_ancestor_earlier_final_rejection_and_eos_are_not_rewards(case, outcome):
    m, ident = setup()
    m.selected(ident, (30, 40), 42, cycle=2)
    if case == 'ancestor':
        commit(m, (10, 20), 99)
    elif case == 'prefix':
        commit(m, (10, 20, 30), 99)
    elif case != 'early_stop':
        commit(m, (10, 20, 30), 40)
        commit(m, (10, 20, 30, 40), 99 if case == 'bonus' else 42)
    m.close(cycle=6)
    assert m.records[0]['outcome'] == outcome
    assert not m.gains['repair']
    assert not m.records[0]['variants']['repair']['eligible_opportunity']


@pytest.mark.parametrize('limit,path,stop', [(1, (30,), 'accept_limit'),
    (6, (30, 50), 'candidate_leaf')])
def test_budget_or_depth_exhaustion_is_not_a_candidate_miss(limit, path, stop):
    m, ident = setup(limit=limit)
    m.selected(ident, path, 42, cycle=2)
    context = (10, 20, 30)
    for token in (*path[1:], 42):
        commit(m, context, token)
        context += (token,)
    m.close(cycle=6)
    assert m.records[0]['stop_reason'] == stop
    assert m.records[0]['outcome'] == 'shape_censored' and not m.gains['repair']


@pytest.mark.parametrize('reason', ['prefix_cut', 'wider', 'computed'])
def test_allocation_must_keep_live_prefix_fit_same_graph_and_add_uncomputed_input(reason):
    baseline = tree([(30, 40, 60), (30, 50)], width=4)
    alt = tree([(30, 50, 42)] if reason == 'prefix_cut' else [(30, 40, 42), (30, 50)],
        width=8 if reason == 'wider' else 4,
        computed=lambda ctx: reason == 'computed' and ctx == (10, 20, 30, 40, 42))
    m, ident = setup(baseline=baseline, alternative=alt)
    m.selected(ident, (30, 40), 42, cycle=2)
    m.cache_used(lane((10, 20, 30, 40), branch=99))
    for context, token in [((10, 20, 30), 40), ((10, 20, 30, 40), 42), ((10, 20, 30, 40, 42), 70)]:
        commit(m, context, token)
    r = m.records[0]['variants']['repair']
    assert not r['eligible_opportunity'] and not m.gains['repair']
    assert r['cuts_final_prefix'] == (reason == 'prefix_cut')
    assert m.losses['repair'] == ({4} if reason == 'prefix_cut' else set())


def test_same_token_different_full_context_is_not_actual_cache_consumption():
    m, ident = setup()
    m.selected(ident, (30, 40), 42, cycle=2)
    m.cache_used(lane((99, 20, 30, 40)))
    assert not m.active[ident].reused
    with pytest.raises(ValueError, match='origin'):
        m.committed(NS(context=(10, 20, 30), index=4), 40, cycle=3)


def test_same_prefix_other_cohort_is_not_the_physical_cache_owner():
    m, first = setup()
    template = m.active[first]
    second = m.launch(lane(branch=2), template.tree, template.alternatives,
        cycle=1, max_accept=6, budget=8)
    for ident in (first, second):
        m.selected(ident, (30, 40), 42, cycle=2)
    m.cache_used(lane((10, 20, 30, 40), branch=99, cohort=(2, 3)))
    assert not m.active[first].reused and m.active[second].reused == {1}
    m.cache_used(lane((10, 20, 30, 40), cohort=None))
    assert m.counts['cache_use_missing_owner'] == 1 and not m.active[first].reused


def test_late_selection_unique_positions_and_closure_conservation():
    m, first = setup()
    template = m.active[first]
    second = m.launch(lane(branch=2), template.tree, template.alternatives,
        cycle=1, max_accept=6, budget=8)
    for context, token in [((10, 20, 30), 40), ((10, 20, 30, 40), 42), ((10, 20, 30, 40, 42), 70)]:
        commit(m, context, token)
    for ident in (first, second):
        m.selected(ident, (30, 40), 42, cycle=6)
    assert m.counts['repair_live_eligible_opportunity'] == 2 and m.gains['repair'] == {5}
    before = m.metrics()
    m.close(cycle=7)
    m.close(cycle=8)
    assert m.metrics() == before and not m.active


def test_selection_identity_and_order_fail_closed():
    m, ident = setup()
    for tokens, next_token in [((99,), 42), ((30, 41), 42), ((30,), 40)]:
        with pytest.raises(ValueError):
            m.selected(ident, tokens, next_token, cycle=2)
    commit(m, (10, 20, 30), 40)
    with pytest.raises(ValueError, match='ordered'):
        commit(m, (10, 20, 30, 40, 42), 70)
    m.close(cycle=6)
    assert m.records[0]['outcome'] == 'unselected'


def test_read_only_alternative_retrieval_preserves_all_memory_and_receipts():
    ex = executor(context_witness_mode='shadow', suffix_backoff=1, suffix_min_support=1)
    m = ex.tree_memory
    m.commit((1, 2, 3), (90, 91, 92), 4, cycle=1)
    m.context_witness.publish((1, 2, 3), (10, 11, 12), 10,
        input_index=1, position=3, source='ordinary', available_cycle=1)
    before = repr(vars(m)), deepcopy(vars(m.context_witness)), deepcopy(vars(m.computed_logits))
    query = (1, 2, 3, 4, 3)
    rows = [ReadOnlyWitnessMemory(m, policy).lookup_topk(query, current_cycle=2)[0]
            for policy in ('baseline', 'context', 'mix', 'repair')]
    assert rows == [(90, 91, 92), (10, 11, 12), (10, 11, 12), (90, 91, 10)]
    assert before == (repr(vars(m)), vars(m.context_witness), vars(m.computed_logits))
    with pytest.raises(ValueError, match='read-only'):
        m.context_witness.choose(query, None, mode='repair')


@pytest.mark.parametrize('budget,depth', [(4, 3), (8, 6), (16, 14)])
def test_runtime_freezes_same_budget_builder_and_never_changes_cache(budget, depth):
    ex = executor(context_witness_mode='shadow')
    ex._q1_frontier = Q1FrontierLedger()
    ex.request.runner = NS(decode_cuda_graph_runner=NS(q1_tree_graph_width=
        lambda n: next(w for w in (1, 4, 8, 16) if w >= n)))
    history = NS(candidates=[[3, 4, 5], [3, 6]])
    arguments = dict(root_token=3, context=(1, 2, 3), branch_overlay=(), current_cycle=5,
        max_nodes=budget, breadth=4, spine_first=True, max_depth=depth,
        spine_reserve_nodes=2, q1_priority=True)
    buffer, _ = refill_tree_with_context_logits(history, memory=ex.tree_memory, **arguments)
    actual = EchoQ1Tree.from_buffer(buffer, 3)
    before = deepcopy(vars(ex.tree_memory.context_witness)), repr(vars(ex.tree_memory))
    ident = ex._capture_q1_frontier(lane((1, 2, 3)), history, arguments, actual, max_accept=depth)
    cohort = ex._q1_frontier.active[ident]
    assert cohort.tree.tokens == actual.tokens and cohort.max_accept == depth
    assert all(len(tree.tokens) <= budget for tree in cohort.alternatives.values())
    assert before == (vars(ex.tree_memory.context_witness), repr(vars(ex.tree_memory)))
    with pytest.raises(RuntimeError, match='topology'):
        ex._capture_q1_frontier(lane((1, 2, 3)), history, arguments,
            replace(actual, sources=('wrong',)), max_accept=depth)


def test_records_capacity_is_reported_and_active_capacity_fails_closed():
    m, ident = setup(max_active=1, max_records=1)
    template = m.active[ident]
    with pytest.raises(RuntimeError, match='capacity'):
        m.launch(lane(), template.tree, template.alternatives, cycle=1, max_accept=6, budget=8)
    m.close(cycle=2)
    m.launch(lane(), template.tree, template.alternatives, cycle=3, max_accept=6, budget=8)
    m.close(cycle=4)
    assert len(m.records) == 1 and m.counts['records_dropped'] == 1


def test_runtime_freezes_before_launch_and_scores_before_new_readout_publication():
    import inspect
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
    launch = inspect.getsource(LosslessLoopSpecExecutor.launch_prefetch_q1_tree)
    finish = inspect.getsource(LosslessLoopSpecExecutor.finish_prefetch_q1_tree)
    assert launch.index('self._capture_q1_frontier(') < launch.index('self.request.launch_q1_tree(')
    assert finish.index('frontier.selected(') < finish.index('self._publish_computed_q1_path(')

import os
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from sglang_recurrent.loopspec.ordinary_causal import causal_cursor_views, equal_stage_edge, causal_stage_ready, cached_birth_budget
from sglang_recurrent.loopspec.branching.manager import TimelineCursor
from sglang_recurrent.loopspec.pipeline import (
    PipelineLane, PipelineResult, PipelineSchedule, PrefetchedQ1Node,
    _fill_raven_ordinary_q1_suffix, continue_pipelined,
)


class Manager:
    def __init__(self):
        self.cursors = {0: TimelineCursor(0, 300)}
    def get_or_create_cursors(self, role, stages, branches, parents):
        branch, parent = branches[0], parents[0]
        if branch not in self.cursors:
            original = self.cursors[parent]
            self.cursors[branch] = TimelineCursor(len(self.cursors), original.seq_len,
                pending_parent_req_pool_idx=original.req_pool_idx)
        return [self.cursors[branch]]


def test_causal_cursor_uploads_resolve_reverse_order_without_owning_ancestor_slots():
    manager = Manager()
    cursors, views = causal_cursor_views(manager, 'core', [5, 5, 5], [3, 1, 2], [2, 0, 1], [302, 300, 301])
    assert [c.seq_len for c in cursors] == [302, 300, 301]
    assert [v.pending_parent_req_pool_idx for v in views] == [-3, 0, -2]
    assert all(not c.owned_kv_slots for c in cursors)
    assert all(c.pending_parent_req_pool_idx >= 0 for c in cursors)
    with pytest.raises(ValueError, match='position'):
        causal_cursor_views(Manager(), 'core', [5, 5], [1, 2], [0, 1], [300, 302])
    manager.cursors[3].owned_kv_slots = [99]
    with pytest.raises(RuntimeError, match='stale'):
        causal_cursor_views(manager, 'core', [5], [3], [2], [305])


def test_edge_requires_actual_q1_token_full_context_state_and_equal_stage():
    parent = PipelineLane(2, 1, 7, state=1, branch=1, context=(7,), first_token=8)
    child = PipelineLane(2, 2, 8, state=2, parent_branch=1, origin_stage=1, context=(7, 8))
    assert equal_stage_edge(parent, child, 1)
    child.origin_stage = 7
    assert not equal_stage_edge(parent, child, 1)
    child.origin_stage = 1
    child.context = (0, 8)
    assert not equal_stage_edge(parent, child, 1)


def test_suspended_same_stage_producer_holds_all_descendants_but_not_older_ready_roles():
    root = PipelineLane(20, 1, 7, state=1, branch=1, context=(7,), first_token=8)
    child = PipelineLane(20, 2, 8, state=2, branch=2, parent_branch=1,
        origin_stage=0, context=(7, 8), first_token=9)
    grandchild = PipelineLane(20, 3, 9, state=3, branch=3, parent_branch=2,
        origin_stage=0, context=(7, 8, 9))
    by_branch = {1: root, 2: child, 3: grandchild}
    parents = {1: None, 2: 1, 3: 2}
    assert causal_stage_ready(grandchild, by_branch, parents, 0)
    assert not causal_stage_ready(grandchild, by_branch, parents, 0, {2})
    assert not causal_stage_ready(grandchild, by_branch, parents, 0, {1})
    root.stage, child.stage, grandchild.stage = 22, 21, 20
    assert causal_stage_ready(grandchild, by_branch, parents, 0, {2})


def test_checked_computed_correction_can_form_a_same_stage_causal_fork():
    owner=PipelineLane(8,1,7,state=1,branch=1,context=(90,7),first_token=8)
    greedy=PipelineLane(8,2,8,state=2,branch=2,parent_branch=1,origin_stage=7,
        context=(90,7,8))
    repair=PipelineLane(8,2,9,state=3,branch=3,parent_branch=1,origin_stage=7,
        context=(90,7,9),first_token=10,q1_repair_dormant=True)
    tail=PipelineLane(8,3,10,state=4,branch=4,parent_branch=3,origin_stage=7,
        context=(90,7,9,10))
    rows={r.branch:r for r in (owner,greedy,repair,tail)}
    parents={1:None,2:1,3:1,4:3}
    assert not equal_stage_edge(owner,repair,7)
    assert not causal_stage_ready(tail,rows,parents,7)
    repair.q1_repair_computed_causal=True
    assert equal_stage_edge(owner,repair,7)
    assert causal_stage_ready(repair,rows,parents,7)
    assert causal_stage_ready(tail,rows,parents,7)
    assert not causal_stage_ready(tail,rows,parents,7,{1})
    assert not causal_stage_ready(tail,rows,parents,7,{3})
    owner.stage=0
    assert not causal_stage_ready(repair,rows,parents,7)
    owner.stage=8
    repair.context=(0,9)
    assert not equal_stage_edge(owner,repair,7)
    repair.context=(90,7,9)
    repair.state=None
    assert not equal_stage_edge(owner,repair,7)


def test_causal_role_mapping_separates_computed_correction_and_greedy_siblings():
    manager=Manager()
    # Reverse-topological input, ordinary slots and virtual prefix sources.
    cursors,views=causal_cursor_views(manager,'core',[8]*4,[4,3,2,1],
        [3,1,1,0],[302,301,301,300])
    assert [v.pending_parent_req_pool_idx for v in views]==[-2,-4,-4,0]
    assert [v.seq_len for v in views]==[302,301,301,300]
    assert len({v.req_pool_idx for v in views})==4
    assert all(not c.owned_kv_slots for c in cursors)


def test_same_batch_prefix_is_not_reported_as_missing_physical_kv():
    from sglang_recurrent.loopspec.raven_refill import refill_dependency_snapshot
    parent = PipelineLane(18, 32, 7, state=1, branch=31, context=(7,), first_token=8)
    child = PipelineLane(18, 33, 8, state=2, branch=32, parent_branch=31,
        origin_stage=1, context=(7, 8))
    node = lambda core: NS(pre_cursors={}, post_cursors={}, core_cursors=core)
    manager = NS(_branch_nodes={31: node({18: TimelineCursor(1, 35)}), 32: node({})})
    snapshot = refill_dependency_snapshot(child, (parent, child), {31: None, 32: 31}, manager,
        prefill_len=3, stages=32, step_size=2, proposal_stage=1, endpoints=(1, 15, 31), causal_wide=True)
    assert snapshot['ancestor_holds'] == []
    assert len(snapshot['same_batch_ancestors']) == 1
    assert snapshot['missing_next_roles'] == []
    assert all(row['prefix_source'] == 'same_batch_parent' for row in snapshot['next_roles'])


def test_ledger_records_actual_ordinary_commits_separately_from_block_outputs(tmp_path):
    import json
    from sglang_recurrent.loopspec.block_ledger import BlockPipelineLedger
    ledger = BlockPipelineLedger(str(tmp_path), (1,), 4)
    ledger.offer(branch=1, parent_branch=0, index=1, tokens=(2, 3),
        tree_path_length=2, tree_node_count=16, cycle=1)
    for index, cycle in ((1, 10), (2, 10), (3, 11)):
        ledger.ordinary_final(PipelineLane(7, index, index, branch=index, parent_branch=index-1),
            PipelineResult(index, index+1, accepted_stage=0), cycle)
    ledger.mark(1, status='ordinary_causal_final_reused')
    ledger.mark_if_open(1, status='discarded')
    payload = json.loads(ledger.write([1, 2, 3, 4], {}).read_text())
    assert [len(batch['rows']) for batch in payload['ordinary_final_batches']] == [2, 1]
    assert payload['blocks'][0]['status'] == 'ordinary_causal_final_reused'


def test_cache_births_do_not_execute_or_authorize_final_and_keep_normal_tail_birth():
    nodes = [PrefetchedQ1Node(i, i, i + 1, i + 100) for i in range(2, 6)]
    root = PipelineLane(1, 1, 1, state=1, branch=0, context=(1,), first_token=2)
    head = PipelineLane(0, 2, 2, state=2, branch=1, parent_branch=0, origin_stage=0,
        context=(1, 2), prefetched_q1=nodes[0], prefetched_q1_suffix=tuple(nodes[1:]))
    calls = []
    ex = NS(ordinary_causal_active=True, schedule=PipelineSchedule(32, 1, 16),
        _pending_raven_q1_blocks={}, q1_tree_reused_rows=0, ordinary_causal_births=0,
        materialize_prefetched_q1=lambda lane: calls.append(lane.token),
        should_prefetch_q1_tree=lambda _: True, echo_q1_tree_depth=6)
    following, parents = [root, head], {0: None, 1: 0}
    branch = _fill_raven_ordinary_q1_suffix(ex, following, parents, 2, 30)
    assert branch == 6
    assert [x.stage for x in following] == [1, 1, 1, 1, 1, 0]
    assert [x.token for x in following] == [1, 2, 3, 4, 5, 6]
    assert all(x.raven_block_tail_prediction is None for x in following)
    assert calls == [3, 4, 5]
    assert following[-1].pending_q1_tree_max_accept == 6
    assert ex.ordinary_causal_births == 4


@pytest.mark.parametrize('value,available,expected',[('6',14,6),('full',14,14),('full',0,0),('6',3,3)])
def test_cached_birth_budget_uses_only_existing_cache(value,available,expected):
    assert cached_birth_budget(value,available)==expected


@pytest.mark.parametrize('stages,step,second',[(8,1,4),(24,2,6),(48,3,8)])
def test_full_cached_births_preserve_same_stage_chain_and_capacity(stages,step,second,monkeypatch):
    monkeypatch.setenv('LOOPSPEC_RAVEN_ORDINARY_CAUSAL_BIRTHS','full')
    for width,capacity,limit in [(14,200,100),(14,10,100),(14,200,9)]:
        nodes=[PrefetchedQ1Node(i+2,i+2,i+3,i+100) for i in range(width)]
        root=PipelineLane(step,1,1,state=1,branch=0,context=(1,),first_token=2)
        head=PipelineLane(0,2,2,state=2,branch=1,parent_branch=0,origin_stage=step-1,
            context=(1,2),prefetched_q1=nodes[0],prefetched_q1_suffix=tuple(nodes[1:]))
        calls=[]
        schedule=NS(proposal_stage=step-1,max_rows=capacity)
        ex=NS(ordinary_causal_active=True,schedule=schedule,_pending_raven_q1_blocks={},
            q1_tree_reused_rows=0,ordinary_causal_births=0,echo_q1_tree_depth=14,
            materialize_prefetched_q1=lambda lane:calls.append(lane.token),
            should_prefetch_q1_tree=lambda lane:False)
        following,parents=[root,head],{0:None,1:0}
        _fill_raven_ordinary_q1_suffix(ex,following,parents,2,limit)
        assert len(following)<capacity
        consumed=[row for row in following[1:] if row.stage==step]
        assert all(row.prefetched_q1 is None and row.state is not None for row in consumed)
        assert all(equal_stage_edge(a,b,step-1) for a,b in zip(following,consumed))
        assert all(row.raven_block_tail_prediction is None for row in following)
        assert consumed[-1].index<=limit
        if capacity==200 and limit==100:
            assert len(consumed)==14 and len(calls)==13
            assert ex.ordinary_causal_deferred_cached_birth_rows==0
            assert ex.ordinary_causal_max_cached_birth_width==14
        if capacity==10:
            assert ex.ordinary_causal_deferred_cached_birth_rows>0


@pytest.mark.parametrize('stages,stride,second', [(4, 1, 2), (8, 1, 4), (12, 2, 3), (18, 3, 3)])
@pytest.mark.parametrize('cached_width',[3,14])
@pytest.mark.parametrize('birth_budget',['6','full'])
def test_ordinary_same_stage_finals_commit_in_parent_order_and_reject_wrong_descendants(
        stages,stride,second,cached_width,birth_budget,monkeypatch):
    monkeypatch.setenv('LOOPSPEC_RAVEN_ORDINARY_CAUSAL_BIRTHS',birth_budget)
    class Executor:
        schedule = PipelineSchedule(8, 1, 4)
        ordinary_causal_active = True
        ordinary_causal_births = 0
        q1_tree_reused_rows = 0
        echo_q1_tree = True
        echo_q1_tree_depth = 3
        _pending_raven_q1_blocks = {}
        def __init__(self, reject):
            self.cycles = 0
            self.reject = reject
        def should_stop(self, _): return False
        def retain_branches(self, *args): pass
        def should_prefetch_q1_tree(self, _): return False
        def materialize_prefetched_q1(self, lane): pass
        def forward(self, lanes):
            self.cycles += 1
            results = []
            for lane in lanes:
                end = lane.stage + self.schedule.step_size - 1
                prediction = lane.token + 1
                if end == self.schedule.stages - 1 and self.reject and lane.index == 9:
                    prediction = 99
                if end == self.schedule.proposal_stage:
                    lane.prefetched_q1_suffix = tuple(PrefetchedQ1Node(
                        lane.token + i, lane.branch + i + 100, lane.token + i + 1, i)
                        for i in range(1, cached_width+1))
                results.append(PipelineResult(lane.state or lane.branch, prediction,
                    proposed=end == self.schedule.proposal_stage,
                    accepted_stage=self.schedule.proposal_stage if end == self.schedule.stages - 1
                                   and prediction == lane.token + 1 else None))
            return results
    for reject in (False, True):
        ex = Executor(reject)
        ex.schedule = PipelineSchedule(stages, stride, second)
        actual = continue_pipelined(1, 28, ex)
        expected = list(range(1, 29)) if not reject else list(range(1, 10)) + list(range(99, 118))
        assert actual == expected
        assert ex.ordinary_causal_births > 0
        if not reject:
            assert ex.cycles < ex.schedule.depth + 27


@pytest.mark.skipif(os.environ.get('LOOPSPEC_RUN_GPU_TESTS') != '1', reason='explicit unsandboxed CUDA test')
def test_gpu_causal_mapping_is_race_free_with_reverse_rows_and_sibling_branches():
    from sglang_recurrent.loopspec.graph_ops import update_causal_request_mapping
    mapping = torch.full((8, 512), -123, dtype=torch.int32, device='cuda')
    mapping[0, :300] = torch.arange(300, device='cuda')
    # reverse row order: descendant branch3, root1, child2, sibling4.
    destinations, sources = [3, 1, 2, 4], [-3, 0, -2, -2]
    positions, slots = [302, 300, 301, 301], [903, 901, 902, 904]
    tensor = lambda x: torch.tensor(x, dtype=torch.int64, device='cuda')
    for _ in range(20):
        update_causal_request_mapping(mapping, tensor(destinations), tensor(sources),
            tensor(positions), tensor(positions), tensor(slots))
    expected = torch.arange(300, dtype=torch.int32)
    torch.testing.assert_close(mapping[3, :300].cpu(), expected)
    assert mapping[3, 300:304].tolist() == [901, 902, 903, -123]
    assert mapping[4, 300:303].tolist() == [901, 904, -123]

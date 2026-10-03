from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.pipeline import PipelineLane
from sglang_recurrent.loopspec.ordinary_patch import ordinary_patch_plan, ordinary_patch_kv_ready
from sglang_recurrent.loopspec.ordinary_patch import CommittedWaitAudit


def cohort(stages=32, step=1):
    root = PipelineLane(stages-step, 10, 7, state=1, branch=1, context=(7,), first_token=8)
    children = [PipelineLane(stages-4*step, 11+i, 8+i, state=2+i, branch=2+i,
        parent_branch=1+i, origin_stage=step-1, first_token=9+i,
        context=tuple(range(7, 9+i))) for i in range(3)]
    return [root, *children]


@pytest.mark.parametrize('stages,step', [(8,1),(16,2),(24,3),(32,1),(48,2)])
def test_critical_only_advances_final_authorized_contiguous_equal_deadline_prefix(stages, step):
    rows=cohort(stages,step)[1:]
    receipt=(1,11,8,(7,8))
    result=ordinary_patch_plan(rows,stages=stages,step_size=step,proposal_stage=step-1,
        endpoints=(step-1,stages//step//2*step-1,stages-1),batches=4,
        maximum_rows=6,window=32,policy='critical',committed_parent=receipt)
    assert [stage for _,stage in result] == list(range(stages-4*step,stages-step,step))
    assert all(tuple(row.branch for row in group)==(2,3,4) for group,_ in result)
    assert [row.stage for row in rows]==[stages-4*step]*3


@pytest.mark.parametrize('fault', ['receipt','truncated','readout','pending','early'])
def test_critical_rejects_no_real_root_or_debt_transfer_or_readout_cross(fault):
    rows=cohort()[1:]
    receipt=(1,11,8,(7,8))
    width=6
    if fault=='receipt':receipt=(1,11,8,(99,8))
    if fault=='truncated':width=2
    if fault=='readout':
        for row in rows:row.stage=15
    if fault=='pending':rows[0].pending_q1_tree_max_accept=6
    if fault=='early':rows[0].stage=0
    assert not ordinary_patch_plan(rows,stages=32,step_size=1,proposal_stage=0,
        endpoints=(0,15,31),batches=4,maximum_rows=width,window=32,policy='critical',
        committed_parent=receipt)


def test_critical_admits_single_real_q2_correction_root_but_not_one_step_chase():
    row=cohort()[1]
    row.stage=16
    row.origin_stage=15
    def make():
        return ordinary_patch_plan([row],stages=32,step_size=1,proposal_stage=0,
            endpoints=(0,15,31),batches=4,maximum_rows=6,window=32,policy='critical',
            committed_parent=(1,11,8,(7,8)))
    assert [start for _,start in make()]==[16,17,18,19]
    row.stage=30
    assert not make()


@pytest.mark.parametrize('stages,step',[(8,1),(16,2),(24,3),(32,1),(48,2)])
def test_window_catches_lagging_suffix_not_the_already_leading_confirmed_root(stages,step):
    rows=cohort(stages,step)
    result=ordinary_patch_plan(rows,stages=stages,step_size=step,proposal_stage=step-1,
        endpoints=(step-1,stages//2-1,stages-1),batches=4,maximum_rows=6,window=32,policy='window',
        committed_parent=(None,10,7,(7,)))
    assert [stage for _,stage in result]==list(range(stages-4*step,stages-step,step))
    assert all(tuple(row.branch for row in group)==(2,3,4) for group,_ in result)


def test_window_does_not_count_an_unadvanced_younger_row_as_window_saving():
    rows=cohort()
    rows.append(PipelineLane(27,14,11,state=5,branch=5,parent_branch=4,
        origin_stage=0,context=(7,8,9,10,11)))
    assert not ordinary_patch_plan(rows,stages=32,step_size=1,proposal_stage=0,
        endpoints=(0,15,31),batches=4,maximum_rows=6,window=32,policy='window',
        committed_parent=(None,10,7,(7,)))


def test_wait_audit_attributes_speculative_patch_only_after_exact_final_selection():
    row=cohort()[1]
    audit=CommittedWaitAudit(32,1)
    audit.patched([row],3)
    row.stage=31
    audit.selected(row,10,final_ready=True)
    audit.committed(row,10)
    assert audit.counts['patched_roots']==1
    assert audit.counts['patched_wait_cycles']==0
    assert audit.counts['patched_estimated_wait_cycles']==3


def test_detached_inherited_kv_requires_real_receipt_physical_cursor_and_exact_position():
    row=cohort()[1]
    cursor=NS(seq_len=14,pending_parent_req_pool_idx=None)
    node=NS(parent=None,core_cursors={28:cursor})
    manager=NS(_branch_nodes={row.branch:node})
    receipt=(1,11,8,(7,8))
    def check():
        return ordinary_patch_kv_ready([row],28,manager,step_size=1,prefill_len=3,committed_parent=receipt)
    assert check()
    node.parent=NS()
    assert not check()
    node.parent=None
    cursor.pending_parent_req_pool_idx=12
    assert not check()
    cursor.pending_parent_req_pool_idx=None
    cursor.seq_len=15
    assert not check()
    cursor.seq_len=14
    assert not ordinary_patch_kv_ready([row],28,manager,step_size=1,prefill_len=3)


def test_wait_audit_never_counts_uncommitted_final_rows_and_separates_estimate(tmp_path):
    row=cohort()[1]
    audit=CommittedWaitAudit(32,1,str(tmp_path))
    audit.selected(row,10)
    audit.patched([row],3)
    audit.committed(cohort()[2],11)  # speculative sibling/descendant is not a root commit
    assert not audit.counts
    audit.committed(row,11)
    metrics=audit.metrics()
    assert metrics['raven_ordinary_wait_patched_wait_cycles']==1
    assert metrics['raven_ordinary_wait_patched_estimated_wait_cycles']==4
    assert metrics['raven_ordinary_wait_patched_core_steps']==3
    assert len(list(tmp_path.glob('*.json')))==1
    audit.metrics()
    assert len(list(tmp_path.glob('*.json')))==1


def test_wait_milestone_counts_actual_committed_completion_prefix_not_input_index():
    row=cohort()[1]
    row.index=63
    audit=CommittedWaitAudit(32,1)
    audit.selected(row,10)
    other=cohort()[2]
    other.index=63
    audit.committed(other,12,100)
    assert audit.metrics()['raven_ordinary_wait_prefix64_cycle']==0
    audit.committed(row,13,102)
    assert audit.metrics()['raven_ordinary_wait_prefix64_cycle']==13
    assert audit.metrics()['raven_ordinary_wait_prefix64_core_replays']==102


def test_fused_executor_preserves_same_rows_iterations_and_readout_boundary():
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
    from sglang_recurrent.loopspec.pipeline import PipelineSchedule
    rows=cohort()[1:]
    calls=[]
    graph=NS(shapes={3:object()},execute=lambda request,*args:calls.append(args))
    cursors={stage:NS(seq_len=14,pending_parent_req_pool_idx=None) for stage in range(28,31)}
    request=NS(prefill_len=3,branch_manager=NS(_branch_nodes={1:NS(core_cursors=cursors)}),
        runner=NS(decode_cuda_graph_runner=NS(raven_ordinary_patch_graphs={3:graph})),
        ordinary_core_graph_launches=0,ordinary_core_fused_cycles=0)
    ex=NS(ordinary_patch_batches=4,ordinary_causal_active=True,_pending_raven_q1_blocks={},
        schedule=PipelineSchedule(32,1,16),ordinary_patch_rows=6,ordinary_patch_window=32,
        ordinary_patch_policy='critical',_ordinary_patch_committed_parent=(1,11,8,(7,8)),
        _ordinary_patch_fused=True,
        request=request,metrics={'recurrent_rows':0},endpoint_kind={0:'q1',15:'q2',31:'final'},
        ordinary_patch_counts=dict.fromkeys(
            ('batches','core_rows','core_launches','aligned_rows','joined_final_rows','kv_skips','host_seconds'),0))
    cycle=NS(start_stages=[28]*3,end_stages=[28]*3,endpoints={})
    LosslessLoopSpecExecutor._patch_ordinary_cohort(ex,rows,cycle)
    assert len(calls)==1 and calls[0][0]==[28]*3
    assert ex.metrics['recurrent_rows']==9
    assert request.ordinary_core_graph_launches==1
    assert request.ordinary_core_model_batches==3
    assert ex.ordinary_patch_counts['batches']==3
    assert ex.ordinary_patch_counts['core_launches']==1
    assert [row.stage for row in rows]==[31]*3
    assert cycle.endpoints=={i:'final' for i in range(3)}


def test_fusion_uses_largest_captured_prefix_divisible_by_real_k():
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
    from sglang_recurrent.loopspec.pipeline import PipelineSchedule
    rows=cohort(32,2)[1:]
    calls=[]
    def graph(size):
        return NS(shapes={3:object()},execute=lambda request,*args:calls.append((size,args[0])))
    graphs={2:graph(2),3:graph(3),4:graph(4)}
    cursors={stage:NS(seq_len=14,pending_parent_req_pool_idx=None) for stage in range(24,30)}
    request=NS(prefill_len=3,branch_manager=NS(_branch_nodes={1:NS(core_cursors=cursors)}),
        runner=NS(decode_cuda_graph_runner=NS(raven_ordinary_patch_graphs=graphs)),
        ordinary_core_graph_launches=0,ordinary_core_fused_cycles=0)
    ex=NS(ordinary_patch_batches=4,ordinary_causal_active=True,_pending_raven_q1_blocks={},
        schedule=PipelineSchedule(32,2,8),ordinary_patch_rows=6,ordinary_patch_window=32,
        ordinary_patch_policy='critical',_ordinary_patch_committed_parent=(1,11,8,(7,8)),
        _ordinary_patch_fused=True,request=request,metrics={'recurrent_rows':0},
        endpoint_kind={1:'q1',15:'q2',31:'final'},ordinary_patch_counts=dict.fromkeys(
            ('batches','core_rows','core_launches','aligned_rows','joined_final_rows','kv_skips','host_seconds'),0))
    cycle=NS(start_stages=[24]*3,end_stages=[25]*3,endpoints={})
    LosslessLoopSpecExecutor._patch_ordinary_cohort(ex,rows,cycle)
    assert calls==[(4,[24]*3),(2,[28]*3)]
    assert ex.metrics['recurrent_rows']==18
    assert request.ordinary_core_graph_launches==2
    assert ex.ordinary_patch_counts['batches']==3
    assert [row.stage for row in rows]==[30]*3
    assert cycle.endpoints=={i:'final' for i in range(3)}


def plan(rows, stages=32, step=1, batches=4, maximum_rows=6):
    return ordinary_patch_plan(rows, stages=stages, step_size=step,
        proposal_stage=step-1, endpoints=(step-1, stages//2-1, stages-1),
        batches=batches, maximum_rows=maximum_rows, window=6, policy='bounded')


@pytest.mark.parametrize('stages,step', [(8,1),(12,2),(18,3),(32,1)])
def test_only_actual_missing_core_iterations_are_planned_without_changing_state(stages, step):
    rows = cohort(stages,step)
    before = [(row.stage,row.state,row.parent_branch) for row in rows]
    result = plan(rows,stages,step)
    assert all(all(row is not rows[0] for row in group) for group,_ in result)
    assert len(result) <= 3
    for group,start in result:
        assert len(group) == 3
        assert not any(start <= endpoint < start+step for endpoint in (step-1,stages//2-1,stages-1))
        assert start+step <= rows[0].stage
    assert [(row.stage,row.state,row.parent_branch) for row in rows] == before


def test_near_final_cohort_can_align_in_three_passes_without_recomputing_parent():
    rows=cohort()
    result=plan(rows)
    assert [start for _,start in result] == [28,29,30]
    assert [tuple(row.branch for row in group) for group,_ in result] == [(2,3,4)]*3
    assert plan(cohort(),batches=1)[0][1] == 28


@pytest.mark.parametrize('fault', ['q2_origin','context','token','state','endpoint','early','tree'])
def test_patch_excludes_unauthorized_or_readout_crossing_rows(fault):
    rows=cohort()
    if fault=='q2_origin':rows[1].origin_stage=15
    elif fault=='context':rows[1].context=(99,8)
    elif fault=='token':rows[1].token=99
    elif fault=='state':rows[1].state=None
    elif fault=='endpoint':rows[1].stage=15
    elif fault=='early':rows[0].stage=20
    elif fault=='tree':rows[1].pending_q1_tree_max_accept=6
    assert not plan(rows)


def test_budget_caps_the_real_group_without_promoting_any_uncomputed_stage():
    result=plan(cohort(),batches=1,maximum_rows=2)
    assert [row.branch for row in result[0][0]] == [2,3]


def test_external_parent_kv_must_be_finished_and_at_exact_absolute_prefix():
    rows=cohort()
    cursor=NS(seq_len=14,pending_parent_req_pool_idx=None)
    manager=NS(_branch_nodes={1:NS(core_cursors={28:cursor})})
    assert ordinary_patch_kv_ready(rows[1:],28,manager,step_size=1,prefill_len=3)
    for invalid in ('missing','position','pending'):
        source=NS(seq_len=14,pending_parent_req_pool_idx=None)
        if invalid=='position':source.seq_len=13
        if invalid=='pending':source.pending_parent_req_pool_idx=9
        manager._branch_nodes[1].core_cursors={28:source} if invalid!='missing' else {}
        assert not ordinary_patch_kv_ready(rows[1:],28,manager,step_size=1,prefill_len=3)


def test_every_k_step_external_role_is_required():
    rows=cohort(32,2)
    manager=NS(_branch_nodes={1:NS(core_cursors={24:NS(seq_len=14,pending_parent_req_pool_idx=None)})})
    assert not ordinary_patch_kv_ready(rows[1:],24,manager,step_size=2,prefill_len=3)


@pytest.mark.parametrize('ready', [True, False])
def test_executor_counts_every_extra_iteration_and_leaves_readouts_to_normal_batch(ready):
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
    from sglang_recurrent.loopspec.pipeline import PipelineSchedule
    rows=cohort()
    calls=[]
    cursors={stage:NS(seq_len=14,pending_parent_req_pool_idx=None) for stage in range(28,31)}
    if not ready:cursors.pop(28)
    request=NS(prefill_len=3,branch_manager=NS(_branch_nodes={1:NS(core_cursors=cursors)}),
        recurrent_cycle=lambda stages,tokens,branches,parents,slots,k:calls.append(
            (tuple(stages),tuple(branches),tuple(slots),k)))
    ex=NS(ordinary_patch_batches=4,ordinary_causal_active=True,_pending_raven_q1_blocks={},
        schedule=PipelineSchedule(32,1,16),ordinary_patch_rows=6,ordinary_patch_window=6,
        ordinary_patch_policy='final',
        request=request,metrics={'recurrent_rows':0},endpoint_kind={0:'q1',15:'q2',31:'final'},
        ordinary_patch_counts=dict.fromkeys(
            ('batches','core_rows','core_launches','aligned_rows','joined_final_rows','kv_skips','host_seconds'),0))
    cycle=NS(start_stages=[31,28,28,28],end_stages=[31,28,28,28],endpoints={0:'final'})
    LosslessLoopSpecExecutor._patch_ordinary_cohort(ex,rows,cycle)
    assert ex.metrics['recurrent_rows'] == (9 if ready else 0)
    assert ex.ordinary_patch_counts['core_launches'] == (3 if ready else 0)
    assert [stages for stages,_,_,_ in calls] == ([(28,)*3,(29,)*3,(30,)*3] if ready else [])
    assert cycle.start_stages == ([31]*4 if ready else [31,28,28,28])
    assert cycle.endpoints == ({i:'final' for i in range(4)} if ready else {0:'final'})
    assert all(row.raven_block_tail_prediction is None for row in rows)
    assert [row.state for row in rows] == [1,2,3,4]


@pytest.mark.parametrize('failure', ['early_parent','incomplete_budget','tiny_group','q2_crossing'])
def test_final_join_does_not_launch_uncovered_one_row_chases(failure):
    rows=cohort()
    batches=4
    if failure=='early_parent':rows[0].stage=30
    elif failure=='incomplete_budget':batches=2
    elif failure=='tiny_group':rows=rows[:2]
    elif failure=='q2_crossing':
        for row in rows[1:]:row.stage=15
        batches=32
    assert not ordinary_patch_plan(rows,stages=32,step_size=1,proposal_stage=0,
        endpoints=(0,15,31),batches=batches,maximum_rows=6,window=6,policy='final')


@pytest.mark.parametrize('fault',[None,'branch','index','token','context','origin'])
def test_committed_frontier_requires_real_exact_final_authorization(fault):
    rows=cohort()[1:]
    receipt=(1,11,8,(7,8))
    if fault=='branch':receipt=(99,11,8,(7,8))
    elif fault=='index':receipt=(1,12,8,(7,8))
    elif fault=='token':receipt=(1,11,99,(7,8))
    elif fault=='context':receipt=(1,11,8,(99,8))
    elif fault=='origin':rows[0].origin_stage=15
    result=ordinary_patch_plan(rows,stages=32,step_size=1,proposal_stage=0,
        endpoints=(0,15,31),batches=4,maximum_rows=6,window=6,
        policy='frontier',committed_parent=receipt)
    assert bool(result) == (fault is None)
    if result:
        assert [stage for _,stage in result]==[28,29,30]
        assert all([row.stage for row in group]==[28]*3 for group,_ in result)


def test_live_producer_cannot_be_overridden_by_stale_committed_receipt():
    rows=cohort()
    rows[0].stage=20
    assert not ordinary_patch_plan(rows,stages=32,step_size=1,proposal_stage=0,
        endpoints=(0,15,31),batches=4,maximum_rows=6,window=6,
        policy='frontier',committed_parent=(1,11,8,(7,8)))


def test_wide_patch_packs_ready_roles_of_multiple_real_stages_in_one_batch():
    rows=cohort()
    # A younger independent cohort depends on the last row's already-finished
    # stage27 KV, not on that producer's current stage28 hidden/output.
    rows.extend([PipelineLane(27,14,11,state=5,branch=5,parent_branch=4,
        origin_stage=0,context=(7,8,9,10,11),first_token=12),
        PipelineLane(27,15,12,state=6,branch=6,parent_branch=5,
        origin_stage=0,context=(7,8,9,10,11,12))])
    result=ordinary_patch_plan(rows,stages=32,step_size=1,proposal_stage=0,
        endpoints=(0,15,31),batches=1,maximum_rows=48,window=32,policy='wide')
    assert len(result)==1
    group,sources=result[0]
    assert [row.branch for row in group]==[2,3,4,5,6]
    assert sources==(28,28,28,27,27)
    assert [row.stage for row in rows]==[31,28,28,28,27,27]


def test_mixed_stage_selected_parent_does_not_invent_current_role_kv_for_child():
    parent=PipelineLane(28,11,8,state=2,branch=2,parent_branch=1,
        origin_stage=0,context=(7,8),first_token=9)
    child=PipelineLane(27,12,9,state=3,branch=3,parent_branch=2,
        origin_stage=0,context=(7,8,9))
    cursor=lambda position:NS(seq_len=position,pending_parent_req_pool_idx=None)
    manager=NS(_branch_nodes={1:NS(core_cursors={28:cursor(14)}),
        2:NS(core_cursors={})})
    assert not ordinary_patch_kv_ready([parent,child],(28,27),manager,step_size=1,prefill_len=3)
    manager._branch_nodes[2].core_cursors[27]=cursor(15)
    assert ordinary_patch_kv_ready([parent,child],(28,27),manager,step_size=1,prefill_len=3)


def test_k_batch_cannot_read_a_selected_parent_role_from_a_future_offset():
    rows=cohort()
    manager=NS(_branch_nodes={1:NS(core_cursors={28:NS(seq_len=14,pending_parent_req_pool_idx=None),
        29:NS(seq_len=14,pending_parent_req_pool_idx=None)}),2:NS(core_cursors={})})
    assert not ordinary_patch_kv_ready(rows[1:3],(28,29),manager,step_size=2,prefill_len=3)


@pytest.mark.parametrize('step', [1,2,3])
def test_wide_patch_cannot_advance_child_past_an_unpatched_readout_producer(step):
    rows=cohort(24,step)
    rows[0].stage=12-step
    for row in rows[1:]:row.stage=12-step
    result=ordinary_patch_plan(rows,stages=24,step_size=step,proposal_stage=step-1,
        endpoints=(step-1,11,23),batches=2,maximum_rows=48,window=32,policy='wide')
    assert not result

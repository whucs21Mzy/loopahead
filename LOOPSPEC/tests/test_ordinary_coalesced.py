from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.pipeline import PipelineLane, PipelineSchedule
from sglang_recurrent.loopspec.ordinary_coalesced import coalesced_ready_rows


def chain(stage=10, width=4):
    return [PipelineLane(stage, i+1, i+7, state=i+1, branch=i+1,
            parent_branch=i, origin_stage=0, first_token=i+8,
            context=tuple(range(7,8+i))) for i in range(width)]


def manager_for(rows, points):
    # All external parent roles already contain exactly the parent's token.
    return NS(_branch_nodes={row.parent_branch:NS(core_cursors={point:NS(
        seq_len=3+row.index,pending_parent_req_pool_idx=None) for point in points}) for row in rows})


def ready(rows, progress, completed=(), manager=None, step=1):
    return coalesced_ready_rows(rows, progress, set(completed),
        manager=manager or manager_for(rows, range(32)), step_size=step,
        prefill_len=3, proposal_stage=step-1, committed_parent=(0,1,7,(7,)))


@pytest.mark.parametrize('step',[1,2,3])
def test_native_heterogeneous_roles_and_same_batch_exact_q1_chain(step):
    rows=chain(stage=9)
    for row in rows:row.origin_stage=step-1
    assert ready(rows,[9]*4,step=step)==(0,1,2,3)
    assert ready(rows,[12,9,9,6],step=step)==(0,1,2,3)


@pytest.mark.parametrize('fault',['context','token','index','q2'])
def test_invalid_virtual_parent_prunes_descendants_without_allocating(fault):
    rows=chain()
    manager=manager_for(rows,())
    manager._branch_nodes[0].core_cursors[10]=NS(seq_len=4,pending_parent_req_pool_idx=None)
    if fault=='context':rows[1].context=(99,8)
    if fault=='token':rows[1].token=99
    if fault=='index':rows[1].index=99
    if fault=='q2':rows[1].origin_stage=15
    assert ready(rows,[10]*4,manager=manager)==(0,)


def test_frozen_parent_cannot_license_future_core_role_and_no_pending_prefix():
    rows=chain()
    manager=manager_for(rows,())
    assert ready(rows,[16]*4,completed={0},manager=manager)==()
    manager._branch_nodes[1].core_cursors[16]=NS(seq_len=5,pending_parent_req_pool_idx=99)
    assert ready(rows,[16]*4,completed={0},manager=manager)==()
    manager._branch_nodes[1].core_cursors[16].pending_parent_req_pool_idx=None
    assert ready(rows,[16]*4,completed={0},manager=manager)==(1,2,3)


def test_k_offset_never_uses_future_offset_parent_kv():
    rows=chain(width=2)
    assert ready(rows,[10,9],manager=manager_for(rows,()),step=2)==()


@pytest.mark.parametrize('step,stages,q2',[(1,8,4),(2,16,4),(3,24,4),(2,48,12)])
def test_executor_freezes_each_endpoint_and_publishes_only_executed_steps(step,stages,q2):
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
    schedule=PipelineSchedule(stages,step,q2)
    # Root is confirmed; another row reaches q2 on the mandatory pass and
    # must never be advanced past it. Root catches up in broad native batches.
    rows=chain(stage=schedule.second_stage+1-3*step,width=3)
    for row in rows:row.origin_stage=step-1
    rows[2].stage=schedule.second_stage-step+1
    calls=[]
    ex=NS(schedule=schedule,ordinary_coalesced_passes=4,ordinary_coalesced_min_rows=2,
        _ordinary_patch_committed_parent=(0,1,7,(7,)),_ordinary_wait_audit=None,
        endpoint_kind={schedule.proposal_stage:'q1',schedule.second_stage:'q2',stages-1:'final'},
        metrics={'recurrent_rows':0},ordinary_coalesced_counts=dict.fromkeys(
            ('extra_passes','core_batches','extra_core_rows','endpoint_rows','width_stops','root_stops','host_seconds'),0),
        request=NS(prefill_len=3,branch_manager=manager_for(rows,range(stages)),
            recurrent_cycle=lambda *args:calls.append(args) or NS()))
    original=[row.stage for row in rows]
    cycle=NS(start_stages=original.copy(),end_stages=[s+step-1 for s in original],
        token_ids=[r.token for r in rows],branch_ids=[r.branch for r in rows],
        parent_branch_ids=[r.parent_branch for r in rows],state_slots=[r.state for r in rows],endpoints={})
    LosslessLoopSpecExecutor._coalesced_ordinary_core(ex,rows,cycle)
    assert [len(c[0]) for c in calls]==[3,2,2]
    assert cycle.endpoints=={0:'q2',1:'q2',2:'q2'}
    assert cycle.end_stages==[schedule.second_stage]*3
    assert [row.stage+step-1 for row in rows]==cycle.end_stages
    assert ex.metrics['recurrent_rows']==4*step
    assert ex.ordinary_coalesced_counts['core_batches']==3*step


def test_extra_pass_requires_actual_confirmed_root_and_width():
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
    rows=chain()
    for receipt,min_rows in [(None,1),((0,1,7,(99,)),1),((0,1,7,(7,)),5)]:
        calls=[]
        ex=NS(schedule=PipelineSchedule(32,1,16),ordinary_coalesced_passes=4,
            ordinary_coalesced_min_rows=min_rows,_ordinary_patch_committed_parent=receipt,
            _ordinary_wait_audit=None,endpoint_kind={0:'q1',15:'q2',31:'final'},
            metrics={'recurrent_rows':0},ordinary_coalesced_counts=dict.fromkeys(
                ('extra_passes','core_batches','extra_core_rows','endpoint_rows','width_stops','root_stops','host_seconds'),0),
            request=NS(prefill_len=3,branch_manager=manager_for(rows,range(32)),
                recurrent_cycle=lambda *args:calls.append(args) or NS()))
        cycle=NS(start_stages=[10]*4,end_stages=[10]*4,token_ids=[r.token for r in rows],
            branch_ids=[r.branch for r in rows],parent_branch_ids=[r.parent_branch for r in rows],
            state_slots=[r.state for r in rows],endpoints={})
        LosslessLoopSpecExecutor._coalesced_ordinary_core(ex,rows,cycle)
        assert len(calls)==1
        assert [row.stage for row in rows]==[10]*4

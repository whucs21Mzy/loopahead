from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.ordinary_block_repair import (
    BlockRepairPolicy, alternatives, candidate_rank)
from sglang_recurrent.loopspec.ordinary_rejection import RejectionAccounting, q1_suffix_cost
from sglang_recurrent.loopspec.pipeline import _birth_ordinary_repairs, continue_pipelined
from test_ordinary_repair import RepairExecutor, leaf, parent


def policy(second=16, **kw):
    return BlockRepairPolicy(step_size=8,stages=32,second_loop=second,**kw)


def test_rank_is_an_actual_own_context_alternate_not_topk_zero():
    p=parent(q1_topk=(7,7,6,8,-1))
    assert alternatives(p,3)==(7,8)
    assert candidate_rank(p,6)==1 and candidate_rank(p,8)==3


def test_multiple_heads_compete_for_same_bounded_budget_and_start_without_state():
    p=parent()
    rows=[p]
    pol=policy(min_gain=0,max_leaves=2)
    ex=NS(schedule=NS(max_rows=64,proposal_stage=7),_ordinary_repair=pol)
    assert _birth_ordinary_repairs(ex,rows,{},2,20,0)==4
    assert [a.token for a in rows[1:]]==[7,8]
    assert all(a.context==p.context+(a.token,) and a.stage==0 and a.state is None for a in rows[1:])
    assert pol.counts['block_rank_2_births']==pol.counts['block_rank_3_births']==1
    assert _birth_ordinary_repairs(ex,rows,{},4,20,0)==4
    pol.retain([])
    assert not pol.metrics()['ordinary_repair_block_unsettled']
    assert pol.counts['block_pruned_or_unconsumed']==2


def chain(owner, branch, stage=24):
    return parent(stage=stage,index=owner.index+1,token=owner.first_token,branch=branch,
        parent_branch=owner.branch,context=owner.context+(owner.first_token,),
        first_token=owner.first_token+1,q1_topk=(owner.first_token+1,owner.first_token+2))


def test_loss_weight_prefers_real_advanced_suffix_not_uncomputed_or_wrong_prefix():
    a,b=parent(branch=1),parent(branch=2,context=(90,4,5))
    child=chain(b,3)
    tail=chain(child,4)
    rows=[a,b,child,tail]
    assert q1_suffix_cost(b,rows,32)==(2,48)
    weighted=policy(rank_limit=2,loss_weight=1,min_gain=0)
    plain=policy(rank_limit=2,loss_weight=0,min_gain=0)
    assert plain.candidates(rows,0)[0].parent is a
    assert weighted.candidates(rows,0)[0].parent is b
    child.context=(999,6)
    assert q1_suffix_cost(b,rows,32)==(0,0)


def test_existing_full_prefix_progress_is_never_replaced_by_duplicate_row():
    p=parent()
    exact=leaf(stage=24,state=99)
    pol=policy(min_gain=0)
    plans=pol.candidates([p,exact],0)
    assert all(c.plan.token!=7 for c in plans if c.parent is p)
    assert exact.stage==24 and exact.state==99
    assert pol.counts['critical_already_live_skips']==1


def test_top3_statistics_only_learn_from_canonical_final_and_q2_changes_real_risk():
    pol=policy(min_gain=0)
    p=parent()
    pol.observe_q2(p,p.first_token,[])
    before=pol.critical.token_risk(p,8)
    pol.committed(p,8)
    assert pol.counts['block_rank_3_compared']==pol.counts['block_rank_3_matched']==1
    assert pol.counts['block_rank_3_q2_agreed_matched']==1
    pol.observe_q2(p,p.first_token,[])
    assert pol.critical.token_risk(p,8)>before
    abandoned=parent(branch=99)
    pol.observe_q2(abandoned,8,[])
    pol.retain([])
    assert pol.counts['block_rank_3_compared']==1 and not pol.q2_tokens


def test_actual_midblock_rejection_counts_discarded_work_and_retained_progress():
    root=parent(stage=32)
    child=chain(root,2)
    tail=chain(child,3)
    alternative=leaf(branch=4,stage=24,state=77)
    ledger=RejectionAccounting(32)
    ledger.selected(root,alternative,[root,child,tail,alternative],final_ready={tail.branch},cycle=9)
    c=ledger.counts
    assert c['discarded_ordinary_rows']==2 and c['discarded_row_iterations']==56
    assert c['discarded_final_ready_rows']==1 and c['multirow_rejections']==1
    assert c['rejected_selected_stage_24']==1
    ledger.committed(alternative,10)
    assert c['rejected_selected_wait_cycles']==1
    assert not ledger.metrics()['ordinary_repair_rejection_unsettled']
    assert alternative.state==77 and alternative.stage==24


def test_cousin_with_equal_token_and_index_is_not_a_safe_continuation():
    root=parent(stage=32)
    wrong=leaf(context=(999,7))
    with pytest.raises(RuntimeError,match='prefix'):
        RejectionAccounting(32).selected(root,wrong,[root,wrong],final_ready=set(),cycle=1)


class BlockExecutor(RepairExecutor):
    def __init__(self,*schedule,rank=3,weight=1,span=2,max_leaves=4,gain=.025):
        super().__init__(*schedule,mode='top2_critical',span=span,max_leaves=max_leaves,min_gain=gain)
        S,K,Q=schedule
        self._ordinary_repair=BlockRepairPolicy(stages=S,step_size=K,second_loop=Q,
            rank_limit=rank,loss_weight=weight,span=span,max_leaves=max_leaves,min_gain=gain)
        self.peak_dormant=0

    def forward(self,lanes):
        self.peak_dormant=max(self.peak_dormant,sum(r.q1_repair_dormant for r in lanes))
        result=super().forward(lanes)
        for row in lanes:
            if row.stage+self.schedule.step_size-1==self.schedule.proposal_stage:
                target,first,_=self.predictions(row.token,row.index)
                # Force a real rank-3 correction inside a continuous chain.
                row.q1_topk=(first,first+100,target) if first!=target else (first,first+100,first+200)
        return result

    def record_committed_final(self,lane,token):
        # Same full-role/final assertion as the reference, plus real cycles.
        assert self.roles[lane.branch]==self.schedule.stages
        self.final_ids.append(token)
        self._ordinary_repair.committed(lane,token,cycle=self.metrics['pipeline_cycles'])


@pytest.mark.parametrize('schedule',[(32,8,None),(32,8,16),(32,8,24),(24,3,12),(12,2,4)])
@pytest.mark.parametrize('rank,weight,span',[(2,0,2),(2,1,2),(3,1,2),(3,1,3)])
def test_block_alternatives_keep_full_role_progress_and_final_outputs(schedule,rank,weight,span):
    opt=BlockExecutor(*schedule,rank=rank,weight=weight,span=span,gain=0)
    base=BlockExecutor(*schedule,gain=1000)
    assert continue_pipelined(1,65,opt,initial_context=(90,))==continue_pipelined(
        1,65,base,initial_context=(90,))==list(range(1,66))
    assert opt.peak_dormant<=4 and opt.final_ids==base.final_ids
    c=opt._ordinary_repair.counts
    assert c['block_births']==c['block_final_used']+c['block_pruned_or_unconsumed']
    assert c['critical_births']==c['births']
    m=opt._ordinary_repair.metrics()
    assert not any(m[k] for k in m if k.endswith('_unsettled'))
    if rank==3:
        assert c['block_rank_3_births']


@pytest.mark.parametrize('schedule',[(32,8,None),(32,8,16),(32,8,24),(24,3,12),(12,2,4)])
def test_rank3_final_correction_preserves_preheated_successor_across_loop_depths(schedule):
    class RootThird(BlockExecutor):
        @staticmethod
        def predictions(token,index):
            return token+1,token+11 if index==1 else token+1,token+21 if index==1 else token+1
        def forward(self,lanes):
            result=super().forward(lanes)
            for row in lanes:
                if row.index!=1:
                    row.q1_topk=()
            return result
    base=RootThird(*schedule,gain=1000)
    opt=RootThird(*schedule,gain=0,span=3)
    assert continue_pipelined(1,30,opt,initial_context=(90,))==continue_pipelined(
        1,30,base,initial_context=(90,))==list(range(1,31))
    assert opt._ordinary_repair.counts['block_rank_3_final_used']==1
    assert opt._ordinary_repair.counts['final_reused']==1
    assert opt.metrics['pipeline_cycles']<base.metrics['pipeline_cycles']


@pytest.mark.parametrize('second',[None,16,24])
def test_normal_eos_closes_all_alternative_and_rejection_receipts(second):
    class EOS(BlockExecutor):
        def should_stop(self,ids): return len(ids)>=17
    ex=EOS(32,8,second,gain=0,span=3)
    assert continue_pipelined(1,100,ex,initial_context=(90,))==list(range(1,18))
    m=ex._ordinary_repair.metrics()
    assert not any(m[k] for k in m if k.endswith('_unsettled'))
    c=ex._ordinary_repair.rejection.counts
    assert c['selected_events']==c['selected_finalized']+c['selected_censored']

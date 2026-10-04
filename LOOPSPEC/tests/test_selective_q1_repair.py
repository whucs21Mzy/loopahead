from types import SimpleNamespace as NS
import pytest

from sglang_recurrent.loopspec.q1_sibling_cache import (
    Q1SiblingCache, repair_sibling_candidates)
from sglang_recurrent.loopspec.ordinary_repair import OrdinaryRepairPolicy
from sglang_recurrent.loopspec.pipeline import (
    PipelineLane, PipelineResult, PrefetchedQ1Node, PipelineSchedule, _birth_ordinary_repairs, continue_pipelined)
from test_ordinary_repair import parent
from test_conflict_pipeline import ScriptedExecutor


def test_only_actual_top2_corrections_of_the_selected_prefix_are_snapshotted():
    root=PipelineLane(0,1,7,context=(90,7),branch=1)
    tree=NS(tokens=(7,8,9,10,11,12,13),paths=((0,1,3),(0,2,4),(0,1,5),(0,1,6)))
    predictions=(8,10,12,0,0,0,0)
    topk=((8,9),(10,13),(12,11),(0,1),(0,1),(0,1),(0,1))
    assert repair_sibling_candidates(root,tree,(0,1,3),predictions,topk)==((1,(90,7),2),)
    assert repair_sibling_candidates(root,tree,(0,1,3),predictions,topk,maximum=2)==(
        (1,(90,7),2),(2,(90,7,8),6))
    # topk tie order cannot override the actual argmax.
    topk=((9,8),*topk[1:])
    assert repair_sibling_candidates(root,tree,(0,1,3),predictions,topk)==((1,(90,7),2),)
    with pytest.raises(ValueError):
        repair_sibling_candidates(root,tree,(0,1,3),predictions[:-1],topk)
    with pytest.raises(ValueError):
        Q1SiblingCache(lambda slots:None,scope='repair',suffix=True)


def test_chain_layout_keeps_own_actual_greedy_tail_before_disconnected_head():
    root = PipelineLane(0, 1, 7, context=(90, 7), branch=1)
    tree = NS(tokens=(7, 8, 9, 10, 11, 12, 13),
              paths=((0, 1, 3), (0, 2, 4), (0, 2, 5), (0, 1, 6)))
    predictions = (8, 10, 12, 0, 0, 0, 0)
    topk = ((8, 9), (10, 13), (11, 12), (0, 1), (0, 1), (0, 1), (0, 1))
    assert repair_sibling_candidates(root, tree, (0, 1, 3), predictions, topk,
        maximum=2, layout='heads') == ((1, (90, 7), 2), (2, (90, 7, 8), 6))
    assert repair_sibling_candidates(root, tree, (0, 1, 3), predictions, topk,
        maximum=2, layout='chain') == ((1, (90, 7), 2), (2, (90, 7, 9), 5))
    # A guessed tail or cached topk[0] cannot replace its own actual argmax.
    assert repair_sibling_candidates(root, tree, (0, 1, 3),
        (8, 10, 99, 0, 0, 0, 0), topk, maximum=2, layout='chain') == (
            (1, (90, 7), 2), (2, (90, 7, 8), 6))
    assert repair_sibling_candidates(root, tree, (0, 1, 3), predictions, topk,
        maximum=1, layout='chain') == ((1, (90, 7), 2),)
    with pytest.raises(ValueError):
        Q1SiblingCache(lambda slots: None, layout='chain')


def test_chain_tail_final_credit_requires_its_own_ordered_commit():
    cache = Q1SiblingCache(lambda slots: None, scope='repair', layout='chain')
    a = PipelineLane(8, 2, 9, context=(90, 7, 9), branch=2)
    b = PipelineLane(8, 3, 12, context=(90, 7, 9, 12), branch=3)
    cache.promoted(a)
    cache.promoted(b, repair_tail=True)
    cache.committed(a)
    assert cache.counts['final_used'] == 1 and not cache.counts['chain_tail_final_used']
    cache.committed(b)
    assert cache.counts['chain_tail_final_used'] == 1
    cache.close()


@pytest.mark.parametrize('K,S,Q', [(8,32,16), (3,24,12), (2,12,4)])
def test_computed_correction_and_computed_tail_preserve_both_own_q1_states(K,S,Q):
    policy = OrdinaryRepairPolicy(step_size=K, stages=S, second_loop=Q,
        mode='top2_critical', span=2, min_gain=.001, continuation='keep')
    p = parent(stage=K)
    cached = {(p.context + (7,)): PrefetchedQ1Node(7, 71, 11, 81, (11,12)),
              (p.context + (7,11)): PrefetchedQ1Node(11, 72, 13, 82, (13,14))}
    ex = NS(schedule=NS(max_rows=64, proposal_stage=K-1, step_size=K),
        _q1_sibling_cache=NS(scope='repair', chain=True, causal=True),
        _ordinary_repair=policy, reuse_q2_sibling=lambda row, parents: cached.get(row.context))
    rows = [p]
    assert _birth_ordinary_repairs(ex, rows, {1:None}, 2, 20, 1) == 4
    assert [(row.stage,row.state,row.first_token) for row in rows[1:]] == [(K,71,11),(K,72,13)]
    assert [row.q1_repair_depth for row in rows[1:]] == [0,1]
    assert all(row.q1_repair_computed_causal for row in rows[1:])
    assert policy.counts['computed_q1_avoided_rows'] == 2*K


def test_first_rejection_arms_keep_tree_and_state_budgets_fixed():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
    from benchmark_first_rejection_repair import arms
    ordinary = arms()
    diagnostic = arms(diagnostic=True)
    assert [s['name'] for s in ordinary] == ['loopspec_kernels', 'repair_first_control',
        'repair_first_heads2', 'repair_first_chain2', 'repair_first_chain_budget']
    for specs in (ordinary,diagnostic):
        for spec in specs[1:]:
            assert (spec['K'],spec['second'],spec['nodes'],spec['depth'],spec['gate']) == (8,16,8,6,2)
            assert spec['env']['LOOPSPEC_RAVEN_Q1_SIBLING_CAPACITY'] == '4'
            assert spec['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_LEAVES'] == '4'
            assert spec['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_EARLY_SUCCESSORS'] == 'spare'
            assert spec['env']['LOOPSPEC_RAVEN_ORDINARY_CORE_K'] == '1'
            assert spec['env']['LOOPSPEC_RAVEN_Q1_REPAIR_COVERAGE'] == ('1' if specs is diagnostic else '0')
    assert ordinary[-1]['env']['LOOPSPEC_Q1_TREE_RESERVE_POLICY'] == 'continuation'


@pytest.mark.parametrize('K,S,Q',[(8,32,16),(3,24,12),(2,12,4)])
def test_cached_repair_birth_admits_only_its_own_readout_tail(K,S,Q):
    policy=OrdinaryRepairPolicy(step_size=K,stages=S,second_loop=Q,
        mode='top2_critical',span=2,min_gain=.001,continuation='keep')
    p=parent(stage=K)
    calls=[]
    def reuse(row,parents):
        calls.append(row.branch)
        assert row.context==p.context+(7,) if row.q1_repair_depth==0 else row.context==p.context+(7,11)
        return PrefetchedQ1Node(7,71,11,81,(11,12)) if row.q1_repair_depth==0 else None
    ex=NS(schedule=NS(max_rows=64,proposal_stage=K-1,step_size=K),
        _q1_sibling_cache=NS(scope='repair'),_ordinary_repair=policy,reuse_q2_sibling=reuse)
    rows=[p]
    end=_birth_ordinary_repairs(ex,rows,{1:None},2,20,1)
    assert end==4
    correction,tail=rows[1:]
    assert correction.stage==K and correction.state==71 and correction.first_token==11
    assert tail.stage==0 and tail.state is None and tail.token==11
    assert tail.q1_repair_depth==1 and tail.q1_repair_dormant
    assert correction.q1_repair_dormant and correction.origin_stage==K-1
    assert policy.counts['computed_q1_promotions']==1
    assert calls==[2,3]
    policy.retain([])
    assert not policy.receipts and not policy._admitted_plans


class ComputedRepairExecutor(ScriptedExecutor):
    def __init__(self,S,K,Q,hit,causal=False):
        super().__init__(S,K,Q)
        self.schedule=PipelineSchedule(S,K,Q//K,live_row_capacity=64)
        self.ordinary_causal_wide=True
        self._ordinary_repair=OrdinaryRepairPolicy(step_size=K,stages=S,second_loop=Q,
            mode='top2_critical',span=2,min_gain=.001,continuation='keep')
        self._q1_sibling_cache=NS(scope='repair',suffix=False,causal=causal)
        self.hit=hit
        self.promotions=[]

    def reuse_q2_sibling(self,lane,parents):
        if not self.hit or not lane.q1_repair_dormant or lane.q1_repair_depth:
            return None
        # Model a real earlier tree row having completed exactly these K roles.
        assert lane.branch not in self.roles and lane.stage==0 and lane.state is None
        self.roles[lane.branch]=self.schedule.step_size
        self.promotions.append((lane.branch,tuple(lane.context)))
        _,first,_=self.predictions(lane.token,lane.index)
        return PrefetchedQ1Node(lane.token,lane.branch,first,1000+lane.branch,(first,first+100))

    def forward(self,rows):
        result=super().forward(rows)
        for row,out in zip(rows,result,strict=True):
            if row.stage+self.schedule.step_size-1==self.schedule.proposal_stage:
                target,first,_=self.predictions(row.token,row.index)
                row.q1_topk=(first,target if first!=target else first+10)
        return result

    def record_committed_final(self,lane,token):
        super().record_committed_final(lane,token)
        self._ordinary_repair.committed(lane,token)

    def retain_branches(self,rows,accepted_stage=None):
        super().retain_branches(rows,accepted_stage)
        self._ordinary_repair.retain(rows)


@pytest.mark.parametrize('S,K,Q',[(32,8,16),(24,3,12),(12,2,4)])
@pytest.mark.parametrize('hit',[False,True])
def test_full_pipeline_never_skips_uncomputed_roles_or_final_with_cached_repairs(S,K,Q,hit):
    baseline=ScriptedExecutor(S,K,Q)
    opt=ComputedRepairExecutor(S,K,Q,hit)
    expected=continue_pipelined(1,65,baseline,initial_context=(90,))
    actual=continue_pipelined(1,65,opt,initial_context=(90,))
    assert actual==expected==list(range(1,66)) and opt.final_ids==baseline.final_ids
    assert bool(opt.promotions)==hit
    m=opt._ordinary_repair.metrics()
    assert m['ordinary_repair_unsettled']==m['ordinary_repair_critical_unsettled']==0
    assert not opt._ordinary_repair.receipts


def test_benchmark_preserves_budget_kernels_q2_and_full_final(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from benchmark_selective_q1_repair import arms
    specs=arms()
    assert [s['name'] for s in specs]==['loopspec_kernels','repair_selective_default',
        'repair_computed_1','repair_computed_2','repair_computed_causal','repair_computed_causal_spare',
        'repair_computed_gain_0125','repair_computed_gain_05']
    for spec in specs[1:]:
        assert (spec['K'],spec['second'],spec['nodes'],spec['depth'],spec['gate'])==(8,16,8,6,2)
        assert spec['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_LEAVES']=='4'
        assert spec['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_EARLY_SUCCESSORS']==(
            'spare' if spec['name'].endswith('causal_spare') or '_gain_' in spec['name'] else 'off')
        assert spec['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_CONTINUATION']=='keep'
        assert spec['env']['LOOPSPEC_RAVEN_ORDINARY_CORE_K']=='1'
    assert specs[1]['env']['LOOPSPEC_RAVEN_Q1_SIBLING_REUSE']=='0'


@pytest.mark.parametrize('S,K,Q',[(32,8,16),(24,3,12),(12,2,4)])
@pytest.mark.parametrize('seed',range(4))
@pytest.mark.parametrize('eos',[False,True])
@pytest.mark.parametrize('causal',[False,True])
def test_computed_readouts_are_full_prefix_sensitive_and_preserve_final_reversals(S,K,Q,seed,eos,causal):
    class Executor(ComputedRepairExecutor):
        @staticmethod
        def values(context):
            h=sum((i+1)*t for i,t in enumerate(context))+101*seed
            target=1+h%127
            return target,target if h%7 else target+127,target if h%13 else target+254

        def __init__(self,hit):
            super().__init__(S,K,Q,hit,causal)
            self.identities={}

        def should_stop(self,ids):
            return eos and len(ids)>=27

        def reuse_q2_sibling(self,lane,parents):
            if not self.hit or not lane.q1_repair_dormant or lane.q1_repair_depth:
                return None
            assert lane.stage==0 and lane.state is None and lane.branch not in self.roles
            self.identities[lane.branch]=(lane.index,lane.token,lane.context)
            self.roles[lane.branch]=K
            self.promotions.append((lane.branch,tuple(lane.context)))
            target,first,_=self.values(lane.context)
            return PrefetchedQ1Node(lane.token,lane.branch,first,lane.branch+1000,(first,target))

        def forward(self,rows):
            self.metrics['pipeline_cycles']+=1
            assert self.metrics['pipeline_cycles']<500
            assert sum(r.q1_repair_dormant for r in rows)<=4
            result=[]
            producing={r.branch:r.stage+K for r in rows}
            for row in rows:
                identity=(row.index,row.token,row.context)
                assert self.identities.setdefault(row.branch,identity)==identity
                assert row.stage==self.roles.get(row.branch,0)
                # A real ancestor must have completed this role or be a live
                # same-stage producer in this already-existing normal batch.
                if row.parent_branch in self.roles:
                    assert max(self.roles[row.parent_branch],producing.get(row.parent_branch,0))>=row.stage+K
                self.roles[row.branch]=row.stage+K
                target,first,q2=self.values(row.context)
                end=row.stage+K-1
                if end==self.schedule.proposal_stage:
                    row.q1_topk=(first,target if first!=target else first+381)
                    result.append(PipelineResult(row.branch,first,proposed=True))
                elif end==self.schedule.second_stage:
                    result.append(PipelineResult(row.branch,q2,proposed=q2!=row.first_token,
                        proposal_action='argmax'))
                elif end==S-1:
                    selected=(self.schedule.proposal_stage if target==row.first_token else
                        self.schedule.second_stage if target==row.second_token else None)
                    result.append(PipelineResult(row.branch,target,accepted_stage=selected))
                else:
                    result.append(PipelineResult(row.branch,-1))
            return result

    old,new=Executor(False),Executor(True)
    assert continue_pipelined(1,65,new,initial_context=(90,91))==continue_pipelined(
        1,65,old,initial_context=(90,91))
    assert new.final_ids==old.final_ids
    for executor in (old,new):
        m=executor._ordinary_repair.metrics()
        assert m['ordinary_repair_unsettled']==m['ordinary_repair_critical_unsettled']==0
        assert m['ordinary_repair_canonical_positions']==len(executor.final_ids)

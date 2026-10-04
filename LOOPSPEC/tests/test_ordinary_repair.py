from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.ordinary_repair import (
    OrdinaryRepairPolicy, matching_child, ordinary_repair_defaults, ordinary_repair_lifecycle_defaults,
    resolve_ordinary_repair_mode)
from sglang_recurrent.loopspec.pipeline import (
    PipelineLane, PipelineResult, PipelineSchedule, _birth_ordinary_repairs, continue_pipelined)
from test_conflict_pipeline import ScriptedExecutor


def parent(**changes):
    args = dict(stage=8, index=2, token=5, state=0, branch=1,
                context=(90, 4, 5), first_token=6, q1_topk=(6, 7, 8))
    return PipelineLane(**(args | changes))


def leaf(**changes):
    args = dict(stage=0, index=3, token=7, branch=2, parent_branch=1,
                context=(90, 4, 5, 7), origin_stage=7, q1_repair_dormant=True)
    return PipelineLane(**(args | changes))


@pytest.mark.parametrize('supported', [False, True])
def test_supported_default_on_and_explicit_override(supported):
    assert resolve_ordinary_repair_mode(None, supported=supported) == ('top2_critical' if supported else 'off')
    assert resolve_ordinary_repair_mode('off', supported=supported) == 'off'
    with pytest.raises(ValueError, match='mode must'):
        resolve_ordinary_repair_mode('invalid', supported=supported)
    if not supported:
        with pytest.raises(ValueError, match='requires greedy Raven'):
            resolve_ordinary_repair_mode('top2', supported=False)


@pytest.mark.parametrize('second,gain', [(None,.10),(16,.025),(24,.025),(4,.025)])
def test_measured_selective_defaults_do_not_change_legacy_options(second,gain):
    assert ordinary_repair_defaults('top2_critical',second_loop=second)==(2,gain)
    assert ordinary_repair_defaults('top2_critical',second_loop=second,max_leaves=1)==(1,gain)
    assert ordinary_repair_defaults('top2',second_loop=second)==(1,.05)


@pytest.mark.parametrize('mode,S,K,Q,span,expected', [
    ('top2_critical',32,8,24,2,('keep','spare')),
    ('top2_critical',32,8,16,2,('off','off')),
    ('top2_critical',32,8,None,2,('off','off')),
    ('top2_critical',32,8,24,1,('off','off')),
    ('top2_critical',24,3,12,2,('off','off')),
    ('top2_critical',32,4,24,2,('off','off')),
    ('off',32,8,24,2,('off','off')),
    ('top2',32,8,24,2,('off','off')),
    ('block_critical',32,8,24,2,('off','off'))])
def test_q24_lifecycle_defaults_are_limited_to_the_measured_schedule(mode,S,K,Q,span,expected):
    assert ordinary_repair_lifecycle_defaults(mode,stages=S,step_size=K,
        second_loop=Q,span=span)==expected


def test_span_reserves_same_total_leaf_budget_and_uses_actual_q1_only():
    policy = OrdinaryRepairPolicy(step_size=8, max_leaves=4, span=2)
    p = parent()
    a = leaf(stage=8, first_token=11, q1_topk=(99,98), q1_repair_depth=0)
    b = leaf(branch=3, token=8, context=(90,4,5,8))
    policy.born(a); policy.born(b)
    assert policy.offer(p, [a,b]) is None  # Two root slots reserve two tails.
    assert policy.offer(a, [a,b]) == 11  # Readout, NOT topk[0]/automaton.
    a.q1_repair_offered = False
    assert policy.candidates([a,b], 0) == [a]
    tail = leaf(branch=4, q1_repair_depth=1, stage=8, first_token=12)
    policy.born(tail)
    assert policy.offer(tail, [a,b,tail]) is None  # Bounded, no recursive tree.
    assert tail not in policy.candidates([tail], 0)
    policy.retain([])
    assert policy.counts['births'] == policy.counts['pruned_or_unconsumed']


def test_canonical_q2_accounting_excludes_pruned_final_predictions():
    policy = OrdinaryRepairPolicy(step_size=8)
    p = parent(first_token=6)
    speculative = parent(branch=99)
    policy.observe_q2(p, 7, [])
    policy.observe_q2(speculative, 13, [])
    policy.committed(p, 7)
    policy.retain([])
    assert policy.counts['canonical_positions'] == 1
    assert policy.counts['canonical_q1_matched'] == 0
    assert policy.counts['canonical_q2_corrections'] == 1
    assert not policy.q2_tokens


@pytest.mark.parametrize('step', [1, 2, 3, 8, 16])
def test_birth_uses_actual_top2_and_full_context_with_no_state_guess(step):
    policy = OrdinaryRepairPolicy(step_size=step, max_leaves=2)
    p = parent(stage=step)
    rows, parents = [p], {1: None}
    ex = NS(schedule=NS(max_rows=64, proposal_stage=step-1), _ordinary_repair=policy)
    assert _birth_ordinary_repairs(ex, rows, parents, 2, 20, 1) == 3
    child = rows[-1]
    assert child.token == 7 and child.state is None and child.stage == 0
    assert child.context == p.context + (7,) and parents[child.branch] == p.branch
    assert child.origin_stage == step-1 and child.q1_repair_dormant
    assert _birth_ordinary_repairs(ex, rows, parents, 3, 20, 1) == 3
    policy.retain([])
    assert policy.counts['births'] == policy.counts['pruned_or_unconsumed'] == 1
    assert policy.metrics()['ordinary_repair_unsettled'] == 0


def test_capacity_shadow_duplicates_and_unavailable_logits_do_not_birth():
    p = parent()
    assert OrdinaryRepairPolicy(step_size=8, mode='shadow').offer(p, [p]) is None
    assert OrdinaryRepairPolicy(step_size=8).offer(parent(q1_topk=()), []) is None
    assert OrdinaryRepairPolicy(step_size=8).offer(parent(q1_topk=(6, 6)), []) is None
    assert OrdinaryRepairPolicy(step_size=8).offer(parent(), [leaf()]) is None
    policy = OrdinaryRepairPolicy(step_size=8, max_leaves=1)
    assert policy.offer(parent(), [leaf(token=8, context=(90, 4, 5, 8))]) is None
    assert policy.counts['capacity_skips'] == 1


@pytest.mark.parametrize('fault', ['parent', 'index', 'token', 'context'])
def test_reuse_rejects_nonidentical_computation(fault):
    policy = OrdinaryRepairPolicy(step_size=8)
    row = leaf()
    policy.born(row)
    setattr(row, {'parent': 'parent_branch', 'index': 'index',
                  'token': 'token', 'context': 'context'}[fault],
            (99,) if fault == 'context' else 99)
    assert policy.reuse(parent(), 7, [row], kind='q2', cycle=2) is None
    policy.retain([])


def test_reuse_keeps_state_and_highest_progress_and_receipt_closes_once():
    policy = OrdinaryRepairPolicy(step_size=8)
    a, b = leaf(stage=8, state=10), leaf(branch=3, stage=24, state=11)
    policy.born(a); policy.born(b)
    selected = policy.reuse(parent(), 7, [a, b], kind='final', cycle=4)
    assert selected is b and b.state == 11 and b.stage == 24
    assert not b.q1_repair_dormant and a.q1_repair_dormant
    policy.committed(b); policy.committed(b); policy.retain([])
    assert policy.counts['births'] == 2
    assert policy.counts['final_used'] == policy.counts['pruned_or_unconsumed'] == 1
    assert policy.counts['final_stage_24'] == 1


def test_q2_gate_pauses_without_discarding_state_and_final_can_reverse():
    policy = OrdinaryRepairPolicy(step_size=8, mode='top2_q2_gate')
    row = leaf(stage=8, state=12)
    policy.born(row)
    policy.observe_q2(parent(), 6, [row])
    policy.observe_q2(parent(), 6, [row])
    assert row.q1_repair_parked and row.q1_repair_dormant
    assert row.state == 12 and row.stage == 8 and policy.counts['q2_parked'] == 1
    assert policy.reuse(parent(), 7, [row], kind='final', cycle=4) is row
    assert not row.q1_repair_parked and not row.q1_repair_dormant
    assert row.state == 12 and row.stage == 8
    assert policy.counts['final_revived'] == 1


def test_q2_agreement_does_not_park_and_gate_checks_full_prefix():
    policy = OrdinaryRepairPolicy(step_size=8, mode='top2_q2_gate')
    row = leaf()
    policy.observe_q2(parent(), 7, [row])
    assert not row.q1_repair_parked
    row.context = (99,7)
    with pytest.raises(RuntimeError, match='prefix'):
        policy.observe_q2(parent(), 6, [row])


class RepairExecutor(ScriptedExecutor):
    def __init__(self, *schedule, mode='top2', max_leaves=4, span=1, min_gain=0.05):
        stages, stride, second = schedule
        super().__init__(stages, stride, second if second is not None else stride*2)
        self.schedule = PipelineSchedule(self.schedule.stages, self.schedule.step_size,
            second // stride if second is not None else None, live_row_capacity=64)
        self._ordinary_repair = OrdinaryRepairPolicy(step_size=self.schedule.step_size,
            max_leaves=max_leaves, mode=mode, span=span,
            stages=stages, second_loop=second, min_gain=min_gain)
        self.birth_tokens, self.work_rows = [], 0

    def forward(self, lanes):
        self.work_rows += len(lanes) * self.schedule.step_size
        result = super().forward(lanes)
        for lane, value in zip(lanes, result, strict=True):
            if lane.stage + self.schedule.step_size - 1 == self.schedule.proposal_stage:
                target, first, _ = self.predictions(lane.token, lane.index)
                lane.q1_topk = (first, target if first != target else first+10, first+20)
            if lane.stage == 0 and lane.q1_repair_dormant:
                self.birth_tokens.append((lane.branch, lane.index, lane.token))
        return result

    def record_committed_final(self, lane, token):
        super().record_committed_final(lane, token)
        self._ordinary_repair.committed(lane, token)

    def retain_branches(self, lanes, accepted_stage=None):
        self._ordinary_repair.retain(lanes)


@pytest.mark.parametrize('schedule', [(32, 8, 16), (12, 2, 4), (24, 3, 12)])
@pytest.mark.parametrize('max_leaves', [1, 4])
def test_ordinary_correction_preserves_final_ids_all_levels(schedule, max_leaves):
    base, opt = RepairExecutor(*schedule, mode='shadow'), RepairExecutor(*schedule, max_leaves=max_leaves)
    expected = continue_pipelined(1, 65, base, initial_context=(90,))
    actual = continue_pipelined(1, 65, opt, initial_context=(90,))
    assert actual == expected == list(range(1, 66))
    assert opt.final_ids == base.final_ids
    assert opt.birth_tokens
    assert opt._ordinary_repair.counts['q2_reused'] > 0
    if schedule == (32, 8, 16):
        assert opt.metrics['pipeline_cycles'] < base.metrics['pipeline_cycles']
    counts = opt._ordinary_repair.counts
    assert counts['births'] == counts['final_used'] + counts['pruned_or_unconsumed']
    assert not opt._ordinary_repair.receipts


def test_shadow_leaves_original_wavefront_and_final_outputs_unchanged():
    base, opt = ScriptedExecutor(32, 8, 16), RepairExecutor(32, 8, 16, mode='shadow')
    base.schedule = PipelineSchedule(32, 8, 2, live_row_capacity=64)
    expected = continue_pipelined(1, 65, base, initial_context=(90,))
    actual = continue_pipelined(1, 65, opt, initial_context=(90,))
    assert actual == expected
    assert opt.metrics == base.metrics and opt.roles == base.roles
    assert not opt.birth_tokens and opt._ordinary_repair.counts['births'] == 0


@pytest.mark.parametrize('schedule', [(32,8,16),(12,2,4),(24,3,12)])
def test_q2_gate_preserves_roles_on_park_resume_and_reduces_row_work(schedule):
    base = RepairExecutor(*schedule, mode='top2')
    opt = RepairExecutor(*schedule, mode='top2_q2_gate')
    expected = continue_pipelined(1,65,base,initial_context=(90,))
    actual = continue_pipelined(1,65,opt,initial_context=(90,))
    assert actual == expected == list(range(1,66))
    assert opt.final_ids == base.final_ids
    assert opt._ordinary_repair.counts['q2_parked'] > 0
    assert opt._ordinary_repair.counts['parked_row_cycles'] > 0
    assert opt._ordinary_repair.counts['final_revived'] > 0
    assert opt.work_rows < base.work_rows
    assert not opt._ordinary_repair.receipts


@pytest.mark.parametrize('schedule', [(32, 8, 16), (12, 2, 4), (24, 3, 12)])
@pytest.mark.parametrize('mode', ['top2','top2_q2_gate'])
def test_final_fallback_reuses_warmed_top2_and_restores_recorded_readouts(schedule, mode):
    class FinalFallback(RepairExecutor):
        @staticmethod
        def predictions(token, index):
            return token+1, token+11 if index == 1 else token+1, token+21 if index == 1 else token+1
    base, opt = FinalFallback(*schedule, mode='shadow'), FinalFallback(*schedule, max_leaves=1, mode=mode)
    expected = continue_pipelined(1, 20, base, initial_context=(90,))
    actual = continue_pipelined(1, 20, opt, initial_context=(90,))
    assert actual == expected == list(range(1, 21))
    assert opt._ordinary_repair.counts['final_reused'] == 1
    assert opt.metrics['pipeline_cycles'] < base.metrics['pipeline_cycles']
    assert not opt._ordinary_repair.receipts


@pytest.mark.parametrize('schedule', [(32,8,None), (32,8,16), (32,8,24), (24,3,12)])
@pytest.mark.parametrize('span,capacity', [(2,4), (2,8), (3,6)])
def test_narrow_fallback_wavefront_keeps_every_real_role_and_exact_final_ids(schedule, span, capacity):
    class FinalFallback(RepairExecutor):
        @staticmethod
        def predictions(token, index):
            return token+1, token+11 if index == 1 else token+1, token+21 if index == 1 else token+1
    base = FinalFallback(*schedule, max_leaves=capacity)
    opt = FinalFallback(*schedule, max_leaves=capacity, span=span)
    expected = continue_pipelined(1,40,base,initial_context=(90,))
    actual = continue_pipelined(1,40,opt,initial_context=(90,))
    assert actual == expected == list(range(1,41))
    assert opt.final_ids == base.final_ids
    c = opt._ordinary_repair.counts
    assert c['continuation_births'] > 0 and c['continuation_final_used'] > 0
    assert c['readout_reused'] > 0
    assert c['canonical_positions'] == 39
    assert c['births'] == c['final_used'] + c['pruned_or_unconsumed']
    assert c['root_births'] + c['continuation_births'] == c['births']
    assert not opt._ordinary_repair.receipts and not opt._ordinary_repair.q2_tokens
    assert opt.metrics['pipeline_cycles'] < base.metrics['pipeline_cycles']


@pytest.mark.parametrize('mode',['top2', 'top2_critical', 'block_critical'])
@pytest.mark.parametrize('second',[None,16,24])
@pytest.mark.parametrize('seed',range(10))
def test_full_prefix_sensitive_rejections_preserve_ids_and_exact_role_sequence(second,seed,mode):
    class ContextExecutor(RepairExecutor):
        def __init__(self,span):
            super().__init__(32,8,second,span=span,max_leaves=4,
                mode='top2_critical' if mode=='block_critical' else mode)
            if mode=='block_critical':
                from sglang_recurrent.loopspec.ordinary_block_repair import BlockRepairPolicy
                self._ordinary_repair=BlockRepairPolicy(stages=32,step_size=8,
                    second_loop=second,span=span,max_leaves=4)
            self.identities = {}

        def forward(self,lanes):
            self.metrics['pipeline_cycles'] += 1
            self.work_rows += len(lanes)*8
            assert self.metrics['pipeline_cycles'] < 500
            results = []
            for lane in lanes:
                identity = (lane.index,lane.token,lane.context)
                assert self.identities.setdefault(lane.branch,identity) == identity
                assert lane.stage == self.roles.get(lane.branch,0)
                end = lane.stage+8-1
                self.roles[lane.branch] = end+1
                # Same token/index on a different full prefix is deliberately
                # a different computation. Future identities cannot be guessed.
                h = sum((i+1)*t for i,t in enumerate(lane.context)) + seed*101
                target = 1+h%127
                first = target if h%7 else target+127
                q2 = target if h%13 else target+254
                if end == self.schedule.proposal_stage:
                    lane.q1_topk = (first,target if h%3 else target+381)
                    results.append(PipelineResult(lane.branch,first,proposed=True))
                elif end == self.schedule.second_stage:
                    results.append(PipelineResult(lane.branch,q2,
                        proposed=q2!=lane.first_token,proposal_action='argmax'))
                elif end == self.schedule.stages-1:
                    selected = (self.schedule.proposal_stage if target==lane.first_token else
                        self.schedule.second_stage if target==lane.second_token else None)
                    results.append(PipelineResult(lane.branch,target,accepted_stage=selected))
                else:
                    results.append(PipelineResult(lane.branch,0))
            return results

    base,opt = ContextExecutor(1),ContextExecutor(2)
    assert continue_pipelined(1,56,opt,initial_context=(90,91)) == continue_pipelined(
        1,56,base,initial_context=(90,91))
    assert opt.final_ids == base.final_ids
    for executor in (base,opt):
        c = executor._ordinary_repair.counts
        assert c['births'] == c['final_used']+c['pruned_or_unconsumed']
        assert c['canonical_positions'] == 55
        assert not executor._ordinary_repair.receipts and not executor._ordinary_repair.q2_tokens

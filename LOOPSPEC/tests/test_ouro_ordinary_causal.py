"""Ouro port is opt-in and reuses the causal ordinary-KV contract."""
from types import SimpleNamespace as NS

import pytest
import torch

from sglang_recurrent.loopspec.ordinary_causal import (
    ordinary_causal_enabled, ordinary_causal_option, validate_ouro_causal, configure_ouro_causal_defaults,
)


def test_supported_ouro_tree_defaults_on_and_explicit_opt_out_wins(monkeypatch):
    for key in ('WIDE','START','BIRTHS','ROWS'):
        monkeypatch.delenv('LOOPSPEC_OURO_ORDINARY_CAUSAL_'+key,raising=False)
    monkeypatch.delenv('LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE',raising=False)
    args=NS(echo_q1_tree_nodes=16,recurrent_step_size=1)
    configure_ouro_causal_defaults(NS(model_type='ouro'),args)
    assert ordinary_causal_enabled()
    assert ordinary_causal_option('START','')=='always'
    assert ordinary_causal_option('BIRTHS','')=='full'
    monkeypatch.setenv('LOOPSPEC_OURO_ORDINARY_CAUSAL_WIDE','0')
    configure_ouro_causal_defaults(NS(model_type='ouro'),args)
    assert not ordinary_causal_enabled()


@pytest.mark.parametrize('family,kwargs',[
    ('huginn_raven',{}),('ouro',{'echo_q1_tree_nodes':0}),
    ('ouro',{'recurrent_step_size':2}),('ouro',{'echo_q1_block_consume':True}),
    ('ouro',{'echo_q1_block_size':4}),('ouro',{'echo_q2_tree_prefetch':True})])
def test_default_does_not_change_native_raven_or_independent_experiments(monkeypatch,family,kwargs):
    monkeypatch.delenv('LOOPSPEC_OURO_ORDINARY_CAUSAL_WIDE',raising=False)
    monkeypatch.delenv('LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE',raising=False)
    args=NS(**({'echo_q1_tree_nodes':16,'recurrent_step_size':1}|kwargs))
    configure_ouro_causal_defaults(NS(model_type=family),args)
    assert not ordinary_causal_enabled()


def valid():
    return dict(family='ouro', step_size=1, tree=True, block=False, sampling=False,
                pre_attention=False, post_attention=False, q2_tree=False, start='always')


@pytest.mark.parametrize('field,value', [('family','raven'), ('step_size',2), ('tree',False),
    ('block',True), ('sampling',True), ('pre_attention',True), ('post_attention',True),
    ('q2_tree',True), ('start','block')])
def test_ouro_rejects_unsupported_execution(field, value):
    args = valid()
    args[field] = value
    with pytest.raises(ValueError, match='Ouro causal'):
        validate_ouro_causal(**args)


def test_ouro_options_do_not_change_raven_defaults(monkeypatch):
    monkeypatch.delenv('LOOPSPEC_OURO_ORDINARY_CAUSAL_WIDE', raising=False)
    monkeypatch.delenv('LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE', raising=False)
    assert not ordinary_causal_enabled()
    monkeypatch.setenv('LOOPSPEC_RAVEN_ORDINARY_CAUSAL_BIRTHS','6')
    monkeypatch.setenv('LOOPSPEC_OURO_ORDINARY_CAUSAL_BIRTHS','full')
    assert ordinary_causal_option('BIRTHS','3') == '6'
    monkeypatch.setenv('LOOPSPEC_OURO_ORDINARY_CAUSAL_WIDE','1')
    assert ordinary_causal_enabled()
    assert ordinary_causal_option('BIRTHS','3') == 'full'
    validate_ouro_causal(**valid())
    args=valid()
    args['start']='off'
    validate_ouro_causal(**args)


def test_ouro_captures_all_ordinary_endpoint_widths(monkeypatch):
    from sglang_recurrent.server.loopspec_runner import _graph_configuration
    from sglang_recurrent.loopspec.pipeline import PipelineSchedule
    monkeypatch.setenv('LOOPSPEC_OURO_ORDINARY_CAUSAL_WIDE','1')
    for loops in (4,8,16):
        rows=max(64,sum(PipelineSchedule(loops,1,2).row_birth_sizes))
        monkeypatch.setenv('LOOPSPEC_OURO_ORDINARY_CAUSAL_ROWS',str(rows))
        schedule, roles, widths, capacity = _graph_configuration(loops,1,2,1)
        assert schedule.stages == loops
        assert roles['pre'] == roles['post'] == list(range(1,rows+1))
        assert rows in widths and capacity >= (2*rows+1) * (loops+4)


@pytest.mark.parametrize('prefix,pending,error', [(4,None,'unexpected'),(5,0,'materialized')])
def test_ouro_cached_node_rejects_invalid_prefix_before_mapping_writes(prefix,pending,error):
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
    from sglang_recurrent.loopspec.pipeline import PipelineLane, PrefetchedQ1Node
    mapping=torch.full((3,20),-1,dtype=torch.int32)
    parent=NS(seq_len=prefix,pending_parent_req_pool_idx=pending)
    manager=NS(get_or_create_cursors=lambda *args:[parent])
    request=NS(prefill_len=3,branch_manager=manager,
        runner=NS(req_to_token_pool=NS(req_to_token=mapping)))
    ex=NS(request=request)
    lane=PipelineLane(0,2,10,branch=2,parent_branch=1,
        prefetched_q1=PrefetchedQ1Node(10,7,11,999))
    with pytest.raises(RuntimeError,match=error):
        LosslessLoopSpecExecutor._materialize_prefetched_q1_runtime(ex,lane)
    assert torch.all(mapping == -1)


def test_ouro_cached_chain_installs_exact_prefix_without_copying_slot_ownership():
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
    from sglang_recurrent.loopspec.branching.manager import TimelineCursor
    from sglang_recurrent.loopspec.pipeline import PipelineLane, PrefetchedQ1Node
    mapping=torch.full((4,20),-1,dtype=torch.int32)
    mapping[0,:5]=torch.arange(5)
    cursors={1:TimelineCursor(0,5,owned_kv_slots=[4,90,91])}
    def get(role,stages,branches,parents):
        branch,parent=branches[0],parents[0]
        assert role == 'core' and stages == [0]
        if branch not in cursors:
            cursors[branch]=TimelineCursor(len(cursors),cursors[parent].seq_len,
                pending_parent_req_pool_idx=cursors[parent].req_pool_idx)
        return [cursors[branch]]
    request=NS(prefill_len=3,branch_manager=NS(get_or_create_cursors=get),
        runner=NS(req_to_token_pool=NS(req_to_token=mapping)))
    for index,slot in ((2,90),(3,91)):
        lane=PipelineLane(0,index,10+index,branch=index,parent_branch=index-1,
            prefetched_q1=PrefetchedQ1Node(10+index,7+index,11+index,slot))
        LosslessLoopSpecExecutor._materialize_prefetched_q1_runtime(NS(request=request),lane)
    assert mapping[2,:7].tolist() == [0,1,2,3,4,90,91]
    assert cursors[1].owned_kv_slots == [4,90,91]
    assert cursors[2].owned_kv_slots == cursors[3].owned_kv_slots == []
    assert cursors[3].seq_len == 7 and cursors[3].pending_parent_req_pool_idx is None

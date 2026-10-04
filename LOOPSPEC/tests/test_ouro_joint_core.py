"""CPU safety/lifecycle checks for Ouro's injection-free joint core."""
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from sglang_recurrent.loopspec.joint_core import RavenJointCoreGraphs, JointCoreShape
from sglang_recurrent.loopspec.ouro_joint_core import OuroJointCoreGraphs
from sglang_recurrent.loopspec.metadata import MetadataRow, payload_size, payload_views
from sglang_recurrent.loopspec.request import RecurrentRequest
from sglang_recurrent.modeling.contracts import RecurrentState


@pytest.mark.parametrize('mode,expected_calls',[('joined',1),('split',2)])
def test_ouro_joint_core_executes_without_injected_state(mode,expected_calls):
    @dataclass
    class Meta:
        kv_indptr: object
        attn_logits: object
        attn_lse: object
        num_kv_splits: object
    n,t=2,3
    payload=torch.zeros(payload_size(n+t),dtype=torch.uint8)
    values,orig=payload_views(payload,n+t)
    values[MetadataRow.STATE_INPUT]=torch.tensor([0,1,-1,-1,-1])
    values[MetadataRow.STATE_OUTPUT]=values[MetadataRow.STATE_INPUT]
    hidden=torch.zeros(n+t,4)
    bank=torch.arange(20,dtype=torch.float32).reshape(5,4)
    original=bank.clone()
    batch=NS(input_ids=values[MetadataRow.TOKEN],positions=values[MetadataRow.POSITION],
        req_pool_indices=values[MetadataRow.REQUEST],seq_lens=values[MetadataRow.SEQUENCE_LENGTH],
        orig_seq_lens=orig,out_cache_loc=torch.zeros(n+t,dtype=torch.int64))
    meta=Meta(torch.arange(n+t+1),torch.zeros(n+t),torch.zeros(n+t),torch.ones(n+t))
    attn=NS(init_forward_metadata_out_graph=lambda _:None,forward_metadata=meta,
            req_to_token=torch.zeros(12,24),kv_indptr=meta.kv_indptr,cuda_graph_kv_indices=None)
    calls=[]
    def core(state,batch):
        assert state.injected is None
        calls.append(state.hidden.shape[0])
        return RecurrentState(state.hidden*2,state.positions)
    graph=NS(recurrent_hidden_bank=bank,recurrent_injected_bank=None,
        recurrent_token_bank=torch.zeros(5,dtype=torch.int64),
        recurrent_position_bank=torch.zeros(5,dtype=torch.int64),
        decode_slots=NS(free_slots=None,allocation_cursor=None),
        model_runner=NS(model=NS(recurrent_executor=core),req_to_token_pool=NS(req_to_token=None)))
    shape=JointCoreShape(n,t,payload,batch.out_cache_loc,hidden,None,
                        torch.full((t,4),7.),None,None,None,None,batch,attn)
    def copy_rows(src,dst,slots,*,gather):
        for i,slot in enumerate(slots.tolist()):
            if slot>=0:
                if gather: dst[i].copy_(src[slot])
                else: dst[slot].copy_(src[i])
    class Kernel:
        def __getitem__(self,grid): return lambda *args:None
    mod='sglang_recurrent.loopspec.joint_core.'
    with patch(mod+'copy_state_rows',side_effect=copy_rows), \
         patch(mod+'allocate_decode_slots'),patch(mod+'update_causal_request_mapping'), \
         patch(mod+'_fill_tree_indices',Kernel()), \
         patch(mod+'forward_context',return_value=nullcontext()):
        joint=RavenJointCoreGraphs.__new__(RavenJointCoreGraphs)
        joint.graph=graph
        joint._run(shape,mode)
    assert len(calls)==expected_calls and sum(calls)==n+t
    torch.testing.assert_close(bank[:n],original[:n]*2)
    torch.testing.assert_close(bank[n:],original[n:])
    torch.testing.assert_close(shape.tree_hidden,torch.full((t,4),14.))


def test_ouro_core_completion_queues_only_attention_free_post():
    events=[]
    pending=NS(joint_ouro=True,joint_core_steps=1,model_done=NS(record=lambda _:events.append('done')),
               keepalive=())
    graph=NS(ouro_joint_core=NS(post=lambda p:'logits'),q1_tree_stream=NS(wait_event=lambda _:None))
    req=RecurrentRequest.__new__(RecurrentRequest)
    req.runner=NS(decode_cuda_graph_runner=graph,device='cpu')
    req.endpoint_stages=(0,1,3)
    req._joint_q1_pending=pending
    with patch('torch.cuda.Event',return_value=NS(record=lambda _:None)), \
         patch('torch.cuda.current_stream',return_value=None), \
         patch('torch.cuda.stream',return_value=nullcontext()):
        req._finish_joint_q1_core(pending)
    assert req._joint_q1_pending is None
    assert pending.q1_logits=='logits' and events==['done']


@pytest.mark.parametrize('inline_pre',[False,True])
@pytest.mark.parametrize('inline_post',[False,True])
def test_inline_io_uses_only_tree_rows_and_preserves_core_shape(inline_pre,inline_post):
    n,t=2,3
    batch=NS(batch_size=n+t)
    for field in ('input_ids','positions','req_pool_indices','seq_lens','orig_seq_lens','out_cache_loc'):
        setattr(batch,field,torch.arange(n+t))
    hidden=torch.arange((n+t)*4).reshape(n+t,4).float()
    shape=NS(batch=batch,normal=n,tree=t,hidden=hidden.clone(),tree_hidden=hidden[n:].clone())
    events=[]
    def pre(ids,positions,b):
        events.append('pre')
        assert b.batch_size==t and ids.tolist()==[2,3,4] and positions.tolist()==[2,3,4]
        return RecurrentState(torch.full((t,4),11.),positions)
    def core(self,s,mode,*,gather,scatter):
        events.append('core')
        assert mode=='joined' and gather and scatter and s.batch.batch_size==n+t
        s.hidden[n:].copy_(s.tree_hidden)
        s.hidden.add_(2)
        s.tree_hidden.copy_(s.hidden[n:])
        return RecurrentState(s.hidden,batch.positions)
    def post(state,ids,b):
        events.append('post')
        assert b.batch_size==t and state.hidden.shape==(t,4) and b.loopspec_all_logits
        return NS(next_token_logits=state.hidden*3)
    joint=OuroJointCoreGraphs.__new__(OuroJointCoreGraphs)
    joint.inline_pre,joint.inline_post=inline_pre,inline_post
    joint.graph=NS(model_runner=NS(model=NS(pre_executor=pre,post_executor=post)))
    with patch.object(RavenJointCoreGraphs,'_run',core):
        output=joint._run(shape,'joined')
    assert events==(['pre'] if inline_pre else [])+['core']+(['post'] if inline_post else [])
    torch.testing.assert_close(shape.hidden[:n],hidden[:n]+2)
    expected=torch.full((t,4),13.) if inline_pre else hidden[n:]+2
    torch.testing.assert_close(shape.tree_hidden,expected)
    if inline_post: torch.testing.assert_close(output[1],expected*3)
    else: assert isinstance(output,RecurrentState)


def test_inline_post_completion_never_replays_post_or_waits_on_tree_stream():
    events=[]
    pending=NS(joint_ouro=True,joint_core_steps=1,joint_post_inline=True,q1_logits='ready',
               model_done=NS(record=lambda s:events.append(s)))
    request=RecurrentRequest.__new__(RecurrentRequest)
    request.runner=NS(device='cpu',decode_cuda_graph_runner=NS())
    request.endpoint_stages=(0,1,3)
    request._joint_q1_pending=pending
    with patch('torch.cuda.current_stream',return_value='ordinary'), \
         patch.object(request,'_queue_standalone_joint_q1_post',side_effect=AssertionError):
        request._finish_joint_q1_core(pending)
    assert request._joint_q1_pending is None and events==['ordinary']
    assert request.joint_core_inline_post_calls==1
    pending.q1_logits=None
    with pytest.raises(RuntimeError,match='without logits'):
        request._finish_joint_q1_core(pending)


def test_inline_flags_reject_ambiguous_values(monkeypatch):
    for key in ('INLINE_PRE','INLINE_POST'):
        monkeypatch.setenv('LOOPSPEC_OURO_JOINT_Q1_'+key,'yes')
        with pytest.raises(ValueError): OuroJointCoreGraphs._flag(key)


def test_inline_execute_snapshots_hidden_and_publishes_logits_without_pre_wait():
    cursor=NS(req_pool_idx=1,seq_len=10,pending_parent_req_pool_idx=None,owned_kv_slots=[])
    tree_cursor=NS(req_pool_idx=4,seq_len=10,pending_parent_req_pool_idx=None)
    shape=NS(payload=object(),normal=1,tree=2,tree_hidden=torch.zeros(2,3),tree_injected=None,
        ancestors=torch.zeros(2,2,dtype=torch.int32),sums=torch.zeros(3,dtype=torch.int32),
        prefix=torch.zeros(1,dtype=torch.int32),cache=torch.zeros(3,dtype=torch.int64),
        key='joined',batch=object())
    logits=torch.ones(2,8)
    def replay(key,batch):
        assert key=='joined' and batch is shape.batch
        shape.tree_hidden.fill_(17.)
        return RecurrentState(shape.tree_hidden,None),logits
    pending=NS(graph_width=2,joint_core_steps=0,joint_ouro=True,cursor=tree_cursor,
        prefix=10,reserved=(22,23),tree=NS(depths=(0,1),node_count=2),joint_ids=(7,8),
        joint_pre_done=None,hidden=None,joint_ancestors=torch.eye(2,dtype=torch.int32),
        joint_sums=torch.tensor([0,1,3],dtype=torch.int32),joint_metadata=((None,None,torch.tensor([22,23])),))
    request=NS(batches=NS(_acquire=lambda *args:NS(stage=lambda *args:None)))
    joint=OuroJointCoreGraphs.__new__(OuroJointCoreGraphs)
    joint.graph=NS(decode_slots=NS(allocate=lambda n:[21]))
    joint.shapes={(1,2):shape}
    joint.inline_pre=joint.inline_post=True
    joint.check=False
    joint.backend=NS(replay=replay)
    with patch('torch.cuda.current_stream',side_effect=AssertionError('no PRE producer to wait for')):
        result=joint.execute(request,pending,[cursor],[cursor],[6],[0])
    assert result is shape.batch and pending.joint_core_steps==1
    assert cursor.seq_len==11 and cursor.owned_kv_slots==[21]
    assert tree_cursor.seq_len==10  # still private, not prematurely committed
    assert pending.q1_logits is logits and pending.joint_post_inline
    shape.tree_hidden.zero_()
    torch.testing.assert_close(pending.hidden,torch.full((2,3),17.))

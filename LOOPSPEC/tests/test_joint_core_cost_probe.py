from copy import copy
from contextlib import nullcontext
from dataclasses import dataclass
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from sglang_recurrent.loopspec.joint_core_k import JointKShape, joint_k_layout
from sglang_recurrent.loopspec.joint_core_cost_probe import FixedKState, prefix_bucket, private_cycle
from sglang_recurrent.loopspec.joint_core_cost_probe import cost_control, tile_launch_summary
from sglang_recurrent.loopspec.metadata import MetadataRow, payload_views


@pytest.mark.parametrize('prefix,expected',[(0,1),(1,1),(63,64),(64,64),(65,128),(257,512)])
def test_prefix_buckets_are_cpu_only_and_context_sensitive(prefix, expected):
    assert prefix_bucket(prefix)==expected


@pytest.mark.parametrize('prefix',[-1,True,1.2])
def test_prefix_bucket_rejects_invalid_lengths(prefix):
    with pytest.raises(ValueError): prefix_bucket(prefix)


def fixture():
    n,t,K,h=2,2,2,3
    meta,footer,stride=joint_k_layout(n,t)
    packed=torch.zeros(K*stride,dtype=torch.uint8)
    first=NS(normal=n,tree=t,hidden=torch.arange((n+t)*h).view(n+t,h).float(),
        injected=torch.ones(n+t,h),tree_hidden=torch.ones(t,h)*3,
        tree_injected=torch.ones(t,h)*4,ancestors=torch.eye(t,dtype=torch.int32),
        sums=torch.arange(t+1,dtype=torch.int32),attn=NS(marker=torch.tensor([2.])),group_attn=None,
        batch=NS())
    steps=[]
    records=[]
    for i in range(K):
        step=copy(first)
        chunk=packed[i*stride:(i+1)*stride]
        step.payload=chunk[:meta]
        values,original=payload_views(step.payload,n+t)
        values[MetadataRow.REQUEST]=torch.tensor([1+i*3,2+i*3,3+i*3,3+i*3])
        original.fill_(8)
        extra=chunk[footer:].view(torch.int64)
        step.cache,step.prefix=extra[:n+t],extra[n+t:]
        steps.append(step)
        records.append(('core',i,NS(req_pool_idx=3+i*3),7,(8+i*2,9+i*2)))
    buffers=[torch.arange(90.).view(30,3)+100*i for i in range(4)]
    graph=NS(recurrent_hidden_bank=torch.arange(18.).view(6,3),
        recurrent_injected_bank=torch.arange(18.).view(6,3)+200,
        recurrent_token_bank=torch.arange(6),recurrent_position_bank=torch.arange(6)+10,
        decode_slots=NS(allocation_cursor=torch.tensor(3),next=9,ring_head=9,live={1,2,3},shared_refs={2:1}),
        model_runner=NS(req_to_token_pool=NS(req_to_token=torch.arange(100).view(10,10)),
            model=NS(attention_layers={'recurrent':[NS(layer_id=0),NS(layer_id=1)]}),
            token_to_kv_pool=NS(get_key_buffer=lambda i:buffers[i*2],get_value_buffer=lambda i:buffers[i*2+1])))
    return graph,JointKShape(packed,stride,tuple(steps),None),records,buffers


def test_fixed_K_restores_every_role_KV_mapping_bank_and_ring_without_hiding_input_writes():
    graph,source,records,buffers=fixture()
    saved=FixedKState(graph,source,[0,2],[4,5,6,7],records)
    digest=saved.live_digest()
    graph.model_runner.req_to_token_pool.req_to_token[saved.row_ids]=0
    graph.decode_slots.allocation_cursor.fill_(44)
    for name in ('recurrent_hidden_bank','recurrent_injected_bank','recurrent_token_bank','recurrent_position_bank'):
        getattr(graph,name)[saved.state_ids]=0
    for buffer in buffers: buffer[saved.kv_ids]=0
    saved.restore()
    assert saved.live_digest()==digest
    # A production input accidentally changed by a probe is an error, not
    # an alias that restore should silently repair.
    source.payload.zero_()
    saved.restore()
    assert saved.live_digest()!=digest


def test_probe_arena_shares_carry_within_K_but_no_live_buffers(monkeypatch):
    from sglang_recurrent.loopspec import joint_core_cost_probe as module
    monkeypatch.setattr(module,'private_triton_backend',lambda attn,**_:NS(marker=attn.marker.clone()))
    graph,source,records,_=fixture()
    target=private_cycle(source)
    for name in ('hidden','injected','tree_hidden','tree_injected','ancestors','sums'):
        assert getattr(target.steps[0],name).data_ptr()!=getattr(source.steps[0],name).data_ptr()
        assert getattr(target.steps[0],name).data_ptr()==getattr(target.steps[1],name).data_ptr()
    assert target.payload.data_ptr()!=source.payload.data_ptr()
    assert target.steps[0].attn.marker.data_ptr()!=source.steps[0].attn.marker.data_ptr()
    assert target.steps[0].cache.data_ptr()!=target.steps[1].cache.data_ptr()
    saved=FixedKState(graph,source,[0,2],[4,5,6,7],records)
    saved.prepare(target,model_only=True)
    assert torch.equal(target.steps[0].hidden[:2],saved.bank)
    assert target.steps[0].cache[:2].tolist()==[4,5]
    assert torch.equal(target.steps[0].injected[:2],saved.bank_injected)
    assert saved.live_digest()==FixedKState(graph,source,[0,2],[4,5,6,7],records).live_digest()


def test_probe_rejects_KV_aliasing_missing_roles_and_CPU_ownership_mutations():
    graph,source,records,_=fixture()
    with pytest.raises(ValueError): FixedKState(graph,source,[0,2],[4,5,6,8],records)
    with pytest.raises(ValueError): FixedKState(graph,source,[0,2],[4,5],records)
    saved=FixedKState(graph,source,[0,2],[4,5,6,7],records)
    graph.decode_slots.shared_refs[2]=2
    with pytest.raises(RuntimeError,match='ownership'): saved.restore()


def bench():
    sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
    return importlib.import_module('benchmark_raven_joint_cost')


def report(joined=1.,split=2.):
    case=dict(signature=[8,8,128],normal=8,tree=8,prefix=90,start_stages=[0]*8,
        actual_tree_nodes=8,live_state_restored_exact=True,measurements=[])
    for scope in ('K_full','step_full','step_model'):
        for mode,value in [('joined',joined),('split',split)]:
            for repeat in range(3):
                case['measurements'].append(dict(scope=scope,mode=mode,repeat_round=repeat,
                    gpu_ms=dict(samples=8,median=value),output_hidden_kv_sha256=scope))
    return dict(diagnostic_only=True,timing_eligible=False,identity={},cases=[case],
                observations=[dict(normal=8,tree=8,prefix_upper=128,calls=11)])


@pytest.mark.parametrize('joined,split,action',[(1.,2.,'joined'),(2.,1.,'split'),
                                             (1.,1.02,'uncertain_keep_current')])
def test_selection_requires_consistent_gain_not_only_fewer_calls(joined,split,action):
    summary=bench().summarize_cost(report(joined,split))
    assert summary['shape_recommendations'][0]['recommendation']==action
    assert summary['measured_calls']==summary['observed_calls']==11
    assert summary['timing_eligible'] is False


def test_unrestored_incomplete_or_numerically_different_costs_cannot_be_promoted():
    data=report()
    data['cases'][0]['live_state_restored_exact']=False
    with pytest.raises(ValueError,match='unrestored'): bench().summarize_cost(data)
    data=report()
    data['cases'][0]['measurements'].pop()
    with pytest.raises(ValueError,match='incomplete'): bench().summarize_cost(data)
    data=report()
    data['cases'][0]['measurements'][0]['output_hidden_kv_sha256']='mismatched'
    assert bench().summarize_cost(data)['cases'][0]['recommendation']=='numerical_mismatch'


def test_only_diagnostic_arm_enables_cost_probe_and_all_arms_keep_numerics_and_budget(tmp_path):
    choices=bench().arms(bench().REPO/'models/Recurrent-OLMo-2-0425-train-recurrence-32',tmp_path)
    assert choices[0]['arm']=='loopspec' and all(row['K']==4 and row['second']==16 for row in choices)
    assert all(row['nodes']==8 and row['depth']==6 for row in choices[1:])
    assert all(row['env']['LOOPSPEC_OLMO_QK_ROPE']=='1' for row in choices)
    assert all(row['env']['LOOPSPEC_RAVEN_SMALL_GEMM_TILE']=='adaptive32' for row in choices)
    assert all('LOOPSPEC_RAVEN_JOINT_COST_DIR' not in row['env'] for row in choices[:-1])
    assert choices[-1]['env']['LOOPSPEC_RAVEN_JOINT_COST_DIR']==str(tmp_path/'fixed_cost')


def test_parallel_control_must_win_against_both_serial_and_joined_not_just_serial():
    data=report()
    data['modes']=['joined','split','parallel']
    for scope in ('K_full','step_full','step_model'):
        for repeat in range(3):
            data['cases'][0]['measurements'].append(dict(scope=scope,mode='parallel',repeat_round=repeat,
                gpu_ms=dict(samples=8,median=.8),output_hidden_kv_sha256=scope))
    summary=bench().summarize_cost(data)
    assert summary['shape_recommendations'][0]['recommendation']=='parallel'
    assert summary['cases'][0]['joined_vs_parallel_K_ratio']==1.25
    # Fast on two rounds but near tied on one is insufficient to promote it.
    data['cases'][0]['measurements'][-1]['gpu_ms']['median']=.995
    # This was model-only timing; only full K timings determine the decision.
    assert bench().summarize_cost(data)['shape_recommendations'][0]['recommendation']=='parallel'
    next(row for row in data['cases'][0]['measurements'] if
         row['mode']=='parallel' and row['scope']=='K_full' and row['repeat_round']==2)['gpu_ms']['median']=.995
    assert bench().summarize_cost(data)['shape_recommendations'][0]['recommendation']=='uncertain_keep_current'


def test_parallel_partitions_are_disjoint_and_join_before_next_role_with_metadata_restored(monkeypatch):
    from sglang_recurrent.loopspec import joint_core_cost_probe as module
    from sglang_recurrent.modeling.contracts import RecurrentState
    @dataclass
    class Metadata:
        kv_indptr: object
        attn_logits: object
        attn_lse: object
        num_kv_splits: object
    graph,source,_,_=fixture()
    shape=source.steps[0]
    n,t=shape.normal,shape.tree
    for name in ('input_ids','positions','req_pool_indices','seq_lens','orig_seq_lens','out_cache_loc'):
        setattr(shape.batch,name,torch.arange(n+t))
    metadata=Metadata(torch.arange(n+t+1),torch.zeros(n+t,2),torch.zeros(n+t,2),torch.ones(n+t))
    shape.attn.forward_metadata=metadata
    events=[]
    def stream(name):
        return NS(name=name,wait_stream=lambda other:events.append((name,'wait',other.name)))
    parent,ordinary,tree=stream('parent'),stream('ordinary'),stream('tree')
    monkeypatch.setattr(torch.cuda,'current_stream',lambda _:parent)
    monkeypatch.setattr(torch.cuda,'stream',lambda _:nullcontext())
    monkeypatch.setattr(module,'forward_context',lambda _:nullcontext())
    calls=[]
    def forward(state,batch):
        calls.append((batch.batch_size,batch.positions.tolist(),shape.attn.forward_metadata.kv_indptr.tolist()))
        return RecurrentState(state.hidden+5,state.positions,state.injected)
    graph.model_runner.model.recurrent_executor=forward
    probe=module.RavenJointCostProbe.__new__(module.RavenJointCostProbe)
    probe.graph,probe.model_streams=graph,(ordinary,tree)
    original=shape.hidden.clone()
    probe.parallel_model(shape,'split')
    assert torch.equal(shape.hidden,original+5)
    assert calls==[(2,[0,1],[0,1,2]),(2,[2,3],[2,3,4])]
    assert events==[('ordinary','wait','parent'),('tree','wait','parent'),
                    ('parent','wait','ordinary'),('parent','wait','tree')]
    assert shape.attn.forward_metadata is metadata


@pytest.mark.parametrize('mode,tile', [('native',None),('m16',16),('m32',32)])
def test_tile_controls_always_capture_the_same_joined_model(mode, tile):
    assert cost_control('tiles', mode) == ('joined', tile)
    with pytest.raises(ValueError): cost_control('tiles', 'parallel')


def test_capture_audit_requires_actual_projection_rows_and_tile():
    from collections import Counter
    audit=Counter({('gemm',17,2048,6144,16):24,('two_source_adapter',17,4096,2048,16):4})
    summary=tile_launch_summary(audit,17,16)
    assert len(summary)==2 and all(row['rows']==17 and row['tile']==16 for row in summary)
    for rows,tile in ((16,16),(17,32)):
        with pytest.raises(RuntimeError): tile_launch_summary(audit,rows,tile)
    with pytest.raises(RuntimeError): tile_launch_summary({},17,16)


def tile_report(*, rows=17):
    data=report()
    data.update(kind='tiles',modes=['native','m16','m32'],
                identity=dict(numeric_env=dict(LOOPSPEC_RAVEN_SMALL_GEMM_TILE='adaptive32')))
    case=data['cases'][0]
    normal=rows-8
    case.update(normal=normal,tree=8,signature=[normal,8,128],physical_rows=rows,K=4,
                input_sha256='same_actual_state',measurements=[],projection_launch_audit={})
    data['observations']=[dict(normal=normal,tree=8,prefix_upper=128,calls=11)]
    native_tile=32 if rows>16 else 16
    for scope in ('K_full','step_full','step_model'):
        case['projection_launch_audit'][scope]={}
        for mode,value,tile in [('native',1.2,native_tile),('m16',1.,16),('m32',1.2,32)]:
            case['projection_launch_audit'][scope][mode]=[
                dict(family='gemm',rows=rows,input_features=2048,output_features=6144,tile=tile,launches=24),
                dict(family='two_source_adapter',rows=rows,input_features=4096,output_features=2048,tile=tile,launches=4)]
            for repeat in range(3):
                case['measurements'].append(dict(scope=scope,mode=mode,repeat_round=repeat,
                    gpu_ms=dict(samples=8,median=value),output_hidden_kv_sha256=scope))
    return data


@pytest.mark.parametrize('rows,native', [(16,16),(17,32),(24,32)])
def test_tile_summary_uses_paired_fixed_state_costs_and_not_native_duplicate_as_competitor(rows,native):
    data=tile_report(rows=rows)
    summary=bench().summarize_tiles(data)
    case=summary['cases'][0]
    assert case['native_tile']==native and case['m32_over_m16_K_ratio']==1.2
    assert case['recommendation']=='m16' and case['projection_work_audited']
    assert summary['measured_calls']==summary['observed_calls']==11
    assert case['hidden_KV_bits_exact'] and summary['timing_eligible'] is False


@pytest.mark.parametrize('failure', ['wrong_tile','changed_work','changed_width','missing_audit','incomplete'])
def test_tile_report_cannot_claim_gain_with_unmatched_capture_or_measurements(failure):
    data=tile_report()
    case=data['cases'][0]
    if failure=='wrong_tile': case['projection_launch_audit']['K_full']['m16'][0]['tile']=32
    if failure=='changed_work': case['projection_launch_audit']['K_full']['m16'][0]['launches']=12
    if failure=='changed_width': case['physical_rows']=16
    if failure=='missing_audit': case['projection_launch_audit']['K_full']['m16']=[]
    if failure=='incomplete': case['measurements'].pop()
    with pytest.raises(ValueError): bench().summarize_tiles(data)


def test_tile_numeric_mismatch_and_marginal_costs_are_not_promoted():
    data=tile_report()
    data['cases'][0]['measurements'][0]['output_hidden_kv_sha256']='different'
    assert bench().summarize_tiles(data)['cases'][0]['recommendation']=='numerical_mismatch'
    data=tile_report()
    next(row for row in data['cases'][0]['measurements'] if
         row['scope']=='K_full' and row['mode']=='m16' and row['repeat_round']==2)['gpu_ms']['median']=1.199
    assert bench().summarize_tiles(data)['cases'][0]['recommendation']=='uncertain_keep_current'


def test_tile_benchmark_keeps_native_production_policy_and_only_changes_diagnostic_kind(tmp_path):
    choices=bench().arms(bench().REPO/'models/Recurrent-OLMo-2-0425-train-recurrence-32',tmp_path,probe_kind='tiles')
    assert all(row['env']['LOOPSPEC_RAVEN_SMALL_GEMM_TILE']=='adaptive32' for row in choices)
    assert all('LOOPSPEC_RAVEN_JOINT_COST_KIND' not in row['env'] for row in choices[:-1])
    assert choices[-1]['env']['LOOPSPEC_RAVEN_JOINT_COST_KIND']=='tiles'

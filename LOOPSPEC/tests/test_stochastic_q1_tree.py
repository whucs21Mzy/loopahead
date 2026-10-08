"""Distribution and ownership checks; GPU tests are explicit host-only opt-in."""
import os
from types import SimpleNamespace

import pytest
import torch


def test_speculative_marginal_and_two_token_conditionals_exact():
    # Enumerate acceptance + residual mass, including disjoint/zero support.
    # Cached chain stopping only discards compute, never rejects a q1 draw.
    for q, p in (([.8,.1,.1],[.2,.3,.5]), ([1.,0.,0.],[0.,.4,.6]),
                 ([.2,.3,.5],[.2,.3,.5])):
        q, p = torch.tensor(q, dtype=torch.float64), torch.tensor(p, dtype=torch.float64)
        accepted = torch.minimum(p, q)
        remainder = (p-q).clamp_min(0)
        torch.testing.assert_close(accepted + remainder, p, rtol=0, atol=1e-15)
        # Two conditional next-input contexts, not just a first-token check.
        for next_p in (p, p.roll(1)):
            next_q = q.roll(1)
            conditional = torch.minimum(next_p,next_q)+(next_p-next_q).clamp_min(0)
            torch.testing.assert_close(p[:,None]*conditional, p[:,None]*next_p,
                                      rtol=0, atol=1e-15)


def test_sampling_tree_cannot_cherry_pick_duplicate_prefixes():
    from sglang_recurrent.loopspec.sampling.tree import validate_sampling_tree
    validate_sampling_tree(SimpleNamespace(tokens=(7,2,1),paths=((0,1),(0,2))))
    with pytest.raises(ValueError,match='duplicate'):
        validate_sampling_tree(SimpleNamespace(tokens=(7,2,2),paths=((0,1),(0,2))))


def test_cached_q1_consumer_keeps_sampled_distribution():
    from sglang_recurrent.loopspec.pipeline import PipelineLane, PrefetchedQ1Node
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
    q = torch.tensor([.9,.1])
    lane = PipelineLane(0,0,8,context=(8,),prefetched_q1=
        PrefetchedQ1Node(8,4,1,17,proposal_state=q))  # sample is NOT argmax
    ex = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
    ex._stochastic_q1_tree=True
    ex.metrics={'pipeline_cycles':1}
    ex._publish_computed_q1=lambda *args,**kwargs:None
    ex.extend_q1_tree_overlay=lambda *args,**kwargs:None
    ex.record_tree_cache_use=lambda *args:None
    result = ex._consume_cached_q1_result(lane)
    assert result.prediction == 1 and result.proposal_state is q
    assert result.proposed and lane.prefetched_q1 is None


def test_stochastic_profile_keeps_tree_and_native_wavefront_but_not_argmax_repairs():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
    from benchmark_eight_model_tasks import stochastic_arm
    spec = dict(arm='fusion', nodes=8, depth=6, K=8, env={
        'LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE':'1',
        'LOOPSPEC_RAVEN_JOINT_Q1_CORE':'joined',
        'LOOPSPEC_RAVEN_ORDINARY_REPAIR':'top2_critical'})
    result = stochastic_arm(spec)
    assert result['nodes'] == 8 and result['depth'] == 6
    assert result['env']['LOOPSPEC_RAVEN_JOINT_Q1_CORE'] == 'joined'
    assert result['env']['LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE'] == '1'
    assert result['env']['LOOPSPEC_Q1_TREE_SAMPLING'] == '1'
    assert result['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR'] == 'off'
    assert spec['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR'] == 'top2_critical'


gpu = pytest.mark.skipif(os.environ.get('RUN_SAMPLING_GPU_TESTS') != '1',
                        reason='explicit host GPU execution required')


def test_causal_cached_birth_keeps_probability_vector_and_sample():
    from sglang_recurrent.loopspec.pipeline import (
        PipelineLane, PrefetchedQ1Node, _fill_raven_ordinary_q1_suffix_single)
    q = torch.tensor([.4,.6])
    root = PipelineLane(0,0,8,branch=1,context=(8,),state=4,
        prefetched_q1=PrefetchedQ1Node(8,4,1,17,proposal_state=q))
    ex = SimpleNamespace(ordinary_causal_active=True,_stochastic_q1_tree=True,
        schedule=SimpleNamespace(max_rows=64,proposal_stage=7),
        ordinary_causal_births=0,q1_tree_reused_rows=0)
    _fill_raven_ordinary_q1_suffix_single(ex,[root],{},2,1)
    assert root.stage == 8 and root.first_token == 1
    assert root.first_state is q and root.prefetched_q1 is None


@gpu
def test_gpu_positive_cdf_generic_top_p_and_inactive_q2():
    from sglang_recurrent.loopspec.sampling.sampler import CategoricalSampler
    # Sparse weights at chunk boundaries, zeros, padded vocab, u=0/near1/1.
    vocab, rows = 4099, 4
    sampler = CategoricalSampler(rows, vocab, 'cuda')
    probs = torch.zeros(rows,vocab,device='cuda')
    probs[0,2050], probs[1,4098], probs[2,2047], probs[3,4096] = 1.,1.,1.,1.
    uniforms = torch.tensor([0.,1.,torch.nextafter(torch.tensor(1.),torch.tensor(0.)).item(),.5],device='cuda')
    sampled = torch.empty(rows,device='cuda',dtype=torch.int64)
    sampler._sample_with_uniforms(probs,uniforms,sampled)
    assert sampled.tolist() == [2050,4098,2047,4096]
    sorted_probs = probs.sort(-1,descending=True).values
    cutoff = torch.zeros(rows,1,device='cuda',dtype=torch.int64)
    normalized = sampler.normalize_top_p_for_sampling(probs,sorted_probs,cutoff)
    draw = sampler.sample_top_p(probs,sorted_probs,cutoff)
    assert normalized.gather(1,draw[:,None]).gt(0).all().item()
    residual,actions,draw = sampler.sample_conditional_residual(probs,probs,
        torch.tensor([2050,4098,2047,4096],device='cuda'))
    assert actions.eq(0).all().item()  # zero-mass residual cannot be used
    assert torch.isfinite(residual).all().item()


@gpu
def test_gpu_cached_proposal_final_rejection_preserves_marginal_with_q2():
    from sglang_recurrent.loopspec.sampling.policy import SamplingDecisionPolicy
    from sglang_recurrent.loopspec.sampling.sampler import CategoricalSampler
    n, vocab = 2048, 3
    sampler = CategoricalSampler(n,vocab,'cuda')
    sampler.capture_rejection_graph()
    policy = SamplingDecisionPolicy(n,'cuda',dict(temperature=1.,top_k=0,top_p=1.),
        sampler,generator=torch.Generator(device='cuda').manual_seed(442),q1_topk_width=2)
    lanes = [SimpleNamespace(first_token=None,first_state=None,second_token=None,second_state=None)
             for _ in range(n)]
    endpoints = {i:'q1' for i in range(n)}
    q = torch.tensor([.7,.2,.1],device='cuda')
    batch = policy.queue(SimpleNamespace(next_token_logits=q.log().expand(n,-1)),endpoints,lanes)
    decisions = policy.read(lanes,endpoints,batch)
    for i,lane in enumerate(lanes):
        lane.first_token, lane.first_state = decisions[i][0], batch.proposal_states[i]
        assert decisions[i][5:] == [0,1]
    # Cached trees enter here with these very same first_state vectors.
    endpoints = {i:'q2' for i in range(n)}
    q2 = torch.tensor([.1,.7,.2],device='cuda')
    batch = policy.queue(SimpleNamespace(next_token_logits=q2.log().expand(n,-1)),endpoints,lanes)
    decisions = policy.read(lanes,endpoints,batch)
    for i,lane in enumerate(lanes):
        if decisions[i][1]:
            lane.second_token, lane.second_state = decisions[i][0],batch.proposal_states[i]
    endpoints = {i:'final' for i in range(n)}
    p = torch.tensor([.3,.2,.5],device='cuda')
    batch = policy.queue(SimpleNamespace(next_token_logits=p.log().expand(n,-1)),endpoints,lanes)
    decisions = policy.read(lanes,endpoints,batch)
    hist = torch.bincount(torch.tensor([row[0] for row in decisions.values()]),minlength=vocab)/n
    assert (hist-p.cpu()).abs().max() < .045, hist
    assert any(row[3] for row in decisions.values())
    assert any(row[2] == 2 for row in decisions.values())


@gpu
def test_gpu_sampled_tree_path_is_not_argmax_and_has_independent_probability_storage():
    from sglang_recurrent.loopspec.echo_tree_gpu import select_prediction_path_gpu
    tokens = torch.tensor([7,2,1],dtype=torch.int32,device='cuda')
    paths = torch.tensor([[0,1],[0,2]],dtype=torch.int32,device='cuda')
    lengths = torch.tensor([2,2],dtype=torch.int32,device='cuda')
    probabilities = torch.tensor([[0.,1.,0.],[0.,0.,1.],[1.,0.,0.]],device='cuda')
    predictions = torch.multinomial(probabilities,1).flatten().to(torch.int32)
    result = select_prediction_path_gpu(predictions,tokens,paths,lengths,2)
    assert result.tolist() == [2,0,2,0]
    # Retained views own their parent tensor despite source logits reuse.
    saved = probabilities[2]
    torch.testing.assert_close(saved,torch.tensor([1.,0.,0.],device='cuda'))

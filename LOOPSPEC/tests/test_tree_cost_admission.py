from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.tree_cost_admission import TreeCostAdmission, context_bucket


def profile(stages=32, step=8, full=2., root=1.):
    identity = dict(model_path='/model', model_config_sha256='cfg', S=stages, K=step,
                    gpu='gpu', capability=[8, 6], numeric_env={'kernel': 'native'})
    return dict(schema='raven_tree_cost_v1', identity=identity, costs=[dict(normal=4, tree=8,
        prefix_upper=256, live_state_restored_exact=True, rounds=3, samples_per_round=3,
        root_lower_ms=root, tree_upper_ms=full)])


def policy(*, stages=32, step=8, full=2., root=1., **kw):
    p = profile(stages, step, full, root)
    return TreeCostAdmission(p, identity=p['identity'], stages=stages, step_size=step,
                             warmup=1, probe_interval=2, **kw)


def receipt(*, useful=1, wasted=0, outcome='complete', root=True):
    return NS(outcome=outcome, width=8, final_nodes=1 + useful if root else useful,
        final_reused=useful + int(root), reused=set(range(1, 1 + useful + wasted)) | ({0} if root else set()))


def test_root_never_counts_as_gain_and_censored_is_not_negative_label():
    p = policy()
    p.settled(receipt(useful=0))
    assert tuple(p.samples[8]) == ((0, 0),)
    p.settled(receipt(useful=0, wasted=4, outcome='censored'))
    assert len(p.samples[8]) == 1
    assert p.counts['censored'] == 1


def test_actual_s_k_scales_useful_q1_share():
    k8, k4 = policy(step=8, full=1.30), policy(step=4, full=1.30)
    for p in (k8, k4): p.settled(receipt(useful=2))
    a = k8.decide(normal=4, tree=8, prefix=200)
    b = k4.decide(normal=4, tree=8, prefix=200)
    assert (a.benefit_ms, b.benefit_ms) == (.5, .25)
    assert a.launch and not b.launch


def test_waste_is_counted_for_all_remaining_levels_not_local_acceptance():
    p = policy(full=1.5)
    p.settled(receipt(useful=1, wasted=6))
    d = p.decide(normal=4, tree=8, prefix=200)
    assert not d.launch and d.cost_ms > .5
    assert p.counts['final_cached_nonroot'] == 1


def test_audit_does_not_change_admission_and_probes_reopen_cold_class():
    audit, net = policy(mode='audit'), policy()
    for p in (audit, net): p.settled(receipt(useful=0))
    assert audit.decide(normal=4, tree=8, prefix=200).launch
    assert not net.decide(normal=4, tree=8, prefix=200).launch
    assert net.decide(normal=4, tree=8, prefix=200).reason == 'probe'


def test_unknown_width_prefix_and_warmup_keep_existing_policy():
    p = policy()
    assert p.decide(normal=4, tree=8, prefix=200).reason == 'warmup'
    assert p.decide(normal=5, tree=8, prefix=200).reason == 'unknown_cost'
    assert p.decide(normal=4, tree=8, prefix=300).reason == 'unknown_cost'
    assert p.decide(normal=0, tree=1, prefix=0).reason == 'singleton'
    assert context_bucket(0) == 1 and context_bucket(129) == 256


def test_uncaptured_ordinary_root_width_cannot_use_singleton_k_cost():
    p = policy()
    p.settled(receipt(useful=0))
    d = p.decide(normal=4, tree=8, prefix=200, root_k_available=False)
    assert d.launch and d.reason == 'fallback_width_unsupported'
    assert p.counts['skipped'] == 0


def test_serving_log_preserves_measured_admission_and_fallback_counters():
    import json
    from collections import defaultdict
    from sglang_recurrent.server.metrics import log_decode_metrics
    logs = []
    stats = defaultdict(int, pipeline_cycles=3, q1_tree_cost_checked=12,
        q1_tree_cost_skipped=4, q1_tree_cost_fallback_width_unsupported=2)
    log_decode_metrics(NS(info=lambda fmt, *args: logs.append(fmt % args)), 2, .1, stats)
    result = json.loads(logs[0].split('generation_metrics ', 1)[1])
    assert result['q1_tree_cost_checked'] == 12
    assert result['q1_tree_cost_skipped'] == 4
    assert result['q1_tree_cost_fallback_width_unsupported'] == 2


def test_singleton_receipts_do_not_make_eight_node_class_warm():
    p = policy()
    single = receipt(useful=0)
    single.width = 1
    p.settled(single)
    assert p.decide(normal=4, tree=8, prefix=200).reason == 'warmup'


def test_profile_reads_full_target_from_serving_config_not_baseline_only_attribute(tmp_path, monkeypatch):
    import torch
    from sglang_recurrent.loopspec.raven_tree_cost_probe import cost_identity
    (tmp_path / 'config.json').write_text('{"model_type":"huginn_raven","mean_recurrence":32}')
    graph = NS(input_ids=torch.empty(1), model_runner=NS(server_args=NS(model_path=str(tmp_path)),
        model=NS(config=NS(model_type='huginn_raven', mean_recurrence=32))))
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda device: NS(name='mock-gpu'))
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: (8, 6))
    monkeypatch.setenv('LOOPSPEC_RAVEN_TREE_COST_PROFILE', '/profile')
    result = cost_identity(graph, 4)
    assert result['S'] == 32 and result['K'] == 4
    assert 'LOOPSPEC_RAVEN_TREE_COST_PROFILE' not in result['numeric_env']


def test_singleton_cost_control_keeps_self_attention_and_only_root_metadata():
    import torch
    from sglang_recurrent.loopspec.metadata import payload_size, payload_views
    from sglang_recurrent.loopspec.raven_tree_cost_probe import RavenTreeCostProbe
    large = torch.zeros(payload_size(6), dtype=torch.uint8)
    small = torch.zeros(payload_size(3), dtype=torch.uint8)
    values, original = payload_views(large, 6)
    values.copy_(torch.arange(values.numel()).reshape_as(values))
    original.copy_(torch.arange(6))
    source = NS(payload=large, cache=torch.arange(6), prefix=torch.tensor([70]))
    dest = NS(payload=small, cache=torch.empty(3, dtype=torch.long), prefix=torch.empty(1, dtype=torch.long),
        tree_hidden=torch.empty(1, 2), tree_injected=torch.empty(1, 2),
        ancestors=torch.empty(1, dtype=torch.int32), sums=torch.empty(2, dtype=torch.int32))
    restores = []
    saved = NS(n=2, t=4, source=NS(steps=[source]), restore=lambda: restores.append(True),
        inputs={'tree_hidden': torch.arange(8).reshape(4, 2), 'tree_injected': torch.arange(8).reshape(4, 2)})
    RavenTreeCostProbe.prepare_root(saved, NS(steps=[dest]))
    copied, copied_original = payload_views(small, 3)
    assert torch.equal(copied, values[:, :3]) and torch.equal(copied_original, original[:3])
    assert dest.sums.tolist() == [0, 1] and dest.ancestors.tolist() == [0]
    assert dest.cache.tolist() == [0, 1, 2] and dest.prefix.item() == 70
    assert restores == [True]


@pytest.mark.parametrize('key,value', [('S', 16), ('K', 4), ('gpu', 'other'),
    ('model_path', '/other'), ('model_config_sha256', 'other'), ('numeric_env', {})])
def test_different_model_schedule_device_or_kernel_cannot_reuse_cost_table(key, value):
    p = profile()
    with pytest.raises(ValueError, match='identity mismatch'):
        TreeCostAdmission(p, identity={**p['identity'], key: value}, stages=32, step_size=8)


@pytest.mark.parametrize('field,value', [('root_lower_ms', float('nan')), ('tree_upper_ms', 0.),
    ('live_state_restored_exact', False), ('rounds', 2), ('samples_per_round', 2)])
def test_reject_invalid_or_unrestored_gpu_measurement(field, value):
    p = profile()
    p['costs'][0][field] = value
    with pytest.raises(ValueError):
        TreeCostAdmission(p, identity=p['identity'], stages=32, step_size=8)


@pytest.mark.parametrize('has_active', [False, True])
def test_cost_rejected_tree_resumes_root_once_without_reallocating_other_states(has_active):
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor as Executor
    from sglang_recurrent.loopspec.pipeline import PipelineLane
    calls = []
    extra = NS(start_stages=[0], end_stages=[7], token_ids=[44], branch_ids=[3],
               parent_branch_ids=[2], state_slots=[99], pre_rows=[0], endpoints={0: 'q1'})
    ex = NS(q1_tree_reused_rows=1, _prepare_cycle=lambda rows, begin: calls.append((rows, begin)) or extra)
    root = PipelineLane(0, 3, 44, branch=3, parent_branch=2, pending_q1_tree_max_accept=6)
    active = [PipelineLane(16, 1, 22, state=88, branch=1)] if has_active else []
    existing = NS(start_stages=[16], end_stages=[23], token_ids=[22], branch_ids=[1],
                  parent_branch_ids=[0], state_slots=[88], pre_rows=[], endpoints={}) if has_active else None
    result = Executor._resume_unlaunched_q1_root(ex, root, active, existing,
        ordered_lanes=[*active, root])
    assert calls == [([root], not has_active)]
    assert result.state_slots == ([88, 99] if has_active else [99])
    assert result.pre_rows == ([1] if has_active else [0])
    assert result.endpoints == ({1: 'q1'} if has_active else {0: 'q1'})
    assert active[-1] is root and not root.pending_q1_tree_max_accept
    assert ex.q1_tree_reused_rows == 0


@pytest.mark.parametrize('root_position', [0, 1, 2])
def test_cost_fallback_preserves_result_to_token_order_at_every_root_position(root_position):
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor as Executor
    from sglang_recurrent.loopspec.pipeline import PipelineLane, PipelineResult
    schedule = NS(step_size=4)
    slots = iter([99])
    ex = NS(schedule=schedule, endpoint_kind={3: 'q1', 15: 'q2', 31: 'final'},
        _state_slots=NS(acquire=lambda: next(slots)), q1_tree_reused_rows=1)
    ex._prepare_cycle = lambda rows, begin: Executor._prepare_cycle(ex, rows, begin=False)
    root = PipelineLane(0, 3, 44, branch=3, parent_branch=2, pending_q1_tree_max_accept=6)
    others = [PipelineLane(28, 1, 22, state=88, branch=1),
              PipelineLane(12, 2, 33, state=77, branch=2, parent_branch=1)]
    ordered = list(others)
    ordered.insert(root_position, root)
    cached = PipelineLane(0, 4, 55, state=66, branch=4, prefetched_q1=object())
    ordered.insert(1, cached)
    active = list(others)
    cycle = Executor._prepare_cycle(ex, active, begin=False)
    cycle = Executor._resume_unlaunched_q1_root(ex, root, active, cycle, ordered_lanes=ordered)
    expected = [item for item in ordered if item is not cached]
    assert all(actual is wanted for actual, wanted in zip(active, expected, strict=True))
    assert cycle.token_ids == [item.token for item in expected]
    assert cycle.state_slots == [99 if item is root else item.state for item in expected]
    assert cycle.branch_ids == [item.branch for item in expected]
    assert cycle.parent_branch_ids == [item.parent_branch for item in expected]
    assert cycle.start_stages == [item.stage for item in expected]
    assert cycle.pre_rows == [expected.index(root)]
    assert cycle.endpoints == {i: ex.endpoint_kind[cycle.end_stages[i]] for i in range(3)}
    # Mirror forward's sequential result delivery, including excluded caches.
    active_results = iter(PipelineResult(state=slot, prediction=token + 100)
        for slot, token in zip(cycle.state_slots, cycle.token_ids, strict=True))
    delivered = [(item, next(active_results)) for item in ordered if item is not cached]
    assert all(result.prediction == item.token + 100 and result.state ==
        (99 if item is root else item.state) for item, result in delivered)

from types import SimpleNamespace as NS
from unittest.mock import patch
import pytest
import torch

from sglang_recurrent.loopspec.joint_core_k import joint_k_layout, validate_joint_cycle
from sglang_recurrent.loopspec.metadata import payload_size, payload_views
from sglang_recurrent.loopspec.ordinary_core_k import fill_core_metadata


@pytest.mark.parametrize('override,expected', [(None, [1, 8, 16]), ('8', [1, 8])])
def test_joint_k_capture_inherits_joint_normal_width_not_silent_eight_row_cap(monkeypatch, override, expected):
    from sglang_recurrent.loopspec import joint_core_k as module
    monkeypatch.setenv('LOOPSPEC_RAVEN_JOINT_Q1_MAX_NORMAL', '16')
    monkeypatch.delenv('LOOPSPEC_RAVEN_JOINT_Q1_K_MAX_NORMAL', raising=False)
    if override is not None:
        monkeypatch.setenv('LOOPSPEC_RAVEN_JOINT_Q1_K_MAX_NORMAL', override)
    monkeypatch.setattr(module, 'FullCudaGraphBackend', lambda graph: None)
    captured = []
    monkeypatch.setattr(module.RavenJointCoreKGraphs, '_capture',
                        lambda self, base: captured.append(base.normal))
    joint = NS(graph=NS(model_runner=NS(server_args=NS(recurrent_step_size=8))),
               shapes={(n, 4): NS(normal=n) for n in (1, 8, 16, 32)})
    module.RavenJointCoreKGraphs(joint)
    assert captured == expected


@pytest.mark.parametrize('normal,tree', [(1,1), (3,4), (5,8), (8,16)])
def test_joint_cycle_layout_keeps_metadata_and_kv_separate(normal, tree):
    meta, footer, stride = joint_k_layout(normal, tree)
    assert meta == payload_size(normal + tree) and footer % 8 == stride % 8 == 0
    packed = torch.zeros(stride * 3, dtype=torch.uint8)
    for step in range(3):
        chunk = packed[step*stride:(step+1)*stride]
        cursors = [NS(req_pool_idx=step*100+i, seq_len=12+i, pending_parent_req_pool_idx=None)
                   for i in range(normal+tree)]
        fill_core_metadata(chunk[:meta], cursors, list(range(normal+tree)), [0]*normal+[-1]*tree)
        extra = chunk[footer:].view(torch.int64)
        extra.fill_(1000+step)
        rows, original = payload_views(chunk[:meta], normal+tree)
        assert original.tolist() == [13+i for i in range(normal+tree)]
        assert rows[0].tolist() == [step*100+i for i in range(normal+tree)]
    assert packed[footer:stride].view(torch.int64).tolist() == [1000]*(normal+tree+1)


def roles(steps):
    cursors = [[NS(req_pool_idx=step*10+i) for i in range(2)] for step in range(steps)]
    views = [[NS(seq_len=11+i) for i in range(2)] for _ in range(steps)]
    records = [('core', step, NS(req_pool_idx=step*10+5, pending_parent_req_pool_idx=None), 12,
                (100+step*4,101+step*4,102+step*4,103+step*4)) for step in range(steps)]
    return cursors, views, records


@pytest.mark.parametrize('steps',[1,2,4,8,16])
def test_joint_cycle_generic_k_preserves_distinct_roles(steps):
    validate_joint_cycle(*roles(steps), [3,4])


def test_joint_cycle_rejects_alias_or_moved_position():
    cursors, views, records = roles(2)
    views[1][0].seq_len += 1
    with pytest.raises(ValueError, match='positions'):
        validate_joint_cycle(cursors, views, records, [3,4])
    cursors, views, records = roles(2)
    cursors[1][0].req_pool_idx = cursors[0][0].req_pool_idx
    with pytest.raises(ValueError, match='alias'):
        validate_joint_cycle(cursors, views, records, [3,4])
    cursors, views, records = roles(2)
    records[1] = (*records[1][:-1],records[0][-1])
    with pytest.raises(ValueError, match='alias'):
        validate_joint_cycle(cursors, views, records, [3,4])


@pytest.mark.parametrize('steps',[1,2,4,8,16])
def test_joint_cycle_runtime_counts_steps_not_graph_replays(steps):
    from sglang_recurrent.loopspec.request import RecurrentRequest
    request = RecurrentRequest.__new__(RecurrentRequest)
    pending = NS(graph_width=8)
    request._joint_q1_pending = pending
    request.endpoint_stages = (steps-1,)
    request.ordinary_core_graph_launches = request.joint_core_graph_launches = 0
    request.joint_core_k_cycles = request.joint_core_batches = 0
    request.joint_core_normal_rows = request.joint_core_tree_rows = 0
    k = NS(supports=lambda n,t,k: True, execute=lambda *args: 'batch')
    request.runner = NS(decode_cuda_graph_runner=NS(raven_joint_core=NS(cycle=k)))
    with patch.object(request, '_finish_joint_q1_core') as finish:
        assert request.recurrent_cycle([8], [1], [2], [1], [0], steps) == 'batch'
        finish.assert_called_once_with(pending)
    assert request.ordinary_core_graph_launches == request.joint_core_graph_launches == 1
    assert request.ordinary_core_model_batches == request.joint_core_batches == steps
    assert request.joint_core_tree_rows == 8 * steps


def test_joint_cycle_post_refuses_incomplete_recurrence():
    from sglang_recurrent.loopspec.request import RecurrentRequest
    request = RecurrentRequest.__new__(RecurrentRequest)
    request.endpoint_stages = (7,)
    with pytest.raises(RuntimeError, match='full core interval'):
        request._finish_joint_q1_core(NS(joint_core_steps=7))


def test_native_stats_export_core_work_without_q1_tree():
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
    request = NS(ordinary_core_model_batches=24, ordinary_core_graph_launches=3,
                 ordinary_core_fused_cycles=3, runner=NS(decode_cuda_graph_runner=NS()))
    executor = NS(request=request, metrics={}, decisions=object(),
                  echo_q1_tree=False, echo_q1_graph_prefetch=False, echo_q2_tree_prefetch=False,
                  decision_read_host_seconds=0., decision_read_sync_wait_seconds=0.,
                  decision_read_cpu_after_sync_seconds=0.)
    stats = LosslessLoopSpecExecutor.stats(executor)
    assert stats['ordinary_core_model_batches'] == 24
    assert stats['ordinary_core_graph_launches'] == 3
    assert stats['ordinary_core_fused_cycles'] == 3

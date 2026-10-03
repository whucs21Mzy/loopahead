import pytest

from sglang_recurrent.loopspec.pipeline import PipelineSchedule


@pytest.mark.parametrize('stages,step,second',[(8,1,4),(24,2,6),(32,1,16),(48,3,8)])
def test_extra_cache_capacity_preserves_schedule_and_sizes_all_core_graphs(stages,step,second):
    native=PipelineSchedule(stages,step,second)
    wide=PipelineSchedule(stages,step,second,live_row_capacity=2*native.max_rows)
    assert wide.row_birth_sizes==native.row_birth_sizes
    assert wide.endpoint_stages==native.endpoint_stages
    assert wide.max_rows==2*native.max_rows
    assert max(wide.role_batch_sizes()['recurrent'])==wide.max_rows
    assert wide.request_pool_capacity()>native.request_pool_capacity()
    for pre,post in [(False,False),(True,False),(True,True)]:
        per_branch=stages+pre+post*len(wide.endpoint_stages)
        assert wide.request_pool_capacity(has_pre_attention=pre,has_post_attention=post)>=(
            2*wide.max_rows+1)*per_branch


@pytest.mark.parametrize('capacity',[-1,0,1,167,1.5,'336'])
def test_explicit_capacity_cannot_shrink_or_invalidate_native_buffers(capacity):
    with pytest.raises(ValueError,match='birth bound'):
        PipelineSchedule(32,1,16,live_row_capacity=capacity)


def test_runner_expands_all_role_and_request_capacities_together(monkeypatch):
    from sglang_recurrent.server.loopspec_runner import _graph_configuration
    monkeypatch.setenv('LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE','1')
    monkeypatch.setenv('LOOPSPEC_RAVEN_ORDINARY_CAUSAL_ROWS','336')
    schedule,roles,shapes,requests=_graph_configuration(32,1,16)
    assert schedule.max_rows==336
    assert all(sizes==list(range(1,337)) for sizes in roles.values())
    assert shapes==list(range(1,337))
    assert requests>=(2*336+1)*(32+4)
    monkeypatch.setenv('LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE','0')
    with pytest.raises(ValueError,match='causal-wide'):
        _graph_configuration(32,1,16)

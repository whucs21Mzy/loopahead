from types import SimpleNamespace as NS
from contextlib import nullcontext
from unittest.mock import patch
import pytest
import torch

from sglang_recurrent.loopspec.joint_core import validate_joint_rows, _fill_tree_indices
from sglang_recurrent.loopspec.echo_tree import EchoQ1Tree


def test_joint_destinations_are_disjoint_before_any_mutation():
    rows = [NS(req_pool_idx=2), NS(req_pool_idx=4)]
    tree = NS(req_pool_idx=9, pending_parent_req_pool_idx=None)
    validate_joint_rows(rows, tree, 13, [0, 8])
    for slots in ([0, 0], [0, -1], [0], []):
        with pytest.raises(ValueError):
            validate_joint_rows(rows, tree, 13, slots)
    for index in (2, 4):
        with pytest.raises(ValueError, match='disjoint'):
            validate_joint_rows(rows, NS(req_pool_idx=index, pending_parent_req_pool_idx=None), 13, [0, 8])
    with pytest.raises(ValueError, match='materialized'):
        validate_joint_rows(rows, NS(req_pool_idx=9, pending_parent_req_pool_idx=1), 13, [0, 8])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='explicit opt-in GPU run')
@pytest.mark.parametrize('normal', [1, 3, 8])
@pytest.mark.parametrize('prefix', [0, 3, 67])
@pytest.mark.parametrize('width', [4, 8, 12])
def test_joint_tree_indices_do_not_expose_siblings_or_normal_rows(normal, prefix, width):
    tree = EchoQ1Tree(tokens=(10, 11, 12), depths=(0, 1, 1),
        ancestor_mask=((True, False, False), (True, True, False), (True, False, True)),
        paths=((0, 1), (0, 2)))
    ancestors, sums = tree.decode_ancestors(width)
    mapping = torch.arange(2 * 80, device='cuda', dtype=torch.int32).view(2, 80)
    lengths = [2] * normal + [prefix + 1, prefix + 2, prefix + 2] + [prefix + 1] * (width - 3)
    ptr = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device='cuda', dtype=torch.int32)
    indices = torch.full((sum(lengths),), -7, device='cuda', dtype=torch.int64)
    slots = torch.arange(501, 501 + width, device='cuda')
    _fill_tree_indices[(width,)](mapping, torch.tensor([1], device='cuda'),
        torch.tensor([prefix], device='cuda'), slots, ancestors.cuda(), sums.cuda(), ptr, indices,
        normal, width, 80, 1 << (width - 1).bit_length())
    result = indices.cpu().tolist()
    assert result[:normal * 2] == [-7] * (normal * 2)
    cursor = normal * 2
    for path in ([501], [501, 502], [501, 503], *([501 + node] for node in range(3, width))):
        expected = list(range(80, 80 + prefix)) + path
        assert result[cursor:cursor + len(expected)] == expected
        cursor += len(expected)


def test_benchmark_keeps_diagnostic_separate_and_no_extra_bonus():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from benchmark_joint_q1_core import arms
    choices = arms()
    assert choices[0]['arm'] == 'loopspec'
    for spec in choices[1:]:
        assert spec['env']['LOOPSPEC_Q1_TREE_BONUS_PROBE'] == '0'
        assert spec['env'].get('LOOPSPEC_RAVEN_JOINT_Q1_CHECK', '0') == ('1' if spec['name'].startswith('joint_check') else '0')


@pytest.mark.parametrize('steps', [1, 2, 4, 8, 16])
def test_joint_runtime_advances_exact_core_count_before_post(steps):
    from sglang_recurrent.loopspec.request import RecurrentRequest
    request = RecurrentRequest.__new__(RecurrentRequest)
    cursor = NS(req_pool_idx=4, seq_len=10)
    pending = NS(joint_normal_width=1, joint_core_steps=0, graph_width=4,
        raven_parallel_roles=(('post', steps - 1, cursor, 10, (1, 2, 3, 4)),),
        joint_metadata=((None, None, None),), keepalive=('ids',), hidden='tree-hidden',
        reference_injected='tree-injected', model_done=NS(record=lambda stream: None))
    request._joint_q1_pending = pending
    request.endpoint_stages = (steps - 1,)
    request.ordinary_core_graph_launches = request.joint_core_batches = 0
    request.joint_core_normal_rows = request.joint_core_tree_rows = 0
    records, forwards = [], []
    def cursors(role, stages, branches, parents):
        records.extend(stages)
        return [cursor]
    request.branch_manager = NS(get_or_create_cursors=cursors)
    def execute(req, task, cursors, views, tokens, slots):
        assert task is pending and tokens == [11] and slots == [5]
        task.joint_core_steps += 1
        return 'batch'
    graph = NS(raven_joint_core=NS(execute=execute), q1_tree_stream=NS(wait_event=lambda event: None),
        execute_raven_q1_role=lambda *args, **kwargs: forwards.append((args, kwargs)) or 'logits')
    request.runner = NS(decode_cuda_graph_runner=graph, device='cpu')
    with patch('torch.cuda.Event', return_value=NS(record=lambda stream: None)), \
         patch('torch.cuda.current_stream', return_value=object()), \
         patch('torch.cuda.stream', return_value=nullcontext()):
        for step in range(steps):
            assert request.recurrent([steps + step], [11], [3], [2], [5]) == 'batch'
            assert len(forwards) == int(step == steps - 1)
            assert pending.joint_core_steps == step + 1
    assert records == list(range(steps, 2 * steps))
    assert forwards[0][1] == {'q1_final_prefix_limits': 0}
    assert request._joint_q1_pending is None and pending.q1_logits == 'logits'
    assert request.joint_core_batches == steps
    assert request.joint_core_normal_rows == steps and request.joint_core_tree_rows == steps * 4


def test_joint_selection_cannot_read_an_unrecorded_completion_event():
    from sglang_recurrent.loopspec.request import RecurrentRequest
    request = RecurrentRequest.__new__(RecurrentRequest)
    with pytest.raises(RuntimeError, match='before all real core steps'):
        request.queue_q1_tree_selection(NS(selection_queued=False, joint_normal_width=4, q1_logits=None))


def test_small_budget_screen_keeps_schedule_and_labels_coverage_changes():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from benchmark_joint_core_budget import arms
    choices = arms()
    for spec in choices:
        assert spec['K'] == 8 and spec['warmup'] == 32 and spec['gate'] == 2
        assert spec['env']['LOOPSPEC_RAVEN_SMALL_GEMM_TILE'] == 'adaptive32'
    for spec in choices[2:]:
        assert spec['nodes'] in (4, 8) and spec['depth'] <= spec['nodes']
        widths = list(map(int, spec['env']['LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS'].split(',')))
        assert max(widths) == spec['nodes']
        assert spec['env'].get('LOOPSPEC_Q1_TREE_LOGIT_ONLY_MIN_PATH') == (
            '3' if spec['name'].endswith('_coverage') else None)

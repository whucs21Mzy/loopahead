from types import SimpleNamespace as NS
import pytest
import torch
from contextlib import nullcontext
from unittest.mock import patch
from sglang_recurrent.loopspec.raven_tail_merge import split_final_slots, eligible_tail


def test_disjoint_owners_keep_absolute_positions():
    for prefix, suffix, tail in ((5, 4, 2), (80, 1, 3), (200, 13, 2)):
        slots = tuple(range(10, 10 + suffix + tail))
        block, tail_prefix, extra = split_final_slots(prefix, slots, suffix)
        assert set(block).isdisjoint(extra)
        assert block + extra == slots
        assert tail_prefix == prefix + suffix
    with pytest.raises(ValueError):
        split_final_slots(3, (10, 10), 1)


def test_tail_never_crosses_q2_or_uses_wrong_token_context_or_stage():
    block = NS(index=10, context=(1, 7))
    nodes = (NS(token=7), NS(token=8, prediction=9))
    first = NS(index=12, token=9, context=(1, 7, 8, 9), state=3,
               stage=25, branch=6, parent_branch=5, first_token=10)
    second = NS(index=13, token=10, context=(1, 7, 8, 9, 10), state=4,
                stage=24, branch=7, parent_branch=6, first_token=11)
    def select():
        return eligible_tail((first, second), block_lane=block, nodes=nodes,
            stages=32, stop=31, q2_depth=16, maximum=2)
    assert select() == (first, second)
    second.token = 99
    assert select() == (first,)
    first.stage = 16
    assert select() == ()
    first.stage = 25
    first.context = (2, 7, 8, 9)
    assert select() == ()


def test_shared_final_graph_splits_real_cursor_ownership_and_keeps_cross_stream_inputs():
    from sglang_recurrent.loopspec.request import RecurrentRequest, PendingRavenQ1Block
    from sglang_recurrent.loopspec.branching.manager import TimelineCursor
    from sglang_recurrent.loopspec.pipeline import PipelineLane, PrefetchedQ1Node

    class Event:
        def record(self, *args):
            pass
        def synchronize(self):
            pass
    class Stream:
        def wait_event(self, event):
            pass

    request = RecurrentRequest.__new__(RecurrentRequest)
    request.stages = 8
    request.prefill_len = 10
    request.endpoint_stages = (0, 3, 7)
    mapping = torch.zeros(24, 32, dtype=torch.int32)
    graph = NS(input_ids=torch.zeros(6, dtype=torch.long),
        raven_q1_role_graphs={('core', 0, 4): object()})
    request.runner = NS(device='cpu', decode_cuda_graph_runner=graph,
        req_to_token_pool=NS(req_to_token=mapping), pipeline_schedule=NS(step_size=1))
    root = PipelineLane(7, 0, 7, branch=1, parent_branch=0, context=(7,))
    first = PipelineLane(5, 3, 10, branch=4, parent_branch=3, state=4,
        context=(7, 8, 9, 10), first_token=11)
    second = PipelineLane(4, 4, 11, branch=5, parent_branch=4, state=5,
        context=(7, 8, 9, 10, 11), first_token=12)
    nodes = (PrefetchedQ1Node(7, 1, 8, 1), PrefetchedQ1Node(8, 2, 9, 2),
             PrefetchedQ1Node(9, 3, 10, 3))
    cursors = {}
    def cursor(role, stages, branches, parents):
        key = (role, stages[0], branches[0])
        if key not in cursors:
            cursors[key] = TimelineCursor(len(cursors), 11)
        return [cursors[key]]
    request.branch_manager = NS(get_or_create_cursors=cursor)
    stream = Stream()
    pending = PendingRavenQ1Block(1, 0, (8, 9), (1, 2, 3), (6, 5),
        [torch.ones(2), torch.ones(2) * 2], [torch.ones(2)] * 2, 7, [], set(),
        Event(), Event(), stream, (), continuation_lanes=(first, second))
    partial_hidden = torch.tensor([[10., 10.], [11., 11.]])
    partial_injected = partial_hidden + 100
    def queue(prefix, job, lanes, **kwargs):
        assert kwargs['target_stage'] == 7
        job.continuation_done = Event()
        job.continuation_hidden = partial_hidden
        job.continuation_injected = partial_injected
        job.continuation_records = []
        job.continuation_shadow_branches = set()
        job.continuation_batch_lanes = lanes
        return True
    request._queue_raven_block_continuation_chain = queue
    def prepare(role, stage, parent, branch, tree):
        shadow = cursor(role, [stage], [branch], [parent])[0]
        slots = tuple(range(20 + 5 * len(cursors), 20 + 5 * len(cursors) + tree.node_count))
        shadow.owned_kv_slots.extend(slots)
        return shadow, 11, slots, torch.zeros(4), torch.zeros(4), torch.zeros(4), torch.zeros(4)
    request._prepare_raven_q1_block_role = prepare
    def execute(job, plan):
        assert job.tokens == (8, 9, 10, 11)
        job.hidden_rows = [row + 1 for row in job.hidden_rows]
        job.target_core_rows = 4
        job.target_core_launches = 1
        job.target_post_rows = 4
        return torch.arange(20.).reshape(4, 5)
    request._execute_raven_block_plan = execute
    with patch.dict('os.environ', {'LOOPSPEC_RAVEN_BLOCK_MERGED_FINAL_TAIL': '1',
                                  'LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_OVERLAP': '0'}), \
         patch('torch.cuda.current_stream', return_value=stream), \
         patch('torch.cuda.Event', Event), patch('torch.cuda.stream', lambda _: nullcontext()):
        assert request._try_merge_raven_block_final_tail(root, NS(nodes=nodes), pending)
    assert pending.continuation_done is pending.done
    assert any(value is partial_hidden for value in pending.keepalive)
    assert any(value is partial_injected for value in pending.keepalive)
    assert torch.equal(pending.continuation_hidden, partial_hidden + 1)
    assert pending.merged_suffix_logits.shape == (2, 5)
    for block_record, tail_record in zip(pending.records, pending.continuation_records, strict=True):
        block_shadow, tail_shadow = block_record[3], tail_record[3]
        assert set(block_shadow.owned_kv_slots).isdisjoint(tail_shadow.owned_kv_slots)
        assert tuple(block_shadow.owned_kv_slots) == block_record[5]
        assert tuple(tail_shadow.owned_kv_slots) == tail_record[5]
        assert tail_record[4] == block_record[4] + 2

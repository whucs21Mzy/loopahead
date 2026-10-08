from types import SimpleNamespace as NS
from collections import Counter
import json
import pytest
import torch
from sglang_recurrent.loopspec.pipeline import PipelineLane
from sglang_recurrent.loopspec.q1_bonus_task import DeferredQ1Bonus, bonus_work_totals
from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor


def fixture():
    owner = PipelineLane(8, 1, 10, branch=3, context=(1, 10))
    lane = PipelineLane(0, 4, 13, branch=7, parent_branch=6, context=(1, 10, 11, 12, 13))
    task = DeferredQ1Bonus(owner, object(), 4, lane.context, 5)
    return task, lane, {7: 6, 6: 5, 5: 3}


def test_exact_stage_zero_descendant_only():
    task, lane, parents = fixture()
    assert task.match([lane], parents) is lane
    assert task.match([lane], {}) is None
    assert task.match([], parents) is None
    assert task.match([lane], {6: 5, 5: 6}) is None


@pytest.mark.parametrize('field,value', [('stage', 8), ('state', 1),
    ('prefetched_q1', object()), ('index', 5), ('token', 14), ('context', (9, 10, 11, 12, 13))])
def test_reject_wrong_identity_or_already_progressing_lane(field, value):
    task, lane, parents = fixture()
    setattr(lane, field, value)
    assert task.match([lane], parents) is None


def test_reject_ambiguous_consumption():
    task, lane, parents = fixture()
    with pytest.raises(RuntimeError, match='multiple consumers'):
        task.match([lane, lane], parents)


def test_graph_arena_lease_blocks_another_tree():
    executor = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
    task, lane, _ = fixture()
    executor._deferred_q1_bonus = task
    assert not executor.should_prefetch_q1_tree(lane)
    assert executor._bonus_holds() == (task.owner,)
    executor.echo_q1_tree_early_launch = True
    executor.prelaunch_q1_tree_for_next_cycle([lane])


def test_discard_drains_before_releasing_owner_without_publishing():
    executor = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
    task, _, _ = fixture()
    executor._deferred_q1_bonus = task
    executor._q1_tree_coverage = dict(bonus_deferred_discard_wait_seconds=0., bonus_deferred_discarded=0)
    log = []
    def finish(pending):
        assert pending is task.pending and executor._bonus_holds() == (task.owner,)
        log.append('drain')
    executor.request = NS(finish_q1_tail_bonus=finish)
    executor._record_deferred_bonus_cost = lambda pending, accepted: log.append(('cost', accepted))
    executor._discard_deferred_bonus()
    assert log == ['drain', ('cost', 0)]
    assert executor._bonus_holds() == ()
    assert executor._q1_tree_coverage['bonus_deferred_discarded'] == 1
    executor._discard_deferred_bonus()
    assert len(log) == 2


def test_deferred_result_does_not_spawn_recursive_probe():
    executor = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
    assert not executor._bonus_probe_eligible(NS(deferred_bonus_consumer=True), 3)


def test_main_path_is_returned_without_finishing_bonus():
    executor = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
    owner = PipelineLane(0, 3, 10, branch=7, context=(1, 10))
    bonus = NS()
    path = NS(tokens=(10, 11), node_indices=(0, 1), next_token=12,
              node_sources=('history', 'history'))
    verified = NS(path=path, topk=((11,), (12,)), hidden=torch.ones(2, 3),
                  injected=torch.ones(2, 3), slots=(8, 9), state_slots=None,
                  proposal_probabilities=None,
                  role_kv_slots=((('core', 0, 8),), (('core', 0, 9),)))
    pending = NS(prepared_verification=verified, bonus_pending=bonus,
                 future_root_lane=owner, graph_width=2, requested_budget=2)
    tree = NS(node_count=2, tokens=(10, 11), sources=('history', 'history'))
    def forbidden(*args):
        pytest.fail('main-path publication must not wait for bonus')
    slots = iter(range(2))
    executor.request = NS(finish_q1_tail_bonus=forbidden, finish_q1_tree=forbidden,
        runner=NS(decode_cuda_graph_runner=NS(recurrent_hidden_bank=torch.zeros(2, 3),
                                             recurrent_injected_bank=torch.zeros(2, 3))))
    executor._state_slots = NS(acquire=lambda: next(slots))
    executor.tree_memory = NS(stage_path=lambda tokens, topk: topk, future_logits=None)
    executor._q1_tree_bonus_cross_cycle = executor._q1_tree_bonus_probe = True
    executor._deferred_q1_bonus = executor._q1_tree_budget = None
    executor._tree_survival = None
    executor._q1_tree_coverage = Counter()
    executor.metrics = dict(pipeline_cycles=7)
    executor.echo_q1_block_min_tokens = 6
    executor.q1_tree_candidate_nodes_by_source = Counter()
    executor.q1_tree_accepted_nodes_by_source = Counter()
    for name in ('q1_tree_calls', 'q1_tree_paths_ge_block_min', 'q1_tree_nodes',
                 'q1_tree_target_rows', 'q1_tree_accepted', 'q1_tree_accept_one',
                 'q1_tree_accept_multi', 'q1_tree_seconds', 'q1_tree_finish_host_seconds'):
        setattr(executor, name, 0)
    result = executor.finish_prefetch_q1_tree((tree, pending))
    assert tuple(node.token for node in result) == (10, 11)
    assert all(node.proposal_state is None for node in result)
    assert executor._deferred_q1_bonus.pending is bonus
    assert executor._deferred_q1_bonus.context == (1, 10, 11, 12)
    assert executor._deferred_q1_bonus.index == 5
    assert executor._deferred_q1_bonus.launch_cycle == 7
    assert executor.q1_tree_accepted == 2


@pytest.mark.parametrize('deferred', [False, True])
def test_normalized_totals_never_double_count_bonus(deferred):
    counts = dict(bonus_probe_calls=4, bonus_probe_model_seconds=2.)
    if deferred:
        counts.update(bonus_deferred_consumed=3,
                      bonus_deferred_consumed_model_seconds=1.5,
                      bonus_deferred_discarded_rows=1)
    totals = bonus_work_totals(13 if deferred else 10, 103 if deferred else 104,
                               6.5 if deferred else 5., counts)
    assert totals == dict(q1_tree_main_calls=10, q1_total_forward_passes=14,
        q1_total_target_rows=104, q1_main_model_event_seconds=5., q1_total_model_event_seconds=7.)


def test_server_exports_normalized_counters():
    from sglang_recurrent.server.metrics import log_decode_metrics
    totals = bonus_work_totals(10, 100, 5., {})
    stats = dict(totals, pipeline_cycles=10, pre_rows=10, recurrent_rows=80, post_rows=10,
                 verified_proposals=8, first_rejections=0, second_verifications=0,
                 second_acceptances=0, second_rejections=0)
    logs = []
    logger = NS(info=lambda message, *args: logs.append(message % args))
    log_decode_metrics(logger, 10, 1., stats)
    payload = json.loads(logs[0].split(' ', 1)[1])
    assert all(payload[key] == value for key, value in totals.items())

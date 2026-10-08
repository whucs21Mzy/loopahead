from types import SimpleNamespace as NS
import pytest

from sglang_recurrent.loopspec.echo_tree import EchoQ1TwoTierMemory, EchoQ1Tree
from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
from sglang_recurrent.loopspec.pipeline import PipelineLane, PrefetchedQ1Node
from sglang_recurrent.loopspec.q1_computed import ComputedQ1Logits


class Automaton:
    def __init__(self): self.inserted = []
    def insert(self, values): self.inserted.append(tuple(values))
    def build(self): pass


def publish(cache, ctx=(1,2,3), row=(4,5), *, index=1, position=2, cycle=5, source='ordinary'):
    return cache.publish(ctx, row, input_index=index, position=position,
                         source=source, available_cycle=cycle)


def executor(mode='available', *, delay=0, **memory_args):
    ex = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
    ex.echo_q1_tree = ex.echo_ordinary_q1_topk = True
    ex.echo_ordinary_q2_topk = ex.echo_q1_tree_target_logits = False
    ex.tree_memory = EchoQ1TwoTierMemory(Automaton(), (1,2,3), 3,
        computed_logits_mode=mode, **memory_args)
    ex.request = NS(prefill_len=2)
    ex.metrics = {'pipeline_cycles': 4}
    ex.decisions = NS(topk_offset=1)
    ex.echo_q1_tree_overlay_delay_cycles = delay
    ex.ordinary_q1_topk_rows = 0
    ex.record_tree_cache_use = lambda lane: None
    return ex


def test_complete_prefix_token_position_and_visibility_not_suffix_alias():
    cache = ComputedQ1Logits()
    assert publish(cache)
    assert cache.lookup((1,2,3), cycle=4) is None
    assert cache.lookup((9,2,3), cycle=5) is None
    assert cache.lookup((2,3), cycle=5) is None
    assert cache.lookup((1,2,3), cycle=5, input_index=2) is None
    assert cache.lookup((1,2,3), cycle=5, position=3) is None
    assert cache.lookup((1,2,3), cycle=5) == (4,5)
    assert cache.counts['hits'] == cache.counts['hit_ordinary'] == 1


def test_prediction_is_not_bonus_own_input_logits():
    cache = ComputedQ1Logits()
    publish(cache, row=(4,5))
    assert cache.lookup((1,2,3,4), cycle=5) is None
    publish(cache, (1,2,3,4), (6,7), index=2, position=3, source='bonus')
    assert cache.lookup((1,2,3,4), cycle=5) == (6,7)
    assert cache.counts['hit_bonus'] == 1


@pytest.mark.parametrize('ctx,index,position', [((2,3),1,2), ((1,2,3),2,3), ((1,2,3),1,3)])
def test_origin_and_absolute_position_changes_rejected_transactionally(ctx,index,position):
    cache = ComputedQ1Logits()
    publish(cache)
    before = dict(cache.rows), dict(cache.counts)
    with pytest.raises(ValueError, match='origin/absolute position'):
        publish(cache, ctx, index=index, position=position)
    assert before == (dict(cache.rows),dict(cache.counts))


def test_final_prefix_rejection_and_consumed_rows_are_pruned():
    cache = ComputedQ1Logits()
    publish(cache)
    publish(cache,(1,2,3,4),(6,), index=2,position=3)
    publish(cache,(1,2,3,9),(8,), index=2,position=3)
    cache.prune((1,2,3,4))
    assert list(cache.rows) == [(1,2,3,4)]
    assert not publish(cache,(1,2,3,9),(8,),index=2,position=3)
    assert cache.lookup((1,2,3,4),cycle=5) == (6,)
    before = dict(cache.rows)
    with pytest.raises(ValueError, match='monotone'):
        cache.prune((1,2,3,9))
    assert dict(cache.rows) == before


def test_bound_and_duplicate_keep_earliest_availability():
    cache = ComputedQ1Logits(2)
    assert publish(cache)
    assert not publish(cache,cycle=7,source='cached')
    assert cache.lookup((1,2,3),cycle=5,record=False) == (4,5)
    assert cache.counts['hits'] == 0
    publish(cache,(1,2,3,4),index=2,position=3)
    publish(cache,(1,2,3,4,5),index=3,position=4)
    assert len(cache.rows) == 2 and cache.counts['evicted'] == 1


@pytest.mark.parametrize('online,promote,overlay', [(False,True,True),(True,False,True),(True,True,False)])
def test_publication_respects_existing_memory_ablation_flags(online,promote,overlay):
    ex = executor(online_updates=online, promote_topk=promote, allow_branch_overlay=overlay)
    assert ex.tree_memory.computed_logits is None
    assert not ex._publish_computed_q1((1,2,3),1,3,(4,),source='ordinary')


def test_ordinary_endpoint_is_visible_request_locally_without_overlay_or_commit():
    ex = executor('ordinary',delay=2)
    lane = PipelineLane(7,1,3,context=(1,2,3))
    history = list(ex.tree_memory.automaton.inserted)
    ex._record_endpoint_topk(lane,'q1',(4,4,5,6))
    assert ex.tree_memory.lookup_topk(lane.context,(),current_cycle=6) == (None,None)
    assert ex.tree_memory.lookup_topk(lane.context,(),current_cycle=7) == ((4,5,6),'computed')
    evidence = ex.tree_memory.lookup_topk_evidence(lane.context,(),current_cycle=7,record_lookup=False)
    assert evidence.scope == 'full_context' and evidence.matched_tokens == 3
    assert ex.tree_memory.lookup_topk((9,2,3),(),current_cycle=7) == (None,None)
    assert ex.tree_memory.automaton.inserted == history
    assert not ex.tree_memory._topk_by_context and ex.tree_memory.promoted_topk_rows == 0


def test_q2_and_final_readouts_never_masquerade_as_computed_q1():
    ex = executor()
    ex.echo_ordinary_q2_topk = ex.echo_q1_tree_target_logits = True
    ex.ordinary_q2_topk_rows = ex.ordinary_q2_topk_changed_rows = 0
    ex.tree_max_breadth = 3
    lane = PipelineLane(7,1,3,context=(1,2,3))
    ex._record_endpoint_topk(lane,'q1',(4,4,5,6))
    ex._record_endpoint_topk(lane,'q2',(7,7,8,9))
    ex._record_endpoint_topk(lane,'final',(10,10,11,12))
    assert ex.tree_memory.lookup_topk(lane.context,(),current_cycle=5) == ((4,5,6),'computed')
    assert ex.tree_memory.computed_logits.counts['publications'] == 1


def test_cached_result_uses_completed_cycle_not_next_cycle():
    ex = executor()
    cached = PrefetchedQ1Node(3,7,4,17,q1_topk=(4,5))
    lane = PipelineLane(0,1,3,context=(1,2,3),prefetched_q1=cached)
    ex._consume_cached_q1_result(lane)
    assert ex.tree_memory.lookup_topk(lane.context,(),current_cycle=4) == ((4,5),'computed')
    assert lane.prefetched_q1 is None


def test_completed_tree_and_bonus_paths_publish_all_inputs_before_lane_birth():
    ex = executor()
    ex._publish_computed_q1_path((1,2,3),1,(3,4,5),((4,6),(5,7),(8,9)),source='tree')
    assert ex.tree_memory.lookup_topk((1,2,3,4),(),current_cycle=5) == ((5,7),'computed')
    # Last path input's logits predict bonus 8, but input 8 was not computed.
    assert ex.tree_memory.lookup_topk((1,2,3,4,5,8),(),current_cycle=5) == (None,None)
    ex._publish_computed_q1_path((1,2,3,4,5,8),4,(8,10),((10,11),(12,13)),source='bonus')
    assert ex.tree_memory.lookup_topk((1,2,3,4,5,8,10),(),current_cycle=5) == ((12,13),'computed')
    ex.tree_memory.commit((1,2,3),(4,),4,cycle=5)
    assert ex.tree_memory.lookup_topk((1,2,3,4,5,8),(),current_cycle=5) == ((10,11),'computed')
    ex.tree_memory.commit((1,2,3,4),(5,),99,cycle=5)
    assert not ex.tree_memory.computed_logits.rows


def test_ordinary_ablation_does_not_publish_tree_cached_or_bonus_rows():
    ex = executor('ordinary')
    ex._publish_computed_q1_path((1,2,3),1,(3,),((4,),),source='tree')
    assert not ex._publish_computed_q1((1,2,3),1,3,(4,),source='cached')
    assert not ex._publish_computed_q1((1,2,3),1,3,(4,),source='bonus')
    assert not ex.tree_memory.computed_logits.rows


def test_computed_row_precedes_stale_bounded_key_and_keeps_exact_ancestry():
    ex = executor()
    ex.tree_memory._topk_by_context[(1,2,3)] = (90,91)
    ex._publish_computed_q1((1,2,3),1,3,(4,5,6),source='ordinary')
    from sglang_recurrent.loopspec.echo_tree import refill_tree_with_context_logits
    b,s = refill_tree_with_context_logits(NS(candidates=[[3]]),root_token=3,
        context=(1,2,3),memory=ex.tree_memory,branch_overlay=(),current_cycle=5,
        max_nodes=8,max_depth=6,breadth=3,spine_first=True,q1_priority=True,
        reserve_policy='root_cover',collect_rank_stats=True)
    tree = EchoQ1Tree.from_buffer(b,3)
    assert tree.tokens == (3,4,5,6)
    assert tree.draft_topk_sources[0] == 'computed'
    assert dict(s.repair_statistics)['root_cover_root_full_context_nodes'] == 3


def test_publication_never_copies_topk_tensor_or_adds_a_forward():
    import inspect
    source = inspect.getsource(LosslessLoopSpecExecutor._publish_computed_q1)
    assert '.forward(' not in source and '.cpu(' not in source and '.synchronize(' not in source
    queued = inspect.getsource(LosslessLoopSpecExecutor.launch_prefetch_q1_tree)
    assignment = queued[queued.index('pending.retain_future_logits ='):queued.index('pending.sibling_cycle =')]
    assert 'computed' not in assignment

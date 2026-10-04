from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.pipeline import PipelineLane
from sglang_recurrent.loopspec.repair_coverage import FirstRejectionCoverage


def fixture():
    root = PipelineLane(8, 1, 7, context=(90, 7), branch=1, first_token=8,
                        q1_topk=(8, 9))
    tree = NS(tokens=(7, 8, 9, 10, 11, 12), paths=((0, 1, 3), (0, 2, 4), (0, 1, 5)))
    path = NS(node_indices=(0, 1, 3), tokens=(7, 8, 10), next_token=99)
    return root, tree, path, ((8, 9), (10, 12), (99, 100))


def assert_closed(ledger):
    ledger.retain([])
    m = ledger.metrics()
    p = 'q1_repair_coverage_'
    assert m[p+'trees'] == sum(m[p+k] for k in (
        'first_rejections', 'ancestor_lost', 'no_rejection', 'censored', 'evicted'))
    assert m[p+'first_rejections'] == m[p+'first_selected'] + m[p+'selection_censored']
    assert m[p+'selected_events'] == m[p+'selected_finalized'] + m[p+'selected_censored']
    assert m[p+'unsettled'] == m[p+'unselected'] == m[p+'wait_unsettled'] == 0


@pytest.mark.parametrize('source,known',[('computed',True),('overlay_backoff',True),('overlay_backoff',False)])
def test_missing_fresh_top2_is_distinguished_from_prebuild_memory_coverage(source,known):
    root,tree,path,topk=fixture()
    tree.draft_topk=((8,55) if known else (8,66),(),(),(),(),())
    tree.draft_topk_sources=(source,None,None,None,None,None)
    ledger=FirstRejectionCoverage(stages=32,keep_records=True)
    ledger.register(root,tree,path,((8,55),*topk[1:]),cycle=1)
    ledger.committed(root,55,cycle=2)
    selected=PipelineLane(8,2,55,context=root.context+(55,),branch=99)
    ledger.selected(root,selected,final_ready=set(),cached=False,cycle=2)
    c=ledger.counts
    assert c['top2_not_in_tree']==1
    assert c['missing_top2_prebuild_present']==known
    assert c['missing_top2_prebuild_absent']==(not known)
    assert c['missing_top2_prebuild_exact']==(known and source=='computed')
    assert ledger.records[0]['prebuild_topk']==list(tree.draft_topk[0])
    assert_closed(ledger)


def test_first_rejection_is_on_canonical_context_not_a_speculative_final_row():
    root, tree, path, topk = fixture()
    ledger = FirstRejectionCoverage(stages=32, keep_records=True)
    ledger.register(root, tree, path, topk, retained=((2, (90, 7, 8), 5),), cycle=3)
    ledger.committed(root, 8, q2=8, cycle=5)
    parent = PipelineLane(32, 2, 8, context=(90, 7, 8), branch=2,
                          first_token=10, q1_topk=(10, 12))
    ledger.committed(parent, 12, q2=12, cycle=6)
    selected = PipelineLane(24, 3, 12, context=(90, 7, 8, 12), branch=3, first_token=20)
    ledger.selected(parent, selected, final_ready=set(), cached=True, cycle=6)
    assert ledger.counts['first_rejections'] == ledger.counts['first_depth_2'] == 1
    assert ledger.counts['top2_covered'] == ledger.counts['tree_covered'] == 1
    assert ledger.counts['retained_selected_cached'] == ledger.counts['selected_stage_24'] == 1
    assert ledger.records[0]['parent_context'] == [90, 7, 8]
    ledger.committed(selected, 20, cycle=7)
    assert ledger.counts['selected_wait_cycles'] == 1
    assert_closed(ledger)


def test_selected_head_records_own_tail_progress_with_exact_parent_prefix():
    root, tree, path, topk = fixture()
    ledger = FirstRejectionCoverage(stages=32, keep_records=True)
    ledger.register(root, tree, path, topk, cycle=1)
    ledger.committed(root, 9, cycle=2)
    head = PipelineLane(24, 2, 9, context=root.context+(9,), branch=2,
                        parent_branch=1, first_token=11, second_token=12)
    valid = PipelineLane(16, 3, 11, context=head.context+(11,), branch=3,
                         parent_branch=2, q1_repair_dormant=True)
    cousin = PipelineLane(24, 3, 11, context=(999, 9, 11), branch=4,
                          parent_branch=2)
    ledger.selected(root, head, final_ready={2, 3}, cached=True, cycle=2,
                    rows=(valid, cousin))
    record = ledger.records[0]
    assert record['selected_stage'] == 32  # Completed GPU result, not stale stage.
    assert (record['selected_own_q1'], record['selected_own_q2']) == (11, 12)
    assert record['successor_rows'] == [dict(index=3, token=11, stage=32, own_q1=None, own_q2=None,
                                           parked=False, dormant=True)]
    assert_closed(ledger)


@pytest.mark.parametrize('own_q1,in_tree', [(11, True), (12, False)])
def test_computed_head_tail_absence_is_not_mistaken_for_failed_cache_transfer(own_q1, in_tree):
    root, tree, path, topk = fixture()
    ledger = FirstRejectionCoverage(stages=32, keep_records=True)
    ledger.register(root, tree, path, topk, cycle=1)
    ledger.committed(root, 9, cycle=2)
    head = PipelineLane(24, 2, 9, context=root.context+(9,), branch=2,
                        parent_branch=1, first_token=own_q1)
    ledger.selected(root, head, final_ready=set(), cached=True, cycle=2)
    assert ledger.records[0]['repair_tail_tree_tokens'] == [11]
    c = ledger.counts
    assert c['computed_head_own_q1_known'] == 1
    assert c['computed_head_own_q1_tail_in_tree'] == int(in_tree)
    assert c['computed_head_own_q1_tail_missing'] == int(not in_tree)
    assert_closed(ledger)


@pytest.mark.parametrize('case', ['absent', 'not_retained', 'retained'])
def test_top2_tree_retention_funnel_is_not_called_a_token_saving(case):
    root, tree, path, topk = fixture()
    ledger = FirstRejectionCoverage(stages=24)
    if case == 'absent':
        tree = NS(tokens=(7, 8, 9, 10, 11, 13), paths=tree.paths)
    kept = ((2, (90, 7, 8), 5),) if case == 'retained' else ()
    ledger.register(root, tree, path, topk, retained=kept, cycle=1)
    ledger.committed(root, 8, cycle=2)
    parent = PipelineLane(24, 2, 8, context=(90, 7, 8), branch=2, first_token=10)
    ledger.committed(parent, 12, cycle=3)
    selected = PipelineLane(0, 3, 12, context=(90, 7, 8, 12), branch=3)
    ledger.selected(parent, selected, final_ready=set(), cached=False, cycle=3)
    assert ledger.counts['top2_covered'] == 1
    assert ledger.counts['tree_covered'] == (case != 'absent')
    assert ledger.counts['top2_not_in_tree'] == (case == 'absent')
    assert ledger.counts['tree_not_retained'] == (case == 'not_retained')
    assert ledger.counts['retained_covered'] == (case == 'retained')
    assert ledger.counts['retained_selected_cached'] == 0  # not installed/ready
    assert_closed(ledger)


def test_identical_token_on_a_different_ancestor_is_not_internal_repair_coverage():
    root, tree, path, topk = fixture()
    ledger = FirstRejectionCoverage(stages=32)
    ledger.register(root, tree, path, topk, cycle=1)
    parent = PipelineLane(32, 0, 90, context=(91,), branch=9, first_token=7)
    ledger.committed(parent, 7, cycle=2)
    assert ledger.counts['ancestor_lost'] == 1
    assert not ledger.counts['first_rejections']
    assert_closed(ledger)


def test_bonus_rejection_and_eos_are_separate_from_rejected_input_nodes():
    root, tree, path, topk = fixture()
    ledger = FirstRejectionCoverage(stages=32)
    ledger.register(root, tree, path, topk, cycle=1)
    for index, (token, prediction) in enumerate(zip(path.tokens, (8, 10, 101)), 1):
        row = PipelineLane(32, index, token, context=root.context + path.tokens[1:index],
                           branch=index, first_token=(8, 10, 99)[index-1])
        ledger.committed(row, prediction, cycle=index+1)
    assert ledger.counts['tail_bonus_rejections'] == ledger.counts['first_depth_3'] == 1
    assert not ledger.counts['tree_covered']
    assert_closed(ledger)  # EOS can stop before the corrected child is born.
    assert ledger.counts['selection_censored'] == 1


def test_overlapping_trees_do_not_duplicate_canonical_wait_events():
    root, tree, path, topk = fixture()
    ledger = FirstRejectionCoverage(stages=32)
    for _ in range(2):
        ledger.register(root, tree, path, topk, cycle=1)
    ledger.committed(root, 9, q2=9, cycle=2)
    selected = PipelineLane(8, 2, 9, context=(90, 7, 9), branch=3, first_token=15)
    ledger.selected(root, selected, final_ready={3}, cached=True, cycle=2)
    assert ledger.counts['first_rejections'] == ledger.counts['first_selected'] == 2
    assert ledger.counts['canonical_q1_rejections'] == ledger.counts['selected_events'] == 1
    assert ledger.counts['selected_stage_32'] == 1
    assert_closed(ledger)


def test_no_rejection_closes_all_accepted_readouts_and_capacity_is_bounded():
    root, tree, path, topk = fixture()
    ledger = FirstRejectionCoverage(stages=16, capacity=1)
    for _ in range(2):
        ledger.register(root, tree, path, topk, cycle=1)
    for offset, (token, prediction) in enumerate(zip(path.tokens, (8, 10, 99))):
        row = PipelineLane(16, root.index + offset, token,
            context=root.context + path.tokens[1:offset+1], branch=offset+1, first_token=prediction)
        ledger.committed(row, prediction, cycle=offset+2)
    assert ledger.counts['no_rejection'] == ledger.counts['evicted'] == 1
    assert_closed(ledger)


def test_misaligned_actual_readouts_or_changed_selected_identity_fail_closed():
    root, tree, path, topk = fixture()
    ledger = FirstRejectionCoverage(stages=32)
    with pytest.raises(ValueError):
        ledger.register(root, tree, path, topk[:-1], cycle=1)
    with pytest.raises(RuntimeError):
        ledger.selected(root, PipelineLane(0, 2, 9, context=(90, 8, 9), branch=3),
                        final_ready=set(), cached=False, cycle=2)


def test_first_rejection_metrics_and_records_survive_server_export():
    import json
    from sglang_recurrent.server.metrics import log_decode_metrics
    captured = []
    logger = NS(info=lambda fmt, value: captured.append(json.loads(value)))
    stats = dict(pipeline_cycles=3, pre_rows=1, recurrent_rows=32, post_rows=4,
        verified_proposals=2, first_rejections=1, second_verifications=1,
        second_acceptances=1, second_rejections=0,
        q1_repair_coverage_first_rejections=2,
        q1_repair_coverage_records=[dict(parent_index=1, selected_stage=24)])
    log_decode_metrics(logger, 2, .1, stats, request_id='coverage-test')
    assert captured[0]['q1_repair_coverage_first_rejections'] == 2
    assert captured[0]['q1_repair_coverage_records'] == stats['q1_repair_coverage_records']

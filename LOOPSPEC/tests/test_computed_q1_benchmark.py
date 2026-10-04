import importlib
from pathlib import Path
import sys


def benchmark():
    sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
    return importlib.import_module('benchmark_raven_computed_q1')


def test_publication_modes_preserve_model_work_and_only_change_one_switch():
    bm = benchmark()
    specs = {s['name']:s for s in bm.arms()}
    for left,right in [('current8_b4','current_computed_available'),
            ('root3_context','root3_computed_ordinary'),
            ('root3_computed_ordinary','root3_computed_available')]:
        a,b = specs[left],specs[right]
        assert {k:v for k,v in a.items() if k not in ('name','env')} == {
            k:v for k,v in b.items() if k not in ('name','env')}
        assert {k for k in a['env'] if a['env'][k] != b['env'][k]} == {bm.MODE}
        assert (a['nodes'],a['depth'],a['K'],a['gate']) == (8,6,8,2)
        assert a['env']['LOOPSPEC_Q1_TREE_BONUS_PROBE'] == '0'
        assert a['env']['LOOPSPEC_Q1_TREE_FUTURE_LOGITS'] == 'off'
        assert a['env']['LOOPSPEC_RAVEN_JOINT_Q1_K'] == '1'
        assert a['env']['LOOPSPEC_RAVEN_JOINT_Q1_POST'] == '1'


def test_timing_switch_only_disables_detailed_diagnostics():
    bm = benchmark()
    for a,b in zip(bm.arms(),bm.arms(timing_only=True),strict=True):
        assert a['name'] == b['name']
        changed = {k for k in a['env'] if a['env'][k] != b['env'][k]}
        assert changed == ({'LOOPSPEC_Q1_TREE_STRUCTURE_LEDGER','LOOPSPEC_Q1_TREE_SURVIVAL_RECORDS'}
            if a['arm'] == 'fusion' else set())

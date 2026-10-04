from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from benchmark_boundary_repair import FLAG,arms


def test_boundary_ablations_keep_tree_graphs_kernels_and_repair_budgets_fixed():
    specs=arms()
    assert len(specs)==7 and specs[0]['arm']=='loopspec'
    control=specs[1]
    for spec in specs[1:]:
        assert (spec['K'],spec['nodes'],spec['depth'],spec['gate'])==(8,8,6,2)
        changed={key for key in spec['env'] if spec['env'][key]!=control['env'].get(key)}
        assert changed<={FLAG,'LOOPSPEC_Q1_TREE_RESERVE_POLICY'}
        assert spec['env']['LOOPSPEC_RAVEN_Q1_SIBLING_CAPACITY']=='4'
        assert spec['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_LEAVES']=='4'
        assert spec['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_EARLY_SUCCESSORS']=='spare'
    assert all(s['env'].get('LOOPSPEC_RAVEN_Q1_REPAIR_COVERAGE')=='1' for s in arms(diagnostic=True)[1:])

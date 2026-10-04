import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.ouro_rope_core_probe import rope_dispatch


def test_rope_probe_restores_dispatch_on_failure():
    original=lambda *args:None
    module=NS(_forward_method=original,forward_native=lambda *args:('q','k'),
              is_neox_style=True,rotary_dim=128,head_size=128)
    block=NS(self_attn=NS(rotary_emb=module,forward=original))
    with pytest.raises(RuntimeError,match='injected'):
        with rope_dispatch([block],True):
            assert module._forward_method is not original
            raise RuntimeError('injected')
    assert module._forward_method is original


def bench():
    sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
    return importlib.import_module('benchmark_ouro_core_gain')


def test_core_gain_separates_generic_rope_from_algorithm_and_depth(tmp_path):
    arms=bench().arms(tmp_path)
    by_name={a['name']:a for a in arms}
    assert by_name['loopspec']['arm']==by_name['loopspec_rope']['arm']=='loopspec'
    assert by_name['loopspec_rope']['env']['LOOPSPEC_OURO_FUSED_ROPE']=='1'
    for name in ['joint_rope','joint_rope_io','joint_rope_d10','joint_rope_d14']:
        arm=by_name[name]
        assert arm['nodes']==16 and arm['K']==1 and arm['gate']==2
        assert arm['updates']==by_name['joint_joined']['updates']
        assert not arm['env'].get('LOOPSPEC_OURO_ROPE_CORE_PROBE_DIR')
        assert arm['env']['LOOPSPEC_OURO_JOINT_Q1_CORE']=='joined'
    assert by_name['joint_rope_d10']['depth']==10
    assert by_name['joint_rope_d14']['depth']==14
    assert by_name['joint_rope']['depth']==6


def test_finalize_keeps_outputs_and_eos_cap_separate(tmp_path):
    row=dict(round=0,prompt_id=2,text='Final answer: 18',output_ids=[3,2],
        prompt_token_ids=[1,4],finish_reason=dict(type='stop',matched=2),
        metrics=dict(decode_tokens=1,decode_seconds=.1,pipeline_cycles=2))
    reports=[]
    for name in ['loopspec','loopspec_rope','joint_joined','joint_rope']:
        path=tmp_path/'gpu8_ouro/screen'/name/'online16'
        path.mkdir(parents=True)
        (path/'requests.json').write_text(json.dumps([row]))
        reports.append(dict(name=name))
    (tmp_path/'summary.json').write_text(json.dumps(reports))
    bench().finalize(tmp_path)
    summary=json.loads((tmp_path/'core_gain_summary.json').read_text())
    assert all(r['exact_ids']['loopspec'] for r in summary)
    assert all(r['strata']['natural_eos']['requests']==1 for r in summary)
    assert all(r['strata']['length_limited']['requests']==0 for r in summary)
    assert 'Final answer: 18' in (tmp_path/'model_outputs.txt').read_text()

import importlib
import json
from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as F

from sglang_recurrent.loopspec.ouro_projection_probe import errors
from sglang_recurrent.modeling.ouro_pointwise import ouro_silu_mul
from sglang_recurrent.modeling.ouro_projection import install_ouro_projection


def test_errors_separate_exactness_from_small_rounding():
    x = torch.tensor([1., 2.])
    assert errors(x, x)['exact']
    changed = errors(x+0.01, x)
    assert not changed['exact'] and changed['finite']
    assert changed['unequal_fraction'] == 1
    assert 0 < changed['relative_rms'] < .01


def test_pointwise_refuses_cpu():
    with pytest.raises(ValueError, match='CUDA'):
        ouro_silu_mul(torch.ones(3, 8))


def test_kernel_install_default_and_cpu_fallback_preserve_parameters(monkeypatch):
    from types import SimpleNamespace as NS
    original = lambda x: (x*3, None)
    module = NS(forward=original, tp_size=1, bias=None, weight=torch.ones(4,4),
        quant_method=type('UnquantizedLinearMethod', (), {})())
    monkeypatch.delenv('LOOPSPEC_OURO_PROJECTION_KERNEL', raising=False)
    install_ouro_projection(module, 'qkv')
    assert module.forward is original
    monkeypatch.setenv('LOOPSPEC_OURO_PROJECTION_KERNEL', 'qkv')
    weight = module.weight
    install_ouro_projection(module, 'qkv')
    assert module.weight is weight
    x = torch.ones(19,4)
    assert torch.equal(module.forward(x)[0], original(x)[0])


def test_kernel_install_rejects_bad_policy_and_quantization(monkeypatch):
    from types import SimpleNamespace as NS
    monkeypatch.setenv('LOOPSPEC_OURO_PROJECTION_KERNEL', 'auto')
    with pytest.raises(ValueError,match='policy'): install_ouro_projection(None,'qkv')
    monkeypatch.setenv('LOOPSPEC_OURO_PROJECTION_KERNEL', 'qkv')
    with pytest.raises(ValueError,match='unquantized'):
        install_ouro_projection(NS(tp_size=2), 'qkv')


def test_narrow_projection_window_is_explicit_and_validated(monkeypatch):
    from sglang_recurrent.modeling.ouro_projection import projection_window
    monkeypatch.delenv('LOOPSPEC_OURO_PROJECTION_MIN_ROWS', raising=False)
    monkeypatch.delenv('LOOPSPEC_OURO_PROJECTION_MAX_ROWS', raising=False)
    assert projection_window() == (17, 32)
    monkeypatch.setenv('LOOPSPEC_OURO_PROJECTION_MIN_ROWS', '1')
    monkeypatch.setenv('LOOPSPEC_OURO_PROJECTION_MAX_ROWS', '16')
    assert projection_window() == (1, 16)
    monkeypatch.setenv('LOOPSPEC_OURO_PROJECTION_MAX_ROWS', '0')
    with pytest.raises(ValueError, match='window'):
        projection_window()


def test_projection_context_restores_every_module_on_error():
    from types import SimpleNamespace as NS
    from sglang_recurrent.modeling.ouro_projection import projection_dispatch
    def module():
        return NS(forward=lambda x: (x*3, None), tp_size=1, bias=None,
            weight=torch.ones(4, 4), quant_method=type('UnquantizedLinearMethod', (), {})())
    qkv, output, down = module(), module(), module()
    block = NS(self_attn=NS(qkv_proj=qkv, o_proj=output), mlp=NS(down_proj=down))
    previous = [m.forward for m in (qkv, output, down)]
    with pytest.raises(RuntimeError, match='restore'):
        with projection_dispatch([block], 'balanced', cols=64):
            assert all(m.forward is not f for m, f in zip((qkv, output, down), previous))
            raise RuntimeError('restore')
    assert all(m.forward is f for m, f in zip((qkv, output, down), previous))


def test_silu_disabled_and_cpu_fallback(monkeypatch):
    from types import SimpleNamespace as NS
    from sglang_recurrent.modeling.ouro_pointwise import install_ouro_silu
    original = lambda x: x+1
    module = NS(_forward_method=original)
    monkeypatch.setenv('LOOPSPEC_OURO_FUSED_SILU', '0')
    install_ouro_silu(module)
    assert module._forward_method is original
    monkeypatch.delenv('LOOPSPEC_OURO_FUSED_SILU', raising=False)
    install_ouro_silu(module)
    assert module._forward_method is not original
    x = torch.zeros(2,4)
    assert torch.equal(module._forward_method(x),original(x))


def test_projection_does_not_install_core_consumer_interface():
    # The core timing probe and operand probe have distinct lifecycles. A
    # projection-only arm must never enter finish_q1_tree's readiness logging.
    from sglang_recurrent.loopspec.ouro_projection_probe import OuroProjectionProbe
    assert not hasattr(OuroProjectionProbe, 'record_consumer')
    from sglang_recurrent.loopspec.ouro_joint_core import OuroJointCoreGraphs
    import inspect
    assert 'self.projection_probe = OuroProjectionProbe' in inspect.getsource(OuroJointCoreGraphs.__init__)


def test_projection_arm_does_not_change_draft_budget(tmp_path):
    sys.path.insert(0, str(Path(__file__).parents[1]/'scripts'))
    bench = importlib.import_module('benchmark_ouro_projection')
    choices = bench.arms(tmp_path)
    assert [x['name'] for x in choices] == ['loopspec', 'joint_joined', 'joint_projection_probe']
    base, diag = choices[1:]
    for field in ('nodes', 'depth', 'gate', 'reserve', 'K', 'updates'):
        assert base[field] == diag[field]
    assert base['nodes'] == 16 and base['depth'] == 6
    assert not base['env'].get('LOOPSPEC_OURO_PROJECTION_PROBE_DIR')
    for arm in ('joint_joined', 'joint_projection_probe'):
        folder = tmp_path/'gpu8_ouro/screen'/arm/'online16'
        folder.mkdir(parents=True)
        (folder/'requests.json').write_text(json.dumps([dict(round=0,prompt_id=4,
            output_ids=[10, 2],prompt_token_ids=[3],text='Final answer: 540',finish_reason='stop')]))
    bench.export_outputs(tmp_path)
    assert 'Final answer: 540' in (tmp_path/'model_outputs.txt').read_text()
    assert json.loads((tmp_path/'probe_output_parity.json').read_text())['diagnostic_output_ids_exact']


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('rows', [1, 17, 19, 32])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
def test_silu_fusion_preserves_narrow_rounding(rows, dtype):
    x = torch.randn(rows, 2*5632, device='cuda', dtype=dtype)
    actual = ouro_silu_mul(x)
    expected = F.silu(x[:,:5632])*x[:,5632:]
    # Different exp implementations may disagree close to dtype half-way
    # points; never claim exactness on arbitrary inputs from a loose tolerance.
    torch.testing.assert_close(actual, expected, atol=.016 if dtype==torch.bfloat16 else .002,
        rtol=.008 if dtype==torch.bfloat16 else .001)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_silu_graph_and_row_stride():
    x = torch.randn(6, 32, device='cuda', dtype=torch.bfloat16)[::2]
    ouro_silu_mul(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph): actual = ouro_silu_mul(x)
    graph.replay()
    torch.testing.assert_close(actual, F.silu(x[:,:16])*x[:,16:], atol=.016, rtol=.008)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('rows', [16, 19, 32, 33])
def test_projection_dispatch_measured_widths_and_native_fallback(rows, monkeypatch):
    from types import SimpleNamespace as NS
    from sglang_recurrent.modeling.skinny_gemm import skinny_linear
    monkeypatch.setenv('LOOPSPEC_OURO_PROJECTION_KERNEL', 'balanced')
    weight = torch.randn(128, 256, device='cuda', dtype=torch.bfloat16)*.01
    x = torch.randn(rows, 256, device='cuda', dtype=weight.dtype)
    for kind in ('qkv', 'o', 'down'):
        original = lambda x: (F.linear(x, weight), None)
        module = NS(forward=original, tp_size=1, bias=None, weight=weight,
            quant_method=type('UnquantizedLinearMethod', (), {})())
        install_ouro_projection(module,kind)
        actual = module.forward(x)[0]
        expected = (skinny_linear(x, weight, splits=1 if kind=='qkv' else 4)
                    if 17 <= rows <= 32 else original(x)[0])
        assert torch.equal(actual,expected)
        assert module.weight is weight


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('rows', [1, 8, 13, 16, 17])
def test_explicit_narrow_dispatch_retains_native_outside_window(rows, monkeypatch):
    from types import SimpleNamespace as NS
    from sglang_recurrent.modeling.skinny_gemm import skinny_linear
    monkeypatch.setenv('LOOPSPEC_OURO_PROJECTION_KERNEL', 'balanced')
    monkeypatch.setenv('LOOPSPEC_OURO_PROJECTION_MIN_ROWS', '1')
    monkeypatch.setenv('LOOPSPEC_OURO_PROJECTION_MAX_ROWS', '16')
    monkeypatch.setenv('LOOPSPEC_OURO_PROJECTION_BLOCK_COLS', '64')
    weight = torch.randn(128, 256, device='cuda', dtype=torch.bfloat16)*.01
    x = torch.randn(rows, 256, device='cuda', dtype=weight.dtype)
    for kind in ('qkv', 'o', 'down'):
        original = lambda x: (F.linear(x, weight), None)
        module = NS(forward=original, tp_size=1, bias=None, weight=weight,
            quant_method=type('UnquantizedLinearMethod', (), {})())
        install_ouro_projection(module, kind)
        expected = (skinny_linear(x, weight, splits=1 if kind=='qkv' else 4, block_cols=64)
                    if rows <= 16 else original(x)[0])
        assert torch.equal(module.forward(x)[0], expected)

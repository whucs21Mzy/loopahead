from contextvars import Context
from types import SimpleNamespace as NS

import pytest
import torch

from sglang_recurrent.modeling import invariant_gemm as module


@pytest.mark.parametrize('rows,tile', [(1,16),(16,16),(17,32),(32,32),(33,16),(64,16)])
def test_native_policy_and_override_do_not_pad_or_change_rows(rows, tile):
    assert module.projection_tile(rows, 'adaptive32') == tile
    assert module.projection_tile(rows, '16') == 16
    with module.projection_tile_override(32):
        assert module.projection_tile(rows, '16') == 32
        with module.projection_tile_override(16):
            assert module.projection_tile(rows, 'adaptive32') == 16
        assert module.projection_tile(rows, 'adaptive32') == 32
        assert Context().run(module.projection_tile, rows, '16') == 16
    assert module.projection_tile(rows, 'adaptive32') == tile


@pytest.mark.parametrize('value', [True, None, 0, 64, '16', 16.0])
def test_invalid_tile_cannot_be_silently_cast(value):
    with pytest.raises(ValueError):
        with module.projection_tile_override(value): pass


def test_override_and_audit_restore_after_exceptions():
    with pytest.raises(RuntimeError):
        with module.projection_tile_override(32), module.projection_launch_audit() as audit:
            module.record_projection_launch('gemm', 17, 2048, 6144, 32)
            with module.projection_launch_audit() as inner:
                module.record_projection_launch('two_source_adapter', 17, 4096, 2048, 32)
            raise RuntimeError('capture failure')
    assert module.projection_tile(17, '16') == 16
    module.record_projection_launch('gemm', 17, 2048, 6144, 16)
    assert list(audit.values()) == [1] and list(inner.values()) == [1]
    assert module._launch_audit.get() is None


def test_installed_dispatch_and_two_source_adapter_share_capture_override(monkeypatch):
    from sglang.srt.batch_invariant_ops import batch_invariant_ops as ops
    from sglang_recurrent.modeling import two_source_adapter as adapter_module
    calls = []
    monkeypatch.setenv('LOOPSPEC_RAVEN_SMALL_GEMM_TILE', 'adaptive32')
    monkeypatch.setattr(module, '_installed', False)
    monkeypatch.setattr(ops, '_matmul_persistent_triton', lambda *args: 'fallback')
    monkeypatch.setattr(module, 'small_invariant_mm', lambda *args,block_rows: calls.append(('gemm',block_rows)))
    monkeypatch.setattr(adapter_module, 'two_source_adapter', lambda *args,block_rows: calls.append(('adapter',block_rows)))
    monkeypatch.setattr(adapter_module, 'adapter_policy_supported', lambda *args,**kwargs: True)
    monkeypatch.setattr('sglang.srt.batch_invariant_ops.is_batch_invariant_mode_enabled', lambda: True)
    monkeypatch.setattr('sglang.srt.server_args.get_global_server_args', lambda: NS(enable_lora=False))
    module.install_small_invariant_gemm()
    def tensor(shape):
        return NS(ndim=2,shape=shape,dtype=torch.bfloat16,is_cuda=True,device='cuda:0')
    hidden, injected, weight = tensor((17,2048)), tensor((17,2048)), tensor((2048,4096))
    adapter = NS(weight=weight,bias=None)
    def both():
        ops._matmul_persistent_triton(hidden,tensor((2048,6144)))
        adapter_module.try_two_source_adapter(adapter,hidden,injected)
    both()
    with module.projection_tile_override(16): both()
    with module.projection_tile_override(32): both()
    both()
    assert calls == [('gemm',32),('adapter',32),('gemm',16),('adapter',16),
                     ('gemm',32),('adapter',32),('gemm',32),('adapter',32)]

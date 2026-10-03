from sglang_recurrent.integrations import flashinfer
from sglang_recurrent.modeling import invariant_gemm


def test_canonical_target_cannot_be_bypassed_by_tinygemm(monkeypatch):
    calls = []
    monkeypatch.setenv("LOOPSPEC_RAVEN_SMALL_INVARIANT_GEMM", "1")
    monkeypatch.setattr(invariant_gemm, "install_small_invariant_gemm", lambda: calls.append(1))

    def no_tinygemm_probe():
        raise AssertionError("canonical target must not probe/install TinyGEMM")

    monkeypatch.setattr(flashinfer.torch.cuda, "is_available", no_tinygemm_probe)
    result = flashinfer.install_linear_backend()
    assert calls == [1]
    assert result["active"] == "torch"
    assert "bypass disabled" in result["reason"]


def test_default_cpu_path_does_not_install_canonical_patch(monkeypatch):
    monkeypatch.delenv("LOOPSPEC_RAVEN_SMALL_INVARIANT_GEMM", raising=False)
    monkeypatch.setattr(flashinfer, "_installed", False)
    monkeypatch.setattr(flashinfer.torch.cuda, "is_available", lambda: False)

    def not_requested():
        raise AssertionError("canonical GEMM is opt-in")

    monkeypatch.setattr(invariant_gemm, "install_small_invariant_gemm", not_requested)
    assert flashinfer.install_linear_backend() == {"active": "torch", "reason": "CUDA is unavailable"}

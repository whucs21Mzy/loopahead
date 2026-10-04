import importlib.util
import importlib.metadata as metadata
from pathlib import Path


spec = importlib.util.spec_from_file_location('reproduction_env',
    Path(__file__).resolve().parents[1] / 'scripts/check_reproduction_env.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_exact_versions_pass_without_importing_model_or_gpu_packages():
    packages, errors = module.inspect_dependencies(module.EXPECTED.__getitem__)
    assert not errors and set(packages) == set(module.EXPECTED)


def test_torch_build_suffix_is_allowed():
    _, errors = module.inspect_dependencies(lambda name:
        '2.11.0+cu130' if name == 'torch' else module.EXPECTED[name])
    assert not errors


def test_missing_dependency_is_not_silently_accepted():
    def version(name):
        if name == 'flashinfer-cubin':
            raise metadata.PackageNotFoundError(name)
        return module.EXPECTED[name]
    packages, errors = module.inspect_dependencies(version)
    assert packages['flashinfer-cubin']['installed'] is None
    assert len(errors) == 1 and 'flashinfer-cubin' in errors[0]


def test_wrong_kernel_version_fails():
    _, errors = module.inspect_dependencies(lambda name:
        '0.4.3' if name == 'sglang-kernel' else module.EXPECTED[name])
    assert len(errors) == 1 and 'sglang-kernel' in errors[0]

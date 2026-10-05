import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from benchmark_joint_core_gemm import projection_dimensions


def test_olmo_uses_actual_width_not_huginn_5280():
    shapes = dict((name, (k, n)) for name, k, n in projection_dimensions(
        dict(n_embd=2048, intermediate_size=8192, n_heads=16, num_key_value_heads=16)))
    assert shapes == dict(adapter=(4096, 2048), qkv=(2048, 6144),
        o=(2048, 2048), gate_up=(2048, 16384), down=(8192, 2048))


def test_gqa_dimensions_and_old_default_are_explicit():
    shapes = dict((name, (k, n)) for name, k, n in projection_dimensions(
        dict(n_embd=2048, intermediate_size=8192, n_heads=32, num_key_value_heads=8)))
    assert shapes['qkv'] == (2048, 3072)
    assert projection_dimensions()[0] == ('adapter', 10560, 5280)


def test_unknown_or_nondivisible_head_geometry_fails_closed():
    with pytest.raises(ValueError):
        projection_dimensions(dict(n_embd=2048, intermediate_size=8192, n_heads=17))

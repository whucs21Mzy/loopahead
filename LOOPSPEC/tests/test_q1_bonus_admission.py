"""No GPU, tensor readback, model forward or mutable automaton is needed."""

from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.q1_bonus_admission import (
    bonus_candidate_admitted,
    bonus_candidate_path_length,
)


@pytest.mark.parametrize("length", (1, 2, 3, 4, 8, 16))
@pytest.mark.parametrize("minimum", (1, 2, 3, 4, 8, 16))
def test_contiguous_input_length_includes_bonus_root(length, minimum):
    tree = NS(paths=(tuple(range(length)),))
    assert bonus_candidate_path_length(tree) == length
    assert bonus_candidate_admitted(tree, minimum) == (length >= minimum)


def test_padding_and_sibling_count_are_not_continuation_length():
    tree = NS(paths=((0, 1), (0, 2), (0, 3)), node_count=4, graph_width=16)
    assert bonus_candidate_path_length(tree) == 2
    assert bonus_candidate_admitted(tree, 2)
    assert not bonus_candidate_admitted(tree, 3)


def test_one_deep_branch_counts_once_without_summing_paths():
    tree = NS(paths=((0, 1), (0, 2, 3), (0, 2, 4)))
    assert bonus_candidate_path_length(tree) == 3
    assert bonus_candidate_admitted(tree, 3)
    assert not bonus_candidate_admitted(tree, 4)


@pytest.mark.parametrize("capacity", (0, 1, 2, 3, 4, 10))
def test_remaining_capacity_caps_candidate_extent(capacity):
    tree = NS(paths=((0, 1, 2, 3),))
    assert bonus_candidate_path_length(tree, max_accept=capacity) == min(4, capacity)
    assert bonus_candidate_admitted(tree, 3, max_accept=capacity) == (capacity >= 3)


def test_singleton_default_admits_but_coverage_gate_rejects():
    tree = NS(paths=((0,),))
    assert bonus_candidate_admitted(tree)
    assert not bonus_candidate_admitted(tree, 2)


def test_empty_candidate_cannot_be_admitted():
    tree = NS(paths=())
    assert bonus_candidate_path_length(tree) == 0
    assert not bonus_candidate_admitted(tree)


def test_gate_does_not_mutate_candidate():
    tree = NS(paths=[[0, 1, 2], [0, 3]], node_count=4)
    original = deepcopy(tree)
    bonus_candidate_admitted(tree, 3, max_accept=2)
    assert tree == original


@pytest.mark.parametrize("minimum", (0, -1, -8))
def test_invalid_minimum_fails_before_dispatch(minimum):
    with pytest.raises(ValueError, match="minimum candidate path"):
        bonus_candidate_admitted(NS(paths=((0,),)), minimum)


def test_negative_capacity_is_invalid():
    with pytest.raises(ValueError, match="maximum accepted inputs"):
        bonus_candidate_admitted(NS(paths=((0,),)), max_accept=-1)


def test_only_cpu_retrieval_paths_are_read():
    class CPUPathsOnly:
        paths = ((0, 1),)

        def __getattr__(self, key):
            raise AssertionError(f"unexpected access to {key}")

    assert bonus_candidate_admitted(CPUPathsOnly(), 2)

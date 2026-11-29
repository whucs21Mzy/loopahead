from types import SimpleNamespace

import pytest

from loopahead.engine.request_mapping import tree_mapping_reservation


class Pool:
    def __init__(self, size, max_context_len, device, enable_memory_saver):
        self.shape = (size + 1, max_context_len)
        self.device = device
        self.enable_memory_saver = enable_memory_saver


@pytest.mark.parametrize("nodes", [8, 16])
def test_context_boundary_tree_has_mapping_space_without_extending_context(nodes):
    config = SimpleNamespace(context_len=2048, max_new_tokens=1024)
    original = Pool.__init__
    with tree_mapping_reservation(Pool, nodes):
        pool = Pool(128, config.context_len + 4, "cpu", False)
        assert 2047 + nodes <= pool.shape[1]
        assert config.context_len == 2048 and config.max_new_tokens == 1024
        assert pool.shape[0] == 129 and pool.device == "cpu"
    assert Pool.__init__ is original
    assert Pool(128, 2052, "cpu", False).shape == (129, 2052)


def test_loader_failure_restores_original_constructor_and_keyword_arguments_work():
    original = Pool.__init__
    with pytest.raises(RuntimeError, match="loader failure"):
        with tree_mapping_reservation(Pool, 16):
            pool = Pool(size=3, max_context_len=2052, device="cpu", enable_memory_saver=True)
            assert pool.shape == (4, 2068) and pool.enable_memory_saver
            raise RuntimeError("loader failure")
    assert Pool.__init__ is original


def test_non_tree_loader_keeps_original_constructor():
    original = Pool.__init__
    with tree_mapping_reservation(Pool, 0):
        assert Pool.__init__ is original


@pytest.mark.parametrize("invalid", [-1, True, 1.5])
def test_invalid_reservation_does_not_change_constructor(invalid):
    original = Pool.__init__
    with pytest.raises(ValueError):
        with tree_mapping_reservation(Pool, invalid):
            pass
    assert Pool.__init__ is original

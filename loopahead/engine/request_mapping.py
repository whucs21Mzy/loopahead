"""Reserve temporary flattened tree columns without extending model context."""

from contextlib import contextmanager


@contextmanager
def tree_mapping_reservation(pool_type, extra_columns: int):
    """Pad only request-to-KV indices, before attention/graphs retain them.

    Siblings occupy separate mapping columns even when they have the same
    logical token position. A tree near the context boundary can therefore
    need more columns than a legal accepted sequence. Model context, RoPE
    positions, request limits, and the physical KV token budget stay intact.
    The class hook is local to this scheduler process and restored on failure.
    """
    if type(extra_columns) is not int or extra_columns < 0:
        raise ValueError("tree mapping reservation must be a nonnegative integer")
    if not extra_columns:
        yield
        return
    original = pool_type.__init__

    def initialize(self, size, max_context_len, device, enable_memory_saver):
        original(self, size, max_context_len + extra_columns,
                 device, enable_memory_saver)

    pool_type.__init__ = initialize
    try:
        yield
    finally:
        pool_type.__init__ = original

"""Opt-in switches for expensive q1 block diagnostics."""

import os


def q1_block_diagnostics_enabled() -> bool:
    """Enable GPU-to-host debugging reads only when explicitly requested."""
    return (
        os.environ.get("LOOPAHEAD_Q1_BLOCK_DIAGNOSTICS") == "1"
        or os.environ.get("LOOPAHEAD_Q1_BLOCK_PREFIX_DIAG") == "1"
    )

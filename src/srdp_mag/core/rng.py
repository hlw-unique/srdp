"""Reproducible random streams.

Each physical process gets its own generator, derived deterministically from
``(seed, stream_name)``.  Adding a new stream therefore never shifts the
numbers drawn by an existing one - a property the legacy code lacked.
"""

from __future__ import annotations

import zlib

import numpy as np

__all__ = ["stream"]


def stream(seed: int, name: str) -> np.random.Generator:
    """Return a generator uniquely determined by (seed, name)."""
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    key = zlib.crc32(name.encode("utf-8"))
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(key)]))

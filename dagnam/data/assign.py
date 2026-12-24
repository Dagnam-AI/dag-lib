"""Stable row assignment: which part a row belongs to depends on the row alone.

Each row gets a fixed number in ``[0, 1]`` from a hash of the seed, the dataset id
and the row's identity (the decimal row number for row files, the relative POSIX
path for folder datasets). Adding rows, or adding or removing another dataset,
moves no existing row. This formula is a contract: changing it changes which rows
every saved plan trains and tests on.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import suppress
import hashlib

import numpy as np
import numpy.typing as npt

from dagnam.data import _engine


def unit(seed: int, dataset_id: str, row_identity: str) -> float:
    """Return the row's number: the first 8 bytes of its SHA-256, divided by 2**64."""
    message = f"{seed}\x1f{dataset_id}\x1f{row_identity}".encode()
    return int.from_bytes(hashlib.sha256(message).digest()[:8], "big") / 2**64


def units(seed: int, dataset_id: str, identities: Sequence[str]) -> npt.NDArray[np.float64]:
    """Return :func:`unit` of every identity, in order, as one array."""
    prefix = f"{seed}\x1f{dataset_id}\x1f"
    rows = [f"{row}" for row in identities]
    engine = _engine.active()
    if engine is not None:
        # Empty is safe: it is returned only by a call that finished, which wrote every item.
        result = np.empty(len(rows), dtype=np.float64)
        # Below: a lone surrogate raises again, as ever; an engine short of memory is made up for.
        with suppress(UnicodeEncodeError, MemoryError):
            engine.assign_units_into(prefix, rows, result)
            return result
        del result
    digests = b"".join(hashlib.sha256(f"{prefix}{row}".encode()).digest() for row in rows)
    # Every fourth big-endian word is the first 8 bytes of a 32-byte digest.
    return np.frombuffer(digests, dtype=">u8")[::4] / 2.0**64


def part(u: float, shares: Mapping[str, float]) -> str:
    """Return ``"test"``, ``"val"`` or ``"train"``: test takes the lowest numbers."""
    test = shares.get("test", 0.0)
    if u < test:
        return "test"
    if u < test + shares.get("val", 0.0):
        return "val"
    return "train"


def in_range(u: float, low: float, high: float) -> bool:
    """Return whether ``low <= u < high``."""
    return low <= u < high

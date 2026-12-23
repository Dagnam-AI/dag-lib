"""The compiled engine against the Python reference, on generated input."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from hypothesis import given, settings, strategies as st
import numpy.typing as npt
import pytest

from dagnam.data import _engine
from dagnam.data._polars_utils import tokenize_text
from dagnam.data.assign import units


def _outcome(call: Callable[[], npt.NDArray[Any]]) -> tuple[object, ...]:
    """What a call did: its array's dtype, shape and bytes, or its error."""
    try:
        array = call()
    except (OverflowError, ValueError) as exc:  # UnicodeEncodeError is a ValueError
        return (type(exc), str(exc))
    return (array.dtype, array.shape, array.tobytes())


def _assert_both_agree(call: Callable[[], npt.NDArray[Any]]) -> None:
    assert _engine.active() is not None, "the compiled engine of dagnam-core is missing"
    compiled = _outcome(call)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_engine, "_ACTIVE", None)
        assert compiled == _outcome(call)


# Every character ``str.split()`` splits on, and two lone surrogates, among any character at all.
_SPECIAL = (
    "\t\n\x0b\x0c\r\x1c\x1d\x1e\x1f \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005"
    "\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ud800\udfff"
)
_TEXTS = st.text(
    alphabet=st.one_of(st.sampled_from(_SPECIAL), st.characters(codec=None)), max_size=60
)
_ITEMS = st.one_of(_TEXTS, st.none(), st.integers(), st.floats())


@settings(max_examples=300, deadline=None)
@given(
    texts=st.lists(_ITEMS, max_size=8),
    maxlen=st.integers(-1, 8),
    num_words=st.one_of(st.integers(-3, 50), st.integers(2, 2**31 + 1)),
)
def test_tokenize_text(texts: list[object], maxlen: int, num_words: int) -> None:
    _assert_both_agree(lambda: tokenize_text(texts, maxlen, num_words))


@settings(max_examples=300, deadline=None)
@given(seed=st.integers(), dataset_id=_TEXTS, identities=st.lists(_TEXTS, max_size=8))
def test_units(seed: int, dataset_id: str, identities: list[str]) -> None:
    _assert_both_agree(lambda: units(seed, dataset_id, identities))

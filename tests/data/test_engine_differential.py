"""The compiled engine against the Python reference, on generated input."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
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


def _compare(call: Callable[[], npt.NDArray[Any]]) -> bool:
    """Assert both paths agree; say whether the engine itself gave the result, not the fallback."""
    engine = _engine.active()
    assert engine is not None, "the compiled engine of dagnam-core is missing"
    answered: list[str] = []

    def recorded(name: str) -> Callable[..., None]:
        def run(*args: object) -> None:
            getattr(engine, name)(*args)
            answered.append(name)

        return run

    names = ("encode_text_into", "assign_units_into")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_engine, "_ACTIVE", SimpleNamespace(**{n: recorded(n) for n in names}))
        compiled = _outcome(call)
        patch.setattr(_engine, "_ACTIVE", None)
        assert compiled == _outcome(call)
    return bool(answered)


# Every character ``str.split()`` splits on.
_SEPARATORS = (
    "\t\n\x0b\x0c\r\x1c\x1d\x1e\x1f \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005"
    "\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"
)
# Text the engine can read, and text with lone surrogates in it, which it hands back to the loop.
# Each has its own tests, so that the first kind cannot be crowded out by the second.
_CLEAN = st.text(
    alphabet=st.one_of(st.sampled_from(_SEPARATORS), st.characters(exclude_categories=("Cs",))),
    max_size=60,
)
_BROKEN = st.text(
    alphabet=st.one_of(st.sampled_from(_SEPARATORS + "\ud800\udfff"), st.characters(codec=None)),
    max_size=60,
)


def _batches(texts: st.SearchStrategy[str]) -> st.SearchStrategy[list[object]]:
    return st.lists(st.one_of(texts, st.none(), st.integers(), st.floats()), max_size=8)


@settings(max_examples=300, deadline=None)
@given(
    texts=_batches(_CLEAN),
    maxlen=st.integers(0, 8),
    num_words=st.one_of(st.integers(-3, 50), st.integers(2, 2**31)),
)
def test_tokenize_text(texts: list[object], maxlen: int, num_words: int) -> None:
    assert _compare(lambda: tokenize_text(texts, maxlen, num_words))


@settings(max_examples=100, deadline=None)
@given(
    texts=_batches(_BROKEN),
    maxlen=st.integers(-1, 8),
    num_words=st.one_of(st.integers(-3, 50), st.integers(2, 2**31 + 1)),
)
def test_tokenize_text_that_may_not_reach_the_engine(
    texts: list[object], maxlen: int, num_words: int
) -> None:
    _compare(lambda: tokenize_text(texts, maxlen, num_words))


@settings(max_examples=300, deadline=None)
@given(seed=st.integers(), dataset_id=_CLEAN, identities=st.lists(_CLEAN, max_size=8))
def test_units(seed: int, dataset_id: str, identities: list[str]) -> None:
    assert _compare(lambda: units(seed, dataset_id, identities))


@settings(max_examples=100, deadline=None)
@given(seed=st.integers(), dataset_id=_BROKEN, identities=st.lists(_BROKEN, max_size=8))
def test_units_with_surrogates(seed: int, dataset_id: str, identities: list[str]) -> None:
    _compare(lambda: units(seed, dataset_id, identities))

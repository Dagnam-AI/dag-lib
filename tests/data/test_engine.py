"""The compiled engine's seam: when it is used, when the Python runs, and what both give.

Every platform these tests run on has a native ``dagnam-core`` wheel, so a missing engine is a
failure here, never a skip.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock
import zlib

import numpy as np
import numpy.typing as npt
import pytest

from dagnam.data import _engine
from dagnam.data._polars_utils import tokenize_text
from dagnam.data.assign import unit, units


def _vectors(name: str) -> Any:
    return json.loads((Path(__file__).parent / name).read_text(encoding="utf-8"))


_TEXT = _vectors("vectors/text_hash_1.json")["cases"]
_SPLITS = _vectors("assign_vectors.json")


def _id(token: str, vocab: int) -> int:
    return zlib.crc32(token.encode("utf-8")) % (vocab - 1) + 1


@pytest.fixture(params=["engine", "python"])
def path(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the test once on the engine and once on the Python."""
    if request.param == "python":
        monkeypatch.setattr(_engine, "_ACTIVE", None)
    else:
        assert _engine.active() is not None, "the compiled engine of dagnam-core is missing"


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """The real engine, with its calls recorded."""
    real = _engine.active()
    assert real is not None, "the compiled engine of dagnam-core is missing"
    recorded = Mock(wraps=real)
    monkeypatch.setattr(_engine, "_ACTIVE", recorded)
    return recorded


def _load() -> ModuleType:
    """A fresh copy of the seam, imported under whatever ``sys.modules`` holds now."""
    spec = importlib.util.find_spec("dagnam.data._engine")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_core(monkeypatch: pytest.MonkeyPatch, **attributes: object) -> None:
    core = ModuleType("dagnam_core")
    core.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, "dagnam_core", core)


def _core_whose_engine_raises(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    def missing(name: str) -> object:
        raise error if name == "engine" else AttributeError(name)

    _fake_core(monkeypatch, __getattr__=missing)


class TestLoading:
    def test_the_engine_is_active_here(self) -> None:
        engine = _engine.active()
        assert engine is not None, "the compiled engine of dagnam-core is missing"
        assert engine.ENGINE_API == _engine.ENGINE_API

    def test_no_core_means_python(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "dagnam_core", None)
        assert _load().active() is None

    def test_the_stub_wheel_means_python(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The stub's ``engine`` raises a plain ImportError, not a ModuleNotFoundError.
        _core_whose_engine_raises(monkeypatch, ImportError("no compiled engine here"))
        assert _load().active() is None

    def test_another_binding_contract_means_python(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _fake_core(monkeypatch, engine=SimpleNamespace(ENGINE_API=2))
        assert _load().active() is None

    def test_any_other_import_failure_is_shown(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _core_whose_engine_raises(monkeypatch, RuntimeError("broken core"))
        with pytest.raises(RuntimeError, match="broken core"):
            _load()


@pytest.mark.usefixtures("path")
class TestBothPaths:
    @pytest.mark.parametrize("case", _TEXT, ids=[case["name"] for case in _TEXT])
    def test_the_shared_text_vectors(self, case: dict[str, Any]) -> None:
        ids = tokenize_text(case["texts"], case["length"], case["vocab"])
        assert ids.tolist() == case["ids"]

    def test_the_committed_split_vectors(self) -> None:
        for vector in _SPLITS:
            [u] = units(vector["seed"], vector["dataset_id"], [str(vector["row"])])
            assert f"{u:.12f}" == vector["u"], vector

    @pytest.mark.parametrize(("rows", "length"), [(0, 5), (3, 0), (0, 0), (2, 3)])
    def test_the_ids_array(self, rows: int, length: int) -> None:
        ids = tokenize_text(["a b"] * rows, length, 50)
        assert ids.dtype == np.int32
        assert ids.shape == (rows, length)
        assert ids.flags.writeable

    @pytest.mark.parametrize("rows", [0, 3])
    def test_the_numbers_array(self, rows: int) -> None:
        identities = [str(i) for i in range(rows)]
        numbers = units(1, "d", identities)
        assert numbers.dtype == np.float64
        assert numbers.shape == (rows,)
        assert numbers.tolist() == [unit(1, "d", row) for row in identities]

    def test_a_numpy_array_of_texts_and_numpy_integers(self) -> None:
        ids = tokenize_text(
            cast("list[object]", np.array(["a b", "c"])),
            cast("int", np.int64(3)),
            50,
        )
        assert ids.tolist() == [[_id("a", 50), _id("b", 50), 0], [_id("c", 50), 0, 0]]
        assert units(cast("int", np.int64(7)), "d", ["0"]).tolist() == [unit(7, "d", "0")]

    def test_a_negative_length_is_refused(self) -> None:
        with pytest.raises(ValueError, match="negative dimensions"):
            tokenize_text(["a"], -1, 50)

    def test_identities_that_are_not_a_list_of_strings(self) -> None:
        expected = [unit(1, "d", "0"), unit(1, "d", "1")]
        numbers = cast("list[str]", range(2))
        once = cast("list[str]", (row for row in "01"))
        for identities in (numbers, once, "01"):
            assert units(1, "d", identities).tolist() == expected

    def test_a_surrogate_past_the_length_is_not_read(self) -> None:
        assert tokenize_text(["a b \ud800"], 2, 50).tolist() == [[_id("a", 50), _id("b", 50)]]

    def test_a_surrogate_within_the_length_is_refused(self) -> None:
        with pytest.raises(UnicodeEncodeError):
            tokenize_text(["a b \ud800"], 3, 50)

    @pytest.mark.parametrize("surrogate_in", ["dataset_id", "identity"])
    def test_a_surrogate_in_a_split_is_refused(self, surrogate_in: str) -> None:
        dataset_id = "\ud800" if surrogate_in == "dataset_id" else "d"
        identity = "\ud800" if surrogate_in == "identity" else "0"
        with pytest.raises(UnicodeEncodeError):
            units(1, dataset_id, [identity])


_REFUSALS = [
    UnicodeEncodeError("utf-8", "", 0, 0, "surrogates not allowed"),
    MemoryError(),
]


class TestDispatch:
    def test_a_list_of_strings_is_handed_over_as_it_is(self, spy: Mock) -> None:
        texts = ["a", "b"]
        tokenize_text(texts, 1, 50)
        assert spy.encode_text_into.call_args.args[0] is texts

    def test_the_engine_gets_every_item_as_text(self, spy: Mock) -> None:
        ids = tokenize_text([None, 7], 2, 50)
        texts, vocab, length, out = spy.encode_text_into.call_args.args
        assert (texts, vocab, length) == (["None", "7"], 50, 2)
        assert out is ids

    def test_the_engine_numbers_the_rows(self, spy: Mock) -> None:
        numbers = units(42, "d", ["0"])
        prefix, rows, out = spy.assign_units_into.call_args.args
        assert (prefix, rows) == ("42\x1fd\x1f", ["0"])
        assert out is numbers
        assert numbers.tolist() == [unit(42, "d", "0")]

    @pytest.mark.parametrize(("num_words", "vocab"), [(-3, 2), (2**31, 2**31)])
    def test_the_vocabulary_is_bounded_first(self, spy: Mock, num_words: int, vocab: int) -> None:
        tokenize_text(["a"], 1, num_words)
        assert spy.encode_text_into.call_args.args[1] == vocab

    @pytest.mark.parametrize(
        "num_words",
        [2**31 + 1, 50.0, np.int64(50)],
        ids=["above_the_engine", "float", "numpy"],
    )
    def test_a_vocabulary_for_the_python(self, spy: Mock, num_words: float) -> None:
        ids = tokenize_text(["a"], 1, cast("int", num_words))
        spy.encode_text_into.assert_not_called()
        assert ids.shape == (1, 1)

    @pytest.mark.parametrize("refusal", _REFUSALS, ids=["surrogate", "memory"])
    def test_part_written_ids_are_thrown_away(
        self, monkeypatch: pytest.MonkeyPatch, refusal: Exception
    ) -> None:
        def partly(texts: object, vocab: int, length: int, out: npt.NDArray[np.int32]) -> None:
            out.fill(-1)
            raise refusal

        monkeypatch.setattr(_engine, "_ACTIVE", SimpleNamespace(encode_text_into=partly))
        assert tokenize_text(["a", ""], 2, 50).tolist() == [[_id("a", 50), 0], [0, 0]]

    @pytest.mark.parametrize("refusal", _REFUSALS, ids=["surrogate", "memory"])
    def test_part_written_numbers_are_thrown_away(
        self, monkeypatch: pytest.MonkeyPatch, refusal: Exception
    ) -> None:
        def partly(prefix: str, rows: object, out: npt.NDArray[np.float64]) -> None:
            out.fill(-1.0)
            raise refusal

        monkeypatch.setattr(_engine, "_ACTIVE", SimpleNamespace(assign_units_into=partly))
        assert units(1, "d", ["0"]).tolist() == [unit(1, "d", "0")]

    def test_any_other_engine_error_is_shown(self, spy: Mock) -> None:
        spy.encode_text_into.side_effect = ValueError("wrong size")
        spy.assign_units_into.side_effect = TypeError("wrong buffer")
        with pytest.raises(ValueError, match="wrong size"):
            tokenize_text(["a"], 1, 50)
        with pytest.raises(TypeError, match="wrong buffer"):
            units(1, "d", ["0"])

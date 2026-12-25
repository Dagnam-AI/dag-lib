"""Tests for the shared polars label/column helpers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import zlib

from hypothesis import given, settings, strategies as st
import numpy as np
import numpy.typing as npt
import polars as pl
import pytest

import dagnam
from dagnam.data._polars_utils import (
    encode_label_series,
    encode_target_series,
    factorize,
    materialize_feature_matrix,
    tokenize_text,
)


class TestEncodeLabelSeries:
    def test_integer_column_maps_by_string_identity(self) -> None:
        # An integer label column (polars Int64) with STRING class_names must
        # encode by string identity — the single canonical mapping shared by
        # to_arrays() and every framework loader — not raise KeyError.
        series = pl.Series([0, 1, 0, 2])
        codes = encode_label_series(series, ["0", "1", "2"])
        assert codes.tolist() == [0, 1, 0, 2]

    def test_string_column_maps_to_class_index(self) -> None:
        series = pl.Series(["dog", "cat", "dog"])
        codes = encode_label_series(series, ["cat", "dog"])
        assert codes.tolist() == [1, 0, 1]

    def test_unknown_value_raises_valueerror_naming_value(self) -> None:
        series = pl.Series(["cat", "unknown"])
        with pytest.raises(ValueError, match="not in class_names"):
            encode_label_series(series, ["cat", "dog"])

    def test_without_class_names_falls_back_to_factorize(self) -> None:
        series = pl.Series(["a", "b", "a", "c"])
        codes = encode_label_series(series, None)
        assert codes.tolist() == factorize(series).tolist()
        assert codes[0] == codes[2]


class TestGapsAreRefused:
    @pytest.mark.parametrize("gap", [None, "", "  "])
    def test_an_empty_label_without_class_names_names_its_column_and_first_row(
        self, gap: str | None
    ) -> None:
        series = pl.Series("kind", ["cat", gap, gap])
        with pytest.raises(
            ValueError, match="target column 'kind' has an empty class label, first at row 2"
        ):
            encode_label_series(series, None)

    @pytest.mark.parametrize("gap", [None, float("inf"), float("nan")])
    def test_a_gap_in_a_numeric_target_is_refused(self, gap: float | None) -> None:
        with pytest.raises(
            ValueError, match="target column 'y' has missing or infinite values, first at row 2"
        ):
            encode_target_series(
                pl.Series("y", [1.0, gap], dtype=pl.Float64),
                None,
                {"target_transform": {"kind": "numeric"}},
            )

    def test_an_empty_label_is_refused_even_when_a_class_is_named_none(self) -> None:
        with pytest.raises(ValueError, match="empty class label, first at row 2"):
            encode_label_series(pl.Series("kind", ["Mild", None]), ["None", "Mild"])

    def test_a_column_of_words_is_left_out_and_not_refused(self) -> None:
        frame = pl.DataFrame(
            {
                "a": [1.0, 2.0],
                "note": ["NA", "red"],
                "code": ["7", "8"],
                "flag": [True, False],
            }
        )
        assert materialize_feature_matrix(frame, ["a", "note", "code", "flag"]).shape == (2, 1)

    @pytest.mark.parametrize(
        "column",
        [
            pl.Series("b", [None, None]),
            pl.Series("b", [None, None], dtype=pl.String),
            pl.Series("b", ["NA", "none"]),
            pl.Series("b", ["nan", None]),
            pl.Series("b", [float("nan"), float("inf")]),
        ],
        ids=["null", "empty", "markers", "nan text", "nan numbers"],
    )
    def test_a_column_with_no_number_is_left_out_unless_it_is_the_input(
        self, column: pl.Series
    ) -> None:
        frame = pl.DataFrame({"a": [1.0, 2.0]}).with_columns(column)
        assert materialize_feature_matrix(frame, ["a", "b"]).tolist() == [[1.0], [2.0]]
        with pytest.raises(ValueError, match="No numeric feature columns"):
            materialize_feature_matrix(frame, ["b"], {"input_column": "b"})

    @pytest.mark.parametrize(
        ("cells", "row"),
        [(["5", "n/a"], 2), (["5", None], 2), (["Infinity", "3"], 1), (["3", "-nan"], 2)],
    )
    def test_a_column_that_is_text_only_for_its_gaps_is_refused(
        self, cells: list[str | None], row: int
    ) -> None:
        frame = pl.DataFrame({"a": [1.0, 2.0], "b": pl.Series(cells, dtype=pl.String)})
        said = f"input column 'b' has missing or infinite values, first at row {row}"
        for stored in ("csv", "TSV"):
            with pytest.raises(ValueError, match=said):
                materialize_feature_matrix(frame, ["a", "b"], stored=stored)

    @pytest.mark.parametrize("stored", ["json", "jsonl"])
    def test_a_json_column_of_text_is_never_read_as_numbers(self, stored: str) -> None:
        frame = pl.DataFrame({"age": [34, 35], "zip": ["94110", None]})
        matrix = materialize_feature_matrix(frame, ["age", "zip"], stored=stored)
        assert matrix.tolist() == [[34.0], [35.0]]

    def test_the_first_row_with_a_gap_is_the_one_named(self) -> None:
        frame = pl.DataFrame({"a": [1.0, 2.0, None], "b": [1.0, None, 3.0]})
        with pytest.raises(
            ValueError, match="input column 'b' has missing or infinite values, first at row 2"
        ):
            materialize_feature_matrix(frame, ["a", "b"])


class TestMaterializeFeatureMatrixTokenizeBinding:
    """The tokenize branch's rejection paths.

    A tokenize binding names the column it reads. Both ways that name can be
    wrong raise rather than silently falling through to the numeric path — a
    fallthrough would train on entirely different columns than the architecture
    declared, which is exactly the "declared intent vs actual data" mismatch the
    binding exists to prevent.
    """

    @staticmethod
    def _frame() -> pl.DataFrame:
        return pl.DataFrame({"review": ["good movie", "bad movie"], "score": [1.0, 0.0]})

    @staticmethod
    def _binding(column: object) -> dict[str, object]:
        transform: dict[str, object] = {
            "kind": "tokenize",
            "params": {"sequence_length": 4},
        }
        return {"input_column": column, "input_transform": transform}

    @pytest.mark.parametrize("missing", ["absent_column", None, 7])
    def test_a_column_that_is_not_in_the_frame_is_rejected(self, missing: object) -> None:
        with pytest.raises(ValueError, match="existing string input_column"):
            materialize_feature_matrix(self._frame(), ["review"], self._binding(missing))

    def test_a_real_column_that_is_not_an_input_role_is_rejected(self) -> None:
        # The column exists, but the roles assign it to something other than the
        # model's input — tokenizing it anyway would feed the model a column the
        # architecture never bound as input.
        with pytest.raises(ValueError, match="not assigned an input role"):
            materialize_feature_matrix(self._frame(), ["score"], self._binding("review"))

    def test_a_valid_binding_tokenizes_the_named_column(self) -> None:
        matrix = materialize_feature_matrix(self._frame(), ["review"], self._binding("review"))
        assert matrix.shape == (2, 4)

    @pytest.mark.parametrize("bad_length", [0, -5, True, "200", None])
    def test_a_non_positive_sequence_length_falls_back_to_the_default(
        self, bad_length: object
    ) -> None:
        # `True` is deliberately in the list: bool is an int subclass, so a naive
        # `isinstance(value, int) and value > 0` would accept it and produce a
        # one-column matrix.
        transform: dict[str, object] = {
            "kind": "tokenize",
            "params": {"sequence_length": bad_length},
        }
        binding: dict[str, object] = {"input_column": "review", "input_transform": transform}
        matrix = materialize_feature_matrix(self._frame(), ["review"], binding)
        assert matrix.shape == (2, 200)


class TestMaterializeFeatureMatrixNumericPath:
    def test_no_numeric_columns_and_no_transform_is_rejected(self) -> None:
        frame = pl.DataFrame({"label": ["a", "b"]})
        with pytest.raises(ValueError, match="No numeric feature columns"):
            materialize_feature_matrix(frame, ["label"], None)

    def test_numeric_columns_materialize_as_float32(self) -> None:
        frame = pl.DataFrame({"a": [1, 2], "b": [3.5, 4.5]})
        matrix = materialize_feature_matrix(frame, ["a", "b"], None)
        assert matrix.shape == (2, 2)
        assert matrix.dtype.name == "float32"

    def test_a_picture_binding_is_refused_and_never_read_as_numbers(self) -> None:
        # A table with pictures read without a data plan: the number column beside the paths must
        # not become the input of a picture model.
        frame = pl.DataFrame({"image": ["cats/1.png", "dogs/1.png"], "price": [1.0, 2.0]})
        binding: dict[str, object] = {
            "input_column": "image",
            "input_transform": {"kind": "image_resize", "params": {"size": [8, 8]}},
        }
        with pytest.raises(ValueError, match=r"read by dagnam\.load_sources"):
            materialize_feature_matrix(frame, ["image", "price"], binding)
        with pytest.raises(ValueError, match=r"read by dagnam\.load_sources"):
            materialize_feature_matrix(frame, ["image"], binding)
        # A binding that names no column of the table is refused all the same.
        for column in ("gone", None):
            with pytest.raises(ValueError, match=r"read by dagnam\.load_sources"):
                materialize_feature_matrix(
                    frame, ["image", "price"], {**binding, "input_column": column}
                )

    def test_a_number_column_marked_as_the_picture_loads_as_numbers(self) -> None:
        # Pixel columns, one of them given the role of the picture input: as before.
        frame = pl.DataFrame({"p0": [0, 255], "p1": [128, 7]})
        binding: dict[str, object] = {
            "input_column": "p0",
            "input_transform": {"kind": "image_resize", "params": {"size": [1, 2]}},
        }
        matrix = materialize_feature_matrix(frame, ["p0", "p1"], binding)
        assert matrix.tolist() == [[0.0, 128.0], [255.0, 7.0]]


def _classes(*names: object) -> dict[str, object]:
    return {"target_transform": {"kind": "class_index", "params": {"classes": list(names)}}}


class TestBindingClasses:
    def test_the_binding_list_numbers_the_classes_not_the_rows_or_class_names(self) -> None:
        series = pl.Series(["dog", "cat", "dog"])
        binding = _classes("eel", "cat", "dog")
        for class_names in (None, ["dog", "cat"]):
            assert encode_target_series(series, class_names, binding).tolist() == [2, 1, 2]

    def test_number_valued_labels_are_matched_as_text(self) -> None:
        series = pl.Series([2, 10])
        assert encode_target_series(series, None, _classes("10", "2")).tolist() == [1, 0]

    def test_an_unlisted_value_raises(self) -> None:
        with pytest.raises(ValueError, match="'eel' is not in class_names"):
            encode_target_series(pl.Series(["cat", "eel"]), None, _classes("cat"))

    def test_no_list_behaves_as_before(self) -> None:
        series = pl.Series(["dog", "cat"])
        assert encode_target_series(series, ["cat", "dog"], _classes()).tolist() == [1, 0]
        assert encode_target_series(series, None, _classes()).tolist() == [0, 1]


class TestEncodeText:
    def test_it_is_the_training_rule_with_the_models_two_numbers(self) -> None:
        texts = ["Where is my card?", ""]
        ids = dagnam.encode_text(texts, 50, 6)
        assert ids.shape == (2, 6)
        assert ids.tolist() == tokenize_text(texts, maxlen=6, num_words=50).tolist()
        assert ids[1].tolist() == [0] * 6

    def test_a_missing_text_has_no_tokens_while_the_word_none_has_one(self) -> None:
        missing, word = dagnam.encode_text([None, "None"], 50, 3).tolist()
        assert missing == [0, 0, 0]
        assert word[0] != 0

    def test_one_string_is_refused_rather_than_read_letter_by_letter(self) -> None:
        with pytest.raises(TypeError, match="list of strings"):
            dagnam.encode_text("card", 50, 6)


def _tokenize_one_write_per_token(
    texts: Sequence[object], maxlen: int, num_words: int
) -> npt.NDArray[np.int32]:
    """The tokenising rule written the long way: one array write per token."""
    vocab = max(2, num_words)
    result = np.zeros((len(texts), maxlen), dtype=np.int32)
    for row_index, text in enumerate(texts):
        written = "" if text is None else str(text)
        for token_index, token in enumerate(written.split()[:maxlen]):
            result[row_index, token_index] = zlib.crc32(token.encode("utf-8")) % (vocab - 1) + 1
    return result


def _outcome(call: Callable[[], npt.NDArray[np.int32]]) -> tuple[object, ...]:
    """What a tokeniser did: its array's dtype, shape and bytes, or its error."""
    try:
        ids = call()
    except (OverflowError, UnicodeEncodeError) as exc:
        return (type(exc), str(exc))
    return (ids.dtype, ids.shape, ids.tobytes())


def _same_as_long_way(texts: Sequence[object], maxlen: int, num_words: int) -> None:
    assert _outcome(lambda: tokenize_text(texts, maxlen, num_words)) == _outcome(
        lambda: _tokenize_one_write_per_token(texts, maxlen, num_words)
    )


# Every character ``str.split()`` splits on.
_SEPARATORS = (
    "\t\n\x0b\x0c\r\x1c\x1d\x1e\x1f \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005"
    "\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"
)
_TEXTS = st.text(
    alphabet=st.one_of(st.sampled_from(_SEPARATORS), st.characters(exclude_categories=("Cs",))),
    max_size=80,
)


class TestTokenizeTextAgainstTheLongWay:
    @settings(max_examples=200, deadline=None)
    @given(
        texts=st.lists(st.one_of(_TEXTS, st.none(), st.integers(), st.floats()), max_size=6),
        maxlen=st.integers(0, 8),
        num_words=st.integers(-3, 50),
    )
    def test_same_ids_shape_and_dtype(
        self, texts: list[object], maxlen: int, num_words: int
    ) -> None:
        _same_as_long_way(texts, maxlen, num_words)

    def test_the_separator_list_is_the_interpreters(self) -> None:
        assert [c for c in map(chr, range(0x110000)) if c.isspace()] == list(_SEPARATORS)

    @pytest.mark.parametrize(
        "texts",
        [
            [],
            [""],
            ["one"],
            ["a b c d e f g", "a", "", "héllo wörld 漢字 🙂"],
            [f"x{_SEPARATORS}y"],
        ],
    )
    def test_edge_rows(self, texts: list[str]) -> None:
        _same_as_long_way(texts, 3, 20000)
        _same_as_long_way(texts, 0, 20000)

    @pytest.mark.parametrize("num_words", [2**31, 2**31 + 1, 2**40, 2**70])
    def test_an_id_too_large_for_int32_overflows_the_same_way(self, num_words: int) -> None:
        # crc32("a") is above 2**31, so a vocabulary this large gives an id no int32 holds.
        _same_as_long_way(["x a"], 4, num_words)

    @pytest.mark.parametrize("maxlen", [1, 2])
    def test_a_lone_surrogate_raises_only_inside_the_length(self, maxlen: int) -> None:
        _same_as_long_way(["ok \ud800"], maxlen, 20000)

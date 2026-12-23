"""Tests for the shared polars label/column helpers."""

from __future__ import annotations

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

    def test_one_string_is_refused_rather_than_read_letter_by_letter(self) -> None:
        with pytest.raises(TypeError, match="list of strings"):
            dagnam.encode_text("card", 50, 6)

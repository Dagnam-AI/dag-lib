"""Polars helpers shared across dataset and loader modules."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress
from typing import TYPE_CHECKING, Any, cast
import zlib

import numpy as np
import numpy.typing as npt

from dagnam.data import _engine

if TYPE_CHECKING:
    import polars as pl


def factorize(series: pl.Series) -> npt.NDArray[np.int64]:
    """Encode a Series to integer codes in first-seen order.

    Equivalent to ``pandas.factorize(series)[0]``: the i-th element of the
    returned array is the position of ``series[i]`` in the ordered list of
    unique values, where order is the first occurrence in ``series``.
    """
    uniques: list[object] = series.unique(maintain_order=True).to_list()
    mapping: dict[object, int] = {v: i for i, v in enumerate(uniques)}
    return np.array([mapping[v] for v in series.to_list()], dtype=np.int64)


def numeric_columns(df: pl.DataFrame, candidates: list[str]) -> list[str]:
    """Return the subset of ``candidates`` whose columns have numeric dtype."""
    return [c for c in candidates if df.schema[c].is_numeric()]


def _positive_int(value: object, default: int) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return default


def tokenize_text(
    texts: Sequence[object],
    maxlen: int = 200,
    num_words: int = 20000,
) -> npt.NDArray[np.int32]:
    """Hash-tokenize strings deterministically with zero reserved for padding.

    A missing text (``None``, an empty cell of a table) has no tokens.
    The compiled engine does it when there is one; the loop here is the reference.
    """
    vocab = max(2, num_words)
    # Zeros: the engine and the loop both write only the ids, so the padding of this array is what
    # they rely on. Its untouched pages cost nothing, and a bad ``maxlen`` is refused here.
    result = np.zeros((len(texts), maxlen), dtype=np.int32)
    # A list of plain strings is used as it is, not held a second time.
    strings = (
        cast("list[str]", texts)
        if type(texts) is list and all(type(text) is str for text in texts)
        else ["" if text is None else str(text) for text in texts]
    )
    engine = _engine.active()
    # Only a plain ``int`` goes to the engine: a float or numpy vocabulary keeps the loop's answer.
    if engine is not None and type(vocab) is int and vocab <= 2**31:
        # The loop takes over from a lone surrogate, which the engine cannot read (the loop skips it
        # past ``maxlen`` or raises), and from an engine that could not get its memory.
        with suppress(UnicodeEncodeError, MemoryError):
            engine.encode_text_into(strings, vocab, result.shape[1], result)
            return result
        # The engine may have written some rows. That array is dropped before the new one is made.
        shape = result.shape
        del result
        result = np.zeros(shape, dtype=np.int32)
    for row_index, text in enumerate(strings):
        ids = [
            zlib.crc32(token.encode("utf-8")) % (vocab - 1) + 1 for token in text.split()[:maxlen]
        ]
        result[row_index, : len(ids)] = ids  # one numpy write per row, not one per token
    return result


def encode_text(texts: Sequence[object], vocab: int, length: int) -> npt.NDArray[np.int32]:
    """Encode raw text into the token ids a model trained on text takes.

    The stateless rule a training run uses: a token is a run of non-space
    characters as written, its id is ``crc32(utf-8 token) % (vocab - 1) + 1``,
    0 pads, and each row is cut or padded to ``length``. ``vocab`` and ``length``
    are the model's vocabulary size and input length. Returns ``(rows, length)``.
    """
    if isinstance(texts, str):
        raise TypeError("texts must be a list of strings, not one string")
    return tokenize_text(texts, maxlen=length, num_words=vocab)


def materialize_feature_matrix(
    df: pl.DataFrame,
    candidates: list[str],
    binding: dict[str, object] | None = None,
) -> npt.NDArray[np.generic]:
    """Materialize bound tabular inputs into one framework-neutral matrix.

    Text bindings select the declared input column and use the dataset's
    deterministic hash tokenizer. Other tabular inputs retain the legacy
    numeric-column behavior. A picture binding is refused here unless the bound
    column holds numbers: a table's pictures are served by ``dagnam.load_sources``.
    """
    raw_transform = binding.get("input_transform") if binding is not None else None
    if isinstance(raw_transform, dict) and raw_transform.get("kind") == "tokenize":
        input_column = binding.get("input_column") if binding is not None else None
        if not isinstance(input_column, str) or input_column not in df.columns:
            raise ValueError("tokenize binding requires an existing string input_column")
        if input_column not in candidates:
            raise ValueError(
                f"tokenize binding input_column {input_column!r} is not assigned an input role"
            )
        raw_params = raw_transform.get("params")
        params = raw_params if isinstance(raw_params, dict) else {}
        sequence_length = _positive_int(params.get("sequence_length"), 200)
        vocab_size = _positive_int(params.get("vocab_size"), 20000)
        return tokenize_text(
            df[input_column].to_list(),
            maxlen=sequence_length,
            num_words=vocab_size,
        )

    if (
        isinstance(raw_transform, dict)
        and raw_transform.get("kind") == "image_resize"
        # A number column marked as the picture holds pixels and loads like any other. For
        # anything else, falling through would train a picture model on the table's numbers.
        and (binding or {}).get("input_column") not in numeric_columns(df, df.columns)
    ):
        raise ValueError("A picture column of a table is read by dagnam.load_sources(plan) only.")

    numeric = numeric_columns(df, candidates)
    if not numeric:
        raise ValueError(
            "No numeric feature columns were selected and the binding has no supported "
            "input transform"
        )
    return np.asarray(df.select(numeric).to_numpy(), dtype=np.float32)


def encode_label_series(series: pl.Series, class_names: list[str] | None) -> npt.NDArray[np.int64]:
    """Encode a label Series to ``int64`` codes — the one canonical mapping.

    With ``class_names``, each value maps to its index by STRING identity, so an
    integer label column (polars ``Int64`` holding ``0/1/2``) matches
    ``class_names`` ``["0", "1", "2"]`` exactly as ``DagnamDataset.to_arrays``
    does. Every framework loader (PyTorch/TF/Flax) and ``to_arrays`` route
    through here so they can never diverge. Without ``class_names``, falls back
    to first-seen-order factorization.

    Raises:
        ValueError: a label value is absent from ``class_names`` (message names
            the offending value and the known classes).
    """
    if not class_names:
        return factorize(series)
    mapping: dict[str, int] = {name: idx for idx, name in enumerate(class_names)}
    try:
        return np.array([mapping[str(v)] for v in series.to_list()], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(
            f"Label value {exc.args[0]!r} is not in class_names {class_names}"
        ) from exc


def clamp_token_ids(array: npt.NDArray[Any], vocab_size: int) -> npt.NDArray[Any]:
    """Clamp out-of-vocab token ids to 0 so an Embedding never indexes past its table.

    Mirrors ``tokenize_text``'s reserved-zero-for-padding convention for rectangular
    (already-padded) token arrays, which otherwise pass raw ids straight through and
    crash a vocab-sized embedding with "index out of range". Shared by the PyTorch,
    Flax, and TensorFlow native-numpy converters so all three frameworks clamp
    identically.
    """
    return np.where(array < vocab_size, array, 0)


def column_roles_from_binding(binding: dict[str, Any]) -> dict[str, str] | None:
    """Derive a ``column_roles`` mapping from a resolver binding's input/target columns.

    Shared by the PyTorch, Flax, and TensorFlow dataset converters so a caller that
    only supplies ``binding`` (and not ``column_roles`` directly) gets identical
    feature/target role assignment across frameworks.
    """
    roles: dict[str, str] = {}
    input_column = binding.get("input_column")
    target_column = binding.get("target_column")
    if isinstance(input_column, str) and input_column:
        roles[input_column] = "feature"
    if isinstance(target_column, str) and target_column:
        roles[target_column] = "target"
    return roles or None


def encode_target_series(
    series: pl.Series,
    class_names: list[str] | None,
    binding: dict[str, object] | None = None,
) -> npt.NDArray[np.int64] | npt.NDArray[np.float32]:
    """Materialize a bound target according to its resolver transform.

    Classification remains the default for backward compatibility. A numeric
    target transform is the explicit regression contract and produces
    ``[samples, 1]`` float32 values to match a one-unit regression head.

    A transform that carries ``params.classes``, the run's ordered class list,
    decides the class numbers in place of ``class_names``.
    """
    raw_transform = binding.get("target_transform") if binding is not None else None
    if isinstance(raw_transform, dict):
        if raw_transform.get("kind") == "numeric":
            return np.asarray(series.to_numpy(), dtype=np.float32).reshape(-1, 1)
        params = raw_transform.get("params")
        classes = params.get("classes") if isinstance(params, dict) else None
        if isinstance(classes, list) and classes:
            class_names = [str(name) for name in classes]
    return encode_label_series(series, class_names)


def pad_sequences(
    sequences: Sequence[Sequence[int]],
    maxlen: int = 200,
    num_words: int = 20000,
) -> npt.NDArray[np.int32]:
    """Cut or pad integer sequences to ``maxlen``; an id of ``num_words`` or more becomes 0."""
    bounds = np.iinfo(np.int32)
    result = np.zeros((len(sequences), maxlen), dtype=np.int32)
    for row_index, sequence in enumerate(sequences):
        # The whole row, not its first ``maxlen`` items: a bad item past them still raises.
        try:
            ids = np.asarray(sequence)
        except (OverflowError, ValueError):  # ragged and the like: the loop below decides
            ids = np.empty(0, dtype=object)
        if ids.ndim == 1 and ids.dtype.kind == "i":
            ids = np.where(ids < num_words, ids, 0)[:maxlen]
            # An array assignment would wrap an id no int32 holds, where the loop below raises.
            if bounds.min <= ids.min(initial=0) and ids.max(initial=0) <= bounds.max:
                result[row_index, : ids.size] = ids
                continue
        # Anything but a flat run of int32 ids: floats, huge ints and the like, one at a time.
        kept = [w if w < num_words else 0 for w in sequence][:maxlen]
        result[row_index, : len(kept)] = kept
    return result

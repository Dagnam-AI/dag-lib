"""A built-in table is loaded like an upload and encoded by the class list its binding carries.

The fixtures are the first 200 rows of two real built-in datasets, with the
metadata the platform serves for them (see ``fixtures/builtin_tables/README.md``).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from tests.data._plan_helpers import A, plan, source, write_sidecar

from dagnam import encode_text, load_dataset, load_sources

FIXTURES = Path(__file__).parent / "fixtures" / "builtin_tables"
FOLDERS = ("banking77", "palmer_penguins")
PARTS = ("train", "val", "test")
MEASUREMENTS = ("bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g", "year")
#: Each framework's extra and the module that proves it is installed.
FRAMEWORKS = {"pytorch": "torch", "tensorflow": "tensorflow", "flax": "jax"}

Row = tuple[tuple[float, ...], int]


def _meta(folder: str) -> dict[str, Any]:
    return json.loads((FIXTURES / folder / "dataset.json").read_text(encoding="utf-8"))


def _sidecar(meta_dir: Path, folder: str, **extra: object) -> None:
    meta = {**_meta(folder), "source_type": "system", "class_names": None, **extra}
    write_sidecar(meta_dir, A, FIXTURES / folder, ["rows.csv"], **meta)


def _classes(folder: str) -> list[str]:
    return next(
        column["values"] for column in _meta(folder)["columns"] if column["name"] == "label"
    )


def _binding(folder: str) -> dict[str, Any]:
    """What the platform binds for a text classifier and for a tabular one."""
    text = folder == "banking77"
    tokenize = {"kind": "tokenize", "params": {"vocab_size": 20000, "sequence_length": 32}}
    return {
        "input_column": "input" if text else None,
        "target_column": "label",
        "input_transform": tokenize if text else {"kind": "identity", "params": {}},
        "target_transform": {"kind": "class_index", "params": {"classes": _classes(folder)}},
    }


def _expected(folder: str) -> list[Row]:
    """Every fixture row as a model should see it, read with the standard library."""
    with open(FIXTURES / folder / "rows.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if folder == "banking77":
        features = encode_text([row["input"] for row in rows], 20000, 32)
    else:
        features = np.array([[row[c] for c in MEASUREMENTS] for row in rows], dtype=np.float32)
    classes = _classes(folder)
    return [
        (tuple(x.tolist()), classes.index(row["label"]))
        for x, row in zip(features, rows, strict=True)
    ]


def _rows(data: Any, framework: str, split: str, **kwargs: object) -> list[Row]:
    pairs: list[tuple[Any, Any]]
    if framework == "pytorch":
        loader = data.to_pytorch_loader(
            split=split, batch_size=1, num_workers=0, shuffle=False, **kwargs
        )
        pairs = [(x.numpy(), y.numpy()) for x, y in loader]
    elif framework == "tensorflow":
        dataset = data.to_tensorflow_dataset(split=split, batch_size=1, shuffle=False, **kwargs)
        pairs = list(dataset.as_numpy_iterator())
    else:
        batches = data.to_flax_dataset(split=split, batch_size=1, shuffle=False, **kwargs)
        pairs = [(np.asarray(x), np.asarray(y)) for x, y in batches]
    assert all(np.issubdtype(y.dtype, np.integer) for _, y in pairs)
    return [(tuple(x[0].tolist()), int(y[0])) for x, y in pairs]


@pytest.mark.parametrize("stored", ["tabular", "csv"])
def test_a_built_in_table_is_read_as_the_file_it_is(server_mode: Path, stored: str) -> None:
    _sidecar(server_mode, "palmer_penguins", format=stored)
    dataset = load_dataset(A)
    assert dataset.native_train is None
    assert dataset.format == "csv"
    assert dataset.to_polars().height == 200


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("folder", FOLDERS)
def test_every_row_reaches_one_split_with_the_declared_class_number(
    server_mode: Path, folder: str, framework: str
) -> None:
    pytest.importorskip(FRAMEWORKS[framework])
    _sidecar(server_mode, folder)
    binding = _binding(folder)
    dataset = load_dataset(A, binding=binding)
    kwargs = {"binding": binding, "column_roles": _meta(folder)["column_roles"]}
    splits = [_rows(dataset, framework, split, **kwargs) for split in PARTS]
    assert [len(rows) for rows in splits] == [160, 20, 20]
    # The fixture's encoded rows are all different, so equality also means disjoint splits.
    assert sorted(row for rows in splits for row in rows) == sorted(_expected(folder))


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("folder", FOLDERS)
def test_a_data_plan_reads_a_built_in_table(server_mode: Path, folder: str, framework: str) -> None:
    pytest.importorskip(FRAMEWORKS[framework])
    _sidecar(server_mode, folder)
    binding = _binding(folder)
    entry = source(0, A)
    entry["binding"] = {
        "fields": {
            name: {"column": binding[f"{name}_column"], "transform": binding[f"{name}_transform"]}
            for name in ("input", "target")
        }
    }
    pool = load_sources(plan(entry))
    splits = [_rows(pool, framework, split) for split in PARTS]
    assert all(splits)
    assert sorted(row for rows in splits for row in rows) == sorted(_expected(folder))


def test_a_downloaded_built_in_table_is_read_as_a_table(tmp_path: Path) -> None:
    meta = {
        **_meta("banking77"),
        "id": A,
        "source_type": "system",
        "filename": "rows.csv",
        "checksum": None,
    }

    def download(_dataset_id: str, output_dir: Path, **_: object) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        return Path(shutil.copy(FIXTURES / "banking77" / "rows.csv", output_dir / "rows.csv"))

    with (
        patch("dagnam.data.load.get_api_key", return_value="key"),
        patch("dagnam.data.load.get_api_url", return_value="http://localhost"),
        patch("dagnam.data.load.DagnamClient") as client,
    ):
        client.return_value.get_dataset_meta.return_value = meta
        client.return_value.download_dataset.side_effect = download
        dataset = load_dataset(A, cache_dir=str(tmp_path))

    assert dataset.format == "csv"
    assert dataset.native_train is None
    assert dataset.to_polars().columns == ["input", "label"]


def test_a_built_in_table_without_a_file_says_so(server_mode: Path) -> None:
    meta = {**_meta("banking77"), "id": A, "source_type": "system"}
    (server_mode / f"{A}.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Dataset file not found"):
        load_dataset(A)

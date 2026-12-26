"""Builders for the data-plan tests: sidecar-described datasets on disk and plan sources."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import io
import json
from pathlib import Path
from typing import Any
import zipfile

import numpy as np
from PIL import Image

A = "11111111-1111-4111-8111-111111111111"
B = "9f0c2b6e-3d57-4a1a-8f2e-6b1d4c7a9e05"
RANDOM: Mapping[str, object] = {
    "method": "random",
    "shares": {"train": 0.8, "val": 0.1, "test": 0.1},
}
DECLARED: Mapping[str, object] = {"method": "declared"}


def write_sidecar(
    meta_dir: Path,
    dataset_id: str,
    root: Path,
    files: Sequence[str],
    **meta: object,
) -> None:
    """Write the ``{id}.meta.json`` the loader reads in server mode."""
    payload: dict[str, object] = {
        "id": dataset_id,
        "name": f"ds-{dataset_id[:4]}",
        "format": "csv",
        "dataset_type": "tabular",
        "num_samples": 0,
        "num_classes": 0,
        "root": str(root),
        "files": [{"path": path, "bytes": 1, "sha256": None} for path in files],
        **meta,
    }
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / f"{dataset_id}.meta.json").write_text(json.dumps(payload), encoding="utf-8")


def write_csv(
    meta_dir: Path,
    dataset_id: str,
    rows: Sequence[tuple[float, str]],
    columns: tuple[str, str] = ("x", "label"),
    **meta: object,
) -> None:
    """A two-column CSV dataset: one numeric feature and one class name per row."""
    root = meta_dir / dataset_id
    root.mkdir(parents=True, exist_ok=True)
    lines = [",".join(columns), *(f"{value},{label}" for value, label in rows)]
    (root / "data.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_sidecar(meta_dir, dataset_id, root, ["data.csv"], **meta)


def numbered(count: int, start: int = 0) -> list[tuple[float, str]]:
    """``count`` rows whose feature is the row's own number, alternating cat and dog."""
    return [(float(start + i), "cat" if i % 2 == 0 else "dog") for i in range(count)]


def source(
    position: int,
    dataset_id: str,
    *,
    split: Mapping[str, object] = RANDOM,
    roles: Sequence[str] = ("training", "validation", "testing"),
    input_column: str | None = "x",
    target_column: str | None = "label",
    input_transform: Mapping[str, object] | None = None,
    target_kind: str = "class_index",
    label_map: dict[str, int] | None = None,
) -> dict[str, object]:
    """One plan source, with a map for cat and dog unless another is given."""
    return {
        "position": position,
        "stream": "main",
        "dataset_id": dataset_id,
        "version": None,
        "roles": list(roles),
        "split": split,
        "binding": {
            "fields": {
                "input": {
                    "column": input_column,
                    "transform": input_transform or {"kind": "identity", "params": {}},
                },
                "target": {
                    "column": target_column,
                    "transform": {"kind": target_kind, "params": {}},
                },
            },
            "label_map": {"cat": 0, "dog": 1} if label_map is None else label_map,
        },
    }


def plan(*sources: dict[str, object], seed: int = 42) -> dict[str, object]:
    return {"plan": 1, "seed": seed, "sources": list(sources)}


NUMBERS: Mapping[str, object] = {
    "columns": ["price", "weight"],
    "transform": {"kind": "identity", "params": {}},
}
TEXT: Mapping[str, object] = {
    "column": "caption",
    "transform": {"kind": "tokenize", "params": {"vocab_size": 50, "sequence_length": 4}},
}
CATEGORY: Mapping[str, object] = {
    "column": "country",
    "transform": {"kind": "class_index", "params": {"classes": ["DE", "FR", "US"]}},
}


def port_source(
    position: int,
    dataset_id: str,
    *,
    inputs: Mapping[str, Mapping[str, object]] | None = None,
    split: Mapping[str, object] = RANDOM,
    roles: Sequence[str] = ("training", "validation", "testing"),
    target_column: str = "label",
    label_map: dict[str, int] | None = None,
) -> dict[str, object]:
    """One plan source with named inputs: two number columns and a caption unless others are given."""
    fields: dict[str, object] = copy.deepcopy(dict(inputs or {"numbers": NUMBERS, "text": TEXT}))
    fields["target"] = {
        "column": target_column,
        "transform": {"kind": "class_index", "params": {}},
    }
    return {
        "position": position,
        "stream": "main",
        "dataset_id": dataset_id,
        "version": None,
        "roles": list(roles),
        "split": split,
        "binding": {
            "fields": fields,
            "label_map": {"cat": 0, "dog": 1} if label_map is None else label_map,
        },
    }


def write_products(
    meta_dir: Path,
    dataset_id: str,
    count: int,
    *,
    start: int = 0,
    header: tuple[str, str, str, str] = ("price", "weight", "caption", "label"),
    **meta: object,
) -> None:
    """A four-column CSV. Row ``i``: price ``i``, weight ``2 * i``, then a caption and a class.

    Even rows (counted from ``start``) are ``red box`` and ``cat``; odd rows ``blue ball`` and ``dog``.
    """
    root = meta_dir / dataset_id
    root.mkdir(parents=True, exist_ok=True)
    lines = [",".join(header)]
    for i in range(start, start + count):
        even = (i - start) % 2 == 0
        caption, label = ("red box", "cat") if even else ("blue ball", "dog")
        lines.append(f"{float(i)},{float(2 * i)},{caption},{label}")
    (root / "data.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_sidecar(meta_dir, dataset_id, root, ["data.csv"], **meta)


PETS_SCHEMA: Mapping[str, object] = {
    "columns": [
        {"name": "image", "type": "image"},
        {"name": "price", "type": "numeric"},
        {"name": "label", "type": "categorical"},
    ]
}


def write_pets(
    meta_dir: Path,
    dataset_id: str,
    count: int,
    *,
    missing: int | None = None,
    **meta: object,
) -> None:
    """A ZIP of ``data.csv`` (image, price, label) and ``count`` pictures, as a run receives it.

    Picture ``i`` is 6 wide, 4 high and one colour, ``(i, 0, 0)``; its price is ``i``; even rows
    are ``cat``, odd rows ``dog``. ``missing`` leaves picture ``i`` out of the archive: that is
    row ``i + 1`` of the table, since rows are counted from 1.
    """
    root = meta_dir / dataset_id
    root.mkdir(parents=True, exist_ok=True)
    lines = ["image,price,label"]
    with zipfile.ZipFile(root / "pets.zip", "w") as zf:
        for i in range(count):
            name = f"images/{i % 2}/{i}.png"
            lines.append(f"{name},{float(i)},{'cat' if i % 2 == 0 else 'dog'}")
            if i == missing:
                continue
            pixels = io.BytesIO()
            Image.new("RGB", (6, 4), (i, 0, 0)).save(pixels, format="PNG")
            zf.writestr(name, pixels.getvalue())
        zf.writestr("data.csv", "\n".join(lines) + "\n")
    described: dict[str, object] = {"feature_schema": PETS_SCHEMA, **meta}
    write_sidecar(meta_dir, dataset_id, root, ["pets.zip"], **described)


def write_system(
    meta_dir: Path,
    dataset_id: str,
    labels: list[int],
    test_labels: list[int],
    class_names: list[str] | None = None,
    **meta: object,
) -> None:
    root = meta_dir / dataset_id
    root.mkdir()
    np.savez(
        root / "data.npz",
        x=np.arange(len(labels), dtype=np.int64).reshape(-1, 1),
        y=np.asarray(labels, dtype=np.int64),
        xt=100 + np.arange(len(test_labels), dtype=np.int64).reshape(-1, 1),
        yt=np.asarray(test_labels, dtype=np.int64),
    )
    write_sidecar(
        meta_dir,
        dataset_id,
        root,
        [],
        format="array",
        source_type="system",
        file_path=str(root / "data.npz"),
        layout={"x": {"key": "x", "test_key": "xt"}, "label": {"key": "y", "test_key": "yt"}},
        class_names=class_names,
        **meta,
    )


def torch_rows(loader: Any) -> list[tuple[Any, Any]]:
    return [(x, y) for batch_x, batch_y in loader for x, y in zip(batch_x, batch_y, strict=True)]

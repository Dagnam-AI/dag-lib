"""Builders for the data-plan tests: sidecar-described datasets on disk and plan sources."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path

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

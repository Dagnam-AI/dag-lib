"""CSV/TSV loader — converts tabular data into PyTorch DataLoaders."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
import numpy.typing as npt

from dagnam._types import JsonObject
from dagnam.data._polars_utils import encode_target_series, materialize_feature_matrix
from dagnam.data.loaders.media import select_split_indices
from dagnam.data.loaders.torch_utils import should_pin_memory

if TYPE_CHECKING:
    import polars as pl
    from torch.utils.data import DataLoader, Dataset

    from dagnam.data.dataset._typing import DatasetMixinBase

#: Rows already chosen and encoded: ``(features, labels)``.
Arrays = tuple[npt.NDArray[np.generic], npt.NDArray[np.generic]]


class TorchTensor(Protocol):
    """Torch tensor surface used by the tabular loader."""

    def __len__(self) -> int: ...

    def __getitem__(self, index: object) -> TorchTensor: ...


class TorchModule(Protocol):
    """Torch factory and dtype surface used by the tabular loader."""

    float32: object
    long: object

    def tensor(self, data: object, *, dtype: object) -> TorchTensor: ...


def _load_torch() -> TorchModule:
    return cast("TorchModule", import_module("torch"))


class _TabularDataset:
    """Internal PyTorch Dataset wrapping feature and label tensors."""

    def __init__(self, features: TorchTensor, labels: TorchTensor) -> None:
        self.features = features  # float32, shape (n_samples, n_features)
        self.labels = labels  # long, shape (n_samples,)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[TorchTensor, TorchTensor]:
        return self.features[idx], self.labels[idx]


TabularDataset = _TabularDataset


def create_pytorch_loader(
    dagnam_ds: DatasetMixinBase,
    split: str,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    column_roles: dict[str, str] | None = None,
    binding: dict[str, object] | None = None,
    arrays: Arrays | None = None,
) -> DataLoader[object]:
    """Create a PyTorch DataLoader from a CSV/TSV dataset.

    Label detection, encoding, deterministic splitting, and DataLoader
    configuration are all handled here.  Invalid split names are already
    validated by ``DagnamDataset.to_pytorch_loader()``.

    When *column_roles* is provided, it is used to separate feature and
    target columns instead of the heuristic-based detection.  Columns
    with role ``"ignore"`` are excluded entirely.
    """
    from torch.utils.data import DataLoader

    torch = _load_torch()
    feature_matrix, label_array, split_indices = table_rows(
        dagnam_ds, split, val_ratio, test_ratio, seed, column_roles, binding, arrays
    )
    feature_dtype = torch.long if np.issubdtype(feature_matrix.dtype, np.integer) else torch.float32
    features = torch.tensor(feature_matrix, dtype=feature_dtype)
    labels = _label_tensor(torch, label_array)

    # ---- build dataset & loader ----
    ds = _TabularDataset(features[split_indices], labels[split_indices])

    loader = DataLoader(
        cast("Dataset[object]", ds),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=should_pin_memory(),
        drop_last=(split == "train"),
    )
    return loader


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

# Role sets used by split_by_roles to classify columns.
FEATURE_ROLES = frozenset(
    {
        "feature",
        "text_input",
        "image_input",
        "audio_input",
        "prompt",
        "anchor",
    }
)
TARGET_ROLES = frozenset({"target", "text_target", "completion", "label"})


def table_rows(
    dagnam_ds: DatasetMixinBase,
    split: str,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    column_roles: dict[str, str] | None,
    binding: dict[str, object] | None,
    arrays: Arrays | None = None,
) -> tuple[npt.NDArray[np.generic], npt.NDArray[np.generic], list[int]]:
    """Encoded features and labels, and the row numbers of *split*.

    The three tabular loaders share this. With *arrays* (a data plan's pooled
    rows) every row belongs to the split and the table is not read again.
    """
    if arrays is not None:
        return arrays[0], arrays[1], list(range(len(arrays[1])))
    df = dagnam_ds.to_polars()
    if column_roles is not None:
        label_col, feature_cols = split_by_roles(df, column_roles)
    else:
        # ---- legacy heuristic path ----
        label_col = detect_label_column(df, dagnam_ds.feature_schema)
        feature_cols = [c for c in df.columns if c != label_col]
    labels = encode_target_series(df[label_col], dagnam_ds.class_names, binding)
    features = materialize_feature_matrix(df, feature_cols, binding, stored=dagnam_ds.format)
    # Server-declared membership wins when the dataset has any; the ratio
    # partition is the fallback for a dataset the platform never split.
    split_indices = select_split_indices(
        df.height,
        split,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        membership=dagnam_ds.split_membership or None,
    )
    return features, labels, list(split_indices)


def split_by_roles(
    df: pl.DataFrame,
    column_roles: dict[str, str],
) -> tuple[str, list[str]]:
    """Separate feature and target columns using an explicit role mapping.

    Returns ``(label_col, feature_cols)`` where *feature_cols* preserves
    the original DataFrame column order.  Columns with role ``"ignore"``
    (or object role not in the feature/target sets) are excluded from both
    lists.
    """
    feature_cols: list[str] = []
    target_cols: list[str] = []

    for col_obj in df.columns:
        col = str(col_obj)
        role = column_roles.get(col)
        if role in FEATURE_ROLES:
            feature_cols.append(col)
        elif role in TARGET_ROLES:
            target_cols.append(col)
        # else: ignore / unknown role — skip

    if not target_cols:
        raise ValueError(
            "column_roles does not specify object target column "
            "(expected a column with role 'target', 'label', 'text_target', or 'completion')"
        )

    # Use the first target column as the label column.
    label_col = target_cols[0]
    return label_col, feature_cols


def detect_label_column(
    df: pl.DataFrame,
    feature_schema: JsonObject | None,
    column_roles: dict[str, str] | None = None,
) -> str:
    """Return the label column name.

    Priority:
    1. Column explicitly marked ``"target"`` / ``"label"`` in *column_roles*.
    2. First column with type ``"categorical"`` in *feature_schema*.
    3. Last DataFrame column as fallback.
    """
    if column_roles:
        for col, role in column_roles.items():
            if role in ("target", "label") and col in df.columns:
                return col

    if feature_schema and "columns" in feature_schema:
        columns = feature_schema["columns"]
        if isinstance(columns, list):
            for col_info in columns:
                if not isinstance(col_info, dict):
                    continue
                if col_info.get("type") != "categorical":
                    continue
                name = col_info.get("name")
                if isinstance(name, str):
                    return name

    # Fallback: last column
    return df.columns[-1]


def _encode_labels(
    series: pl.Series,
    class_names: list[str] | None,
    binding: dict[str, object] | None = None,
) -> TorchTensor:
    """Encode a target series according to the resolved binding.

    Numeric regression targets become ``[samples, 1]`` float32 tensors. All
    other targets retain the canonical long class-index behavior.
    """
    return _label_tensor(_load_torch(), encode_target_series(series, class_names, binding))


def _label_tensor(torch: TorchModule, encoded: npt.NDArray[np.generic]) -> TorchTensor:
    dtype = torch.float32 if np.issubdtype(encoded.dtype, np.floating) else torch.long
    return torch.tensor(encoded, dtype=dtype)


def encode_labels(series: pl.Series, class_names: list[str] | None) -> TorchTensor:
    return _encode_labels(series, class_names)

"""``dagnam.load_sources``: load every source of a data plan and divide its rows.

Each source is loaded with :func:`dagnam.data.load.load_dataset` (so binding,
cache and formats are the ordinary ones), then every row gets a part: by its
stable number (``random``) or from the dataset's own splits (``declared``).
:class:`~dagnam.data.pool.DataPool` puts the parts of all sources end to end.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import functools
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt

from dagnam._core.exceptions import DataPlanError
from dagnam._types import IndexedDataset
from dagnam.data._polars_utils import (
    encode_target_series,
    materialize_feature_matrix,
    numeric_columns,
)
from dagnam.data.assign import in_range, part, units
from dagnam.data.dataset import DagnamDataset
from dagnam.data.load import load_dataset
from dagnam.data.loaders.archive import ensure_extracted
from dagnam.data.loaders.audio.dataset import collect_audio_files
from dagnam.data.loaders.csv import FEATURE_ROLES, TARGET_ROLES
from dagnam.data.loaders.media import SPLIT_NAMES, discover_class_folders, scan_class_samples
from dagnam.data.pictures import (
    bound_column,
    bound_pictures,
    pictures_root,
    require_no_picture_target,
)
from dagnam.data.plan import PlanSource, parse_plan
from dagnam.data.pool import DataPool, LoadedSource, NativeRow
from dagnam.data.ports import TABLE_FORMATS, input_arrays, picture_inputs, require_table

if TYPE_CHECKING:
    import polars as pl
#: The names a dataset's own splits may use for each part. Narrower than the
#: loaders' ratio-era aliases on purpose: validation rows never stand in for test.
_ALIASES = {
    "train": ("train", "training"),
    "val": ("val", "validation", "dev", "eval_holdout", "eval"),
    "test": ("test",),
}
#: A dataset's own splits: name to row indices, ``None`` when they cannot be used.
Declared = dict[str, "list[int] | None"]
#: A source's stable row numbers under a seed, in row order.
Numbers = Callable[[int], npt.NDArray[np.float64]]
#: Per table source: whether its input column is bound, and the columns its features hold.
Columns = list[tuple[bool, tuple[str, ...]]]


def load_sources(plan: Mapping[str, object]) -> DataPool:
    """Load the sources of a data plan as one pool with the three framework converters.

    Raises:
        DataPlanError: the plan cannot be honoured exactly: it needs a newer
            dagnam, gives shares to a dataset with its own splits, asks for a
            split a dataset does not have, or misses a class name.
    """
    sources = parse_plan(plan)
    loaded: list[LoadedSource] = []
    columns: Columns = []
    for source in sources:
        _require_label_map(source, pooled=len(sources) > 1)
        dataset = load_dataset(source.dataset_id, version=source.version, binding=source.binding)
        loaded.append(_load(source, dataset, columns))
    # A table of pictures is served as a built-in dataset is, but is not stored as one, and the
    # two need not agree on channels: they do not pool either.
    if len({(item.kind, item.pictures is None) for item in loaded}) > 1:
        raise DataPlanError(
            "Sources stored differently (tables, class folders, built-in datasets) "
            "cannot be pooled yet."
        )
    _require_same_columns(columns)
    _require_same_shape(loaded)
    _require_same_pictures(loaded)
    # ``parse_plan`` checked it: the plan's own seed, whatever a source's split uses.
    return DataPool(loaded, cast("int", plan.get("seed", 42)))


def _require_label_map(source: PlanSource, *, pooled: bool) -> None:
    """Refuse to pool targets that each source would number in its own way."""
    transform = source.binding.get("target_transform")
    kind = cast("dict[str, object]", transform).get("kind") if transform else None
    # Numbers and masks are stored as they are, and a self-supervised target is the input.
    as_stored = kind in ("numeric", "mask") or "self_supervised" in source.binding
    if pooled and source.label_map is None and not as_stored:
        raise DataPlanError(f"Source {source.position}: pooling classes needs a label_map.")


def _require_same_shape(loaded: Sequence[LoadedSource]) -> None:
    shapes = {
        (features.shape[1:], features.dtype.kind, labels.shape[1:], labels.dtype.kind)
        for features, labels in (item.arrays for item in loaded if item.arrays is not None)
    }
    named = {
        (
            tuple((name, array.shape[1:], array.dtype.kind) for name, array in inputs.items()),
            labels.shape[1:],
            labels.dtype.kind,
        )
        for inputs, labels in (item.named for item in loaded if item.named is not None)
    }
    pictured = {
        (labels.shape[1:], labels.dtype.kind)
        for labels in (item.labels for item in loaded)
        if labels is not None
    }
    if len(shapes) > 1 or len(named) > 1 or len(pictured) > 1:
        raise DataPlanError("Sources do not give features and targets of the same shape.")


def _require_same_pictures(loaded: Sequence[LoadedSource]) -> None:
    """Refuse pooled picture sources whose pictures would reach the model differently.

    Named inputs are already held to this by ``parse_plan``; a source with one input is not.
    """
    first, *rest = [item.pictures or {} for item in loaded]
    for name, transform in first.items():
        if any(other[name] != transform for other in rest):
            raise DataPlanError(
                f"Data plan: input {name!r} must have the same transform in every source."
            )


def _require_same_columns(columns: Columns) -> None:
    """Refuse tables whose columns would meet in the wrong place.

    A bound input column may be named differently in each source: the binding says
    which is which. Unbound columns are only known by their names and order.
    """
    if not all(bound for bound, _ in columns) and len({names for _, names in columns}) > 1:
        raise DataPlanError(
            "Sources do not give the same feature columns in the same order "
            f"({[list(names) for _, names in columns]}); bind an input column in each."
        )


def _load(source: PlanSource, dataset: DagnamDataset, columns: Columns) -> LoadedSource:
    require_table(source, dataset.format, native=dataset.native_train is not None)
    if dataset.native_train is not None:
        return _load_native(source, dataset)
    fmt = dataset.format.lower()
    if fmt in TABLE_FORMATS:
        return _load_table(source, dataset, columns)
    if fmt == "image_folder":
        return _load_folder(source, dataset, "image")
    if fmt == "audio_folder" or dataset.dataset_type == "audio":
        return _load_folder(source, dataset, "audio")
    raise DataPlanError(f"A {dataset.format!r} dataset cannot be pooled by this dagnam.")


# -- tables -------------------------------------------------------------------


def _load_table(source: PlanSource, dataset: DagnamDataset, columns: Columns) -> LoadedSource:
    df = dataset.to_polars()
    target = source.binding.get("target_column")
    if not isinstance(target, str) or target not in df.columns:
        raise DataPlanError(f"Source {source.position}: the binding names no target column here.")
    picture = None if source.inputs else bound_column(source, dataset)
    pictured = picture_inputs(source)
    if picture is not None or pictured:
        require_no_picture_target(source, dataset)
    root = pictures_root(dataset) if pictured else None
    named = input_arrays(source, df, root) if source.inputs else None
    features = (
        None
        if source.inputs or picture is not None
        else _feature_matrix(source, dataset, df, target, columns)
    )
    if source.label_map is None:
        labels: npt.NDArray[np.generic] = encode_target_series(
            df[target], dataset.class_names, source.binding
        )
    else:
        names = [str(value) for value in df[target].to_list()]
        _require_names(source, names)
        labels = np.array([source.label_map[name] for name in names], dtype=np.int64)
    # An empty cell of a numeric target comes out as NaN, as it would in an input column.
    if named is not None and not np.isfinite(labels.astype(np.float64)).all():
        raise DataPlanError(
            f"Source {source.position}: target column {target!r} has missing or infinite values."
        )
    height = df.height
    declared: Declared = {
        name.lower(): [i for i in rows if 0 <= i < height]
        for name, rows in dataset.split_membership.items()
    }
    identities = [str(i) for i in range(height)]
    parts = _assign(source, dataset, identities, declared)
    if picture is not None:
        shown, rows = bound_pictures(source, dataset, df, picture, labels)
        return LoadedSource(
            position=source.position,
            dataset=shown,
            binding=source.binding,
            kind="native",
            identities=identities,
            parts=parts,
            native=[(rows, i, None) for i in range(height)],
            pictures={"input": cast("dict[str, object]", source.binding["input_transform"])},
            labels=labels,
        )
    return LoadedSource(
        position=source.position,
        dataset=dataset,
        binding=source.binding,
        kind="table" if named is None else "ports",
        identities=identities,
        parts=parts,
        arrays=None if features is None else (features, labels),
        named=None if named is None else (named, labels),
        pictures=pictured or None,
    )


def _feature_matrix(
    source: PlanSource,
    dataset: DagnamDataset,
    df: pl.DataFrame,
    target: str,
    columns: Columns,
) -> npt.NDArray[np.generic]:
    """The features of a table source with one input, noting which columns they hold."""
    features_from = _feature_columns(source, dataset, df.columns, target)
    transform = cast("dict[str, object]", source.binding.get("input_transform") or {})
    # Ahead of the matrix maker's own refusal, which sends the reader to ``load_sources``.
    if transform.get("kind") == "image_resize" and source.binding.get(
        "input_column"
    ) not in numeric_columns(df, df.columns):
        raise DataPlanError(
            f"Source {source.position}: the input takes pictures, and the dataset has no picture "
            "column there: a table and its pictures come in one ZIP."
        )
    features = materialize_feature_matrix(df, features_from, source.binding)
    bound = isinstance(source.binding.get("input_column"), str)
    # What the matrix holds: non-numeric columns are dropped from an unbound table.
    used = features_from if bound else numeric_columns(df, features_from)
    columns.append((bound, tuple(used)))
    return features


def _feature_columns(
    source: PlanSource, dataset: DagnamDataset, columns: Sequence[str], target: str
) -> list[str]:
    """The bound input column, else the dataset's feature columns, else all but the target."""
    bound = source.binding.get("input_column")
    if isinstance(bound, str):
        if bound not in columns:
            raise DataPlanError(f"Source {source.position}: input column {bound!r} is missing.")
        return [bound]
    raw = dataset.raw_meta.get("column_roles")
    roles = raw if isinstance(raw, dict) else {}
    others = [column for column in columns if column != target]
    return [column for column in others if roles.get(column) in FEATURE_ROLES] or others


def _require_names(source: PlanSource, names: Sequence[str]) -> None:
    if source.label_map is None:
        return
    if missing := sorted(set(names) - set(source.label_map)):
        raise DataPlanError(
            f"Source {source.position}: class name(s) {missing[:5]} are not in label_map."
        )


# -- class folders ------------------------------------------------------------


def _folder_files(directory: Path, kind: str) -> list[Path]:
    if kind == "image":
        return [path for path, _ in scan_class_samples(directory)[0]]
    return collect_audio_files(directory)[0]


def _load_folder(source: PlanSource, dataset: DagnamDataset, kind: str) -> LoadedSource:
    root = ensure_extracted(dataset.data_dir)
    layout = discover_class_folders(root)
    files: list[Path] = []
    # Row numbers cannot name files, so a membership list is declared but unusable.
    declared: Declared = {name.lower(): None for name in dataset.split_membership}
    if layout.has_explicit_splits:
        for split_dir in layout.splits:
            found = _folder_files(root / split_dir, kind)
            declared[split_dir.lower()] = list(range(len(files), len(files) + len(found)))
            files.extend(found)
    else:
        files = _folder_files(root, kind)
    names = [path.parent.name for path in files]
    _require_names(source, names)
    codes = source.label_map or {name: i for i, name in enumerate(sorted(set(names)))}
    identities = [path.relative_to(root).as_posix() for path in files]
    return LoadedSource(
        position=source.position,
        dataset=dataset,
        binding=source.binding,
        kind=kind,
        identities=identities,
        parts=_assign(source, dataset, identities, declared),
        samples=[(path, codes[name]) for path, name in zip(files, names, strict=True)],
    )


# -- built-in datasets --------------------------------------------------------


def _load_native(source: PlanSource, dataset: DagnamDataset) -> LoadedSource:
    train = cast("IndexedDataset", dataset.native_train)
    test = cast("IndexedDataset | None", dataset.native_test)
    lookup: npt.NDArray[np.int64] | None = None
    if source.label_map is not None:
        class_names = _native_class_names(source, dataset, train)
        if not class_names:
            raise DataPlanError(
                f"Source {source.position}: the dataset has no class names to match."
            )
        _require_names(source, class_names)
        lookup = np.array([source.label_map[n] for n in class_names], dtype=np.int64)
    rows: list[NativeRow] = []
    declared: Declared = {}
    identities: list[str] = []
    val = cast("IndexedDataset | None", dataset.native_val)
    for name, own in (("train", train), ("test", test), ("val", val)):
        if own is None:
            continue
        declared[name] = list(range(len(rows), len(rows) + len(own)))
        rows += [(own, i, lookup) for i in range(len(own))]
        identities += [str(i) for i in range(len(own))]
    return LoadedSource(
        position=source.position,
        dataset=dataset,
        binding=source.binding,
        kind="native",
        identities=identities,
        parts=_assign(source, dataset, identities, declared),
        native=rows,
    )


def _native_class_names(
    source: PlanSource, dataset: DagnamDataset, train: IndexedDataset
) -> list[str]:
    """A built-in dataset's class names; native class ``i`` is entry ``i``.

    A folder decoder numbers its own folders, so their names are the answer, and a list naming
    other classes is refused rather than guessed at. Otherwise the listed names must be as many
    as the dataset's classes.
    """
    listed = _class_names(source, dataset)
    numbered = list(cast("tuple[str, ...]", getattr(train, "class_names", ())))
    who = f"Source {source.position}"
    if numbered:
        if listed and set(listed) != set(numbered):
            differ = sorted(set(listed) ^ set(numbered))[:5]
            raise DataPlanError(
                f"{who}: the dataset's class list differs from its class folders: {differ}."
            )
        return numbered
    if listed and dataset.num_classes and len(listed) != dataset.num_classes:
        raise DataPlanError(
            f"{who}: the dataset lists {len(listed)} class names for {dataset.num_classes} classes."
        )
    return listed


def _class_names(source: PlanSource, dataset: DagnamDataset) -> list[str]:
    """The class names a dataset lists.

    The platform's rule, so both sides list alike: the dataset's own list, else the values
    analysis read from the target column, else its class folders (unless they are split folders),
    else the values its ``columns`` declare for the target.
    """
    if dataset.class_names:
        return dataset.class_names
    raw_schema = dataset.raw_meta.get("feature_schema")
    schema = raw_schema if isinstance(raw_schema, dict) else {}
    raw_analysed = schema.get("class_values")
    analysed = raw_analysed if isinstance(raw_analysed, dict) else {}
    raw_columns = dataset.raw_meta.get("columns")
    entries = raw_columns if isinstance(raw_columns, list) else []
    declared = {
        str(entry.get("name")): entry.get("values") for entry in entries if isinstance(entry, dict)
    }
    target = str(source.binding.get("target_column"))
    if target not in declared and target not in analysed:
        # The binding may carry a generic name; the dataset's column roles say which is the target.
        raw_roles = dataset.raw_meta.get("column_roles")
        roles = raw_roles if isinstance(raw_roles, dict) else {}
        target = next((name for name, role in roles.items() if role in TARGET_ROLES), "")
    folders = _texts(schema.get("classes"))
    if any(name.lower() in SPLIT_NAMES for name in folders):
        folders = []
    return _texts(analysed.get(target)) or folders or _texts(declared.get(target))


def _texts(values: object) -> list[str]:
    return (
        [str(value) for value in cast("list[object]", values)] if isinstance(values, list) else []
    )


# -- which rows go where ------------------------------------------------------


def _rules(dataset: DagnamDataset) -> dict[str, dict[str, object]]:
    """The dataset's rule rows: a split stored as a range of row numbers in ``[0, 1)``."""
    raw = dataset.raw_meta.get("splits")
    rules: dict[str, dict[str, object]] = {}
    for entry in raw if isinstance(raw, list) else []:
        if not isinstance(entry, dict) or isinstance(entry.get("member_row_indices"), list):
            continue
        name, rule = entry.get("split_name"), entry.get("rule")
        if isinstance(name, str) and isinstance(rule, dict):
            rules[name.lower()] = dict(rule)
    return rules


def _rule_rows(numbers: Numbers, rule: Mapping[str, object]) -> list[int]:
    seed, low, high = rule.get("seed"), rule.get("from"), rule.get("to")
    if (
        rule.get("method") != "random"
        or not isinstance(seed, int)
        or not isinstance(low, int | float)
        or not isinstance(high, int | float)
    ):
        raise DataPlanError("The dataset's split rule needs a newer dagnam.")
    return [i for i, u in enumerate(numbers(seed).tolist()) if in_range(u, low, high)]


def _assign(
    source: PlanSource, dataset: DagnamDataset, identities: Sequence[str], declared: Declared
) -> dict[str, list[int]]:
    """Return ``{part: row indices}`` for the parts this source's roles cover."""
    rules = _rules(dataset)
    split = source.split
    who = f"Source {source.position}"

    # Each row is hashed once per seed. ``typed``: a seed of ``true`` is not the seed ``1``.
    @functools.lru_cache(typed=True)
    def numbers(seed: int) -> npt.NDArray[np.float64]:
        return units(seed, source.dataset_id, identities)

    if not declared and not rules:
        if split.method == "declared" or split.shares is None:
            raise DataPlanError(f"{who}: the dataset has no splits of its own.")
        assigned: dict[str, list[int]] = {name: [] for name in source.parts}
        for i, u in enumerate(numbers(split.seed).tolist()):
            where = part(u, split.shares)
            if where in assigned:
                assigned[where].append(i)
        return assigned

    def own(wanted: str) -> list[int] | None:
        # Membership lists (and split folders) first, then a rule row's range.
        for alias in _ALIASES[wanted]:
            if alias in declared:
                rows = declared[alias]
                if rows is None:
                    raise DataPlanError(
                        f"{who}: split {alias!r} lists row numbers, which cannot name files."
                    )
                return rows
        for alias in _ALIASES[wanted]:
            if alias in rules:
                return _rule_rows(numbers, rules[alias])
        return None

    carved: dict[str, list[int]] = {}
    if split.shares is not None:
        # The one share a dataset with its own splits takes: validation cut out of train.
        share = split.shares.get("val", 0.0)
        train = own("train")
        # Only a built-in train/test dataset: a stored range may already exclude what a cut takes.
        built_in = dataset.native_train is not None
        takes = built_in and share and not split.shares.get("test")
        if not takes or train is None or own("val") is not None:
            raise DataPlanError(
                f"{who}: the dataset ships its own splits; shares cannot be given for it."
            )
        drawn = numbers(split.seed).tolist()
        cut = {i for i in train if drawn[i] < share}
        carved = {
            "train": [i for i in train if i not in cut],
            "val": [i for i in train if i in cut],
        }
    assigned = {}
    for wanted in source.parts:
        rows = carved[wanted] if wanted in carved else own(wanted)
        if rows is None:
            raise DataPlanError(f"{who}: the dataset has no {wanted} split of its own.")
        assigned[wanted] = rows
    unique = [set(rows) for rows in assigned.values()]
    if sum(map(len, unique)) != len(set[int]().union(*unique)):
        raise DataPlanError(f"{who}: its {', '.join(assigned)} splits share rows.")
    return assigned


__all__ = ["DataPool", "load_sources"]

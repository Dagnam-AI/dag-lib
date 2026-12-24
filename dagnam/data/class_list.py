"""Which class names a dataset lists, for matching its native classes to a ``label_map``."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from dagnam._core.exceptions import DataPlanError
from dagnam.data.loaders.csv import TARGET_ROLES
from dagnam.data.loaders.media import SPLIT_NAMES

if TYPE_CHECKING:
    from dagnam._types import IndexedDataset
    from dagnam.data.dataset import DagnamDataset
    from dagnam.data.plan import PlanSource


def native_class_names(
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
    # Where analysis recorded the split folders apart, a class named like one is a class.
    if "split_folders" not in schema and any(name.lower() in SPLIT_NAMES for name in folders):
        folders = []
    return _texts(analysed.get(target)) or folders or _texts(declared.get(target))


def _texts(values: object) -> list[str]:
    return (
        [str(value) for value in cast("list[object]", values)] if isinstance(values, list) else []
    )

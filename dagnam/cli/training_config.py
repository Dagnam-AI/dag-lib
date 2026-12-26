"""The run settings the ``training`` flags spell, as the config the SDK sends."""

from __future__ import annotations

import argparse
import json

from dagnam._types import JsonObject, JsonValue, ensure_json_array
from dagnam.cli.common import error, load_json_arg
from dagnam.resources import training


def _job_overrides(args: argparse.Namespace) -> JsonObject | None:
    if not args.config:
        return None
    try:
        overrides = load_json_arg(args.config)
    except (json.JSONDecodeError, OSError) as exc:
        error(f"Could not read --config JSON: {exc}")
    if not isinstance(overrides, dict):
        error("--config must be a JSON object of TrainingConfig overrides.")
    return overrides


# The server's words for what a source is used for; the short forms are accepted too.
_ROLES = {
    "train": "training",
    "val": "validation",
    "test": "testing",
    "training": "training",
    "validation": "validation",
    "testing": "testing",
}


def _data(args: argparse.Namespace) -> JsonObject | None:
    sources: dict[str, JsonObject] = {}
    ids: list[str] = list(args.dataset_id or [])
    if args.val_dataset_id or args.test_dataset_id:
        ids = [item if ":" in item else item + ":training" for item in ids]
        for role, dataset in (
            ("validation", args.val_dataset_id),
            ("testing", args.test_dataset_id),
        ):
            if dataset:
                ids.append(f"{dataset}:{role}")
    for item in ids:
        key, _, role = item.partition(":")
        source = sources.setdefault(key, {"dataset_id": key})
        if role:
            if role not in _ROLES:
                error(f"Unknown dataset role '{role}': use training, validation or testing.")
            source["roles"] = [*ensure_json_array(source.get("roles", [])), _ROLES[role]]
    for pair in args.dataset_version or []:
        key, _, version = pair.partition("=")
        if key not in sources or not version:
            error("Use --dataset-version ID=VERSION with a matching --dataset-id.")
        sources[key]["version"] = version
    data: JsonObject = {}
    if sources:
        data["sources"] = list[JsonValue](sources.values())
    if args.seed is not None:
        data["seed"] = args.seed
    splits: JsonObject = {
        key: getattr(args, key + "_split")
        for key in ("train", "val", "test")
        if getattr(args, key + "_split") is not None
    }
    if splits:
        data["splits"] = splits
    return data or None


def config_from_args(args: argparse.Namespace) -> JsonObject:
    return training.build_training_config(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        optimizer=args.optimizer,
        loss_function=args.loss_function,
        data=_data(args),
        config_overrides=_job_overrides(args),
        final_evaluation=False if args.no_final_evaluation else None,
    )

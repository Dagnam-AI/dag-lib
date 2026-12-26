"""The ``config`` a create, an estimate and a price are all made from."""

from __future__ import annotations

from typing import Optional
from uuid import UUID

from dagnam._types import JsonObject, JsonValue


def build_training_config(
    *,
    epochs: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    optimizer: str | None = None,
    loss_function: str | None = None,
    training_dataset_id: str | UUID | None = None,
    validation_dataset_id: Optional[str | UUID] = None,
    test_dataset_id: Optional[str | UUID] = None,
    train_split: float | None = None,
    val_split: float | None = None,
    test_split: float | None = None,
    data: JsonObject | None = None,
    config_overrides: Optional[JsonObject] = None,
    final_evaluation: bool | None = None,
) -> JsonObject:
    config: JsonObject = {}
    settings: JsonObject = {
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "optimizer": optimizer,
        "loss_function": loss_function,
        "final_evaluation": final_evaluation,
    }
    config.update({k: v for k, v in settings.items() if v is not None})
    inputs: JsonObject = dict(data or {})
    splits = {
        k: v
        for k, v in (("train", train_split), ("val", val_split), ("test", test_split))
        if v is not None
    }
    if splits:
        inputs["splits"] = dict[str, JsonValue](splits)
    separate = validation_dataset_id is not None or test_dataset_id is not None
    sources: list[JsonValue] = []
    for role, dataset in (
        ("training", training_dataset_id),
        ("validation", validation_dataset_id),
        ("testing", test_dataset_id),
    ):
        if dataset is not None:
            source: JsonObject = {"dataset_id": str(dataset)}
            if separate:
                source["roles"] = [role]
            sources.append(source)
    if sources:
        inputs["sources"] = sources
    if inputs:
        config["data"] = inputs
    config.update(config_overrides or {})
    return config

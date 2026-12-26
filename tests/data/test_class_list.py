"""The class names a built-in dataset lists, and the ``label_map`` matched against them."""

from __future__ import annotations

from pathlib import Path
import tarfile
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from tests.data._plan_helpers import (
    DECLARED,
    A,
    B,
    plan,
    source,
    torch_rows,
    write_sidecar,
    write_system,
)

from dagnam import DataPlanError, load_sources
from dagnam.data import class_list
from dagnam.data.class_list import native_class_names

if TYPE_CHECKING:
    from dagnam._types import IndexedDataset
    from dagnam.data.dataset import DagnamDataset
    from dagnam.data.plan import PlanSource

pytest.importorskip("torch")

SOUND = {"kind": "audio", "params": {"target_length": 8}}


def _system_wavs(meta_dir: Path, dataset_id: str, folders: list[str], listed: list[str]) -> None:
    """A built-in audio dataset: the decoder numbers its folders, ``listed`` is what it declares."""
    import soundfile

    root = meta_dir / dataset_id
    tarball = root / "clips.tar.gz"
    for name in folders:
        (root / name).mkdir(parents=True)
        soundfile.write(root / name / "0.wav", np.full(8, 0.5, dtype=np.float32), 16000)
    with tarfile.open(tarball, "w:gz") as archive:
        for name in folders:
            archive.add(root / name, arcname=name)
    write_sidecar(
        meta_dir,
        dataset_id,
        root,
        [],
        format="audio_folder",
        source_type="system",
        file_path=str(tarball),
        layout={"audio": {"ext": [".wav"]}, "label": {"from": "subdir"}},
        columns=[{"name": "audio"}, {"name": "label"}],
        feature_schema={"classes": listed},
    )


def _built_in_sound(label_map: dict[str, int]) -> dict[str, object]:
    return plan(
        source(
            0,
            A,
            roles=["training"],
            split=DECLARED,
            input_column="audio",
            input_transform=SOUND,
            label_map=label_map,
        )
    )


def test_a_built_in_folder_dataset_is_numbered_by_the_folders_its_decoder_read(
    server_mode: Path,
) -> None:
    _system_wavs(server_mode, A, ["dog", "cat"], ["dog", "cat"])
    pool = load_sources(_built_in_sound({"cat": 5, "dog": 3}))
    items = torch_rows(
        pool.to_pytorch_loader("train", batch_size=1, shuffle=False, num_workers=0)
    )  # a train loader drops an incomplete batch, so 32 would give nothing
    assert sorted(int(y) for _, y in items) == [3, 5]


def test_a_built_in_folder_list_that_differs_from_the_decoders_is_refused(
    server_mode: Path,
) -> None:
    _system_wavs(server_mode, A, ["_noise_", "cat"], ["_noise_", "cat"])
    with pytest.raises(DataPlanError, match="differs from its class folders"):
        load_sources(_built_in_sound({"_noise_": 0, "cat": 1}))


def test_a_built_in_class_list_of_the_wrong_length_is_refused(server_mode: Path) -> None:
    write_system(server_mode, A, [0, 1], [0], class_names=["cat", "dog", "eel"], num_classes=2)
    with pytest.raises(DataPlanError, match="3 class names for 2 classes"):
        load_sources(plan(source(0, A, split=DECLARED, roles=["training"])))


def test_a_built_in_dataset_needs_class_names_for_a_label_map(server_mode: Path) -> None:
    write_system(server_mode, A, [0, 1], [0])
    with pytest.raises(DataPlanError, match="class names"):
        load_sources(plan(source(0, A, split=DECLARED, roles=["training"])))
    write_system(server_mode, B, [0, 1], [0], class_names=["cat", "eel"])
    with pytest.raises(DataPlanError, match="eel"):
        load_sources(plan(source(0, B, split=DECLARED, roles=["training"])))


def test_split_folder_names_are_no_classes_and_the_column_roles_name_the_target() -> None:
    meta = {
        "feature_schema": {"classes": ["train", "test"]},
        "column_roles": {"species": "target"},
        "columns": [{"name": "species", "values": ["b", "a"]}],
    }
    entry = SimpleNamespace(position=0, binding={"target_column": "a_generic_name"})
    dataset = SimpleNamespace(class_names=None, num_classes=2, raw_meta=meta)
    found = native_class_names(
        cast("PlanSource", entry),
        cast("DagnamDataset", dataset),
        cast("IndexedDataset", object()),
    )
    assert found == ["b", "a"]


@pytest.mark.parametrize(
    ("schema", "listed"),
    [
        # What the platform's analysis records: its own tests pin the same pair.
        ({"classes": ["bus", "train"], "split_folders": []}, ["bus", "train"]),
        ({"classes": ["train", "test"]}, []),
    ],
)
def test_a_class_named_like_a_split_is_listed_where_the_split_folders_are_recorded(
    schema: dict[str, object], listed: list[str]
) -> None:
    dataset = SimpleNamespace(class_names=None, raw_meta={"feature_schema": schema})
    source_ = SimpleNamespace(binding={"target_column": "label"})
    found = class_list._class_names(cast("PlanSource", source_), cast("DagnamDataset", dataset))
    assert found == listed

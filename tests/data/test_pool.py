"""The pool's three converters, over tables, class folders and built-in (array) datasets."""

from __future__ import annotations

from pathlib import Path
import tarfile
from typing import Any, cast
import zipfile

import numpy as np
from PIL import Image
import pytest
from tests.data._plan_helpers import (
    DECLARED,
    A,
    B,
    numbered,
    plan,
    source,
    write_csv,
    write_pets,
    write_sidecar,
)

from dagnam import DataPlanError, load_dataset, load_sources
from dagnam.data.assign import part, unit

pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("tensorflow")
pytest.importorskip("jax")

ALL_TRAIN = {"method": "random", "shares": {"train": 1}}
ALL_TEST = {"method": "random", "shares": {"test": 1}}
SOUND = {"kind": "audio", "params": {"target_length": 8}}
COLOURS = {"cat": (255, 0, 0), "dog": (0, 0, 255), "eel": (0, 255, 0)}


def _two(**second: Any) -> dict[str, object]:
    return plan(
        source(0, A, split=ALL_TEST, roles=["testing"], **second),
        source(1, B, split=ALL_TEST, roles=["testing"], **second),
    )


def _images(root: Path, classes: dict[str, int], size: int = 6) -> list[str]:
    names: list[str] = []
    for name, count in classes.items():
        (root / name).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            Image.new("RGB", (size, size), color=COLOURS[name]).save(root / name / f"{i}.png")
            names.append(f"{name}/{i}.png")
    return names


def _image_source(meta_dir: Path, dataset_id: str, classes: dict[str, int], **meta: object) -> None:
    root = meta_dir / dataset_id
    files = _images(root, classes)
    write_sidecar(
        meta_dir, dataset_id, root, files, format="image_folder", dataset_type="image", **meta
    )


def _wavs(meta_dir: Path, dataset_id: str, classes: tuple[str, ...]) -> None:
    import soundfile

    root = meta_dir / dataset_id
    files: list[str] = []
    for name in classes:
        (root / name).mkdir(parents=True)
        soundfile.write(root / name / "0.wav", np.full(8, 0.5, dtype=np.float32), 16000)
        files.append(f"{name}/0.wav")
    write_sidecar(meta_dir, dataset_id, root, files, format="audio_folder", dataset_type="audio")


def _system(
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


def _torch_items(loader: Any) -> list[tuple[Any, Any]]:
    return [(x, y) for batch_x, batch_y in loader for x, y in zip(batch_x, batch_y, strict=True)]


def _tf_items(dataset: Any) -> list[tuple[Any, Any]]:
    return [
        (x, y)
        for batch_x, batch_y in dataset.as_numpy_iterator()
        for x, y in zip(batch_x, batch_y, strict=True)
    ]


def _flax_items(batches: Any) -> list[tuple[Any, Any]]:
    return [
        (np.asarray(x), np.asarray(y))
        for batch in batches
        for x, y in zip(batch[0], batch[1], strict=True)
    ]


def _by_value(item: tuple[Any, Any]) -> tuple[int, bytes]:
    return int(item[1]), np.asarray(item[0]).tobytes()


def _all_frameworks(pool: Any, split: str, **kwargs: Any) -> list[list[tuple[Any, Any]]]:
    return [
        _torch_items(pool.to_pytorch_loader(split=split, batch_size=2, num_workers=0, **kwargs)),
        _tf_items(pool.to_tensorflow_dataset(split=split, batch_size=2, **kwargs)),
        _flax_items(pool.to_flax_dataset(split=split, batch_size=2, **kwargs)),
    ]


def test_tables_pool_in_all_three_frameworks(server_mode: Path) -> None:
    write_csv(server_mode, A, numbered(3))
    write_csv(server_mode, B, numbered(2, start=10))
    for items in _all_frameworks(load_sources(_two()), "test"):
        assert [(float(x[0]), int(y)) for x, y in items] == [
            (0.0, 0),
            (1.0, 1),
            (2.0, 0),
            (10.0, 0),
            (11.0, 1),
        ]


def test_the_training_pool_is_shuffled_and_its_hooks_apply(server_mode: Path) -> None:
    write_csv(server_mode, A, numbered(50))
    write_csv(server_mode, B, numbered(50, start=100))
    pool = load_sources(
        plan(
            source(0, A, split=ALL_TRAIN, roles=["training"]),
            source(1, B, split=ALL_TRAIN, roles=["training"]),
        )
    )
    loader: Any = pool.to_pytorch_loader(
        batch_size=100, num_workers=0, batch_transform=lambda _: "hooked"
    )
    assert next(iter(loader)) == "hooked"
    tf_data: Any = pool.to_tensorflow_dataset(batch_size=50)
    tf_batch: Any = next(iter(tf_data.as_numpy_iterator()))
    flax_batches: Any = pool.to_flax_dataset(batch_size=50)
    for features in (tf_batch[0], np.asarray(flax_batches[0][0])):
        assert 0 < int((features[:, 0] >= 100).sum()) < 50


def test_image_folders_pool_with_classes_matched_by_name(server_mode: Path) -> None:
    _image_source(server_mode, A, {"cat": 2, "dog": 1})
    _image_source(server_mode, B, {"dog": 1, "eel": 1})
    labels = {"cat": 0, "dog": 1, "eel": 2}
    pool = load_sources(_two(label_map=labels, input_column=None, target_column=None))
    for items in _all_frameworks(pool, "test", image_size=(4, 4)):
        assert [int(y) for _, y in items] == [0, 0, 1, 1, 2]


@pytest.mark.parametrize("split_dirs", [False, True])
def test_a_pooled_folder_gives_the_same_samples_as_loading_it_alone(
    server_mode: Path, split_dirs: bool
) -> None:
    root = server_mode / A
    inner = root / "test" if split_dirs else root
    files = _images(inner, {"cat": 2, "dog": 2}, size=9)
    if split_dirs:
        files = [f"test/{name}" for name in files]
    write_sidecar(server_mode, A, root, files, format="image_folder", dataset_type="image")
    split = DECLARED if split_dirs else ALL_TEST
    pool = load_sources(
        plan(source(0, A, split=split, roles=["testing"], label_map={}, target_column=None))
    )
    alone = load_dataset(A)
    ratios: Any = {"val_ratio": 0.0, "test_ratio": 1.0}
    expected = [
        _torch_items(
            alone.to_pytorch_loader("test", 4, num_workers=0, image_size=(4, 4), **ratios)
        ),
        _tf_items(alone.to_tensorflow_dataset("test", 4, image_size=(4, 4), **ratios)),
        _flax_items(alone.to_flax_dataset("test", 4, image_size=(4, 4), **ratios)),
    ]
    for got, want in zip(_all_frameworks(pool, "test", image_size=(4, 4)), expected, strict=True):
        got, want = sorted(got, key=_by_value), sorted(want, key=_by_value)
        assert len(got) == len(want) == 4
        for (x, y), (want_x, want_y) in zip(got, want, strict=True):
            np.testing.assert_allclose(np.asarray(x), np.asarray(want_x))
            assert int(y) == int(want_y)


def test_a_zipped_folder_is_identified_by_the_path_inside_the_dataset(server_mode: Path) -> None:
    built = server_mode / "built"
    names = _images(built / "pets", {"cat": 6, "dog": 6})
    root = server_mode / A
    root.mkdir()
    with zipfile.ZipFile(root / "data.zip", "w") as archive:
        for name in names:
            archive.write(built / "pets" / name, f"pets/{name}")
    write_sidecar(server_mode, A, root, ["data.zip"], format="image_folder", dataset_type="image")
    half = {"method": "random", "shares": {"train": 0.5, "test": 0.5}}
    entry = source(0, A, split=half, roles=["testing"], label_map={})
    expected = sum(part(unit(42, A, name), {"test": 0.5}) == "test" for name in names)
    # The second load finds the archive already extracted and must name rows the same way.
    for _ in range(2):
        loader: Any = load_sources(plan(entry)).to_pytorch_loader("test", num_workers=0)
        assert len(loader.dataset) == expected


def test_folder_rules_and_split_directories(server_mode: Path) -> None:
    root = server_mode / A
    files = [f"train/{name}" for name in _images(root / "train", {"cat": 2})]
    files += [f"validation/{name}" for name in _images(root / "validation", {"cat": 1})]
    write_sidecar(server_mode, A, root, files, format="image_folder", dataset_type="image")
    declared = source(0, A, split=DECLARED, roles=["training", "validation"], label_map={})
    pool = load_sources(plan(declared))
    for split, count in (("train", 2), ("val", 1)):
        assert len(pool.to_flax_dataset(split, batch_size=1)) == count
    with pytest.raises(DataPlanError, match="no test split"):
        load_sources(plan(source(0, A, split=DECLARED, label_map={})))
    with pytest.raises(DataPlanError, match="its own splits"):
        load_sources(plan(source(0, A, label_map={})))


def test_a_folder_cannot_use_row_numbers(server_mode: Path) -> None:
    splits = [{"split_name": "train", "member_row_indices": [0]}]
    _image_source(server_mode, A, {"cat": 2}, splits=splits)
    with pytest.raises(DataPlanError, match="row numbers"):
        load_sources(plan(source(0, A, split=DECLARED, roles=["training"], label_map={})))


def test_a_folder_class_missing_from_the_label_map(server_mode: Path) -> None:
    _image_source(server_mode, A, {"cat": 1, "eel": 1})
    with pytest.raises(DataPlanError, match="eel"):
        load_sources(plan(source(0, A)))


def test_audio_folders_pool(server_mode: Path) -> None:
    _wavs(server_mode, A, ("cat", "dog"))
    _wavs(server_mode, B, ("dog",))
    pool = load_sources(_two(input_column=None, target_column=None, input_transform=SOUND))
    torch_items = _torch_items(pool.to_pytorch_loader("test", num_workers=0))
    assert [int(y) for _, y in torch_items] == [0, 1, 1]
    assert [x.shape[0] for x, _ in torch_items] == [8, 8, 8]
    for items in (
        _tf_items(pool.to_tensorflow_dataset("test")),
        _flax_items(pool.to_flax_dataset("test")),
    ):
        assert [int(y) for _, y in items] == [0, 1, 1]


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
    items = _torch_items(pool.to_pytorch_loader("train", shuffle=False, num_workers=0))
    assert sorted(int(y) for _, y in items) == [3, 5]


def test_a_built_in_folder_list_that_differs_from_the_decoders_is_refused(
    server_mode: Path,
) -> None:
    _system_wavs(server_mode, A, ["_noise_", "cat"], ["_noise_", "cat"])
    with pytest.raises(DataPlanError, match="differs from its class folders"):
        load_sources(_built_in_sound({"_noise_": 0, "cat": 1}))


def test_a_built_in_class_list_of_the_wrong_length_is_refused(server_mode: Path) -> None:
    _system(server_mode, A, [0, 1], [0], class_names=["cat", "dog", "eel"], num_classes=2)
    with pytest.raises(DataPlanError, match="3 class names for 2 classes"):
        load_sources(plan(source(0, A, split=DECLARED, roles=["training"])))


def test_built_in_datasets_pool_and_keep_their_own_train_and_test(server_mode: Path) -> None:
    _system(server_mode, A, [0, 1, 0, 1], [1], class_names=["cat", "dog"])
    _system(server_mode, B, [0, 1], [0], class_names=["dog", "cat"])
    binding: Any = {"input_column": "x", "target_column": "label"}
    pool = load_sources(
        plan(
            source(0, A, split=DECLARED, roles=["training", "testing"], **binding),
            source(1, B, split=DECLARED, roles=["training", "testing"], **binding),
        )
    )
    for items in _all_frameworks(pool, "test"):
        assert [(int(x[0]), int(y)) for x, y in items] == [(100, 1), (100, 1)]
    for items in _all_frameworks(pool, "train", shuffle=False):
        assert sorted((int(x[0]), int(y)) for x, y in items) == [
            (0, 0),
            (0, 1),
            (1, 0),
            (1, 1),
            (2, 0),
            (3, 1),
        ]


def test_the_validation_share_of_a_built_in_train_and_test_pair(server_mode: Path) -> None:
    _system(server_mode, A, [0] * 40, [1] * 5)
    carve = {"method": "declared", "shares": {"train": 0.75, "val": 0.25}}
    pool = load_sources(
        plan(source(0, A, split=carve, label_map={}, input_column="x", target_column="label"))
    )
    cut = [i for i in range(40) if unit(42, A, str(i)) < 0.25]
    for split, expected in (
        ("val", cut),
        ("train", [i for i in range(40) if i not in cut]),
        ("test", [100 + i for i in range(5)]),
    ):
        items = _torch_items(
            pool.to_pytorch_loader(split=split, shuffle=False, num_workers=0, batch_size=1)
        )
        # The built-in loader permutes training rows, so compare the rows, not their order.
        assert sorted(int(x[0]) for x, _ in items) == expected, split


def test_a_built_in_dataset_without_a_test_set_is_not_tested_on_its_training_set(
    server_mode: Path,
) -> None:
    _system(server_mode, A, [0, 1], [])
    entry = source(0, A, split=DECLARED, label_map={}, input_column="x")
    with pytest.raises(DataPlanError, match=r"no (val|test) split"):
        load_sources(plan(entry))


def test_a_built_in_dataset_needs_class_names_for_a_label_map(server_mode: Path) -> None:
    _system(server_mode, A, [0, 1], [0])
    with pytest.raises(DataPlanError, match="class names"):
        load_sources(plan(source(0, A, split=DECLARED, roles=["training"])))
    _system(server_mode, B, [0, 1], [0], class_names=["cat", "eel"])
    with pytest.raises(DataPlanError, match="eel"):
        load_sources(plan(source(0, B, split=DECLARED, roles=["training"])))


@pytest.mark.parametrize("target", ["label", "a_generic_name"])
def test_a_built_in_dataset_is_matched_by_the_values_its_target_column_declares(
    server_mode: Path, target: str
) -> None:
    _system(
        server_mode,
        A,
        [0, 1],
        [1, 0],
        columns=[{"name": "x"}, {"name": "label", "values": ["cat", "dog"]}],
        column_roles={"label": "target"},
    )
    entry = source(
        0,
        A,
        split=DECLARED,
        roles=["testing"],
        input_column="x",
        target_column=target,
        label_map={"cat": 5, "dog": 3},
    )
    pool = load_sources(plan(entry))
    for items in _all_frameworks(pool, "test"):
        assert [int(y) for _, y in items] == [3, 5]


def test_a_table_of_pictures_and_a_built_in_dataset_cannot_pool(server_mode: Path) -> None:
    write_pets(server_mode, A, 20)
    _system(server_mode, B, [0, 1], [0], class_names=["cat", "dog"])
    photo: Any = {
        "input_column": "image",
        "input_transform": {"kind": "image_resize", "params": {"size": [8, 8]}},
    }
    built_in = source(1, B, split=DECLARED, roles=["training", "testing"], input_column="x")
    with pytest.raises(DataPlanError, match="cannot be pooled"):
        load_sources(plan(source(0, A, **photo), built_in))


def test_sources_stored_differently_cannot_pool(server_mode: Path) -> None:
    write_csv(server_mode, A, numbered(2))
    _image_source(server_mode, B, {"cat": 1})
    with pytest.raises(DataPlanError, match="cannot be pooled"):
        load_sources(plan(source(0, A), source(1, B)))


def test_image_hooks_apply_to_pooled_files(server_mode: Path) -> None:
    _image_source(server_mode, A, {"dog": 2})
    pool = load_sources(plan(source(0, A, split=ALL_TEST, roles=["testing"], label_map={"dog": 1})))
    loader: Any = pool.to_pytorch_loader(
        "test", num_workers=0, transform=lambda image: cast("Any", image).size, target_transform=str
    )
    assert loader.dataset[0] == ((6, 6), "1")
    shuffled = pool.to_tensorflow_dataset("test", batch_size=2, shuffle=True, image_size=(4, 4))
    assert [int(y) for _, y in _tf_items(shuffled)] == [1, 1]


def test_a_hidden_folder_in_an_archive_is_not_its_root(server_mode: Path) -> None:
    built = server_mode / "built"
    names = _images(built / "pets", {"cat": 1, "dog": 1})
    root = server_mode / A
    root.mkdir()
    with zipfile.ZipFile(root / "data.zip", "w") as archive:
        for name in names:
            archive.write(built / "pets" / name, f"pets/{name}")
        archive.writestr(".cache/index", "x")
    write_sidecar(server_mode, A, root, ["data.zip"], format="image_folder", dataset_type="image")
    pool = load_sources(plan(source(0, A, split=ALL_TEST, roles=["testing"])))
    assert len(pool.to_flax_dataset("test", batch_size=1)) == len(names)


def test_an_archive_of_class_folders_loads_twice(server_mode: Path) -> None:
    names = _images(server_mode / "built", {"cat": 1, "dog": 1})
    root = server_mode / A
    root.mkdir()
    with zipfile.ZipFile(root / "data.zip", "w") as archive:
        for name in names:
            archive.write(server_mode / "built" / name, name)
    write_sidecar(server_mode, A, root, ["data.zip"], format="image_folder", dataset_type="image")
    entry = source(0, A, split=ALL_TEST, roles=["testing"])
    for _ in range(2):
        assert len(load_sources(plan(entry)).to_flax_dataset("test", batch_size=1)) == 2


def test_built_in_targets_that_need_no_numbering_pool_without_a_label_map(
    server_mode: Path,
) -> None:
    _system(server_mode, A, [3], [4])
    _system(server_mode, B, [5], [6])
    for kind in ("mask", "identity"):
        entries = [
            source(
                i,
                dataset_id,
                split=DECLARED,
                label_map={},
                roles=["training"],
                input_column="x",
                target_kind=kind,
            )
            for i, dataset_id in enumerate((A, B))
        ]
        if kind == "identity":
            for entry in entries:
                binding: Any = entry["binding"]
                binding["self_supervised"] = {"kind": "next_token", "where": "model"}
        pool = load_sources(plan(*entries))
        items = _torch_items(pool.to_pytorch_loader(shuffle=False, num_workers=0, batch_size=1))
        assert [int(y) for _, y in items] == [3, 5]


def test_a_built_in_dataset_hands_its_transform_the_array(server_mode: Path) -> None:
    _system(server_mode, A, [0, 1], [1], class_names=["cat", "dog"])
    seen: list[type] = []

    def look(sample: object) -> object:
        seen.append(type(sample))
        return sample

    entry = source(0, A, split=DECLARED, roles=["training", "testing"], input_column="x")
    loader: Any = load_sources(plan(entry)).to_pytorch_loader(
        "test", batch_size=1, num_workers=0, transform=look
    )
    x, _ = loader.dataset[0]
    # Only a table's pictures become PIL images.
    assert (seen, x.tolist()) == ([np.ndarray], [100])

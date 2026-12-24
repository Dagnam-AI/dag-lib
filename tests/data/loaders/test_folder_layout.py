"""A class-folder archive is read as the platform counted it at upload.

The platform analyses the archive's member names before a run; every case here is one the run
then has to read with the same classes and the same class numbers.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
import io
from pathlib import Path
import tarfile
from typing import Any, cast
import zipfile

import numpy as np
import pytest

from dagnam.data.dataset import DagnamDataset
from dagnam.data.loaders import image_folder
from dagnam.data.loaders.archive import ensure_extracted, root_table
from dagnam.data.loaders.audio.io import collect_audio_samples
from dagnam.data.loaders.media import discover_class_folders, resolve_split_dir

pytest.importorskip("torch")
pytest.importorskip("torchvision")
PIL = pytest.importorskip("PIL.Image")


def _picture(name: str) -> bytes:
    """A real picture of the type ``name`` says; decoders read the bytes, not the name."""
    out = io.BytesIO()
    suffix = Path(name).suffix[1:].upper()
    PIL.new("RGB", (4, 4)).save(out, suffix if suffix in {"GIF", "WEBP", "TIFF"} else "PNG")
    return out.getvalue()


def _zip(folder: Path, members: Iterable[str]) -> Path:
    """An archive of ``members``; what a tool adds beside the real files holds no picture."""
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(folder / "data.zip", "w") as archive:
        for name in members:
            junk = name.startswith("__MACOSX") or "/." in f"/{name}"
            archive.writestr(name, b"junk" if junk or name.endswith("/") else _picture(name))
    return folder


def _dataset(folder: Path) -> DagnamDataset:
    meta = {"id": "d", "name": "d", "format": "image_folder", "dataset_type": "image"}
    return DagnamDataset({**meta, "num_samples": 3, "num_classes": 2}, data_dir=folder)


def _pytorch_labels(dataset: DagnamDataset, split: str) -> list[int]:
    loader = image_folder.create_pytorch_loader(
        dataset, split=split, batch_size=1, num_workers=0, shuffle=False, image_size=(4, 4)
    )
    # ``train`` drops no batch of one.
    return sorted(int(label) for _, label in cast("Iterable[Any]", loader))


def _tensorflow_labels(dataset: DagnamDataset, split: str) -> list[int]:
    pytest.importorskip("tensorflow")
    built = image_folder.create_tensorflow_dataset(
        dataset, split=split, batch_size=1, shuffle=False, image_size=(4, 4)
    )
    return sorted(int(label[0]) for _, label in cast("Iterable[Any]", built))


def _flax_labels(dataset: DagnamDataset, split: str) -> list[int]:
    pytest.importorskip("jax")
    batches = image_folder.create_flax_dataset(
        dataset, split=split, batch_size=1, shuffle=False, image_size=(4, 4)
    )
    return sorted(int(np.asarray(batch.labels)[0]) for batch in batches)


LOADERS = [_pytorch_labels, _tensorflow_labels, _flax_labels]
Labels = Callable[[DagnamDataset, str], list[int]]


def test_a_compressed_folder_is_read_without_what_macos_adds(tmp_path: Path) -> None:
    folder = _zip(
        tmp_path,
        [
            "pets/",
            "pets/cat/1.png",
            "pets/dog/2.png",
            "pets/.DS_Store",
            "pets/cat/.hidden.png",
            "__MACOSX/pets/cat/._1.png",
        ],
    )
    root = ensure_extracted(folder)
    assert root.name == "pets"
    assert discover_class_folders(root).class_names == ["cat", "dog"]
    assert sorted(p.name for p in root.rglob("*") if p.is_file()) == ["1.png", "2.png"]
    assert not (root.parent / "__MACOSX").exists()


@pytest.mark.parametrize("load", LOADERS)
def test_hidden_names_and_macos_copies_are_no_classes_and_no_pictures(
    tmp_path: Path, load: Labels
) -> None:
    folder = _zip(
        tmp_path,
        [
            "cat/1.png",
            "cat/._1.png",
            "dog/2.png",
            ".ipynb_checkpoints/3.png",
            "__MACOSX/cat/._1.png",
        ],
    )
    # Every part of the unsplit ratio partition together: all the pictures there are.
    labels = [x for split in ("train", "val", "test") for x in load(_dataset(folder), split)]
    assert sorted(labels) == [0, 1]


def test_a_tar_is_extracted_without_them_too(tmp_path: Path) -> None:
    png = _picture("x.png")
    with tarfile.open(tmp_path / "data.tar", "w") as archive:
        for name in ["./cat/1.png", "./cat/._1.png", "./__MACOSX/cat/._1.png", "./.x/2.png"]:
            member = tarfile.TarInfo(name)
            member.size = len(png)
            archive.addfile(member, io.BytesIO(png))
    root = ensure_extracted(tmp_path)
    assert [p.relative_to(root).as_posix() for p in root.rglob("*.png")] == ["cat/1.png"]


def test_an_extraction_made_before_still_steps_into_its_one_folder(tmp_path: Path) -> None:
    done = tmp_path / "_extracted"
    (done / "__MACOSX" / "pets").mkdir(parents=True)
    (done / "pets" / "cat").mkdir(parents=True)
    (done / ".dagnam-complete").touch()
    assert ensure_extracted(tmp_path) == done / "pets"
    # And a lone class folder with a hidden file in it is still a class.
    lone = tmp_path / "lone"
    (lone / "_extracted" / "cat").mkdir(parents=True)
    (lone / "_extracted" / "cat" / ".DS_Store").touch()
    (lone / "_extracted" / ".dagnam-complete").touch()
    assert ensure_extracted(lone) == lone / "_extracted"


@pytest.mark.parametrize(
    ("members", "classes"),
    [
        (["bus/1.png", "car/1.png", "train/1.png"], ["bus", "car", "train"]),
        (["v/bus/1.png", "v/dev/1.png"], ["bus", "dev"]),
    ],
)
def test_a_folder_named_like_a_split_is_a_class(
    tmp_path: Path, members: list[str], classes: list[str]
) -> None:
    layout = discover_class_folders(ensure_extracted(_zip(tmp_path, members)))
    assert (layout.has_explicit_splits, layout.class_names) == (False, classes)


def test_a_lone_folder_of_tif_pictures_is_a_class(tmp_path: Path) -> None:
    root = ensure_extracted(_zip(tmp_path, ["scans/a.tif"]))
    assert discover_class_folders(root).class_names == ["scans"]


@pytest.mark.parametrize(
    ("split", "available", "expected"),
    [
        ("train", ["Test", "Train"], "Train"),
        ("val", ["TRAIN", "Validation"], "Validation"),
        ("test", ["Dev", "train"], "Dev"),
        ("val", ["Train"], "Train"),
        ("train", ["Train", "train"], "train"),
    ],
)
def test_a_split_folder_is_found_in_any_case(
    tmp_path: Path, split: str, available: list[str], expected: str
) -> None:
    assert resolve_split_dir(tmp_path, split, available) == tmp_path / expected


@pytest.mark.parametrize("load", LOADERS)
def test_a_class_has_one_number_in_every_split(tmp_path: Path, load: Labels) -> None:
    # ``Test`` holds only dogs: numbered on its own, a dog would be class 0 there and 1 in train.
    folder = _zip(tmp_path, ["Train/cat/1.png", "Train/dog/2.png", "Test/dog/3.png"])
    dataset = _dataset(folder)
    assert load(dataset, "train") == [0, 1]
    assert load(dataset, "test") == [1]


def test_an_audio_class_has_one_number_in_every_split(tmp_path: Path) -> None:
    root = tmp_path / "_extracted"
    for name in ("Train/no/1.wav", "Train/yes/2.wav", "Test/yes/3.wav"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).touch()
    (root / ".dagnam-complete").touch()
    samples, classes = collect_audio_samples(_dataset(tmp_path), "test", 0.1, 0.1, 42)
    assert ([label for _, label in samples], classes) == ([1], ["no", "yes"])


def test_the_audio_pytorch_loader_numbers_alike(tmp_path: Path) -> None:
    pytest.importorskip("torchaudio")
    soundfile = pytest.importorskip("soundfile")
    root = tmp_path / "_extracted"
    for name in ("train/no/1.wav", "train/yes/2.wav", "test/yes/3.wav"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        soundfile.write(root / name, np.zeros(1600, dtype=np.float32), 16000)
    (root / ".dagnam-complete").touch()
    from dagnam.data.loaders.audio.transforms import create_pytorch_loader

    loader = create_pytorch_loader(
        _dataset(tmp_path), split="test", batch_size=1, num_workers=0, return_waveform=True
    )
    assert [int(label[0]) for _, label in cast("Iterable[Any]", loader)] == [1]


def test_a_table_in_a_hidden_folder_is_not_the_table(tmp_path: Path) -> None:
    folder = _zip(tmp_path, ["pets/data.csv", "pets/.x/other.csv", ".old/data.csv"])
    assert root_table(folder) == folder / "_extracted" / "pets" / "data.csv"


# The platform counts these; a run that reads none of them has no sample on the paid machine.
@pytest.mark.parametrize("labels", [_pytorch_labels, _tensorflow_labels, _flax_labels])
@pytest.mark.parametrize("folder", ["", "train/"])
@pytest.mark.parametrize("suffix", ["gif", "webp", "bmp", "jpeg"])
def test_every_picture_type_the_platform_counts_is_read(
    tmp_path: Path,
    labels: Callable[[DagnamDataset, str], list[int]],
    folder: str,
    suffix: str,
) -> None:
    data = _zip(tmp_path, [f"{folder}cat/a.{suffix}", f"{folder}dog/b.{suffix}"])

    assert labels(_dataset(data), "train") == [0, 1]


def test_tensorflow_leaves_out_a_tiff_it_cannot_decode(tmp_path: Path) -> None:
    data = _zip(tmp_path, ["cat/a.png", "cat/b.tiff", "dog/c.png"])

    assert _tensorflow_labels(_dataset(data), "train") == [0, 1]


@pytest.mark.parametrize("labels", [_tensorflow_labels, _flax_labels])
def test_a_split_folder_with_no_picture_is_an_error(
    tmp_path: Path, labels: Callable[[DagnamDataset, str], list[int]]
) -> None:
    data = _zip(tmp_path, ["train/cat/a.png", "val/cat/notes.txt"])

    with pytest.raises(ValueError, match="No images"):
        labels(_dataset(data), "val")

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
from dagnam.data.loaders.archive import ensure_extracted, root_table, safe_extract_zip
from dagnam.data.loaders.audio.io import collect_audio_samples
from dagnam.data.loaders.media import (
    FolderLayout,
    discover_class_folders,
    resolve_split_dir,
    scan_split,
)
from dagnam.data.loaders.system.decoders.base import DecodeError

pytest.importorskip("torch")
pytest.importorskip("torchvision")
PIL = pytest.importorskip("PIL.Image")


def _picture(name: str) -> bytes:
    """A real picture of the type ``name`` says; decoders read the bytes, not the name."""
    out = io.BytesIO()
    suffix = Path(name).suffix[1:].upper()
    kind = "TIFF" if suffix == "TIF" else suffix
    PIL.new("RGB", (4, 4)).save(out, kind if kind in {"GIF", "WEBP", "TIFF"} else "PNG")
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
    # A folder of pictures is no class of sound, so it takes no number.
    (root / "train/covers").mkdir()
    (root / "train/covers/1.png").write_bytes(_picture("1.png"))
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
@pytest.mark.parametrize("suffix", ["gif", "webp", "bmp", "jpeg", "tif", "tiff"])
def test_every_picture_type_the_platform_counts_is_read(
    tmp_path: Path,
    labels: Callable[[DagnamDataset, str], list[int]],
    folder: str,
    suffix: str,
) -> None:
    data = _zip(tmp_path, [f"{folder}cat/a.{suffix}", f"{folder}dog/b.{suffix}"])

    assert labels(_dataset(data), "train") == [0, 1]


def test_tensorflow_reads_a_tiff_among_chosen_files(tmp_path: Path) -> None:
    # The data-plan path hands the loader its files, TIFF ones among them.
    pytest.importorskip("tensorflow")
    for name in ("a.tiff", "b.png"):
        (tmp_path / name).write_bytes(_picture(name))
    built = image_folder.create_tensorflow_dataset(
        _dataset(tmp_path),
        batch_size=1,
        shuffle=False,
        image_size=(4, 4),
        samples=[(tmp_path / "a.tiff", 1), (tmp_path / "b.png", 0)],
    )

    assert [int(label[0]) for _, label in cast("Iterable[Any]", built)] == [1, 0]


@pytest.mark.parametrize("suffix", ["png", "tif"])
def test_sixteen_bit_grey_is_scaled_and_not_clipped(tmp_path: Path, suffix: str) -> None:
    path = tmp_path / f"a.{suffix}"
    PIL.fromarray(np.full((4, 4), 0x4000, dtype=np.uint16)).save(path)

    with image_folder.open_rgb(path) as image:
        assert image.getpixel((0, 0)) == (0x40, 0x40, 0x40)


@pytest.mark.parametrize("kind", [np.int32, np.float32])
def test_a_thirty_two_bit_picture_is_refused_by_name(tmp_path: Path, kind: type) -> None:
    # Pillow's own conversion clips these to 0..255: a float picture from 0 to 1 turns black.
    PIL.fromarray(np.full((4, 4), 1, dtype=kind)).save(tmp_path / "deep.tif")

    with pytest.raises(DecodeError, match=r"deep\.tif: .*32-bit or floating-point"):
        image_folder.open_rgb(tmp_path / "deep.tif")


def test_a_class_folder_file_is_read_only_as_a_listed_format(tmp_path: Path) -> None:
    # A name says nothing about the bytes; Pillow would open any format it knows.
    PIL.new("RGB", (4, 4)).save(tmp_path / "a.png", "PPM")

    with pytest.raises(OSError, match="cannot identify image file"):
        image_folder.open_rgb(tmp_path / "a.png")


@pytest.mark.parametrize("load", LOADERS)
def test_a_tree_with_no_picture_is_an_error(tmp_path: Path, load: Labels) -> None:
    (tmp_path / "cat").mkdir()
    (tmp_path / "cat" / "notes.txt").touch()

    with pytest.raises(ValueError, match="No images"):
        load(_dataset(tmp_path), "train")


def test_the_tensorflow_decoder_takes_a_path_as_bytes(tmp_path: Path) -> None:
    # Called directly: TensorFlow runs it in its own threads, where coverage cannot follow.
    (tmp_path / "a.tif").write_bytes(_picture("a.tif"))

    assert image_folder._rgb_array(bytes(tmp_path / "a.tif")).shape == (4, 4, 3)


@pytest.mark.parametrize("load", LOADERS)
def test_a_folder_with_nothing_to_read_is_no_class(tmp_path: Path, load: Labels) -> None:
    folder = _zip(tmp_path, ["cat/1.png", "dog/2.png", "bird/", "__MACOSX/x/3.png"])
    with zipfile.ZipFile(folder / "data.zip", "a") as archive:
        archive.writestr("audit/readme.txt", b"notes")
    dataset = _dataset(folder)

    labels = [x for split in ("train", "val", "test") for x in load(dataset, split)]
    assert sorted(labels) == [0, 1]
    assert discover_class_folders(ensure_extracted(folder)).class_names == ["cat", "dog"]


@pytest.mark.parametrize("load", LOADERS)
def test_a_split_folder_with_nothing_to_read_is_no_split(tmp_path: Path, load: Labels) -> None:
    folder = _zip(tmp_path, ["train/cat/a.png", "train/dog/b.png"])
    with zipfile.ZipFile(folder / "data.zip", "a") as archive:
        archive.writestr("val/cat/notes.txt", b"notes")

    assert load(_dataset(folder), "val") == [0, 1]
    assert discover_class_folders(ensure_extracted(folder)).splits == ["train"]


def test_an_audio_folder_of_a_type_the_loaders_cannot_read_is_no_class(tmp_path: Path) -> None:
    for name in ("cat/1.wav", "dog/2.ogg", "bird/3.aac", "ant/4.png"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()

    samples, classes = collect_audio_samples(_dataset(tmp_path), "train", 0.0, 0.0, 42)

    assert classes == ["cat", "dog"]
    assert sorted((path.name, label) for path, label in samples) == [("1.wav", 0), ("2.ogg", 1)]


def test_pictures_below_a_class_folder_are_not_read(tmp_path: Path) -> None:
    folder = _zip(tmp_path, ["cat/1.png", "dog/2.png", "dog/more/3.png"])
    dataset = _dataset(folder)

    labels = [x for split in ("train", "val", "test") for x in _pytorch_labels(dataset, split)]

    assert sorted(labels) == [0, 1]


def test_split_folders_that_differ_in_case_are_one_split(tmp_path: Path) -> None:
    # A case-insensitive disk holds one of the two, so the folders are stood in for.
    layout = FolderLayout(True, ["cat", "dog"], ["Train", "train", "val"], tmp_path)
    found = {
        "Train": ([(tmp_path / "Train" / "1", 0)], ["cat"]),
        "train": ([(tmp_path / "train" / "2", 0)], ["dog"]),
    }

    samples = scan_split(tmp_path, "train", layout, lambda folder: found[folder.name])

    assert [(path.name, label) for path, label in samples] == [("1", 0), ("2", 1)]


def _unflagged(zipped: Path) -> None:
    """Clear the UTF-8 flag of every header, as macOS "Compress" writes the names."""
    data = bytearray(zipped.read_bytes())
    for signature, offset in ((b"PK\x03\x04", 7), (b"PK\x01\x02", 9)):
        at = data.find(signature)
        while at >= 0:
            data[at + offset] &= ~0x08
            at = data.find(signature, at + 4)
    zipped.write_bytes(data)


def test_names_in_utf8_without_the_flag_are_read_as_utf8(tmp_path: Path) -> None:
    folder = _zip(tmp_path, ["caf\u00e9/1.png", "th\u00e9/2.png"])
    _unflagged(folder / "data.zip")

    root = ensure_extracted(folder)

    assert discover_class_folders(root).class_names == ["caf\u00e9", "th\u00e9"]


def test_flagged_names_are_read_as_they_are(tmp_path: Path) -> None:
    root = ensure_extracted(_zip(tmp_path, ["caf\u00e9/1.png", "dog/2.png"]))

    assert discover_class_folders(root).class_names == ["caf\u00e9", "dog"]


def test_names_that_are_no_utf8_keep_the_cp437_reading(tmp_path: Path) -> None:
    folder = _zip(tmp_path, ["cafQ/1.png", "dog/2.png"])
    zipped = folder / "data.zip"
    # 0x82 is ``\u00e9`` in cp437 and no UTF-8 on its own.
    zipped.write_bytes(zipped.read_bytes().replace(b"cafQ", b"caf\x82"))

    root = ensure_extracted(folder)

    assert discover_class_folders(root).class_names == ["caf\u00e9", "dog"]


def test_adding_to_a_folder_reads_the_names_alike(tmp_path: Path) -> None:
    folder = _zip(tmp_path / "in", ["caf\u00e9/1.png"])
    _unflagged(folder / "data.zip")

    with zipfile.ZipFile(folder / "data.zip") as archive:
        safe_extract_zip(archive, tmp_path / "out")

    assert [p.name for p in (tmp_path / "out").iterdir()] == ["caf\u00e9"]

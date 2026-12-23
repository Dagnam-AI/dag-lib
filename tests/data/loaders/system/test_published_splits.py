"""Built-in datasets serve their own published parts, and never training rows as test rows."""

from __future__ import annotations

from pathlib import Path
import tarfile
from typing import cast
import wave

import numpy as np
import pytest
from tests.typing_helpers import PytestMonkeyPatch

from dagnam._types import JsonObject, NativeSplit
from dagnam.data.dataset import DagnamDataset
from dagnam.data.loaders.system import load_system_dataset
from dagnam.data.loaders.system.decoders import get_decoder
from dagnam.data.loaders.system.decoders.base import DecodeError, SplitNotDeclaredError


def _wav(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(np.full(4, value, dtype=np.int16).tobytes())


def _tar(staging: Path, tarball: Path) -> None:
    with tarfile.open(tarball, "w:gz") as archive:
        for item in sorted(staging.iterdir()):
            archive.add(item, arcname=item.name)


def _speech(tmp_path: Path, lists: dict[str, str]) -> Path:
    staging = tmp_path / "staging"
    for number, name in enumerate(("no/a", "no/b", "yes/c", "yes/d")):
        _wav(staging / f"{name}.wav", number)
    for filename, text in lists.items():
        (staging / filename).write_text(text, encoding="utf-8")
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    _tar(staging, artifact / "speech.tar.gz")
    return artifact


_AUDIO: dict[str, object] = {
    "audio": {
        "ext": [".wav"],
        "split_lists": {"test": "testing_list.txt", "val": "validation_list.txt"},
    }
}


def _paths(artifact: Path, layout: dict[str, object], split: str) -> list[str]:
    column = get_decoder("audio_folder").decode(artifact, layout, split).column("audio")
    paths = column._paths  # pyright: ignore[reportPrivateUsage]
    assert paths is not None
    return [f"{path.parent.name}/{path.name}" for path in paths]


def test_published_lists_divide_the_files(tmp_path: Path) -> None:
    artifact = _speech(
        tmp_path, {"testing_list.txt": "no/b.wav\n", "validation_list.txt": "yes/c.wav\n"}
    )

    assert _paths(artifact, _AUDIO, "train") == ["no/a.wav", "yes/d.wav"]
    assert _paths(artifact, _AUDIO, "val") == ["yes/c.wav"]
    assert _paths(artifact, _AUDIO, "test") == ["no/b.wav"]
    labels = get_decoder("audio_folder").decode(artifact, _AUDIO, "test").column("label")
    assert int(labels[0]) == 0


@pytest.mark.parametrize(
    ("lists", "message"),
    [
        ({"validation_list.txt": "yes/c.wav\n"}, "testing_list.txt"),
        ({"testing_list.txt": "no/b.wav\n", "validation_list.txt": "no/b.wav\n"}, "share"),
        ({"testing_list.txt": "gone.wav\n", "validation_list.txt": "yes/c.wav\n"}, "no file"),
    ],
)
def test_lists_that_cannot_give_the_split_are_refused(
    tmp_path: Path, lists: dict[str, str], message: str
) -> None:
    with pytest.raises(DecodeError, match=message):
        get_decoder("audio_folder").decode(_speech(tmp_path, lists), _AUDIO, "test")


def test_split_lists_must_be_an_object(tmp_path: Path) -> None:
    layout: dict[str, object] = {"audio": {"ext": [".wav"], "split_lists": ["testing_list.txt"]}}
    with pytest.raises(DecodeError, match="split_lists"):
        get_decoder("audio_folder").decode(_speech(tmp_path, {}), layout, "train")


def test_a_listed_training_part_names_samples_without_their_extension(tmp_path: Path) -> None:
    for name in ("cat_1", "cat_2", "cat_3"):
        for folder, suffix in (("images", ".jpg"), ("masks", ".png")):
            (tmp_path / folder).mkdir(exist_ok=True)
            (tmp_path / folder / f"{name}{suffix}").write_bytes(b"")
    (tmp_path / "trainval.txt").write_text("cat_1 1 1 1\n# note\n\n", encoding="utf-8")
    (tmp_path / "test.txt").write_text("cat_2 1 1 1\n", encoding="utf-8")
    layout: dict[str, object] = {
        "image": {
            "dir": "images",
            "ext": [".jpg"],
            "split_lists": {"train": "trainval.txt", "test": "test.txt"},
        },
        "mask": {"dir": "masks", "ext": [".png"]},
    }
    decoder = get_decoder("image_mask_folder")

    for split, stem in (("train", "cat_1"), ("test", "cat_2")):
        paths = decoder.decode(tmp_path, layout, split).column("image")._paths  # pyright: ignore[reportPrivateUsage]
        assert paths is not None
        assert [path.stem for path in paths] == [stem]
    with pytest.raises(SplitNotDeclaredError):
        decoder.decode(tmp_path, layout, "val")


@pytest.mark.parametrize(
    ("format_name", "layout"),
    [
        ("image_folder", {"image": {"dir": ".", "ext": [".jpg"]}}),
        ("image_mask_folder", {"image": {"dir": "images", "ext": [".jpg"]}, "mask": {"dir": "m"}}),
        ("audio_folder", {"audio": {"ext": [".wav"]}}),
        ("text", {"text": {"file": "train.txt"}}),
        ("array", {"image": {"key": "x"}}),
    ],
)
def test_a_layout_without_a_test_part_has_no_test_rows(
    tmp_path: Path, format_name: str, layout: dict[str, object]
) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "a.jpg").write_bytes(b"")
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "a.png").write_bytes(b"")
    _wav(tmp_path / "yes" / "a.wav", 1)
    (tmp_path / "train.txt").write_text("a b", encoding="utf-8")
    np.savez(tmp_path / "d.npz", x=np.zeros(2))
    if "mask" in layout:
        layout = {**layout, "mask": {"dir": "m", "ext": [".png"]}}

    with pytest.raises(SplitNotDeclaredError):
        get_decoder(format_name).decode(tmp_path, layout, "test")


def test_an_array_column_without_a_test_key_is_refused(tmp_path: Path) -> None:
    np.savez(tmp_path / "d.npz", x=np.zeros(2), y=np.zeros(2), x_test=np.zeros(1))
    layout: dict[str, object] = {"image": {"key": "x", "test_key": "x_test"}, "label": {"key": "y"}}
    with pytest.raises(DecodeError, match="missing"):
        get_decoder("array").decode(tmp_path, layout, "test")


_CORPUS: dict[str, object] = {
    "text": {
        "file": "wiki.train.tokens",
        "split_files": {"test": "wiki.test.tokens", "val": "wiki.valid.tokens"},
    }
}


def _corpus(tmp_path: Path, *, with_test: bool = True) -> Path:
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "wiki.train.tokens").write_text("a a a b b c\n", encoding="utf-8")
    (staging / "wiki.valid.tokens").write_text("v\n", encoding="utf-8")
    if with_test:
        (staging / "wiki.test.tokens").write_text("c z a b\n", encoding="utf-8")
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    _tar(staging, artifact / "wikitext.tar.gz")
    return artifact


def test_each_part_of_a_corpus_is_its_own_file(tmp_path: Path) -> None:
    artifact = _corpus(tmp_path)
    decoder = get_decoder("text")

    lines = {
        split: str(decoder.decode(artifact, _CORPUS, split).column("text")[0])
        for split in ("train", "val", "test")
    }

    assert lines == {"train": "a a a b b c", "val": "v", "test": "c z a b"}


def test_next_token_numbers_every_part_by_the_training_vocabulary(tmp_path: Path) -> None:
    spec = cast("dict[str, object]", _CORPUS["text"])
    layout: dict[str, object] = {
        "text": {**spec, "self_supervised": "next_token", "sequence_length": 3}
    }

    store = get_decoder("text").decode(_corpus(tmp_path), layout, "test")

    # Training counts: a=1, b=2, c=3; "z" is unknown (0).
    assert list(store.column("text")[0]) == [3, 0, 1]
    assert list(store.column("target")[0]) == [0, 1, 2]


def test_a_corpus_file_the_archive_does_not_hold_is_refused(tmp_path: Path) -> None:
    with pytest.raises(DecodeError, match=r"wiki\.test\.tokens"):
        get_decoder("text").decode(_corpus(tmp_path, with_test=False), _CORPUS, "test")


def _array(tmp_path: Path, monkeypatch: PytestMonkeyPatch, parts: tuple[str, ...]) -> DagnamDataset:
    """A built-in array dataset of 4 training rows (label 0) and 2 per other part."""
    values = {"train": np.zeros(4), "val": np.ones(2), "test": np.full(2, 2)}
    arrays: dict[str, np.ndarray] = {}
    spec: dict[str, str] = {"key": "x"}
    target: dict[str, str] = {"key": "y"}
    for part in ("train", *parts):
        name = "" if part == "train" else f"_{part}"
        arrays[f"x{name}"] = values[part].reshape(-1, 1).astype(np.float32)
        arrays[f"y{name}"] = values[part].astype(np.int64)
        if name:
            spec[f"{part}_key"] = f"x{name}"
            target[f"{part}_key"] = f"y{name}"
    np.savez(tmp_path / "d.npz", **arrays)
    meta: JsonObject = {
        "id": "a",
        "name": "Built In",
        "format": "array",
        "dataset_type": "tabular",
        "source_type": "system",
        "num_samples": 4,
        "num_classes": 3,
        "layout": cast("JsonObject", {"x": spec, "y": target}),
        "columns": [{"name": "x"}, {"name": "y"}],
    }
    monkeypatch.setattr("dagnam.data.loaders.system.dispatch._artifact_dir", lambda _meta: tmp_path)
    binding: dict[str, object] = {"input_column": "x", "target_column": "y"}
    return load_system_dataset(meta, binding=binding)


def _labels(dataset: DagnamDataset, split: str, framework: str) -> list[int]:
    if framework == "torch":
        loader = dataset.to_pytorch_loader(
            split=split, batch_size=1, num_workers=0, shuffle=False, val_ratio=0.5
        )
        batches = list(loader)
        labels = [cast("tuple[object, ...]", batch)[1] for batch in batches]
    elif framework == "tensorflow":
        ds = dataset.to_tensorflow_dataset(split=split, shuffle=False, val_ratio=0.5)
        labels = [y for _, y in cast("list[tuple[object, object]]", list(ds))]
    else:
        stream = dataset.to_flax_dataset(split=split, shuffle=False, val_ratio=0.5)
        labels = [batch.labels for batch in stream]
    return sorted(int(v) for batch in labels for v in np.asarray(batch))


_FRAMEWORKS = ["torch", "tensorflow", "flax"]


@pytest.mark.parametrize("framework", _FRAMEWORKS)
def test_published_parts_reach_every_framework(
    tmp_path: Path, monkeypatch: PytestMonkeyPatch, framework: str
) -> None:
    dataset = _array(tmp_path, monkeypatch, ("val", "test"))

    assert _labels(dataset, "train", framework) == [0, 0, 0, 0]
    assert _labels(dataset, "val", framework) == [1, 1]
    assert _labels(dataset, "test", framework) == [2, 2]
    assert len(list(dataset.iter_samples("val"))) == 2


@pytest.mark.parametrize("framework", _FRAMEWORKS)
def test_without_a_test_part_the_test_split_is_an_error(
    tmp_path: Path, monkeypatch: PytestMonkeyPatch, framework: str
) -> None:
    dataset = _array(tmp_path, monkeypatch, ())

    with pytest.raises(ValueError, match="no test split"):
        _labels(dataset, "test", framework)
    with pytest.raises(ValueError, match="Unknown split"):
        _labels(dataset, "validation", framework)
    # Validation is cut out of the training rows, which then lose those rows.
    assert _labels(dataset, "val", framework) == [0, 0]
    assert _labels(dataset, "train", framework) == [0, 0]


def test_raw_iteration_never_stands_training_rows_in(
    tmp_path: Path, monkeypatch: PytestMonkeyPatch
) -> None:
    dataset = _array(tmp_path, monkeypatch, ())

    for split, message in (("test", "no test split"), ("val", "no val split")):
        with pytest.raises(ValueError, match=message):
            list(dataset.iter_samples(split))
    assert len(list(dataset.iter_samples("train"))) == 4


def test_array_tuple_splits_without_a_test_part_still_train(tmp_path: Path) -> None:
    ds = DagnamDataset(
        {
            "id": "t",
            "name": "Tuples",
            "format": "native",
            "dataset_type": "text",
            "num_samples": 4,
            "num_classes": 2,
        },
        tmp_path,
        _native_train=cast("NativeSplit", (np.zeros((4, 3), np.int64), np.zeros(4, np.int64))),
    )

    for framework in ("tensorflow", "flax"):
        assert _labels(ds, "train", framework) == [0, 0]

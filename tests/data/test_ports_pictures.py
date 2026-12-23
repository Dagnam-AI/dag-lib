"""A picture column as one of several named inputs of a table row."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any
import zipfile

import numpy as np
from PIL import Image
import pytest
from tests.data._plan_helpers import (
    PETS_SCHEMA,
    A,
    B,
    plan,
    port_source,
    write_pets,
    write_sidecar,
)

from dagnam import DataPlanError, load_sources
from dagnam.data.assign import part, unit
from dagnam.data.load import load_dataset
from dagnam.data.loaders.system.decoders.base import DecodeError

SHARES = {"train": 0.8, "val": 0.1, "test": 0.1}
PHOTO: dict[str, object] = {
    "column": "image",
    "transform": {"kind": "image_resize", "params": {"size": [8, 5]}},
}
PRICE: dict[str, object] = {
    "columns": ["price"],
    "transform": {"kind": "identity", "params": {}},
}
BOTH = {"photo": PHOTO, "numbers": PRICE}


def _train(dataset_id: str, count: int) -> list[int]:
    return [i for i in range(count) if part(unit(42, dataset_id, str(i)), SHARES) == "train"]


def _loader(*sources: dict[str, object]) -> Any:
    return load_sources(plan(*sources)).to_pytorch_loader(
        split="train", batch_size=4, num_workers=0, shuffle=False
    )


def test_a_row_gives_its_picture_and_its_numbers(server_mode: Path) -> None:
    write_pets(server_mode, A, 100)
    loader = _loader(port_source(0, A, inputs=BOTH))
    wanted = _train(A, 100)
    assert len(loader.dataset) == len(wanted)
    for at, i in enumerate(wanted):
        inputs, target = loader.dataset[at]
        assert list(inputs) == ["photo", "numbers"]
        assert tuple(inputs["photo"].shape) == (3, 8, 5)
        assert str(inputs["photo"].dtype) == "torch.float32"
        assert float(inputs["photo"][0, 0, 0]) == pytest.approx(i / 255.0)
        assert inputs["numbers"].tolist() == [float(i)]
        assert int(target) == i % 2
    batch, _ = next(iter(loader))
    assert tuple(batch["photo"].shape) == (4, 3, 8, 5)
    assert tuple(batch["numbers"].shape) == (4, 1)


def test_two_such_tables_pool(server_mode: Path) -> None:
    write_pets(server_mode, A, 60)
    write_pets(server_mode, B, 40)
    loader = _loader(port_source(0, A, inputs=BOTH), port_source(1, B, inputs=BOTH))
    rows = [loader.dataset[at] for at in range(len(loader.dataset))]
    # The first source's rows come first; each picture is still the one of its own row.
    wanted = _train(A, 60) + _train(B, 40)
    assert [round(float(inputs["photo"][0, 0, 0]) * 255) for inputs, _ in rows] == wanted
    assert [inputs["numbers"].tolist() for inputs, _ in rows] == [[float(i)] for i in wanted]


def test_a_picture_the_archive_does_not_hold_is_refused_at_load(server_mode: Path) -> None:
    write_pets(server_mode, A, 20, missing=3)
    # Picture 3 is the fourth row: rows are counted from 1.
    with pytest.raises(DataPlanError, match="Source 0: Row 4 of column 'image' names a picture"):
        load_sources(plan(port_source(0, A, inputs=BOTH)))


def test_a_damaged_picture_names_its_row_when_it_is_asked_for(server_mode: Path) -> None:
    write_pets(server_mode, A, 20)
    loader = _loader(port_source(0, A, inputs=BOTH))
    # Loading checked that every picture is there. Damage them all after it: nothing was decoded yet.
    # In server mode they are extracted beside the links to the files, not beside the files.
    pictures = list(load_dataset(A).data_dir.rglob("*.png"))
    assert len(pictures) == 20
    for picture in pictures:
        picture.write_bytes(b"not a picture")
    first = _train(A, 20)[0]
    with pytest.raises(DecodeError, match=f"Row {first + 1} of column 'image': The file is not"):
        loader.dataset[0]


def test_a_long_path_does_not_widen_every_row(server_mode: Path) -> None:
    write_pets(server_mode, A, 20)
    pool: Any = load_sources(plan(port_source(0, A, inputs=BOTH)))
    # One object per row, whatever the length of a path: a text array would be as wide as the longest.
    named, _ = pool._sources[0].named
    assert named["photo"].dtype.kind == "O"
    assert named["photo"].shape == (20,)


def test_a_picture_input_needs_its_archive(server_mode: Path) -> None:
    root = server_mode / A
    root.mkdir(parents=True)
    (root / "data.csv").write_text("image,price,label\na.png,1.0,cat\nb.png,2.0,dog\n", "utf-8")
    write_sidecar(server_mode, A, root, ["data.csv"], feature_schema=PETS_SCHEMA)
    with pytest.raises(DataPlanError, match="input 'photo' takes pictures, which need the table"):
        load_sources(plan(port_source(0, A, inputs=BOTH)))


@pytest.mark.parametrize(("split", "workers"), [("train", 0), ("val", 0), ("val", 1)])
def test_a_row_stays_together_in_every_batch(server_mode: Path, split: str, workers: int) -> None:
    write_pets(server_mode, A, 100)
    pool = load_sources(plan(port_source(0, A, inputs=BOTH)))
    rows = [i for i in range(100) if part(unit(42, A, str(i)), SHARES) == split]
    # One row is left over: ``val`` gives it as a short last batch, ``train`` drops it.
    loader: Any = pool.to_pytorch_loader(
        split=split, batch_size=len(rows) - 1, num_workers=workers, shuffle=True
    )
    seen: list[int] = []
    for batch, targets in loader:
        for photo, price, target in zip(batch["photo"], batch["numbers"], targets, strict=True):
            i = round(float(photo[0, 0, 0]) * 255)
            assert (price.tolist(), int(target)) == ([float(i)], i % 2)
            seen.append(i)
    assert len(set(seen)) == len(seen) == len(rows) - (split == "train")


def test_a_picture_column_cannot_be_the_target(server_mode: Path) -> None:
    # Its paths would be numbered as if each were a class.
    schema = {"columns": [{"name": "image", "type": "image"}, {"name": "label", "type": "image"}]}
    write_pets(server_mode, A, 20, feature_schema=schema)
    with pytest.raises(DataPlanError, match="picture column 'label' cannot be the target"):
        load_sources(plan(port_source(0, A, inputs=BOTH, label_map={})))


def _mirror(image: Any) -> Any:
    """A transform of a PIL image: the picture's height and width, then its first pixel."""
    return np.array([image.height, image.width, image.getpixel((0, 0))[0]])


def _write_pairs(meta_dir: Path, dataset_id: str, count: int) -> None:
    """Two picture columns: row ``i`` has the colours ``(i, 0, 0)`` left and ``(i + 100, 0, 0)`` right."""
    root = meta_dir / dataset_id
    root.mkdir(parents=True)
    lines = ["left,right,price,label"]
    with zipfile.ZipFile(root / "pairs.zip", "w") as zf:
        for i in range(count):
            lines.append(f"l{i}.png,r{i}.png,{float(i)},{'cat' if i % 2 == 0 else 'dog'}")
            for name, red in ((f"l{i}.png", i), (f"r{i}.png", i + 100)):
                pixels = io.BytesIO()
                Image.new("RGB", (6, 4), (red, 0, 0)).save(pixels, format="PNG")
                zf.writestr(name, pixels.getvalue())
        zf.writestr("data.csv", "\n".join(lines) + "\n")
    write_sidecar(meta_dir, dataset_id, root, ["pairs.zip"])


@pytest.mark.parametrize("pooled", [False, True])
def test_a_transform_runs_over_every_picture_input_and_nothing_else(
    server_mode: Path, pooled: bool
) -> None:
    _write_pairs(server_mode, A, 60)
    _write_pairs(server_mode, B, 40)
    inputs = {
        "left": {**PHOTO, "column": "left"},
        "right": {**PHOTO, "column": "right"},
        "numbers": PRICE,
    }
    entries = [port_source(0, A, inputs=inputs), port_source(1, B, inputs=inputs)]
    wanted = _train(A, 60) + (_train(B, 40) if pooled else [])
    pool: Any = load_sources(plan(*entries[: 1 + pooled]))

    loader: Any = pool.to_pytorch_loader(
        split="train", batch_size=4, num_workers=0, shuffle=False, transform=_mirror
    )

    for at, i in enumerate(wanted):
        row, _ = loader.dataset[at]
        # Already resized as the plan says; what the transform returns is the sample.
        assert (row["left"].tolist(), row["right"].tolist()) == ([8, 5, i], [8, 5, i + 100])
        assert row["numbers"].tolist() == [float(i)]
    # Another loader of the same pool, without one, is as it was.
    plain = pool.to_pytorch_loader(split="train", batch_size=4, num_workers=0, shuffle=False)
    assert tuple(plain.dataset[0][0]["left"].shape) == (3, 8, 5)

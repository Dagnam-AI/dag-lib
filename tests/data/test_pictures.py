"""``dagnam.load_sources`` over a table whose input column names pictures in the same ZIP."""

from __future__ import annotations

import io
from pathlib import Path
import pickle
from typing import Any
import zipfile

import numpy as np
from PIL import Image
import pytest
from tests.data._plan_helpers import (
    PETS_SCHEMA,
    A,
    B,
    numbered,
    plan,
    source,
    write_csv,
    write_pets,
    write_sidecar,
)

from dagnam import DataPlanError, load_sources
from dagnam.data.assign import part, unit
from dagnam.data.load import load_dataset
from dagnam.data.loaders.system.decoders.base import DecodeError

SHARES = {"train": 0.8, "val": 0.1, "test": 0.1}
RESIZE = {"kind": "image_resize", "params": {"size": [8, 8]}}


def _pets(position: int, dataset_id: str, **changes: Any) -> dict[str, object]:
    fields: dict[str, Any] = {"input_column": "image", "input_transform": RESIZE, **changes}
    return source(position, dataset_id, **fields)


def _expected(dataset_id: str, count: int, wanted: str) -> list[int]:
    return [i for i in range(count) if part(unit(42, dataset_id, str(i)), SHARES) == wanted]


def _rows(pool: Any, split: str) -> list[tuple[Any, Any]]:
    loader: Any = pool.to_pytorch_loader(split=split, batch_size=4, num_workers=0, shuffle=False)
    return [loader.dataset[i] for i in range(len(loader.dataset))]


def test_a_picture_column_loads_as_resized_pictures(server_mode: Path) -> None:
    write_pets(server_mode, A, 100)
    pool = load_sources(plan(_pets(0, A)))
    for split in ("train", "val", "test"):
        rows = _rows(pool, split)
        wanted = _expected(A, 100, split)
        assert len(rows) == len(wanted)
        for (x, y), i in zip(rows, wanted, strict=True):
            # Channels first for PyTorch, scaled to 0..1; picture ``i`` is the colour ``(i, 0, 0)``.
            assert tuple(x.shape) == (3, 8, 8)
            assert float(x[0, 0, 0]) == pytest.approx(i / 255.0)
            assert float(x[1, 0, 0]) == 0.0
            assert int(y) == i % 2


@pytest.mark.parametrize("workers", [0, 1])
def test_a_batch_stacks_the_pictures(server_mode: Path, workers: int) -> None:
    write_pets(server_mode, A, 100)
    loader: Any = load_sources(plan(_pets(0, A))).to_pytorch_loader(
        split="train", batch_size=4, num_workers=workers, shuffle=False
    )
    x, y = next(iter(loader))
    assert tuple(x.shape) == (4, 3, 8, 8)
    assert len(y) == 4


def test_two_such_sources_pool(server_mode: Path) -> None:
    write_pets(server_mode, A, 60)
    write_pets(server_mode, B, 40)
    pool = load_sources(plan(_pets(0, A), _pets(1, B)))
    assert len(_rows(pool, "train")) == len(_expected(A, 60, "train")) + len(
        _expected(B, 40, "train")
    )


def test_a_picture_the_archive_does_not_hold_is_refused_at_load(server_mode: Path) -> None:
    write_pets(server_mode, A, 20, missing=7)
    # Picture 7 is the eighth row: rows are counted from 1, as the platform counts them.
    with pytest.raises(DataPlanError, match="Source 0: Row 8 of column 'image' names a picture"):
        load_sources(plan(_pets(0, A)))


def test_a_damaged_picture_names_its_row_when_it_is_asked_for(server_mode: Path) -> None:
    write_pets(server_mode, A, 20)
    pool = load_sources(plan(_pets(0, A)))
    loader: Any = pool.to_pytorch_loader(split="train", batch_size=4, num_workers=0, shuffle=False)
    # Loading checked that every picture is there. Damage them all after it: nothing was decoded yet.
    # In server mode they are extracted beside the links to the files, not beside the files.
    pictures = list(load_dataset(A).data_dir.rglob("*.png"))
    assert len(pictures) == 20
    for picture in pictures:
        picture.write_bytes(b"not a picture")
    first = _expected(A, 20, "train")[0]
    with pytest.raises(DecodeError, match=f"Row {first + 1} of column 'image': The file is not"):
        loader.dataset[0]


@pytest.mark.parametrize(
    "transform",
    [
        {"kind": "identity", "params": {}},
        {"kind": "image_resize", "params": {}},
        {"kind": "image_resize", "params": {"size": None}},
        {"kind": "image_resize"},
    ],
)
def test_a_picture_column_needs_a_size(server_mode: Path, transform: dict[str, object]) -> None:
    write_pets(server_mode, A, 20)
    with pytest.raises(DataPlanError, match="needs an image_resize transform with a size"):
        load_sources(plan(_pets(0, A, input_transform=transform)))


@pytest.mark.parametrize("beside", [None, "pictures.zip"])
def test_a_picture_column_needs_its_archive(server_mode: Path, beside: str | None) -> None:
    root = server_mode / A
    root.mkdir(parents=True)
    (root / "data.csv").write_text("image,price,label\na.png,1.0,cat\nb.png,2.0,dog\n", "utf-8")
    files = ["data.csv"]
    if beside is not None:
        # A ZIP with no table of its own beside a plain table is not this form either.
        with zipfile.ZipFile(root / beside, "w") as zf:
            zf.writestr("a.png", "x")
        files.append(beside)
    write_sidecar(server_mode, A, root, files, feature_schema=PETS_SCHEMA)
    with pytest.raises(DataPlanError, match="the table and its pictures in one ZIP"):
        load_sources(plan(_pets(0, A)))


def test_the_picture_column_cannot_be_the_target(server_mode: Path) -> None:
    write_pets(server_mode, A, 20)
    with pytest.raises(DataPlanError, match="picture column 'image' cannot be the target"):
        load_sources(plan(_pets(0, A, target_column="image")))


def test_another_picture_column_cannot_be_the_target(server_mode: Path) -> None:
    # Its paths would be numbered as if each were a class.
    schema = {"columns": [{"name": "image", "type": "image"}, {"name": "label", "type": "image"}]}
    write_pets(server_mode, A, 20, feature_schema=schema)
    with pytest.raises(DataPlanError, match="picture column 'label' cannot be the target"):
        load_sources(plan(_pets(0, A)))


def test_a_schema_that_names_a_column_the_table_lacks_is_refused(server_mode: Path) -> None:
    schema = {"columns": [{"name": "photo", "type": "image"}]}
    write_pets(server_mode, A, 20, feature_schema=schema)
    with pytest.raises(DataPlanError, match="the table has no column 'photo'"):
        load_sources(plan(_pets(0, A, input_column="photo")))


@pytest.mark.parametrize(
    "schema",
    [
        None,
        {"columns": "odd"},
        {"columns": ["odd"]},
        {"columns": [{"name": "x"}]},
        {"columns": [{"name": "x", "type": "numeric"}]},
        {"columns": [{"name": "label", "type": "image"}]},
    ],
)
def test_a_table_with_no_picture_column_loads_as_before(server_mode: Path, schema: object) -> None:
    meta: dict[str, Any] = {} if schema is None else {"feature_schema": schema}
    write_csv(server_mode, A, numbered(100), **meta)
    pool = load_sources(plan(source(0, A)))
    loader: Any = pool.to_pytorch_loader(split="train", batch_size=4, num_workers=0, shuffle=False)
    assert len(loader.dataset) == len(_expected(A, 100, "train"))
    x, _ = loader.dataset[0]
    assert tuple(x.shape) == (1,)


def test_an_unbound_table_never_reads_pictures(server_mode: Path) -> None:
    # No bound input column: the features are the table's number columns, whatever the schema types.
    write_pets(server_mode, A, 100)
    pool = load_sources(plan(source(0, A, input_column=None)))
    loader: Any = pool.to_pytorch_loader(split="train", batch_size=4, num_workers=0, shuffle=False)
    x, _ = loader.dataset[0]
    assert tuple(x.shape) == (1,)


def test_pooled_picture_tables_must_resize_alike(server_mode: Path) -> None:
    write_pets(server_mode, A, 20)
    write_pets(server_mode, B, 20)
    other = {"kind": "image_resize", "params": {"size": [8, 9]}}
    # A batch of both would fail to stack: refused at load, before anything is trained.
    with pytest.raises(DataPlanError, match="input 'input' must have the same transform"):
        load_sources(plan(_pets(0, A), _pets(1, B, input_transform=other)))


def test_a_picture_is_the_same_through_a_table_and_a_class_folder(server_mode: Path) -> None:
    pytest.importorskip("torchvision")
    # Noise, wider than high, resized higher than wide: a swapped side, another filter or a
    # mirrored picture would show.
    pixels = np.random.default_rng(0).integers(0, 256, (4, 6, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    table = server_mode / A
    table.mkdir(parents=True)
    with zipfile.ZipFile(table / "pets.zip", "w") as zf:
        zf.writestr("cat.png", buffer.getvalue())
        zf.writestr("data.csv", "image,label\ncat.png,cat\n")
    write_sidecar(server_mode, A, table, ["pets.zip"], feature_schema=PETS_SCHEMA)
    folder = server_mode / B
    (folder / "cat").mkdir(parents=True)
    (folder / "cat" / "0.png").write_bytes(buffer.getvalue())
    write_sidecar(
        server_mode, B, folder, ["cat/0.png"], format="image_folder", dataset_type="image"
    )
    train = {"method": "random", "shares": {"train": 1}}
    size = {"kind": "image_resize", "params": {"size": [8, 5]}}
    found: list[Any] = []
    for entry in (_pets(0, A, split=train, input_transform=size), source(0, B, split=train)):
        loader: Any = load_sources(plan(entry)).to_pytorch_loader(
            split="train", batch_size=1, num_workers=0, shuffle=False, image_size=(8, 5)
        )
        x, _ = loader.dataset[0]
        found.append(np.asarray(x))
    assert found[0].shape == (3, 8, 5)
    np.testing.assert_allclose(found[0], found[1], atol=1e-6)


def test_a_table_picture_keeps_height_and_width(server_mode: Path) -> None:
    pixels = np.zeros((2, 12, 3), np.uint8)
    pixels[0] = 255  # the top row white, the bottom row black
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    table = server_mode / A
    table.mkdir(parents=True)
    with zipfile.ZipFile(table / "pets.zip", "w") as zf:
        zf.writestr("cat.png", buffer.getvalue())
        zf.writestr("data.csv", "image,label\ncat.png,cat\n")
    write_sidecar(server_mode, A, table, ["pets.zip"], feature_schema=PETS_SCHEMA)
    size = {"kind": "image_resize", "params": {"size": [2, 6]}}
    entry = _pets(0, A, split={"method": "random", "shares": {"train": 1}}, input_transform=size)

    ((x, _),) = _rows(load_sources(plan(entry)), "train")

    seen = np.asarray(x)
    assert seen.shape == (3, 2, 6)
    np.testing.assert_allclose(seen[:, 0], 1.0)
    np.testing.assert_allclose(seen[:, 1], 0.0)


@pytest.mark.parametrize("size", [8, [8], [8, 0], [8, 6.5]])
def test_a_size_that_is_not_two_whole_numbers_is_refused_at_load(
    server_mode: Path, size: object
) -> None:
    write_pets(server_mode, A, 20)
    transform = {"kind": "image_resize", "params": {"size": size}}
    with pytest.raises(DataPlanError, match="Data plan: input size"):
        load_sources(plan(_pets(0, A, input_transform=transform)))


def test_pooled_picture_tables_must_give_the_same_kind_of_target(server_mode: Path) -> None:
    write_pets(server_mode, A, 20)
    write_pets(server_mode, B, 20)
    number = _pets(1, B, target_column="price", target_kind="numeric", label_map={})
    with pytest.raises(DataPlanError, match="targets of the same shape"):
        load_sources(plan(_pets(0, A), number))


@pytest.mark.parametrize("column", ["image", None])
def test_a_picture_binding_with_no_picture_column_is_a_plan_error(
    server_mode: Path, column: str | None
) -> None:
    # A table of file names that the platform never typed as pictures.
    write_pets(server_mode, A, 20, feature_schema={"columns": []})
    with pytest.raises(DataPlanError, match="no picture column there"):
        load_sources(plan(_pets(0, A, input_column=column)))


# -- the caller's transform ----------------------------------------------------

#: One part holds every row, so that a split is the whole table in its order.
ALL_TRAIN = {"method": "random", "shares": {"train": 1}}
PIXELS = np.random.default_rng(0).integers(0, 256, (8, 8, 3), dtype=np.uint8)


def _write_picture(meta_dir: Path, dataset_id: str, pixels: np.ndarray[Any, Any]) -> None:
    """A table of one picture, already the size ``RESIZE`` asks for."""
    root = meta_dir / dataset_id
    root.mkdir(parents=True)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    with zipfile.ZipFile(root / "pets.zip", "w") as zf:
        zf.writestr("cat.png", buffer.getvalue())
        zf.writestr("data.csv", "image,label\ncat.png,cat\n")
    write_sidecar(meta_dir, dataset_id, root, ["pets.zip"], feature_schema=PETS_SCHEMA)


def _augmented(
    pool: Any,
    transform: object,
    split: str = "train",
    workers: int = 0,
    target_transform: object = None,
) -> Any:
    return pool.to_pytorch_loader(
        split=split,
        batch_size=1,
        num_workers=workers,
        shuffle=False,
        transform=transform,
        target_transform=target_transform,
    )


class _Held:
    """A caller's own transform, which keeps its steps under the name ``Compose`` uses."""

    def __init__(self, steps: Any) -> None:
        self.transforms = steps

    def __call__(self, image: object) -> object:
        return self.transforms(image)


def _shifted(target: Any) -> int:
    return int(target) + 10


@pytest.mark.parametrize("form", ["plain", "Resize", "held"])
def test_plain_torchvision_steps_run_over_a_table_picture(server_mode: Path, form: str) -> None:
    """The steps an older package hands over: they take a PIL image and end in a tensor."""
    transforms = pytest.importorskip("torchvision.transforms")
    _write_picture(server_mode, A, PIXELS)
    first = [transforms.Resize((8, 8))] if form == "Resize" else []
    steps = transforms.Compose(
        [*first, transforms.RandomHorizontalFlip(p=1.0), transforms.ToTensor()]
    )
    pool = load_sources(plan(_pets(0, A, split=ALL_TRAIN)))

    x, _ = _augmented(pool, _Held(steps) if form == "held" else steps).dataset[0]

    assert str(x.dtype) == "torch.float32"
    assert tuple(x.shape) == (3, 8, 8)
    np.testing.assert_allclose(np.asarray(x), PIXELS[:, ::-1].transpose(2, 0, 1) / 255.0, atol=1e-6)


def test_a_transform_that_only_makes_a_tensor_gives_what_no_transform_gives(
    server_mode: Path,
) -> None:
    transforms = pytest.importorskip("torchvision.transforms")
    _write_picture(server_mode, A, PIXELS)
    pool = load_sources(plan(_pets(0, A, split=ALL_TRAIN)))

    ((plain, _),) = _rows(pool, "train")
    made, _ = _augmented(pool, transforms.ToTensor()).dataset[0]

    np.testing.assert_allclose(np.asarray(plain), PIXELS.transpose(2, 0, 1) / 255.0, atol=1e-6)
    assert str(made.dtype) == "torch.float32"
    np.testing.assert_allclose(np.asarray(made), np.asarray(plain), atol=1e-7)


def test_each_split_of_pooled_tables_takes_its_own_transform(server_mode: Path) -> None:
    transforms = pytest.importorskip("torchvision.transforms")
    write_pets(server_mode, A, 100)
    write_pets(server_mode, B, 100)
    pool = load_sources(plan(_pets(0, A), _pets(1, B)))
    whole = transforms.Compose([transforms.ToTensor()])
    small = transforms.Compose([transforms.Resize((4, 4)), transforms.ToTensor()])

    train = _augmented(pool, whole, "train", target_transform=_shifted)
    val = _augmented(pool, small, "val")

    for loader, split, size, shift in ((train, "train", 8, 10), (val, "val", 4, 0)):
        wanted = _expected(A, 100, split) + _expected(B, 100, split)
        rows = [loader.dataset[at] for at in range(len(loader.dataset))]
        assert [tuple(x.shape) for x, _ in rows] == [(3, size, size)] * len(wanted)
        assert [round(float(x[0, 0, 0]) * 255) for x, _ in rows] == wanted
        assert [int(y) for _, y in rows] == [i % 2 + shift for i in wanted]


@pytest.mark.parametrize("gray", [False, True])
def test_a_one_channel_picture_arrives_as_rgb(server_mode: Path, gray: bool) -> None:
    transforms = pytest.importorskip("torchvision.transforms")
    _write_picture(server_mode, A, PIXELS[..., 0])
    steps = [transforms.Grayscale(1)] if gray else []
    pool = load_sources(plan(_pets(0, A, split=ALL_TRAIN)))

    x, _ = _augmented(pool, transforms.Compose([*steps, transforms.ToTensor()])).dataset[0]

    channels = 1 if gray else 3
    assert tuple(x.shape) == (channels, 8, 8)
    expected = np.broadcast_to(PIXELS[..., 0] / 255.0, (channels, 8, 8))
    np.testing.assert_allclose(np.asarray(x), expected, atol=1 / 255)


@pytest.mark.parametrize("workers", [0, 1])
def test_a_transformed_table_still_pickles_and_batches(server_mode: Path, workers: int) -> None:
    transforms = pytest.importorskip("torchvision.transforms")
    write_pets(server_mode, A, 100)
    pool = load_sources(plan(_pets(0, A)))
    loader = _augmented(pool, transforms.ToTensor(), workers=workers)

    pickle.dumps(loader.dataset)
    x, y = next(iter(loader))

    assert tuple(x.shape) == (1, 3, 8, 8)
    assert len(y) == 1


def _refuse(sample: object) -> object:
    raise AssertionError(f"a row of numbers reached the transform: {sample!r}")


@pytest.mark.parametrize("sources", [1, 2])
def test_a_table_of_numbers_is_never_transformed(server_mode: Path, sources: int) -> None:
    write_csv(server_mode, A, numbered(100))
    write_csv(server_mode, B, numbered(100, start=100))
    entries = [source(0, A), source(1, B)][:sources]
    loader = _augmented(load_sources(plan(*entries)), _refuse)

    x, _ = next(iter(loader))

    assert tuple(x.shape) == (1, 1)

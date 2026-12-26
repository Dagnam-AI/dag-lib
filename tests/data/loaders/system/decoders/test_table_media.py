"""A table's picture column: the path rules, the folder check and the decode allow-list."""

from __future__ import annotations

import io
from pathlib import Path
import pickle
import struct
import zipfile

import numpy as np
from PIL import Image, ImageFile
import pytest

from dagnam.data.loaders.archive import root_table
from dagnam.data.loaders.system.decoders import _helpers, table_media
from dagnam.data.loaders.system.decoders.base import DecodeError
from dagnam.data.loaders.system.decoders.table_media import (
    PICTURE_FORMATS,
    PICTURE_SUFFIXES,
    picture_column,
    picture_paths,
    read_picture,
)


def _picture(
    path: Path, colour: tuple[int, int, int] = (255, 0, 0), fmt: str | None = None
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 2), colour).save(path, format=fmt)
    return path


def test_the_lists_are_the_servers() -> None:
    assert PICTURE_SUFFIXES == (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif")
    assert PICTURE_FORMATS == ("JPEG", "PNG", "WEBP", "BMP", "GIF")


def test_each_cell_is_the_file_it_names(tmp_path: Path) -> None:
    one = _picture(tmp_path / "cats" / "1.png")
    two = _picture(tmp_path / "dogs" / "A.JPG", fmt="JPEG")
    found = picture_paths(tmp_path, ["cats/1.png", "dogs/A.JPG", "cats/1.png"], column="image")
    assert found == [one.resolve(), two.resolve(), one.resolve()]


@pytest.mark.parametrize(
    "cell",
    [
        "../x.png",
        "cats/../cats/1.png",
        "/cats/1.png",
        "cats\\1.png",
        "C:/cats/1.png",
        "C:1.png",
        "cats/C:1.png",
        "cats//1.png",
        "./cats/1.png",
        "cats/./1.png",
        "cats/\n1.png",
        "cats/\x001.png",
        "cats/\ud800.png",
        "https://example.com/cats/1.png",
        "cats/1.txt",
        "cats/1.png ",
        "",
        None,
        3,
        "a" * 4097 + ".png",
    ],
)
def test_a_cell_that_is_not_a_plain_path_is_refused(tmp_path: Path, cell: object) -> None:
    _picture(tmp_path / "cats" / "1.png")
    with pytest.raises(DecodeError, match="Row 2 of column 'image' does not hold a plain"):
        picture_paths(tmp_path, ["cats/1.png", cell], column="image")


def test_a_picture_that_is_not_there_is_refused(tmp_path: Path) -> None:
    _picture(tmp_path / "cats" / "1.png")
    (tmp_path / "dir.png").mkdir()
    # The last name is longer than a file system takes: refused like any other missing file.
    for cell in ("cats/2.png", "dir.png", "a" * 300 + ".png"):
        with pytest.raises(DecodeError, match="names a picture the archive does not hold"):
            picture_paths(tmp_path, [cell], column="image")


@pytest.mark.parametrize("cell", [".1.png", "cats/.1.png", "cats/._1.png"])
def test_a_hidden_file_cannot_be_named(tmp_path: Path, cell: str) -> None:
    _picture(tmp_path / cell)
    with pytest.raises(DecodeError, match="names a picture the archive does not hold"):
        picture_paths(tmp_path, [cell], column="image")


def test_a_macosx_folder_beside_the_table_is_read(tmp_path: Path) -> None:
    # The server leaves ``__MACOSX`` out at the archive's root only: inside the one folder that
    # holds everything it is a folder like any other.
    picture = _picture(tmp_path / "__MACOSX" / "1.png")
    assert picture_paths(tmp_path, ["__MACOSX/1.png"], column="image") == [picture.resolve()]


def test_a_link_that_leaves_the_folder_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "data"
    outside = _picture(tmp_path / "outside.png")
    (root / "cats").mkdir(parents=True)
    (root / "cats" / "1.png").symlink_to(outside)
    with pytest.raises(DecodeError, match="escapes dataset directory") as caught:
        picture_paths(root, ["cats/1.png"], column="image")
    assert "Row 1 of column 'image'" in str(caught.value)
    assert "cats" not in str(caught.value)


def test_many_rows_that_name_one_picture_check_it_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _picture(tmp_path / "a.png")
    _picture(tmp_path / "b.png")
    asked: list[str] = []
    real = table_media.safe_subpath

    def counted(base: Path, relative: str) -> Path:
        asked.append(relative)
        return real(base, relative)

    monkeypatch.setattr(table_media, "safe_subpath", counted)
    found = picture_paths(tmp_path, ["a.png"] * 1000 + ["b.png"], column="image")
    assert len(found) == 1001
    assert asked == ["a.png", "b.png"]


def test_a_name_zipped_without_the_utf8_flag_is_found(tmp_path: Path) -> None:
    # What macOS "Compress" writes: UTF-8 bytes in the name, and no flag that says so. Python would
    # read the name as cp437; extraction reads it as UTF-8. Made here by writing an ASCII name of
    # the same length in bytes and putting the UTF-8 bytes in its place.
    pixels = io.BytesIO()
    Image.new("RGB", (4, 2), (9, 8, 7)).save(pixels, format="PNG")
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("data.csv", "image,label\ncaf\u00e9.png,cat\n")
        zf.writestr("cafXX.png", pixels.getvalue())
    named = archive.getvalue().replace(b"cafXX.png", "caf\u00e9.png".encode())
    (tmp_path / "pets.zip").write_bytes(named)
    table = root_table(tmp_path)
    assert table is not None
    [path] = picture_paths(table.parent, ["caf\u00e9.png"], column="image")
    assert path.name == "caf\u00e9.png"
    assert read_picture(path)[0, 0].tolist() == [9, 8, 7]
    # A folder an earlier dagnam extracted holds the cp437 spelling, and is still read.
    path.rename(path.with_name("caf\u00e9.png".encode().decode("cp437")))
    [old] = picture_paths(table.parent, ["caf\u00e9.png"], column="image")
    assert read_picture(old)[0, 0].tolist() == [9, 8, 7]


def test_only_the_listed_formats_are_decoded(tmp_path: Path) -> None:
    pixels = read_picture(_picture(tmp_path / "a.png", (10, 20, 30)))
    assert pixels.shape == (2, 4, 3)
    assert pixels.dtype == np.uint8
    assert pixels[0, 0].tolist() == [10, 20, 30]
    # A TIFF and a text file, both named like a PNG.
    tiff = _picture(tmp_path / "b.png", fmt="TIFF")
    words = tmp_path / "c.png"
    words.write_text("not a picture", encoding="utf-8")
    for bad in (tiff, words):
        with pytest.raises(DecodeError, match="is not a picture this dagnam reads") as caught:
            read_picture(bad)
        assert bad.name not in str(caught.value)


def test_a_picture_too_large_for_pillow_is_refused_as_any_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _picture(tmp_path / "a.png")
    # Eight pixels against a limit of one: Pillow raises its own error type, which is no OSError.
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1)
    with pytest.raises(DecodeError, match="is not a picture this dagnam reads"):
        read_picture(path)


def test_a_picture_over_the_pixel_limit_is_not_decoded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _picture(tmp_path / "a.png")
    monkeypatch.setattr(_helpers, "_MAX_IMAGE_PIXELS", 7)
    with pytest.raises(DecodeError, match="too large to decode safely"):
        read_picture(path)


def test_a_column_is_checked_when_built_and_decoded_when_asked(tmp_path: Path) -> None:
    _picture(tmp_path / "a.png", (1, 2, 3))
    (tmp_path / "b.png").write_text("not a picture", encoding="utf-8")
    column = picture_column(tmp_path, ["a.png", "b.png"], column="image")
    assert len(column) == 2
    assert column[0][0, 0].tolist() == [1, 2, 3]
    with pytest.raises(DecodeError, match="Row 2 of column 'image': The file is not a picture"):
        _ = column[1]
    with pytest.raises(DecodeError, match="does not hold"):
        picture_column(tmp_path, ["a.png", "gone.png"], column="image")


def test_a_column_can_be_sent_to_a_loader_process(tmp_path: Path) -> None:
    _picture(tmp_path / "a.png", (1, 2, 3))
    column = picture_column(tmp_path, ["a.png"], column="image")
    # A loader's worker processes receive the column pickled.
    assert pickle.dumps(column)


@pytest.mark.parametrize(
    ("name", "fmt"),
    [("a.jpg", "JPEG"), ("a.png", "PNG"), ("a.webp", "WEBP"), ("a.bmp", "BMP"), ("a.gif", "GIF")],
)
def test_a_truncated_picture_names_its_row_and_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, fmt: str
) -> None:
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", False)
    # Noise, so that half of the file is well short of the whole picture in every format.
    noise = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    path = tmp_path / name
    Image.fromarray(noise).save(path, format=fmt)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    column = picture_column(tmp_path, [name], column="image")
    with pytest.raises(DecodeError, match="Row 1 of column 'image': The file is not a picture"):
        _ = column[0]


@pytest.mark.parametrize(
    "error",
    [EOFError, IndexError, KeyError, OSError, TypeError, ValueError, SyntaxError, struct.error],
)
def test_whatever_a_reader_raises_is_the_same_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    def damaged(path: Path, formats: tuple[str, ...] | None = None) -> None:
        raise error(f"broken: {path.name}")

    _picture(tmp_path / "a.png")
    column = picture_column(tmp_path, ["a.png"], column="image")
    monkeypatch.setattr(table_media, "read_rgb", damaged)
    with pytest.raises(
        DecodeError, match="Row 1 of column 'image': The file is not a picture"
    ) as e:
        _ = column[0]
    assert "a.png" not in str(e.value)


def test_running_out_of_memory_is_not_a_damaged_picture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(path: Path, formats: tuple[str, ...] | None = None) -> None:
        raise MemoryError

    monkeypatch.setattr(table_media, "read_rgb", full)
    with pytest.raises(MemoryError):
        read_picture(_picture(tmp_path / "a.png"))


def test_a_file_gone_after_the_column_was_built_is_not_a_bad_picture(tmp_path: Path) -> None:
    path = _picture(tmp_path / "a.png")
    column = picture_column(tmp_path, ["a.png"], column="image")
    path.unlink()
    with pytest.raises(
        DecodeError, match=r"Row 1 of column 'image': The file could not be read \("
    ) as caught:
        _ = column[0]
    assert "a.png" not in str(caught.value)

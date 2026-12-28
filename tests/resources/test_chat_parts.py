"""``picture_part``: a local picture as an inline chat content part."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
import struct

from PIL import Image
import pytest

import dagnam
from dagnam.resources.chat_parts import PICTURE_BYTES_MAX, picture_part


def _picture(format_name: str, **options: object) -> bytes:
    buffer = BytesIO()
    Image.new(str(options.pop("mode", "RGB")), (64, 48)).save(buffer, format_name, **options)
    return buffer.getvalue()


def _animated(format_name: str) -> bytes:
    frames = [Image.new("RGB", (8, 8), colour) for colour in ("red", "blue")]
    buffer = BytesIO()
    frames[0].save(buffer, format_name, save_all=True, append_images=frames[1:])
    return buffer.getvalue()


def _png_header(width: int, height: int) -> bytes:
    header = struct.pack(">II", width, height) + b"\x08\x02\x00\x00\x00"
    return (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", 13)
        + b"IHDR"
        + header
        + bytes(4)
        + struct.pack(">I", 0)
        + b"IDAT"
    )


def _file(tmp_path: Path, data: bytes, name: str = "picture.bin") -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


@pytest.mark.parametrize(
    ("data", "mime"),
    [
        (_picture("PNG"), "image/png"),
        (_picture("JPEG"), "image/jpeg"),
        (_picture("JPEG", progressive=True), "image/jpeg"),
        (_picture("WEBP"), "image/webp"),
        (_picture("WEBP", lossless=True), "image/webp"),
        (_picture("WEBP", mode="RGBA"), "image/webp"),
    ],
    ids=["png", "jpeg", "progressive-jpeg", "webp", "lossless-webp", "extended-webp"],
)
def test_one_per_format(tmp_path: Path, data: bytes, mime: str) -> None:
    path = _file(tmp_path, data, "wrong-name.txt")
    url = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
    expected = {"type": "image_url", "image_url": {"url": url}}
    assert picture_part(path) == expected
    assert dagnam.picture_part(str(path)) == expected


def test_a_jpeg_may_pad_its_markers(tmp_path: Path) -> None:
    data = _picture("JPEG")
    part = picture_part(_file(tmp_path, data[:2] + b"\xff" + data[2:]))
    assert part["type"] == "image_url"


@pytest.mark.parametrize(
    "address",
    [
        "http://example.com/a.png",
        "HTTPS://example.com/a.png",
        "ftp://example.com/a.png",
        "file:///tmp/a.png",
        "s3://bucket/a.png",
        "data:image/png;base64,AAAA",
        Path("http://example.com/a.png"),
    ],
)
def test_a_url_is_refused(address: str | Path) -> None:
    with pytest.raises(ValueError, match="not an address"):
        picture_part(address)


@pytest.mark.parametrize(("width", "height"), [(10_000, 10_000), (4001, 4000)])
def test_a_picture_over_the_pixel_cap_is_refused(tmp_path: Path, width: int, height: int) -> None:
    with pytest.raises(ValueError, match=f"16 megapixels; this one is {width} x {height}"):
        picture_part(_file(tmp_path, _png_header(width, height)))


def test_a_picture_at_the_pixel_cap_passes(tmp_path: Path) -> None:
    assert picture_part(_file(tmp_path, _png_header(4000, 4000)))["type"] == "image_url"


def test_a_file_over_the_byte_cap_is_refused(tmp_path: Path) -> None:
    head = _png_header(8, 8)
    at_cap = head + bytes(PICTURE_BYTES_MAX - len(head))
    assert picture_part(_file(tmp_path, at_cap))["type"] == "image_url"
    with pytest.raises(ValueError, match="at most 5 MiB"):
        picture_part(_file(tmp_path, at_cap + b"\x00"))


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"GIF89a" + bytes(40),
        _animated("PNG"),
        _animated("WEBP"),
        _png_header(0, 8),
        _picture("PNG")[:20],
        _picture("PNG")[:33],
        b"\x89PNG\r\n\x1a\n" + bytes(4) + b"IDAT" + bytes(20),
        _picture("JPEG")[:12],
        b"\xff\xd8\xff\xc0\x00\x11\x08\x00",
        b"\xff\xd8\xff\xda\x00\x02" + bytes(20),
        _picture("WEBP")[:20],
        _picture("WEBP", lossless=True)[:22],
        _picture("WEBP", mode="RGBA")[:28],
        b"RIFF\x00\x00\x00\x00WEBPICCP" + bytes(30),
    ],
    ids=[
        "empty",
        "gif",
        "animated-png",
        "animated-webp",
        "no-width",
        "png-cut-in-header",
        "png-without-data",
        "png-without-header",
        "jpeg-without-frame",
        "jpeg-cut-in-frame",
        "jpeg-scan-before-frame",
        "webp-cut",
        "lossless-webp-cut",
        "extended-webp-cut",
        "webp-unknown-first-chunk",
    ],
)
def test_what_is_not_a_still_picture_is_refused(tmp_path: Path, data: bytes) -> None:
    with pytest.raises(ValueError, match="Not a still PNG, JPEG or WebP"):
        picture_part(_file(tmp_path, data))


def test_a_missing_file_raises_as_open_does(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        picture_part(tmp_path / "absent.png")

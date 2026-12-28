"""``picture_part``: a local picture as an inline chat content part."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
import struct
from typing import override

from PIL import Image
import pytest
from tests.audit._fifo import make_fifo

import dagnam
from dagnam.resources import chat_parts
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


_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_DATA = struct.pack(">I", 0) + b"IDAT"


def _ihdr(width: int, height: int) -> bytes:
    header = struct.pack(">II", width, height) + b"\x08\x02\x00\x00\x00"
    return struct.pack(">I", 13) + b"IHDR" + header + bytes(4)


def _png_header(width: int, height: int) -> bytes:
    return _PNG_SIGNATURE + _ihdr(width, height) + _PNG_DATA


def _jpeg_frame(width: int, height: int) -> bytes:
    return b"\xff\xc0\x00\x11\x08" + struct.pack(">HH", height, width) + bytes(10)


def _chunk(kind: bytes, body: bytes) -> bytes:
    return kind + struct.pack("<I", len(body)) + body + bytes(len(body) % 2)


def _webp(*chunks: bytes) -> bytes:
    body = b"WEBP" + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _vp8(width: int, height: int) -> bytes:
    return _chunk(b"VP8 ", bytes(3) + b"\x9d\x01\x2a" + struct.pack("<HH", width, height))


def _vp8l(width: int, height: int) -> bytes:
    bits = (width - 1) | (height - 1) << 14
    return _chunk(b"VP8L", b"\x2f" + bits.to_bytes(4, "little"))


def _vp8x(width: int, height: int) -> bytes:
    canvas = (width - 1).to_bytes(3, "little") + (height - 1).to_bytes(3, "little")
    return _chunk(b"VP8X", bytes(4) + canvas)


def _behind_a_marker(marker: int) -> bytes:
    """A large frame after a marker with no length, and a 1x1 one where a length would lead."""
    head = b"\xff\xd8\xff" + bytes([marker]) + _jpeg_frame(6000, 5000)
    skipped_to = 4 + 0xFFC0  # the frame's own marker, read as a length
    return head + bytes(skipped_to - len(head)) + _jpeg_frame(1, 1)


def _flag_cleared(data: bytes) -> bytes:
    assert data[12:16] == b"VP8X"
    return data[:20] + bytes([data[20] & ~0x02]) + data[21:]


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


@pytest.mark.parametrize(
    "data",
    [
        b"\xff\xd8" + _jpeg_frame(5000, 5000),
        b"\xff\xd8\xff\xc4\x00\x04\x00\x00" + _jpeg_frame(5000, 5000),
        _webp(_vp8(5000, 5000)),
        _webp(_vp8l(5000, 5000)),
        _webp(_vp8x(5000, 5000), _vp8l(5000, 5000)),
    ],
    ids=["jpeg", "jpeg-table-before-frame", "vp8", "vp8l", "vp8x"],
)
def test_every_format_is_held_to_the_pixel_cap(tmp_path: Path, data: bytes) -> None:
    with pytest.raises(ValueError, match="this one is 5000 x 5000"):
        picture_part(_file(tmp_path, data))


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
        _PNG_SIGNATURE + _ihdr(8, 8) + _ihdr(5000, 5000) + _PNG_DATA,
        _webp(_vp8x(8, 8)),
        _webp(_vp8x(8, 8), _vp8l(5000, 5000)),
        _webp(_vp8(8, 8), _vp8(5000, 5000)),
        _webp(_chunk(b"VP8X", bytes(4)), _vp8(8, 8)),
        _flag_cleared(_animated("WEBP")),
        *(_behind_a_marker(marker) for marker in (0x00, 0x01, *range(0xD0, 0xD9))),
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
        "png-second-header",
        "extended-webp-without-image",
        "extended-webp-canvas-differs",
        "webp-two-images",
        "extended-webp-short-canvas",
        "animated-webp-flag-cleared",
        *(f"jpeg-marker-{marker:02x}" for marker in (0x00, 0x01, *range(0xD0, 0xD9))),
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


def test_a_drive_letter_before_two_slashes_is_a_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        picture_part("C://pics/a.png")


def test_a_directory_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="regular file"):
        picture_part(tmp_path)


def test_a_pipe_is_refused_without_opening_it(tmp_path: Path) -> None:
    pipe = make_fifo(tmp_path / "picture.png")
    with pytest.raises(ValueError, match="regular file"):
        picture_part(pipe)


def test_no_more_than_the_byte_cap_plus_one_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[int | None] = []

    class Spy(BytesIO):
        @override
        def read(self, size: int | None = -1) -> bytes:
            asked.append(size)
            return super().read(size)

    path = _file(tmp_path, _png_header(8, 8))
    data = path.read_bytes()
    monkeypatch.setattr(chat_parts, "open", lambda *_: Spy(data), raising=False)
    picture_part(path)
    assert asked == [PICTURE_BYTES_MAX + 1]

"""Content parts of a chat message, built from local files. Nothing here sends a request."""

from __future__ import annotations

import base64
import os
import re
import struct

from dagnam._types import JsonObject

PICTURE_PIXELS_MAX = 16_000_000
PICTURE_BYTES_MAX = 5 * 1024 * 1024

_ADDRESS = re.compile(r"[a-z][a-z0-9+.-]*://|(?:data|file|https?|ftp):", re.IGNORECASE)
# The JPEG markers that open a frame header; C4, C8 and CC share the range and are not frames.
_JPEG_FRAMES = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}


def _png_size(data: bytes) -> tuple[int, int] | None:
    """Width and height of a PNG that reaches its image data and is not animated."""
    if data[12:16] != b"IHDR":
        return None
    position = 8
    while position + 8 <= len(data):
        kind = data[position + 4 : position + 8]
        if kind == b"acTL":
            return None
        if kind == b"IDAT":
            return struct.unpack_from(">II", data, 16)
        position += 12 + int.from_bytes(data[position : position + 4], "big")
    return None


def _jpeg_size(data: bytes) -> tuple[int, int] | None:
    """Width and height from the first frame header of a JPEG."""
    position = 2
    while position + 4 <= len(data) and data[position] == 0xFF:
        marker = data[position + 1]
        if marker == 0xFF:  # a fill byte before a marker
            position += 1
        elif marker in _JPEG_FRAMES:
            if position + 9 > len(data):
                return None
            height, width = struct.unpack_from(">HH", data, position + 5)
            return width, height
        elif marker in (0xD9, 0xDA):  # the picture ended or its scan began with no frame
            return None
        else:
            position += 2 + int.from_bytes(data[position + 2 : position + 4], "big")
    return None


def _webp_size(data: bytes) -> tuple[int, int] | None:
    """Width and height of a WebP that is not animated."""
    kind = data[12:16]
    if kind == b"VP8X" and len(data) >= 30:
        if data[20] & 0x02:  # the animation flag
            return None
        width = int.from_bytes(data[24:27], "little") + 1
        return width, int.from_bytes(data[27:30], "little") + 1
    if kind == b"VP8L" and len(data) >= 25 and data[20] == 0x2F:
        bits = int.from_bytes(data[21:25], "little")
        return (bits & 0x3FFF) + 1, (bits >> 14 & 0x3FFF) + 1
    if kind == b"VP8 " and len(data) >= 30 and data[23:26] == b"\x9d\x01\x2a":
        width, height = struct.unpack_from("<HH", data, 26)
        return width & 0x3FFF, height & 0x3FFF
    return None


def _picture(data: bytes) -> tuple[str, tuple[int, int] | None]:
    """The media type the first bytes name, and the size its header states."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png", _png_size(data)
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg", _jpeg_size(data)
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp", _webp_size(data)
    return "", None


def picture_part(path: str | os.PathLike[str]) -> JsonObject:
    """An OpenAI-style ``image_url`` content part holding the picture in a local file.

    The file is read and placed inline as a ``data:`` URL; nothing is requested.
    It must be a PNG, JPEG or WebP that is not animated, at most 16 megapixels
    (read from its header) and at most 5 MiB. The format is told from the file's
    first bytes, not from its name.

    Raises:
        ValueError: ``path`` is an address, or the file is not such a picture.
        OSError: the file cannot be read.

    >>> part = dagnam.picture_part("cat.png")
    """
    if _ADDRESS.match(os.fspath(path)):
        raise ValueError("picture_part takes the path of a local file, not an address.")
    with open(path, "rb") as file:
        data = file.read(PICTURE_BYTES_MAX + 1)
    if len(data) > PICTURE_BYTES_MAX:
        raise ValueError("A picture file can be at most 5 MiB.")
    media_type, size = _picture(data)
    if size is None or 0 in size:
        raise ValueError("Not a still PNG, JPEG or WebP picture with a readable size.")
    width, height = size
    if width * height > PICTURE_PIXELS_MAX:
        raise ValueError(f"A picture can be at most 16 megapixels; this one is {width} x {height}.")
    url = f"data:{media_type};base64,{base64.b64encode(data).decode('ascii')}"
    return {"type": "image_url", "image_url": {"url": url}}

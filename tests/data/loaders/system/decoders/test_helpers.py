"""Coverage for the shared system-decoder helpers.

Focus on the security-relevant surface: ``safe_subpath`` containment against
server-controlled ``layout`` paths, and the ``read_rgb``/``read_mask`` pixel
ceiling. The tar/extension helpers are exercised via the decoder tests.
"""

from __future__ import annotations

from pathlib import Path
import struct

import numpy as np
from PIL import Image
import pytest

from dagnam.data.loaders.system.decoders import _helpers
from dagnam.data.loaders.system.decoders._helpers import (
    read_mask,
    read_rgb,
    safe_subpath,
)
from dagnam.data.loaders.system.decoders.base import DecodeError


def test_safe_subpath_allows_nested_relative_path(tmp_path: Path) -> None:
    target = tmp_path / "images" / "train"
    target.mkdir(parents=True)
    assert safe_subpath(tmp_path, "images/train") == target.resolve()


def test_safe_subpath_allows_dot(tmp_path: Path) -> None:
    # "." (or "") means "the artifact dir itself" — legitimate for flat datasets.
    assert safe_subpath(tmp_path, ".") == tmp_path.resolve()


@pytest.mark.parametrize(
    "malicious",
    [
        "../escape",
        "a/../../escape",
        "/etc/passwd",
        "..\\..\\windows",  # backslash payload must be caught on POSIX too
        "",
    ],
)
def test_safe_subpath_rejects_traversal_and_absolute(tmp_path: Path, malicious: str) -> None:
    with pytest.raises(DecodeError):
        safe_subpath(tmp_path, malicious)


def test_safe_subpath_rejects_symlink_escape(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside_target"
    outside.mkdir()
    base = tmp_path / "cache"
    base.mkdir()
    (base / "link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(DecodeError):
        safe_subpath(base, "link")


def _make_image(path: Path, size: tuple[int, int]) -> None:
    Image.new("RGB", size, (10, 20, 30)).save(path)


def test_read_rgb_reads_small_image(tmp_path: Path) -> None:
    p = tmp_path / "img.png"
    _make_image(p, (4, 3))
    arr = read_rgb(p)
    assert arr.shape == (3, 4, 3)
    assert arr.dtype == np.uint8


def test_read_mask_reads_small_image(tmp_path: Path) -> None:
    p = tmp_path / "mask.png"
    _make_image(p, (4, 3))
    arr = read_mask(p)
    assert arr.shape == (3, 4)


def test_read_rgb_rejects_oversized_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Lower the ceiling instead of writing a 64 MP file. The check reads only
    # the header (image.size), so a normal small file trips the lowered cap.
    monkeypatch.setattr(_helpers, "_MAX_IMAGE_PIXELS", 3)
    p = tmp_path / "img.png"
    _make_image(p, (4, 3))
    with pytest.raises(DecodeError, match="too large to decode"):
        read_rgb(p)


def test_read_mask_rejects_oversized_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_helpers, "_MAX_IMAGE_PIXELS", 3)
    p = tmp_path / "mask.png"
    _make_image(p, (4, 3))
    with pytest.raises(DecodeError, match="too large to decode"):
        read_mask(p)


def test_read_rgb_tries_only_the_formats_it_is_given(tmp_path: Path) -> None:
    path = tmp_path / "a.png"
    Image.new("RGB", (2, 2), (5, 6, 7)).save(path)
    assert read_rgb(path).shape == (2, 2, 3)
    assert read_rgb(path, formats=("PNG",)).shape == (2, 2, 3)
    with pytest.raises(OSError, match="cannot identify image file"):
        read_rgb(path, formats=("JPEG",))


@pytest.mark.parametrize("suffix", ["png", "tif"])
def test_read_rgb_scales_sixteen_bit_grey_and_does_not_clip_it(tmp_path: Path, suffix: str) -> None:
    # A table's picture column and the built-in datasets read through here.
    path = tmp_path / f"a.{suffix}"
    Image.fromarray(np.full((2, 2), 0x4000, dtype=np.uint16)).save(path)

    assert read_rgb(path).tolist() == [[[0x40, 0x40, 0x40]] * 2] * 2


@pytest.mark.parametrize("kind", [np.int32, np.float32])
def test_read_rgb_refuses_values_it_would_clip(tmp_path: Path, kind: type) -> None:
    path = tmp_path / "a.tif"
    Image.fromarray(np.full((2, 2), 1, dtype=kind)).save(path)

    with pytest.raises(DecodeError, match="32-bit or floating-point"):
        read_rgb(path)


def test_read_rgb_scales_twelve_bit_grey_by_its_own_depth(tmp_path: Path) -> None:
    # Pillow writes no 12-bit TIFF, and opens one in its 16-bit mode with values 0..4095.
    tags = [(256, 3, 2), (257, 3, 1), (258, 3, 12), (259, 3, 1), (262, 3, 1)]
    tags += [(273, 4, 0), (278, 3, 1), (279, 4, 3)]
    start = 8 + 2 + 12 * len(tags) + 4
    entries = b"".join(
        struct.pack("<HHII", tag, kind, 1, start if tag == 273 else value)
        for tag, kind, value in tags
    )
    head = b"II*\0" + struct.pack("<IH", 8, len(tags))
    path = tmp_path / "a.tif"
    # Two samples of 4095, white.
    path.write_bytes(head + entries + struct.pack("<I", 0) + b"\xff\xff\xff")

    assert read_rgb(path).tolist() == [[[255, 255, 255]] * 2]

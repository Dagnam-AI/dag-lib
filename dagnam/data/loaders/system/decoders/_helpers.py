"""Shared helpers for descriptor-driven system decoders."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from pathlib import Path, PurePosixPath
import tarfile
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from PIL import Image

from dagnam.data.loaders.archive import extract_once
from dagnam.data.loaders.system.decoders.base import DecodeError, SplitNotDeclaredError

# Decompression-bomb bounds, matching dagnam.data.loaders.archive: a malicious
# server can serve a checksum-matching tar that expands to exhaust disk/inodes.
_MAX_TAR_MEMBERS = 200_000
_MAX_TAR_UNCOMPRESSED_BYTES = 8 * 1024 * 1024 * 1024

# Per-image pixel ceiling for the decode helpers below. A hostile dataset image
# can otherwise declare enormous dimensions and force a huge allocation before
# any resize (a decompression-bomb DoS). ~64 MP is far above any real training
# image (a 64 MP RGB decode is already ~192 MB).
_MAX_IMAGE_PIXELS = 64_000_000


def spec_dict(layout: dict[str, object], name: str) -> dict[str, Any]:
    value = layout.get(name)
    if not isinstance(value, dict):
        raise DecodeError(f"missing layout for column {name!r}")
    return cast("dict[str, Any]", value)


def safe_subpath(base: Path, relative: str) -> Path:
    """Resolve a server-supplied sub-path strictly within ``base``.

    The ``layout[...]["file"]`` / ``["dir"]`` values in a system-dataset
    descriptor are server-controlled. An absolute value or a ``..`` component
    would escape the artifact cache and let a malicious server read arbitrary
    local files (``/etc/passwd``, ``~/.aws/credentials``) into training data,
    so reject anything that does not resolve inside ``base``. Backslashes are
    normalised to forward slashes so a Windows-style parent-dir payload is
    caught on POSIX too, and the post-resolve containment check also defeats
    symlink escapes.
    """
    normalized = relative.replace("\\", "/")
    pure = PurePosixPath(normalized)
    if not normalized or pure.is_absolute() or ".." in pure.parts:
        raise DecodeError(f"unsafe layout path (absolute or traversal): {relative!r}")
    candidate = base.joinpath(*pure.parts).resolve()
    base_resolved = base.resolve()
    if base_resolved != candidate and base_resolved not in candidate.parents:
        raise DecodeError(f"layout path escapes dataset directory: {relative!r}")
    return candidate


def _check_image_pixels(image: Image.Image) -> None:
    """Reject an image whose declared dimensions exceed the decode ceiling.

    ``Image.open`` only parses the header, so ``image.size`` is available before
    the (expensive) pixel decode — bound the allocation here rather than after.
    """
    width, height = image.size
    if width * height > _MAX_IMAGE_PIXELS:
        raise DecodeError(
            f"image too large to decode safely: {width}x{height} exceeds {_MAX_IMAGE_PIXELS} pixels"
        )


def split_members(base: Path, spec: dict[str, Any], names: Sequence[str], split: str) -> list[int]:
    """Return the positions in ``names`` that are in ``split``, by the lists the layout names.

    ``spec["split_lists"]`` maps a part to a text file under ``base``. Each line
    starts with one sample's relative path, with or without its extension. A part
    with a list holds what it lists; ``train`` without one holds every sample no
    other list names. Without ``split_lists`` every sample is a training sample.

    Raises:
        SplitNotDeclaredError: ``val`` or ``test`` has no list.
        DecodeError: a named list is missing, two lists share a sample, or the
            part holds no sample.
    """
    lists = spec.get("split_lists", {})
    if not isinstance(lists, dict):
        raise DecodeError("layout split_lists must be an object")
    if split != "train" and split not in lists:
        raise SplitNotDeclaredError(split)
    positions: dict[str, int] = {}
    for position, name in enumerate(names):
        positions[name] = positions[PurePosixPath(name).with_suffix("").as_posix()] = position
    parts: dict[str, set[int]] = {}
    for part, filename in cast("dict[str, str]", lists).items():
        path = safe_subpath(base, filename)
        if not path.is_file():
            raise DecodeError(f"the {part} list {filename!r} is not among this dataset's files")
        lines = (line.split() for line in path.read_text(encoding="utf-8").splitlines())
        parts[part] = {positions[words[0]] for words in lines if words and words[0] in positions}
    listed = set[int]().union(*parts.values())
    if sum(map(len, parts.values())) != len(listed):
        raise DecodeError("the dataset's split lists share samples")
    members = parts[split] if split in parts else set(range(len(names))) - listed
    if not members:
        raise DecodeError(f"no file of this dataset is in its {split} split")
    return sorted(members)


def extensions(spec: dict[str, Any]) -> tuple[str, ...]:
    raw = spec.get("ext", [])
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise DecodeError("layout ext must be a list of strings")
    return tuple(raw)


def safe_extract_tar(tarball: Path, destination: Path) -> None:
    resolved_destination = destination.resolve()
    written = 0

    def counted(member: tarfile.TarInfo, path: str) -> tarfile.TarInfo:
        # Asked for everything ``extractall`` writes, including the copy it makes
        # of a linked file where links cannot be made.
        nonlocal written
        member = tarfile.data_filter(member, path)
        if member.isreg():
            written += member.size
            _check_tar_size(written)
        return member

    with tarfile.open(tarball, "r:gz") as archive:
        total_size = 0
        # One header at a time, so that a limit stops the reading too.
        for count, member in enumerate(archive, 1):
            if count > _MAX_TAR_MEMBERS:
                raise DecodeError(f"tar has too many members: {count}")
            resolved_member = (destination / member.name).resolve()
            if resolved_destination not in (resolved_member, *resolved_member.parents):
                raise DecodeError(f"tar member escapes destination: {member.name}")
            total_size += member.size
            _check_tar_size(total_size)
        archive.extractall(destination, filter=counted)


def _check_tar_size(total_size: int) -> None:
    if total_size > _MAX_TAR_UNCOMPRESSED_BYTES:
        raise DecodeError(
            f"tar uncompressed size exceeds limit "
            f"({total_size} > {_MAX_TAR_UNCOMPRESSED_BYTES} bytes)"
        )


def unpack_tar_once(tarball: Path, destination: Path) -> Path:
    """Unpack ``tarball`` into ``destination``, whole and once, and return its root folder."""
    extract_once(destination, partial(safe_extract_tar, tarball))
    roots = [item for item in destination.iterdir() if item.is_dir()]
    return roots[0] if len(roots) == 1 else destination


def to_rgb(image: Image.Image) -> Image.Image:
    """``image`` as 8-bit RGB: the one conversion of every picture loader.

    Grey of more than 8 bits keeps its highest 8. ``convert`` alone clips it to white, and clips 32-bit and
    floating-point pictures (Pillow's ``I`` and ``F``) the same way, so those two are refused.
    The platform's serving and evaluation scripts scale 16-bit grey alike.

    Raises:
        DecodeError: the pixels are 32-bit or floating-point.
    """
    if image.mode in ("I", "F"):
        raise DecodeError(
            "The picture holds 32-bit or floating-point values, which dagnam does not read. "
            "Save it with 8 or 16 bits per channel."
        )
    if image.mode.startswith("I;16"):
        # A TIFF may hold 12 bits in this mode (0..4095), which a shift by 8 would leave nearly black.
        tags = cast("dict[int, tuple[int, ...]]", getattr(image, "tag_v2", {}))
        bits = tags.get(258, (16,))[0]  # BitsPerSample
        image = Image.fromarray((np.asarray(image) >> (bits - 8)).astype(np.uint8))
    return image.convert("RGB")


def read_rgb(path: Path, formats: tuple[str, ...] | None = None) -> npt.NDArray[np.uint8]:
    """Decode an image file as RGB. ``formats`` limits what Pillow may try; ``None`` tries all."""
    with Image.open(path, formats=formats) as image:
        _check_image_pixels(image)
        return np.asarray(to_rgb(image))


def read_mask(path: Path) -> npt.NDArray[np.uint8]:
    with Image.open(path) as image:
        _check_image_pixels(image)
        return np.asarray(image.convert("L"))

"""Media utilities for image and audio dataset loaders.

Provides class-folder discovery and deterministic split helpers used by
image_folder_loader and audio_loader. Archives are handled in
:mod:`dagnam.data.loaders.archive`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # Moved to ``archive``; served here by ``__getattr__``, declared for type checkers.
    from dagnam.data.loaders.archive import (
        ensure_extracted as ensure_extracted,
        safe_extract_zip as safe_extract_zip,
    )

# Standard split folder names recognized by the discovery logic.
SPLIT_NAMES = frozenset({"train", "val", "validation", "test", "dev"})

# Image extensions recognized during folder scanning.
IMAGE_EXTENSIONS = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".gif",
        ".bmp",
        ".tiff",
        ".tif",
        ".webp",
    }
)

#: The formats those names stand for. Pillow is given no other to try, whatever a name says.
IMAGE_FORMATS = ("JPEG", "PNG", "GIF", "BMP", "TIFF", "WEBP")

# Audio extensions recognized during folder scanning: what ``soundfile`` decodes.
AUDIO_EXTENSIONS = frozenset({".wav", ".mp3", ".flac", ".ogg"})


@dataclass(frozen=True)
class FolderLayout:
    """Immutable description of a class-folder dataset layout.

    Attributes:
        has_explicit_splits: True if the root contains split subdirectories
            (e.g. train/, val/, test/) each with class folders inside.
        class_names: Sorted list of discovered class names.
        splits: List of split names found (empty if unsplit).
        root: Root directory of the dataset.
    """

    has_explicit_splits: bool
    class_names: list[str]
    splits: list[str]
    root: Path


def class_folder_names(folder: Path, extensions: frozenset[str]) -> list[str]:
    """The classes under ``folder``: its folders that hold a file a loader reads, directly.

    The platform counts classes by the same rule, so a change here is a change there too.
    """
    return sorted(
        entry.name
        for entry in folder.iterdir()
        if entry.is_dir()
        and not entry.name.startswith(".")
        and entry.name != "__MACOSX"
        and any(
            file.suffix.lower() in extensions and not file.name.startswith(".") and file.is_file()
            for file in entry.iterdir()
        )
    )


def discover_class_folders(
    root: Path, extensions: frozenset[str] = IMAGE_EXTENSIONS | AUDIO_EXTENSIONS
) -> FolderLayout:
    """Discover the class-folder layout of a dataset directory.

    Handles two layouts:
    1. **Split layout**: ``root/{split}/{class}/*.ext``
    2. **Unsplit layout**: ``root/{class}/*.ext``

    Returns a :class:`FolderLayout` describing what was found.
    """
    if not root.exists() or not root.is_dir():
        return FolderLayout(
            has_explicit_splits=False,
            class_names=[],
            splits=[],
            root=root,
        )

    # Check for split-based layout
    subdirs = sorted(d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith("."))

    # Normalize split names for matching
    split_dirs = [d for d in subdirs if d.lower() in SPLIT_NAMES]

    # A split folder holds class folders; one that does not is a class, or nothing at all.
    found = {name: class_folder_names(root / name, extensions) for name in split_dirs}
    if any(found.values()):
        return FolderLayout(
            has_explicit_splits=True,
            class_names=sorted({name for names in found.values() for name in names}),
            splits=sorted(split for split, names in found.items() if names),
            root=root,
        )

    return FolderLayout(
        has_explicit_splits=False,
        class_names=class_folder_names(root, extensions),
        splits=[],
        root=root,
    )


def renumber[PathT](
    samples: Iterable[tuple[PathT, int]], found: Sequence[str], names: Sequence[str]
) -> list[tuple[PathT, int]]:
    """Number each sample's class by its place in ``names``, the classes of all the splits.

    A split folder may lack a class, and numbering the folders it does hold would give one number
    to two classes. ``samples`` are numbered by ``found``; one whose class is not in ``names`` (a
    hidden folder that an earlier extraction left) is dropped.
    """
    number = {name: index for index, name in enumerate(names)}
    return [(path, number[found[label]]) for path, label in samples if found[label] in number]


def scan_class_samples(root: Path) -> tuple[list[tuple[Path, int]], list[str]]:
    """Enumerate ``(image_path, class_idx)`` pairs and the sorted class names.

    The expensive per-class file walk is cached per ``(root, signature)`` so
    repeated loader calls over an unchanged tree do not re-walk every file. The
    signature covers the root *and* each class subdirectory's mtime, so adding or
    removing a file *inside* an existing class folder — which bumps that folder's
    mtime, not the root's — invalidates the entry. Computing the signature is a
    cheap top-level ``iterdir`` + per-class ``stat`` that never descends into the
    files, so the cache still saves the costly inner scan.
    """
    samples, classes = _scan_class_samples_cached(str(root), _scan_signature(root))
    return list(samples), list(classes)


def _scan_signature(root: Path) -> tuple[tuple[str, int], ...]:
    """Freshness key covering the root and every immediate class subdirectory.

    A class folder's mtime — not the root's — changes when a file is added to or
    removed from it, so each class dir's ``st_mtime_ns`` must be part of the key
    for the scan cache to invalidate on intra-class content changes; the leading
    root entry catches added/removed class folders. Nanosecond precision avoids
    the whole-second blind spot of a bare ``int(st_mtime)``.
    """
    signature: list[tuple[str, int]] = [("", root.stat().st_mtime_ns)]
    for entry in sorted(root.iterdir()):
        if entry.is_dir() and not entry.name.startswith("."):
            signature.append((entry.name, entry.stat().st_mtime_ns))
    return tuple(signature)


@lru_cache(maxsize=64)
def _scan_class_samples_cached(
    root_str: str, _signature: tuple[tuple[str, int], ...]
) -> tuple[tuple[tuple[Path, int], ...], tuple[str, ...]]:
    """Cached single-pass scan of a class-folder directory.

    ``_signature`` participates only in the cache key (see ``_scan_signature``);
    a change to the root or any class folder yields a new key and forces a fresh
    scan.
    """
    root = Path(root_str)
    classes = class_folder_names(root, IMAGE_EXTENSIONS)
    class_to_idx = {name: index for index, name in enumerate(classes)}
    samples: list[tuple[Path, int]] = []
    for class_name in classes:
        class_dir = root / class_name
        for path in sorted(class_dir.iterdir()):
            if (
                path.suffix.lower() in IMAGE_EXTENSIONS
                and not path.name.startswith(".")
                and path.is_file()
            ):
                samples.append((path, class_to_idx[class_name]))
    return tuple(samples), tuple(classes)


@lru_cache(maxsize=128)
def _shuffled_indices(n: int, seed: int) -> tuple[int, ...]:
    """Memoize the deterministic shuffle of ``range(n)`` for a given seed.

    The same ``(n, seed)`` permutation backs all three splits, so caching it
    avoids re-shuffling once per split when loaders request train/val/test in
    sequence.
    """
    indices = list(range(n))
    random.Random(seed).shuffle(indices)
    return tuple(indices)


def _split_bounds(n: int, val_ratio: float, test_ratio: float) -> tuple[int, int]:
    """Return the ``(train_end, val_end)`` boundaries of the deterministic split."""
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    n_train = n - n_val - n_test
    return n_train, n_train + n_val


def split_indices(
    n: int,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[int], list[int], list[int]]:
    """Deterministically split indices into train/val/test sets.

    Uses a seeded random shuffle to ensure reproducibility across runs.

    Args:
        n: Total number of samples.
        val_ratio: Fraction for validation set.
        test_ratio: Fraction for test set.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (train_indices, val_indices, test_indices).
    """
    indices = _shuffled_indices(n, seed)
    train_end, val_end = _split_bounds(n, val_ratio, test_ratio)
    return (
        list(indices[:train_end]),
        list(indices[train_end:val_end]),
        list(indices[val_end:]),
    )


def resolve_split_dir(root: Path, split: str, available: list[str]) -> Path:
    """Resolve the directory for a requested split, honoring common aliases and any case.

    Direct match wins; otherwise ``val``/``validation``/``test`` fall back to
    their aliases (``validation``/``dev``); failing that, ``train`` is used if
    present. Raises :class:`FileNotFoundError` when nothing matches.
    """
    aliases = {
        "val": ["validation", "dev"],
        "validation": ["val"],
        "test": ["dev"],
    }
    # ``Train/`` is the train split; a folder spelled exactly wins over one in another case.
    names = {name.lower(): name for name in available} | {name: name for name in available}
    for wanted in (split, *aliases.get(split, []), "train"):
        if wanted in names:
            return root / names[wanted]

    raise FileNotFoundError(
        f"No directory found for split '{split}' in {root}. Available splits: {available}"
    )


def scan_split(
    root: Path,
    split: str,
    layout: FolderLayout,
    scan: Callable[[Path], tuple[list[tuple[Path, int]], list[str]]],
) -> list[tuple[Path, int]]:
    """The samples ``scan`` finds in ``split``'s folder, numbered over all the splits.

    ``Train/`` and ``train/`` are one split: the platform counts both.
    """
    wanted = resolve_split_dir(root, split, layout.splits).name.lower()
    return [
        sample
        for name in layout.splits
        if name.lower() == wanted
        for sample in renumber(*scan(root / name), layout.class_names)
    ]


# Which loaders pass `membership=` and which deliberately do not:
#
# Row-indexed loaders (csv/json_array, tf, flax, and `DagnamDataset`'s own
# tabular iteration) DO, because a platform split is a list of row indices
# into a JSONL/CSV file and those loaders read exactly that file.
#
# Folder-backed loaders (image_folder, audio) do NOT. Their samples come from
# a directory walk whose order the server never saw, so a server row index
# does not name a sample there; honouring one would silently select the wrong
# files. Those datasets keep the deterministic ratio partition, and a
# folder-with-explicit-split-directories dataset uses `resolve_split_dir`
# instead. If folder datasets ever need server splits, the server has to
# record file paths rather than indices.


#: Split names that mean the same thing to a caller and to the server.
#: A generated training script asks for ``train``/``val``/``test`` because that
#: is what the framework templates emit; a platform split is named from
#: `DatasetSplitName`, where the evaluation split is ``eval_holdout``. Without
#: this mapping, a run over a train/eval_holdout dataset would resolve ``train``
#: from membership and ``val`` from a ratio slice — mixing the two partitions
#: and leaking training rows into evaluation. Mirrors the same aliasing
#: `resolve_split_dir` already applies to split *directories*.
SPLIT_ALIASES: dict[str, tuple[str, ...]] = {
    "train": ("training",),
    "val": ("validation", "eval_holdout", "eval", "dev"),
    "validation": ("val", "eval_holdout", "eval", "dev"),
    "test": ("eval_holdout", "eval", "dev", "val", "validation"),
    "eval_holdout": ("val", "validation", "eval", "test"),
}


def resolve_membership_name(split: str, membership: Mapping[str, Sequence[int]]) -> str | None:
    """Resolve `split` to a key of `membership`, honouring `SPLIT_ALIASES`.

    Returns `None` when neither the name nor any of its aliases is declared —
    the caller must then refuse rather than silently partition by ratio.
    """
    if split in membership:
        return split
    for alias in SPLIT_ALIASES.get(split, ()):
        if alias in membership:
            return alias
    return None


def select_split_indices(
    n: int,
    split: str,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    *,
    membership: Mapping[str, Sequence[int]] | None = None,
) -> list[int]:
    """Return only the requested split's indices.

    When the server declared explicit membership for `split`, those exact rows
    are the split — that is the whole point of persisting membership. A ratio
    alone is not consumable: re-deriving "the first 80% of a client-side
    shuffle" produces a partition with no relationship to the split the user
    created, so the eval holdout a contamination guard cleared would not be the
    one a run evaluates against.

    Falls back to the deterministic ratio partition when `membership` has
    nothing for `split` (no versioned splits, or a legacy split row). That
    fallback is a thin selector over the memoized permutation, so loaders never
    rebuild the ``{"train", "val", "test"}[split]`` map by hand and never
    materialize the two splits they did not ask for.

    Indices outside ``range(n)`` are dropped: membership is recorded against a
    specific `DatasetVersion`, and a stale cached file can be shorter than the
    version it was recorded for. Silently indexing past the end would be an
    `IndexError` deep inside a framework loader.
    """
    if membership:
        resolved = resolve_membership_name(split, membership)
        if resolved is None:
            raise ValueError(
                f"Split {split!r} is not declared by this dataset, which defines "
                f"{sorted(membership)}. Refusing to fall back to a ratio partition: "
                "it would hand back rows the declared splits already own, which is "
                "exactly the train/eval leakage server-side splits exist to prevent."
            )
        return [index for index in membership[resolved] if 0 <= index < n]

    indices = _shuffled_indices(n, seed)
    train_end, val_end = _split_bounds(n, val_ratio, test_ratio)
    spans = {"train": (0, train_end), "val": (train_end, val_end), "test": (val_end, n)}
    if split not in spans:
        raise ValueError(
            f"Unknown split {split!r}: this dataset declares no server-side splits, "
            f"and the ratio fallback only defines {sorted(spans)}."
        )
    start, stop = spans[split]
    return list(indices[start:stop])


def __getattr__(name: str) -> object:
    """``ensure_extracted`` and ``safe_extract_zip`` moved to ``archive`` and are still found here."""
    if name in ("ensure_extracted", "safe_extract_zip"):
        # ``archive`` imports this module, so it can only be imported on use.
        from dagnam.data.loaders import archive

        return getattr(archive, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

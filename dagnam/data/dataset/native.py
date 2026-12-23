"""What a built-in dataset's own parts can serve."""

from __future__ import annotations


def require_split(name: str, split: str, test: object) -> None:
    """Refuse a split the dataset cannot give, rather than hand back training rows.

    ``test`` is the dataset's own test part, ``None`` when it ships none.

    Raises:
        ValueError: an unknown split name, or ``test`` without a test part.
    """
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown split {split!r}: expected 'train', 'val' or 'test'.")
    if split == "test" and test is None:
        raise ValueError(
            f"Dataset {name!r} has no test split of its own, and its training rows are "
            "never used as test rows."
        )

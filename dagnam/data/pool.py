"""The pool of a data plan: one converter per framework over every source's rows.

Each converter reuses the loader the sources' kind already has, handing it the
pooled rows instead of letting it pick a split.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt

from dagnam._core.exceptions import DataPlanError
from dagnam._types import IndexedDataset, NativeSplit, TensorflowDataset
from dagnam.data import ports
from dagnam.data.dataset import DagnamDataset
from dagnam.data.dataset.hooks import _with_collate, _wrap_collate
from dagnam.data.dataset.to_pytorch import audio_binding_options
from dagnam.data.loaders import (
    audio,
    csv as csv_loader,
    flax as flax_loader,
    image_folder,
    tf as tf_loader,
)
from dagnam.data.pictures import transform_picture
from dagnam.training import report_data

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from dagnam.data.loaders.flax import FlaxBatch

#: One row of a built-in dataset: its store, its index there, its class renumbering.
NativeRow = tuple[IndexedDataset, int, "npt.NDArray[np.int64] | None"]


@dataclass(frozen=True)
class LoadedSource:
    """One source's rows and which of them each part takes.

    Exactly one of ``arrays`` (table), ``named`` (table with named inputs),
    ``samples`` (class folder) and ``native`` (built-in dataset, or a table's picture
    column) is set; ``parts`` and ``identities`` index into it.
    """

    position: int
    dataset: DagnamDataset
    binding: dict[str, object]
    kind: str
    identities: list[str]
    parts: dict[str, list[int]]
    arrays: tuple[npt.NDArray[np.generic], npt.NDArray[np.generic]] | None = None
    samples: list[tuple[Path, int]] | None = None
    native: list[NativeRow] | None = None
    #: The inputs by name, and the labels.
    named: tuple[ports.Named, npt.NDArray[np.generic]] | None = None
    #: The transform of each picture input, by name (``input`` for a source with one); ``None``
    #: without one.
    pictures: dict[str, dict[str, object]] | None = None
    #: The labels of a picture table, whose rows are ``native``; ``None`` elsewhere.
    labels: npt.NDArray[np.generic] | None = None


class _PooledRows:
    """Rows of several built-in datasets or picture tables as one indexable dataset."""

    def __init__(
        self,
        rows: list[NativeRow],
        input_kind: object,
        picture_transform: Callable[[object], object] | None = None,
    ) -> None:
        self._rows = rows
        self._picture_transform = picture_transform
        # What a picture transform gives is the sample as it is: the loader moves no axis of it.
        self.input_kind = input_kind if picture_transform is None else None

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> tuple[object, object]:
        store, local, lookup = self._rows[index]
        x, y = cast("tuple[object, object]", store[local])
        if self._picture_transform is not None:
            x = transform_picture(cast("npt.NDArray[np.generic]", x), self._picture_transform)
        return x, y if lookup is None else np.asarray(lookup[np.asarray(y, dtype=np.int64)])


def _digest(identities: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(identities)).encode()).hexdigest()


class DataPool:
    """The sources of a data plan, pooled per split.

    The first loader built writes one ``data`` record per source to the metrics
    log: the rows each part got and a fingerprint of which rows they were.
    """

    def __init__(self, sources: list[LoadedSource], seed: int) -> None:
        self._sources = sources
        self._seed = seed
        self._reported = False

    def _take(self, split: str) -> list[tuple[LoadedSource, list[int]]]:
        taken = [(s, s.parts[split]) for s in self._sources if split in s.parts]
        if not taken:
            raise DataPlanError(f"No source of this plan covers the {split!r} split.")
        if not any(rows for _, rows in taken):
            raise DataPlanError(f"The plan leaves no rows for the {split!r} split.")
        if not self._reported:
            for source in self._sources:
                report_data(
                    position=source.position,
                    rows={part: len(rows) for part, rows in source.parts.items()},
                    fingerprint={
                        part: _digest([source.identities[i] for i in rows])
                        for part, rows in source.parts.items()
                    },
                )
            self._reported = True
        return taken

    @property
    def _kind(self) -> str:
        return self._sources[0].kind

    @staticmethod
    def _arrays(
        taken: list[tuple[LoadedSource, list[int]]],
    ) -> tuple[npt.NDArray[np.generic], npt.NDArray[np.generic]]:
        pairs = [(s.arrays, rows) for s, rows in taken if s.arrays is not None]
        features = np.concatenate(
            [arrays[0][np.array(rows, dtype=np.intp)] for arrays, rows in pairs]
        )
        labels = np.concatenate(
            [arrays[1][np.array(rows, dtype=np.intp)] for arrays, rows in pairs]
        )
        return features, labels

    @staticmethod
    def _named(
        taken: list[tuple[LoadedSource, list[int]]],
    ) -> tuple[ports.Named, npt.NDArray[np.generic]]:
        pairs = [
            (s.named, np.array(rows, dtype=np.intp)) for s, rows in taken if s.named is not None
        ]
        inputs = {
            name: np.concatenate([named[0][name][rows] for named, rows in pairs])
            for name in pairs[0][0][0]
        }
        return inputs, np.concatenate([named[1][rows] for named, rows in pairs])

    def _require_one_input(self) -> None:
        """Refuse named inputs in a converter that would read them as one."""
        if self._kind == "ports":
            raise DataPlanError("Several inputs load in PyTorch only for now.")

    @staticmethod
    def _samples(taken: list[tuple[LoadedSource, list[int]]]) -> list[tuple[Path, int]]:
        return [s.samples[i] for s, rows in taken if s.samples is not None for i in rows]

    def _native_dataset(
        self,
        taken: list[tuple[LoadedSource, list[int]]],
        picture_transform: Callable[[object], object] | None = None,
    ) -> DagnamDataset:
        first = self._sources[0].dataset
        pooled = _PooledRows(
            [s.native[i] for s, rows in taken if s.native is not None for i in rows],
            getattr(first.native_train, "input_kind", None),
            picture_transform,
        )
        return DagnamDataset(
            first.raw_meta,
            first.data_dir,
            _native_train=cast("NativeSplit", pooled),
            _native_test=cast("NativeSplit", pooled),
            _native_val=cast("NativeSplit", pooled),
        )

    def to_pytorch_loader(
        self,
        split: str = "train",
        batch_size: int = 32,
        num_workers: int = 4,
        shuffle: bool | None = None,
        image_size: tuple[int, int] = (224, 224),
        transform: Callable[[object], object] | None = None,
        target_transform: Callable[[object], object] | None = None,
        collate_fn: Callable[[object], object] | None = None,
        batch_transform: Callable[[object], object] | None = None,
        waveform_transform: Callable[[object], object] | None = None,
        spectrogram_transform: Callable[[object], object] | None = None,
        vocab_size: int | None = None,
    ) -> DataLoader[object]:
        """A PyTorch DataLoader over every source's ``split`` rows (see ``DagnamDataset``).

        With named inputs each batch is ``({name: tensor}, target)``.

        ``transform`` reaches a table's pictures as it reaches an image folder's: a PIL image,
        here already resized as the plan says, and what it gives is the sample. A built-in
        dataset's takes it on its ``[H, W, C]`` array. A table's numbers never see it.
        """
        taken = self._take(split)
        shuffle = split == "train" if shuffle is None else shuffle
        first = self._sources[0]
        if self._kind == "native":
            # A table of pictures is pooled as a built-in dataset is, but takes its transform
            # as an image folder does.
            picture_transform = None
            if first.pictures is not None:
                picture_transform, transform = transform, None
            native = self._native_dataset(taken, picture_transform)
            # The pooled rows stand for every part, so nothing is cut from them here.
            return native.to_pytorch_loader(
                split="train" if split == "train" else "test",
                batch_size=batch_size,
                num_workers=num_workers,
                shuffle=shuffle,
                val_ratio=0.0,
                seed=self._seed,
                transform=transform,
                target_transform=target_transform,
                collate_fn=collate_fn,
                batch_transform=batch_transform,
                vocab_size=vocab_size,
            )
        if self._kind == "ports":
            inputs, labels = self._named(taken)
            loader = ports.create_pytorch_loader(
                inputs,
                labels,
                split,
                batch_size,
                num_workers,
                shuffle,
                first.pictures,
                transform,
            )
            return _with_collate(loader, collate_fn, batch_transform)
        if self._kind == "table":
            loader = csv_loader.create_pytorch_loader(
                first.dataset,
                split,
                batch_size,
                num_workers,
                shuffle,
                0.0,
                0.0,
                self._seed,
                arrays=self._arrays(taken),
            )
            return _with_collate(loader, collate_fn, batch_transform)
        if self._kind == "image":
            return image_folder.create_pytorch_loader(
                first.dataset,
                split,
                batch_size,
                num_workers,
                shuffle,
                image_size=image_size,
                transform=transform,
                target_transform=target_transform,
                collate_fn=_wrap_collate(collate_fn, batch_transform),
                samples=self._samples(taken),
            )
        return_waveform, target_length = audio_binding_options(first.binding)
        return audio.create_pytorch_loader(
            first.dataset,
            split,
            batch_size,
            num_workers,
            shuffle,
            target_length=target_length,
            return_waveform=return_waveform,
            waveform_transform=waveform_transform,
            spectrogram_transform=spectrogram_transform,
            target_transform=target_transform,
            collate_fn=_wrap_collate(collate_fn, batch_transform),
            samples=self._samples(taken),
        )

    def to_tensorflow_dataset(
        self,
        split: str = "train",
        batch_size: int = 32,
        shuffle: bool | None = None,
        image_size: tuple[int, int] = (224, 224),
        map_fn: Callable[..., object] | None = None,
        batch_map_fn: Callable[..., object] | None = None,
        vocab_size: int | None = None,
        sequence_length: int | None = None,
    ) -> TensorflowDataset:
        """A ``tf.data.Dataset`` over every source's ``split`` rows."""
        self._require_one_input()
        taken = self._take(split)
        shuffle = split == "train" if shuffle is None else shuffle
        first = self._sources[0].dataset
        if self._kind == "native":
            native = self._native_dataset(taken)
            return native.to_tensorflow_dataset(
                split="train",
                batch_size=batch_size,
                shuffle=shuffle,
                seed=self._seed,
                map_fn=map_fn,
                batch_map_fn=batch_map_fn,
                vocab_size=vocab_size,
                sequence_length=sequence_length,
            )
        if self._kind == "table":
            return tf_loader.create_tensorflow_dataset(
                first,
                split,
                batch_size,
                shuffle,
                0.0,
                0.0,
                self._seed,
                map_fn=map_fn,
                batch_map_fn=batch_map_fn,
                arrays=self._arrays(taken),
            )
        if self._kind == "image":
            return image_folder.create_tensorflow_dataset(
                first,
                split,
                batch_size,
                shuffle,
                seed=self._seed,
                image_size=image_size,
                map_fn=map_fn,
                batch_map_fn=batch_map_fn,
                samples=self._samples(taken),
            )
        return audio.create_tensorflow_dataset(
            first,
            split,
            batch_size,
            shuffle,
            seed=self._seed,
            map_fn=map_fn,
            batch_map_fn=batch_map_fn,
            samples=self._samples(taken),
        )

    def to_flax_dataset(
        self,
        split: str = "train",
        batch_size: int = 32,
        shuffle: bool | None = None,
        image_size: tuple[int, int] = (224, 224),
        transform_fn: Callable[..., Any] | None = None,
        batch_transform_fn: Callable[..., Any] | None = None,
        vocab_size: int | None = None,
        sequence_length: int | None = None,
    ) -> list[FlaxBatch]:
        """Flax batches over every source's ``split`` rows."""
        self._require_one_input()
        taken = self._take(split)
        shuffle = split == "train" if shuffle is None else shuffle
        first = self._sources[0].dataset
        if self._kind == "native":
            native = self._native_dataset(taken)
            return cast(
                "list[FlaxBatch]",
                native.to_flax_dataset(
                    split="train",
                    batch_size=batch_size,
                    shuffle=shuffle,
                    seed=self._seed,
                    transform_fn=transform_fn,
                    batch_transform_fn=batch_transform_fn,
                    vocab_size=vocab_size,
                    sequence_length=sequence_length,
                ),
            )
        if self._kind == "table":
            return flax_loader.create_flax_dataset(
                first,
                split,
                batch_size,
                shuffle,
                0.0,
                0.0,
                self._seed,
                transform_fn=transform_fn,
                batch_transform_fn=batch_transform_fn,
                arrays=self._arrays(taken),
            )
        if self._kind == "image":
            return image_folder.create_flax_dataset(
                first,
                split,
                batch_size,
                shuffle,
                seed=self._seed,
                image_size=image_size,
                transform_fn=transform_fn,
                batch_transform_fn=batch_transform_fn,
                samples=self._samples(taken),
            )
        return audio.create_flax_dataset(
            first,
            split,
            batch_size,
            shuffle,
            seed=self._seed,
            transform_fn=transform_fn,
            batch_transform_fn=batch_transform_fn,
            samples=self._samples(taken),
        )

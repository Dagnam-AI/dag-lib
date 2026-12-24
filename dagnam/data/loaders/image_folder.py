"""Image folder dataset loader for PyTorch.

Loads image classification datasets organized in class-folder structure:
- Split layout: root/{split}/{class}/*.jpg
- Unsplit layout: root/{class}/*.jpg (uses deterministic splits)
"""

from __future__ import annotations

from collections.abc import Callable, Sequence, Sized
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np
import numpy.typing as npt

from dagnam._types import TensorflowDataset
from dagnam.data.loaders.archive import ensure_extracted
from dagnam.data.loaders.media import (
    discover_class_folders,
    number_over_splits,
    renumber,
    resolve_split_dir,
    scan_class_samples,
    select_split_indices,
)
from dagnam.data.loaders.torch_utils import should_pin_memory

if TYPE_CHECKING:
    import jax
    from torch.utils.data import DataLoader, Dataset

    from dagnam.data.dataset._typing import DatasetMixinBase
    from dagnam.data.loaders.flax import FlaxBatch

ImageArray = npt.NDArray[np.float32]
TransformFn = Callable[[object], object]
CollateFn = Callable[[object], object]
ImageTransform = Callable[[ImageArray], ImageArray]
BatchTransform = Callable[["jax.Array", "jax.Array"], tuple["jax.Array", "jax.Array"]]


class TorchVisionTransformsModule(Protocol):
    """TorchVision transform constructors used by this adapter."""

    def Compose(self, transforms: Sequence[TransformFn]) -> TransformFn: ...

    def Resize(self, size: tuple[int, int]) -> TransformFn: ...

    def ToTensor(self) -> TransformFn: ...


class TorchVisionDatasetsModule(Protocol):
    """TorchVision dataset constructors used by this adapter."""

    def ImageFolder(
        self,
        root: str,
        transform: TransformFn | None = None,
        target_transform: TransformFn | None = None,
    ) -> object: ...


class TensorflowImageDatasetFactory(Protocol):
    """Keras image dataset factory surface."""

    def image_dataset_from_directory(
        self,
        directory: str,
        *,
        labels: str,
        label_mode: str,
        batch_size: int | None,
        image_size: tuple[int, int],
        shuffle: bool,
        seed: int,
    ) -> TensorflowDataset: ...


class TensorflowImageKeras(Protocol):
    """Keras namespace used by this adapter."""

    utils: TensorflowImageDatasetFactory


class TensorConstant(Protocol):
    """Indexable TensorFlow constant."""

    def __getitem__(self, index: object) -> object: ...


class TensorflowImageModule(Protocol):
    """TensorFlow module surface used by the image adapter."""

    data: object
    keras: TensorflowImageKeras
    bool: object

    def constant(self, value: object, *, dtype: object) -> TensorConstant: ...


def _load_torchvision() -> tuple[TorchVisionDatasetsModule, TorchVisionTransformsModule]:
    return (
        cast("TorchVisionDatasetsModule", import_module("torchvision.datasets")),
        cast("TorchVisionTransformsModule", import_module("torchvision.transforms")),
    )


def _load_tensorflow() -> TensorflowImageModule:
    return cast("TensorflowImageModule", import_module("tensorflow"))


def _cardinality_to_int(value: object) -> int:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, int):
        return value
    raise TypeError(f"Expected TensorFlow cardinality integer, got {type(value).__name__}")


class _ImageFiles:
    """Chosen ``(path, class)`` pairs, read the way ``ImageFolder`` reads them."""

    def __init__(
        self,
        samples: list[tuple[Path, int]],
        transform: TransformFn,
        target_transform: TransformFn | None,
    ) -> None:
        self._samples = samples
        self._transform = transform
        self._target_transform = target_transform

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> tuple[object, object]:
        path, label = self._samples[index]
        with import_module("PIL.Image").open(path) as image:
            rgb = image.convert("RGB")
        target = label if self._target_transform is None else self._target_transform(label)
        return self._transform(rgb), target


def _tensorflow_files(
    samples: list[tuple[Path, int]],
    image_size: tuple[int, int],
    shuffle: bool,
    seed: int,
) -> TensorflowDataset:
    """Chosen files as ``image_dataset_from_directory`` yields them (float 0..255, unscaled)."""
    tf = cast("Any", _load_tensorflow())

    @tf.autograph.experimental.do_not_convert
    def _read(path: object, label: object) -> tuple[object, object]:
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image = tf.image.resize(image, image_size)
        image.set_shape((*image_size, 3))
        return image, label

    paths = tf.constant([str(path) for path, _ in samples], dtype=tf.string)
    labels = tf.constant([label for _, label in samples], dtype=tf.int32)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    # Every path is shuffled, not a window: pooled files arrive grouped by source and class.
    if shuffle:
        ds = ds.shuffle(buffer_size=max(len(samples), 1), seed=seed)
    return cast("TensorflowDataset", ds.map(_read, num_parallel_calls=tf.data.AUTOTUNE))


def _unit_scale(image: Any, label: object) -> tuple[object, object]:
    """Pixels from 0..255, as TensorFlow decodes and resizes them, to 0..1; float32 stays."""
    return image / 255.0, label


def create_pytorch_loader(
    dagnam_ds: DatasetMixinBase,
    split: str = "train",
    batch_size: int = 32,
    num_workers: int = 4,
    shuffle: bool | None = None,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    image_size: tuple[int, int] = (224, 224),
    transform: TransformFn | None = None,
    target_transform: TransformFn | None = None,
    collate_fn: CollateFn | None = None,
    samples: list[tuple[Path, int]] | None = None,
) -> DataLoader[object]:
    """Create a PyTorch DataLoader from an image-folder dataset.

    Requires ``torchvision`` to be installed.

    Args:
        dagnam_ds: The DagnamDataset instance.
        split: One of 'train', 'val', 'test'.
        batch_size: Batch size for the DataLoader.
        num_workers: Number of data loading workers.
        shuffle: Whether to shuffle. Defaults to True for train.
        val_ratio: Fraction for validation when using deterministic splits.
        test_ratio: Fraction for test when using deterministic splits.
        seed: Random seed for deterministic splitting.
        image_size: Target (height, width) for resizing images.

    Returns:
        A PyTorch DataLoader yielding (image_tensor, label) batches.

    Raises:
        ImportError: If torch or torchvision is not installed.
        FileNotFoundError: If the split directory doesn't exist.
    """
    try:
        from torch.utils.data import DataLoader, Subset
    except ImportError:
        raise ImportError(
            "PyTorch is required for image folder loading. "
            "Install with: pip install dagnam[pytorch]"
        )

    try:
        datasets, transforms = _load_torchvision()
    except ImportError:
        raise ImportError(
            "torchvision is required for image folder loading. "
            "Install with: pip install torchvision"
        )

    if shuffle is None:
        shuffle = split == "train"

    # Build default transforms. Augmentation/normalization are explicit hooks.
    if transform is None:
        transform = transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.ToTensor(),
            ]
        )

    if samples is not None:
        dataset = cast("Dataset[object]", _ImageFiles(samples, transform, target_transform))
    else:
        # Ensure archives are extracted
        data_root = ensure_extracted(dagnam_ds.data_dir)

        # Discover folder layout
        layout = discover_class_folders(data_root)

        if layout.has_explicit_splits:
            # Use explicit split directories
            # Normalize split name: 'val' -> check for 'val' or 'validation'
            split_dir = resolve_split_dir(data_root, split, layout.splits)
            dataset = cast(
                "Dataset[object]",
                datasets.ImageFolder(
                    str(split_dir),
                    transform=transform,
                    target_transform=target_transform,
                ),
            )
            number_over_splits(dataset, layout.class_names)
        else:
            # Unsplit: load all images and use deterministic subset
            base_dataset = cast(
                "Dataset[object]",
                datasets.ImageFolder(
                    str(data_root),
                    transform=transform,
                    target_transform=target_transform,
                ),
            )
            keep = select_split_indices(
                len(cast("Sized", base_dataset)),
                split,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                seed=seed,
            )
            dataset = cast("Dataset[object]", Subset(base_dataset, keep))

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=should_pin_memory(),
        drop_last=(split == "train"),
        collate_fn=collate_fn,
    )
    return loader


def create_tensorflow_dataset(
    dagnam_ds: DatasetMixinBase,
    split: str = "train",
    batch_size: int = 32,
    shuffle: bool | None = None,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    image_size: tuple[int, int] = (224, 224),
    map_fn: Callable[..., object] | None = None,
    batch_map_fn: Callable[..., object] | None = None,
    samples: list[tuple[Path, int]] | None = None,
) -> TensorflowDataset:
    """Create a tf.data.Dataset from an image-folder dataset.

    Uses ``tf.keras.utils.image_dataset_from_directory`` under the hood. When
    the dataset has explicit split directories (``root/{train,val,test}/...``),
    the corresponding directory is loaded. When the dataset is unsplit, a
    deterministic train/val/test partition is computed per the ``seed`` and
    ``val_ratio``/``test_ratio`` arguments.

    Pixels are float32 from 0 to 1, as the PyTorch and Flax loaders give them,
    and ``map_fn`` receives them on that scale.

    Args:
        map_fn: Per-sample map function ``(image, label) -> (image, label)``.
        batch_map_fn: Post-batch map function applied to whole batches.
    """
    from dagnam._types import TensorflowModule

    tf = _load_tensorflow()
    tf_data = cast("TensorflowModule", tf).data
    if shuffle is None:
        shuffle = split == "train"

    ds: TensorflowDataset
    if samples is not None:
        ds = _tensorflow_files(samples, image_size, shuffle, seed)
    else:
        data_root = ensure_extracted(dagnam_ds.data_dir)
        layout = discover_class_folders(data_root)

        if layout.has_explicit_splits:
            split_dir = resolve_split_dir(data_root, split, layout.splits)
            ds = tf.keras.utils.image_dataset_from_directory(
                str(split_dir),
                labels="inferred",
                label_mode="int",
                batch_size=None,
                image_size=image_size,
                shuffle=False,
                seed=seed,
            )
            # Keras numbers this split's folders; a class it lacks would shift the others.
            here = sorted(
                d.name for d in split_dir.iterdir() if d.is_dir() and not d.name.startswith(".")
            )
            if here != layout.class_names:
                raw = cast("Any", tf)
                numbers = [layout.class_names.index(name) for name in here]
                table = raw.constant(numbers, dtype=raw.int32)
                ds = ds.map(
                    lambda image, label: (image, raw.gather(table, label)),
                    num_parallel_calls=tf_data.AUTOTUNE,
                )
        else:
            # Use Keras' validation_split API for a train/val cut, then further
            # split the remaining train into a deterministic test subset.
            # For simplicity and robustness we materialize all samples then apply
            # a stable index partition.
            full: TensorflowDataset = tf.keras.utils.image_dataset_from_directory(
                str(data_root),
                labels="inferred",
                label_mode="int",
                batch_size=None,
                image_size=image_size,
                shuffle=False,
                seed=seed,
            )
            # Count cardinality
            n_raw = tf_data.experimental.cardinality(full).numpy()
            n = _cardinality_to_int(n_raw)
            if n == tf_data.experimental.UNKNOWN_CARDINALITY or n < 0:
                # Fall back to Python iteration for count
                n = sum(1 for _ in full)
            keep_indices = set(
                select_split_indices(
                    int(n),
                    split,
                    val_ratio=val_ratio,
                    test_ratio=test_ratio,
                    seed=seed,
                )
            )
            keep_mask = [i in keep_indices for i in range(int(n))]
            keep_tensor = tf.constant(keep_mask, dtype=tf.bool)

            def _keep_index(index: object, _payload: object) -> object:
                return keep_tensor[index]

            def _drop_index(_index: object, payload: object) -> object:
                return payload

            ds = full.enumerate().filter(_keep_index).map(_drop_index)

        if shuffle:
            ds = ds.shuffle(buffer_size=max(batch_size * 16, 1024), seed=seed)

    # Here for every source of files, and before the caller's own functions see a pixel.
    ds = ds.map(_unit_scale, num_parallel_calls=tf_data.AUTOTUNE)

    if map_fn is not None:
        ds = ds.map(map_fn, num_parallel_calls=tf_data.AUTOTUNE)

    ds = ds.batch(batch_size)

    if batch_map_fn is not None:
        ds = ds.map(batch_map_fn, num_parallel_calls=tf_data.AUTOTUNE)

    return ds.prefetch(tf_data.AUTOTUNE)


def create_flax_dataset(
    dagnam_ds: DatasetMixinBase,
    split: str = "train",
    batch_size: int = 32,
    shuffle: bool | None = None,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    image_size: tuple[int, int] = (224, 224),
    transform_fn: ImageTransform | None = None,
    batch_transform_fn: BatchTransform | None = None,
    samples: list[tuple[Path, int]] | None = None,
) -> list[FlaxBatch]:
    """Create a list of FlaxBatch from an image-folder dataset.

    Reads all images for the split into memory as JAX arrays. For very large
    image datasets prefer ``to_tensorflow_dataset`` (streamed) and convert
    to JAX per batch in the training loop instead.
    """
    try:
        from PIL import Image
    except ImportError:
        raise ImportError(
            "Pillow is required for FLAX image-folder loading. "
            "Install with: pip install dagnam[flax] Pillow"
        )

    from dagnam.data.loaders.flax import build_flax_batches

    if shuffle is None:
        shuffle = split == "train"

    if samples is None:
        data_root = ensure_extracted(dagnam_ds.data_dir)
        layout = discover_class_folders(data_root)

        if layout.has_explicit_splits:
            split_dir = resolve_split_dir(data_root, split, layout.splits)
            samples = renumber(*_gather_image_samples(split_dir), layout.class_names)
        else:
            samples, _classes = _gather_image_samples(data_root)
            samples = [
                samples[i]
                for i in select_split_indices(
                    len(samples),
                    split,
                    val_ratio=val_ratio,
                    test_ratio=test_ratio,
                    seed=seed,
                )
            ]

    height, width = image_size

    def _load_sample(sample: tuple[Path, int]) -> tuple[ImageArray, int]:
        path, label = sample
        # PIL takes (width, height); ``image_size`` is (height, width).
        img = Image.open(path).convert("RGB").resize((width, height))
        arr = cast("ImageArray", np.asarray(img, dtype=np.float32) / 255.0)
        if transform_fn is not None:
            arr = transform_fn(arr)
        return arr, label

    return build_flax_batches(
        samples,
        batch_size,
        _load_sample,
        shuffle=shuffle,
        seed=seed,
        batch_transform_fn=batch_transform_fn,
    )


def _gather_image_samples(root: Path) -> tuple[list[tuple[Path, int]], list[str]]:
    """Enumerate (image_path, class_idx) pairs sorted by class name, then filename.

    Delegates to the cached :func:`scan_class_samples` so the directory tree is
    walked at most once per ``(root, mtime)``.
    """
    return scan_class_samples(root)

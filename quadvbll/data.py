import gzip
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from quadvbll.protocol import (EMNIST_PAIRS, FASHION_MEAN, FASHION_PAIRS, FASHION_STD, VALIDATION_FRACTION, VALIDATION_SEED)

DATA = Path(__file__).resolve().parents[3] / "data"


@dataclass(frozen=True)
class Images:
    x: np.ndarray
    y: np.ndarray


@dataclass(frozen=True)
class TaskData:
    name: str
    pairs: tuple[tuple[int, int], ...]
    train: list[Images]
    validation: list[Images]
    test: list[Images]
    pixel_mean: float
    pixel_std: float


def _idx(path: Path, header: int) -> np.ndarray:
    with gzip.open(path, "rb") as file:
        return np.frombuffer(file.read(), dtype=np.uint8, offset=header).copy()


def _fashion_split(split: str) -> Images:
    prefix = "train" if split == "train" else "t10k"
    folder = DATA / "fashion_mnist"
    pixels = _idx(folder / f"{prefix}-images-idx3-ubyte.gz", 16)
    images = pixels.reshape(-1, 784).astype(np.float32) / 255.0
    labels = _idx(folder / f"{prefix}-labels-idx1-ubyte.gz", 8).astype(np.int64)
    return Images((images - FASHION_MEAN) / FASHION_STD, labels)


def _emnist_split(split: str) -> tuple[Images, float, float]:
    folder = DATA / "emnist"
    pixels = _idx(folder / f"emnist-letters-{split}-images-idx3-ubyte.gz", 16)
    labels = _idx(folder / f"emnist-letters-{split}-labels-idx1-ubyte.gz", 8).astype(np.int64) - 1
    images = np.transpose(pixels.reshape(-1, 28, 28), (0, 2, 1))
    upright = images.reshape(-1, 784).astype(np.float32) / 255.0

    if split == "train":
        values = torch.from_numpy(upright)
        mean = float(values.mean())
        std = float(values.std())
    else:
        _, mean, std = _emnist_split("train")

    normalized = ((upright - mean) / std).astype(np.float32)
    return Images(normalized, labels), mean, std


def _holdout(labels: np.ndarray) -> np.ndarray:
    """Use the same torch RNG and class order for the fixed 10% split."""
    generator = torch.Generator().manual_seed(VALIDATION_SEED)
    chosen = []
    for class_id in np.unique(labels):
        positions = np.flatnonzero(labels == class_id)
        order = torch.randperm(len(positions), generator=generator).numpy()
        count = int(round(VALIDATION_FRACTION * len(positions)))
        chosen.append(positions[order[:count]])
    return np.sort(np.concatenate(chosen))


def _by_pair(images: Images, pairs, indices: np.ndarray | None = None) -> list[Images]:
    selected = (np.ones(len(images.y), dtype=bool) if indices is None
                else np.isin(np.arange(len(images.y)), indices))
    tasks = []
    for first, second in pairs:
        mask = selected & ((images.y == first) | (images.y == second))
        tasks.append(Images(images.x[mask], images.y[mask]))
    return tasks


def load_dataset(name: str) -> TaskData:
    """Return train/validation/test lists ordered by two-class task."""
    if name == "fashion":
        train = _fashion_split("train")
        test = _fashion_split("test")
        pairs = FASHION_PAIRS
        mean, std = FASHION_MEAN, FASHION_STD
    elif name == "emnist":
        train, mean, std = _emnist_split("train")
        test, _, _ = _emnist_split("test")
        pairs = EMNIST_PAIRS
    else:
        raise ValueError(f"unknown dataset {name}")

    validation_indices = _holdout(train.y)
    train_indices = np.setdiff1d(np.arange(len(train.y)), validation_indices)
    return TaskData(
        name, pairs,
        _by_pair(train, pairs, train_indices),
        _by_pair(train, pairs, validation_indices),
        _by_pair(test, pairs),
        mean, std)

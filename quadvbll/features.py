"""Frozen linear (raw + Fourier + bias) and quadratic feature maps."""

from dataclasses import dataclass

import numpy as np

from quadvbll.protocol import (BANDWIDTH_SAMPLE, BANDWIDTH_SEED, CODE_DIM, FOURIER_DIM, FOURIER_SEED, QUAD_DIM, STD_FLOOR)


@dataclass(frozen=True)
class FeatureMap:
    mean: np.ndarray
    scale: np.ndarray
    length: float
    frequency: np.ndarray
    phase: np.ndarray

    def standardize(self, codes: np.ndarray) -> np.ndarray:
        return (np.asarray(codes, dtype=np.float64) - self.mean) / np.maximum(self.scale, STD_FLOOR)

    def linear(self, codes: np.ndarray) -> np.ndarray:
        r = self.standardize(codes)
        raw = r / np.sqrt(CODE_DIM)
        fourier = np.sqrt(2.0 / FOURIER_DIM) * np.cos(r @ self.frequency.T + self.phase)
        bias = np.ones((len(r), 1), dtype=np.float64)
        return np.concatenate([raw, fourier, bias], axis=1)

    def quadratic(self, codes: np.ndarray) -> np.ndarray:
        return quadratic_features(self.standardize(codes))


def _half_precision(values: np.ndarray) -> np.ndarray:
    #Keep the original float16 rounding of task-0 mean and std
    return np.float64(np.float16(np.asarray(values, dtype=np.float64)))


def fit_feature_map(task0_codes: np.ndarray) -> FeatureMap:
    # determine all feature parameters using ONLY task-0 training codes
    codes = np.asarray(task0_codes, dtype=np.float64)
    mean = _half_precision(np.mean(codes, axis=0))
    scale = _half_precision(np.std(codes, axis=0, ddof=0))
    standardized = (codes - mean) / np.maximum(scale, STD_FLOOR)

    # Median-distance Fourier bandwidth; order and seeds are fixed.
    rng = np.random.default_rng(BANDWIDTH_SEED)
    sample = standardized[rng.permutation(len(standardized))[:min(BANDWIDTH_SAMPLE, len(standardized))]]
    squared_norm = np.sum(sample * sample, axis=1)
    distances = squared_norm[:, None] + squared_norm[None, :] - 2.0 * (sample @ sample.T)
    median = float(np.median(distances[np.triu_indices(len(sample), k=1)]))
    length = 1.0 if (not np.isfinite(median) or median <= 0.0) else float(np.sqrt(median))
    length = float(np.float32(length))  # original bandwidth rounding

    rng = np.random.default_rng(FOURIER_SEED)
    frequency = rng.standard_normal((FOURIER_DIM, CODE_DIM)) / length
    phase = rng.uniform(0.0, 2.0 * np.pi, size=FOURIER_DIM)
    return FeatureMap(mean, scale, length, frequency, phase)


def quadratic_features(standardized: np.ndarray) -> np.ndarray:
    r = np.asarray(standardized, dtype=np.float64)
    rows, cols = np.triu_indices(CODE_DIM, k=1)
    out = np.empty((len(r), QUAD_DIM), dtype=np.float64)
    scale = 1.0 / CODE_DIM

    # Chunk to limit temporary matrix memory on EMNIST
    for start in range(0, len(r), 4096):
        block = r[start:start + 4096]
        stop = start + len(block)
        out[start:stop, :CODE_DIM] = block * block * scale
        out[start:stop, CODE_DIM:] = np.sqrt(2.0) * block[:, rows] * block[:, cols] * scale
    return out

from __future__ import annotations
import numpy as np

from quadvbll.features import quadratic_features
from quadvbll.objective import loss_and_gradient, unpack
from quadvbll.protocol import CODE_DIM, LINEAR_DIM, QUAD_DIM


def check_quadratic_identity() -> None:
    generator = np.random.default_rng(0)
    standardized = generator.normal(size=(5, CODE_DIM))
    matrix = generator.normal(size=(CODE_DIM, CODE_DIM))
    matrix = 0.5 * (matrix + matrix.T)
    rows, cols = np.triu_indices(CODE_DIM, k=1)
    packed = np.concatenate([np.diag(matrix), np.sqrt(2.0) * matrix[rows, cols]])
    formed = quadratic_features(standardized) @ packed
    direct = np.einsum("ni,ij,nj->n", standardized, matrix, standardized) / CODE_DIM
    gap = float(np.max(np.abs(formed - direct)))
    if gap > 1e-8:
        raise RuntimeError(f"quadratic feature identity failed ({gap})")


def check_gradient() -> None:
    generator = np.random.default_rng(1)
    count, classes = 12, 2
    linear = generator.normal(size=(count, LINEAR_DIM))
    standardized = generator.normal(size=(count, CODE_DIM))
    quad = quadratic_features(standardized)
    labels = generator.integers(0, classes, size=count)
    mean = 0.01 * generator.normal(size=(classes, LINEAR_DIM))
    variance = np.full(classes, 0.7)
    quad_mean = 0.01 * generator.normal(size=(classes, QUAD_DIM))
    free_linear = np.ones(classes, dtype=bool)
    free_quad = np.ones(classes, dtype=bool)
    energy = np.sum(linear * linear, axis=1)
    value, gradient, _probability = loss_and_gradient(
        linear, quad, energy, labels, mean, variance, quad_mean, free_linear, free_quad, True)
    step = 1e-6

    def at(flat):
        held = unpack(flat, mean, variance, quad_mean, free_linear, free_quad, True, clip=False)
        loss, _grad, _prob = loss_and_gradient(linear, quad, energy, labels, *held, free_linear, free_quad, True)
        return loss

    base = np.concatenate([mean.ravel(), variance, quad_mean.ravel()])
    for index in (0, mean.size, mean.size + variance.size):
        plus, minus = base.copy(), base.copy()
        plus[index] += step
        minus[index] -= step
        numerical = (at(plus) - at(minus)) / (2.0 * step)
        if abs(numerical - gradient[index]) > 1e-4:
            raise RuntimeError(f"gradient mismatch at {index}: {numerical} versus {gradient[index]}")
    if not np.isfinite(value):
        raise RuntimeError("the loss is not finite")


if __name__ == "__main__":
    check_quadratic_identity()
    check_gradient()
    print("checks passed")

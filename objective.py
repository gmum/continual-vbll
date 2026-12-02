"""Jensen VBLL training objective, analytic gradients and Hessian products"""

from __future__ import annotations
import numpy as np
from quadvbll.features import quadratic_features
from quadvbll.protocol import BOUND_TOLERANCE, LINEAR_DIM, VARIANCE_MAX, VARIANCE_MIN


def pack(mean, variance, quad, free_linear, free_quad, learn_variance: bool) -> np.ndarray:
    """Flatten only the parameters that the current task may optimize"""
    parts = [np.asarray(mean, dtype=np.float64)[free_linear].ravel()]
    if learn_variance:
        parts.append(np.asarray(variance, dtype=np.float64)[free_linear])
    if np.any(free_quad):
        parts.append(np.asarray(quad, dtype=np.float64)[free_quad].ravel())
    return np.concatenate(parts)

def unpack(flat, mean, variance, quad, free_linear, free_quad, learn_variance: bool, clip: bool):
    mean = np.array(mean, dtype=np.float64, copy=True)
    variance = np.array(variance, dtype=np.float64, copy=True)
    quad = np.array(quad, dtype=np.float64, copy=True)
    cursor = 0
    count = int(np.sum(free_linear))
    mean[free_linear] = flat[cursor:cursor + count * LINEAR_DIM].reshape(count, LINEAR_DIM)
    cursor += count * LINEAR_DIM
    if learn_variance:
        values = np.asarray(flat[cursor:cursor + count], dtype=np.float64)
        variance[free_linear] = np.clip(values, VARIANCE_MIN, VARIANCE_MAX) if clip else values
        cursor += count
    qcount = int(np.sum(free_quad))
    if qcount:
        width = quad.shape[1]
        quad[free_quad] = flat[cursor:cursor + qcount * width].reshape(qcount, width)
    return mean, variance, quad


def loss_and_gradient(linear, quad_rows, energy, labels, mean, variance, quad_mean, free_linear, free_quad, learn_variance: bool):
    # full-history negative Jensen bound plus KL
    total = 0.0
    probability = np.empty((len(labels), len(mean)), dtype=np.float64)
    mean_gradient = np.zeros_like(mean)
    variance_gradient = np.zeros(len(mean))
    quad_gradient = np.zeros_like(quad_mean)
    for start in range(0, len(labels), 4096):
        stop = min(len(labels), start + 4096)
        target = labels[start:stop]
        psi = linear[start:stop]
        rows = None if quad_rows is None else quad_rows[start:stop]
        eta = psi @ mean.T if rows is None else psi @ mean.T + rows @ quad_mean.T
        lifted = eta + (0.5 * energy[start:stop, None] * variance[None, :]) if learn_variance else eta
        shift = np.max(lifted, axis=1, keepdims=True)
        shifted = np.exp(lifted - shift)
        normalizer = np.sum(shifted, axis=1, keepdims=True)
        probs = shifted / normalizer
        probability[start:stop] = probs
        total += float(np.sum(shift.ravel() + np.log(normalizer.ravel()) - eta[np.arange(len(target)), target]))
        residual = probs.copy()
        residual[np.arange(len(target)), target] -= 1.0
        mean_gradient += residual.T @ psi
        if rows is not None and np.any(free_quad):
            quad_gradient += residual.T @ rows
        if learn_variance:
            variance_gradient += 0.5 * np.sum(probs * energy[start:stop, None], axis=0)
    if learn_variance:
        chosen = variance[free_linear]
        total += 0.5 * (float(np.sum(mean[free_linear] ** 2)) + LINEAR_DIM * float(np.sum(chosen - 1.0 - np.log(chosen))))
        mean_gradient[free_linear] += mean[free_linear]
        variance_gradient[free_linear] += 0.5 * LINEAR_DIM * (1.0 - 1.0 / variance[free_linear])
    else:
        total += 0.5 * float(np.sum(mean[free_linear] ** 2))
        mean_gradient[free_linear] += mean[free_linear]
    if np.any(free_quad):
        total += 0.5 * float(np.sum(quad_mean[free_quad] ** 2))
        quad_gradient[free_quad] += quad_mean[free_quad]
    gradient = pack(mean_gradient, variance_gradient, quad_gradient, free_linear, free_quad, learn_variance)
    return float(total), gradient, probability


def hessian_product(linear, quad_rows, energy, probability, mean, variance, quad_mean, direction, free_linear, free_quad, learn_variance: bool):
    # hessian product for Newton refinement
    d_mean, d_variance, d_quad = unpack(direction, np.zeros_like(mean), np.zeros_like(variance), np.zeros_like(quad_mean), free_linear, free_quad, learn_variance, clip=False)
    mean_product = np.array(d_mean, copy=True)
    variance_product = np.zeros(len(mean))
    quad_product = np.array(d_quad, copy=True)
    if learn_variance:
        variance_product[free_linear] = (LINEAR_DIM / (2.0 * variance[free_linear] ** 2)) * d_variance[free_linear]
    for start in range(0, len(probability), 4096):
        stop = min(len(probability), start + 4096)
        psi = linear[start:stop]
        rows = None if quad_rows is None else quad_rows[start:stop]
        mixed = psi @ d_mean.T
        if rows is not None and np.any(free_quad):
            mixed = mixed + rows @ d_quad.T
        if learn_variance:
            mixed = mixed + 0.5 * energy[start:stop, None] * d_variance[None, :]
        probs = probability[start:stop]
        centered = mixed - np.sum(probs * mixed, axis=1, keepdims=True)
        weighted = probs * centered
        mean_product += weighted.T @ psi
        if rows is not None and np.any(free_quad):
            quad_product += weighted.T @ rows
        if learn_variance:
            variance_product += 0.5 * np.sum(weighted * energy[start:stop, None], axis=0)
    return pack(mean_product, variance_product, quad_product, free_linear, free_quad, learn_variance)


def bound_residual(gradient: np.ndarray, variance: np.ndarray) -> np.ndarray:
    residual = np.array(gradient, dtype=np.float64, copy=True)
    lower = variance <= VARIANCE_MIN * (1.0 + BOUND_TOLERANCE)
    upper = variance >= VARIANCE_MAX * (1.0 - BOUND_TOLERANCE)
    residual[lower] = np.minimum(gradient[lower], 0.0)
    residual[upper] = np.maximum(gradient[upper], 0.0)
    return residual


def kkt(gradient, variance, mean, quad, free_linear, free_quad, learn_variance: bool) -> float:
    d_mean, d_variance, d_quad = unpack(gradient, np.zeros_like(mean), np.zeros_like(variance), np.zeros_like(quad), free_linear, free_quad, learn_variance, clip=False)
    parts = [float(np.max(np.abs(d_mean[free_linear])))]
    if learn_variance:
        parts.append(float(np.max(np.abs(bound_residual(d_variance[free_linear], variance[free_linear])))))
    if np.any(free_quad):
        parts.append(float(np.max(np.abs(d_quad[free_quad]))))
    return float(max(parts))

def quadratic_from_linear(linear: np.ndarray) -> np.ndarray:
    standardized = linear[:, :128] * np.sqrt(128.0)
    return quadratic_features(standardized)

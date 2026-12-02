"""float64 L-BFGS-B solver with Newton refinement"""

from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from quadvbll.objective import hessian_product, kkt, loss_and_gradient, pack, unpack
from quadvbll.protocol import ARMIJO, KKT_LIMIT, LINE_SEARCH_STEPS, LINEAR_SOLVER, LOSS_DECREASE, QUADRATIC_SOLVER, VARIANCE_MAX, VARIANCE_MIN


def _cap(direction: np.ndarray, gradient: np.ndarray) -> np.ndarray:
    gradient_norm = float(np.linalg.norm(gradient))
    direction_norm= float(np.linalg.norm(direction))
    if direction_norm == 0.0 or gradient_norm == 0.0 or direction_norm <= gradient_norm:
        return direction.copy()
    return direction * (gradient_norm / direction_norm)


def _call(flat, linear, quad, energy, labels, mean, variance, quad_mean, free_linear, free_quad, learn_variance):
    held = unpack(flat, mean, variance, quad_mean, free_linear, free_quad, learn_variance, clip=True)
    value, gradient, probability = loss_and_gradient(linear, quad, energy, labels, *held, free_linear, free_quad, learn_variance)
    return value, gradient, probability, held

def _bounds(mean, quad_mean, free_linear, free_quad, learn_variance):
    count = int(np.sum(free_linear))
    bounds = [(None, None)] * (count * mean.shape[1])
    if learn_variance:
        bounds += [(float(VARIANCE_MIN), float(VARIANCE_MAX))] * count
    if np.any(free_quad):
        bounds += [(None, None)] * (int(np.sum(free_quad)) * quad_mean.shape[1])
    return bounds

def _newton(point, linear, quad, energy, labels, mean, variance, quad_mean, free_linear, free_quad, learn_variance, steps, conjugate_steps):
    value, gradient, probability, held = _call(point, linear, quad, energy, labels, mean, variance, quad_mean, free_linear, free_quad, learn_variance)
    for _outer in range(steps):
        if kkt(gradient, held[1], held[0], held[2], free_linear, free_quad, learn_variance) <= KKT_LIMIT:
            break
        residual = -gradient
        direction = np.zeros_like(residual)
        conjugate = residual.copy()
        curvature = float(np.dot(residual, residual))
        if curvature <= 0.0:
            break
        for _step in range(min(conjugate_steps, len(point))):
            product = hessian_product(linear, quad, energy, probability, held[0], held[1], held[2], conjugate, free_linear, free_quad, learn_variance)
            denominator = float(np.dot(conjugate, product))
            if denominator <= 1e-12:
                break
            alpha = curvature / denominator
            direction = direction + alpha * conjugate
            residual = residual - alpha * product
            next_curvature = float(np.dot(residual, residual))
            if next_curvature <= 1e-16 * curvature:
                break
            conjugate = residual + (next_curvature / max(curvature, 1e-30)) * conjugate
            curvature = next_curvature
        step = _cap(direction, gradient)
        slope = float(np.dot(gradient, step))
        if slope >= 0.0:
            break
        alpha = 1.0
        accepted = False
        for _line in range(LINE_SEARCH_STEPS):
            trial = point + alpha * step
            trial_value, trial_gradient, trial_probability, trial_held = _call(
                trial, linear, quad, energy, labels, mean, variance, quad_mean, free_linear, free_quad, learn_variance)
            if trial_value <= value + ARMIJO * alpha * slope:
                point, value, gradient, probability, held = trial, trial_value, trial_gradient, trial_probability, trial_held
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
    return point, value, gradient, held

def minimize_objective(linear, quad, labels, mean, variance, quad_mean, free_linear, free_quad, learn_variance: bool, name: str) -> dict:
    """fit free head parameters with the original solver settings"""
    energy = np.sum(linear * linear, axis=1)
    settings = QUADRATIC_SOLVER if np.any(free_quad) else LINEAR_SOLVER
    start = pack(mean, variance, quad_mean, free_linear, free_quad, learn_variance)
    bounds = _bounds(mean, quad_mean, free_linear, free_quad, learn_variance)
    point = np.array(start, dtype=np.float64, copy=True)
    spent = 0
    previous = np.inf

    def objective(flat):
        value, gradient, _probability, _held = _call(flat, linear, quad, energy, labels, mean, variance, quad_mean, free_linear, free_quad, learn_variance)
        return value, gradient
    while spent < settings["max_iterations"]:
        result = minimize(
            objective, point, method="L-BFGS-B", jac=True, bounds=bounds,
            options={
                "maxiter": settings["max_iterations"] - spent,
                "gtol": settings["gtol"],
                "ftol": settings["ftol"],
                "maxfun": settings["max_evaluations"],
            },
        )
        point = np.asarray(result.x, dtype=np.float64)
        spent += max(int(result.nit), 0)
        value, gradient, _probability, held = _call(point, linear, quad, energy, labels, mean, variance, quad_mean, free_linear, free_quad, learn_variance)
        current = kkt(gradient, held[1], held[0], held[2], free_linear, free_quad, learn_variance)
        print(f"{name}: L-BFGS iterations {int(result.nit)}, KKT {current:.3e}", flush=True)
        if current <= KKT_LIMIT or spent >= settings["max_iterations"] or int(result.nit) <= 0 or value >= previous - LOSS_DECREASE:
            break
        previous = value
    if kkt(gradient, held[1], held[0], held[2], free_linear, free_quad, learn_variance) > KKT_LIMIT:
        point, value, gradient, held = _newton(
            point, linear, quad, energy, labels, mean, variance, quad_mean, free_linear, free_quad, learn_variance,
            settings["newton_steps"], settings["conjugate_steps"])
    current = kkt(gradient, held[1], held[0], held[2], free_linear, free_quad, learn_variance)
    print(f"{name}: done, KKT {current:.3e}", flush=True)
    return dict(mean=held[0], variance=held[1], quad=held[2], loss=float(value), kkt=float(current), iterations=int(spent))

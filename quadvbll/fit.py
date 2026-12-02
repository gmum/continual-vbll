"""
Frozen:   train new classes, freeze all old parameters.
Adaptive: train new linear posteriors AND all quadratic means.
Linear:   joint linear VBLL on the final task (no quadratic block).
Joint:    joint quadratic VBLL on the final task (Fashion only).
MAP:      joint quadratic softmax MAP on the final task.
"""

from dataclasses import dataclass

import numpy as np

from quadvbll.data import TaskData, load_dataset
from quadvbll.encoder import encode, train_encoder
from quadvbll.evaluate import predict
from quadvbll.features import FeatureMap, fit_feature_map, quadratic_features
from quadvbll.optimize import minimize_objective
from quadvbll.protocol import CODE_DIM, KKT_LIMIT, LINEAR_DIM, QUAD_DIM


@dataclass
class Head:
    mean: np.ndarray
    variance: np.ndarray
    quad: np.ndarray


@dataclass
class Prepared:
    data: TaskData
    feature_map: FeatureMap
    train_linear: list[np.ndarray]
    eval_linear: list[np.ndarray]
    eval_labels: list[np.ndarray]


def prepare(dataset: str, seed: int, split: str = "validation") -> Prepared:
    data = load_dataset(dataset)
    n_classes = 10 if dataset == "fashion" else 26
    encoder = train_encoder(data.train[0].x, data.train[0].y, seed, n_classes)

    train_codes = [encode(encoder, task.x) for task in data.train]
    features = fit_feature_map(train_codes[0])
    evaluation = data.validation if split == "validation" else data.test

    return Prepared(
        data=data,
        feature_map=features,
        train_linear=[features.linear(codes) for codes in train_codes],
        eval_linear=[features.linear(encode(encoder, task.x)) for task in evaluation],
        eval_labels=[task.y for task in evaluation])


def _history(prepared: Prepared, task: int):
    linear = np.concatenate(prepared.train_linear[:task + 1])
    labels = np.concatenate([prepared.data.train[i].y for i in range(task + 1)])
    return linear, labels


def _seen_evaluation(prepared: Prepared, task: int):
    linear = np.concatenate(prepared.eval_linear[:task + 1])
    labels = np.concatenate(prepared.eval_labels[:task + 1])
    return linear, labels


def _prior(n_classes: int) -> Head:
    return Head(
        np.zeros((n_classes, LINEAR_DIM)),
        np.ones(n_classes),
        np.zeros((n_classes, QUAD_DIM)))


def _extend(head: Head) -> Head:
    # keeping old params
    return Head(
        np.vstack([head.mean, np.zeros((2, LINEAR_DIM))]),
        np.concatenate([head.variance, np.ones(2)]),
        np.vstack([head.quad, np.zeros((2, QUAD_DIM))]))


def _masks(n_classes: int, rule: str):
    all_classes = np.ones(n_classes, dtype=bool)
    no_classes = np.zeros(n_classes, dtype=bool)
    if rule == "joint":
        return all_classes, all_classes.copy(), True
    if rule == "map":
        return all_classes, all_classes.copy(), False
    if rule == "linear":
        return all_classes, no_classes, True

    new_linear = np.zeros(n_classes, dtype=bool)
    new_linear[-2:] = True
    if rule == "frozen":
        return new_linear, new_linear.copy(), True
    if rule == "adaptive":
        return new_linear, all_classes, True
    raise ValueError(f"unknown rule {rule}")


def _quadratic_rows(linear: np.ndarray) -> np.ndarray:
    return quadratic_features(linear[:, :CODE_DIM] * np.sqrt(CODE_DIM))


def fit_rule(prepared: Prepared, rule: str) -> list[dict]:
    last_task = len(prepared.data.pairs) - 1
    joint_fit = rule in ("joint", "map", "linear")
    tasks = (last_task,) if joint_fit else range(last_task + 1)
    head = None
    results = []

    for task in tasks:
        n_classes = 2 * (task + 1)
        if joint_fit or head is None:
            start = _prior(n_classes)
        else:
            start = _extend(head)

        free_linear, free_quad, learn_variance = _masks(n_classes, rule)
        linear, labels = _history(prepared, task)
        quad = None if rule == "linear" else _quadratic_rows(linear)

        solved = minimize_objective(
            linear, quad, labels,
            start.mean, start.variance, start.quad,
            free_linear, free_quad, learn_variance,
            f"{prepared.data.name} {rule} task {task}")
        if solved["kkt"] > KKT_LIMIT:
            raise RuntimeError(
                f"{rule} task {task} finished above the KKT certificate "
                f"({solved['kkt']:.3e})")
        head = Head(solved["mean"], solved["variance"], solved["quad"])

        # Evaluate against ALL classes seen so far, not just the current pair
        eval_linear, eval_labels = _seen_evaluation(prepared, task)
        eval_quad = None if rule == "linear" else _quadratic_rows(eval_linear)
        metrics = predict(
            eval_linear, eval_quad, eval_labels,
            head.mean, None if rule == "linear" else head.quad)
        metrics.update(task=task, rule=rule, kkt=solved["kkt"])
        results.append(metrics)
        print(f"{prepared.data.name} {rule} task {task}: "
            f"accuracy {metrics['accuracy']:.4f}, NLL {metrics['nll']:.4f}",
            flush=True)
        del quad, eval_quad

    return results


def run_comparison(
    dataset: str,
    seed: int,
    split: str = "validation",
    rules: tuple[str, ...] = ("linear", "frozen", "adaptive", "joint", "map")) -> list[dict]:
    """Run each rule on the SAME encoder and task-0 feature map."""
    if dataset == "emnist":
        rules = tuple(rule for rule in rules if rule != "joint")

    prepared = prepare(dataset, seed, split)
    results = []
    for rule in rules:
        for metrics in fit_rule(prepared, rule):
            results.append(dict(dataset=dataset, seed=seed, split=split, **metrics))
    return results

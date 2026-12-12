"""Re-evaluation of saved historical checkpoints."""

import pickle
from pathlib import Path

import numpy as np

from quadvbll.evaluate import predict
from quadvbll.features import quadratic_features
from quadvbll.protocol import CODE_DIM, KKT_LIMIT

RESULTS = Path(__file__).resolve().parent / "results"
SEEDS = (0, 1, 2)


def _load(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    return pickle.loads(path.read_bytes())


def _features(dataset: str, seed: int):
    if dataset == "fashion":
        path = RESULTS / "experiment_73" / "checkpoints" / f"seed{seed}_features.npz"
    else:
        path = RESULTS / "experiment_84" / "features" / f"seed{seed}_features.npz"
    saved = np.load(path)
    return np.asarray(saved["validation"], dtype=np.float64), saved["valid_y"].astype(np.int64)


def _task(saved, mode: str, task: int):
    tasks = saved["modes"][mode]["tasks"]
    if task in tasks:
        return tasks[task]
    if str(task) in tasks:
        return tasks[str(task)]
    raise KeyError(f"{mode} has no task {task}")


def _certificate(record: dict, name: str) -> None:
    if float(record["kkt"]) > KKT_LIMIT or str(record["level"]) not in ("HISTORICAL", "STRICT"):
        raise RuntimeError(
            f"{name} is not certified (kkt {record['kkt']:.3e}, level {record['level']})")


def _stored_accuracy(record: dict) -> float:
    accuracy = record["accuracy"]
    return float(accuracy["accuracy"] if isinstance(accuracy, dict) else accuracy)


def score_saved(psi: np.ndarray, labels: np.ndarray, mean: np.ndarray, quad: np.ndarray) -> float:
    """Use exactly the same mean-score softmax as a fresh model."""
    seen = np.arange(mean.shape[0])
    mask = np.isin(labels, seen)
    psi = psi[mask]
    labels = labels[mask]
    quadratic = quadratic_features(psi[:, :CODE_DIM] * np.sqrt(CODE_DIM))
    return float(predict(psi, quadratic, labels, mean, quad)["accuracy"])


def _trajectory_path(dataset: str, seed: int) -> Path:
    if dataset == "fashion":
        experiment = 95 if seed == 0 else 96
    else:
        experiment = 97 if seed == 0 else 98
    return RESULTS / f"experiment_{experiment}" / "checkpoints" / f"seed{seed}.pkl"


def _joint_path(seed: int) -> Path:
    experiment = 93 if seed == 0 else 94
    return RESULTS / f"experiment_{experiment}" / "checkpoints" / f"seed{seed}.pkl"


def _verified_row(dataset, seed, rule, psi, labels, record, stored_accuracy=None):
    """Check the saved certificate and accuracy before reporting a row."""
    name = f"{dataset} {rule} seed {seed}"
    _certificate(record, name)
    measured = score_saved(psi, labels, record["mean"], record["quad"])
    stored = _stored_accuracy(record) if stored_accuracy is None else float(stored_accuracy)
    if abs(measured - stored) > 1e-8:
        raise RuntimeError(f"{name} rescored {measured:.10f}, checkpoint {stored:.10f}")
    return dict(
        dataset=dataset, seed=seed, rule=rule, accuracy=measured,
        kkt=float(record["kkt"]), level=str(record["level"]))


def rescore(dataset: str, seed: int) -> list[dict]:
    """Rescore the saved sequential heads and available joint references."""
    last_task = 4 if dataset == "fashion" else 12
    psi, labels = _features(dataset, seed)
    trajectory = _load(_trajectory_path(dataset, seed))
    rows = []

    for mode, rule in (("FROZEN", "frozen"), ("ADAPTIVE", "adaptive")):
        record = _task(trajectory, mode, last_task)
        rows.append(_verified_row(dataset, seed, rule, psi, labels, record))

    if dataset == "fashion":
        joint = _load(_joint_path(seed))
        for method, rule in (
            ("POOLED-QUAD", "joint"),
            ("SEQUENTIAL-QUAD", "sequential"),
            ("QUADRATIC-MAP", "map")):
            record = joint["methods"][method]
            rows.append(_verified_row(dataset, seed, rule, psi, labels, record))
    else:
        joint = _load(RESULTS / "experiment_99" / "checkpoints" / f"seed{seed}.pkl")
        rows.append(_verified_row(
            dataset, seed, "map", psi, labels, joint["solved"],
            stored_accuracy=joint["scored"]["accuracy"]))
    return rows


def rescore_encoder_b() -> list[dict]:
    """Rescore the joint encoder-B heads on their saved validation features."""
    folder = RESULTS / "encoder_b"
    if not folder.is_dir():
        print("Encoder-B checkpoints are not included.", flush=True)
        return []
    rows = []
    for dataset in ("fashion", "emnist"):
        for seed in SEEDS:
            saved = np.load(folder / dataset / f"seed{seed}_features.npz")
            psi = np.asarray(saved["valid_psi"], dtype=np.float64)
            labels = saved["valid_y"].astype(np.int64)
            for rule, filename in (("linear", "linear"), ("map", "map"), ("joint", "quad")):
                path = folder / dataset / f"seed{seed}_{filename}.pkl"
                if not path.exists():
                    print(f"{dataset} encoder B {rule} seed {seed}: not saved", flush=True)
                    continue
                record = _load(path)
                name = f"{dataset} encoder B {rule} seed {seed}"
                measured = score_saved(psi, labels, record["mean"], record.get("quad"))
                stored = float(record["accuracy"])
                if abs(measured - stored) > 1e-8:
                    raise RuntimeError(
                        f"{name} rescored {measured:.10f}, checkpoint {stored:.10f}")
                rows.append(dict(
                    dataset=dataset, seed=seed, encoder="B", rule=rule,
                    accuracy=measured, kkt=float(record["kkt"]), level=str(record["level"])))
    return rows


def rescore_all() -> list[dict]:
    rows = []
    for dataset in ("fashion", "emnist"):
        for seed in SEEDS:
            current = rescore(dataset, seed)
            rows.extend(current)
            for item in current:
                print(
                    f"{item['dataset']} {item['rule']} seed {item['seed']}: "
                    f"{item['accuracy']:.4f} {item['level']}",
                    flush=True)
    for item in rescore_encoder_b():
        rows.append(item)
        print(
            f"{item['dataset']} encoder B {item['rule']} seed {item['seed']}: "
            f"{item['accuracy']:.4f} {item['level']}",
            flush=True)
    return rows

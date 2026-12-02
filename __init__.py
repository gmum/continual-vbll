"""Experiments on frozen reprezentation"""

from quadvbll.protocol import DATASETS


def run_comparison(
    dataset,
    seed,
    split="validation",
    rules=("linear", "frozen", "adaptive", "joint", "map")):
    from quadvbll.fit import run_comparison as run
    return run(dataset, seed, split, rules)

__all__ = ["DATASETS", "run_comparison"]

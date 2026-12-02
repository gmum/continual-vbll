"""Class-incremental accuracy, mean-score NLL and error types"""

import numpy as np


def predict(linear, quad, labels, mean, quad_mean) -> dict:
    """Evaluate all classes seen so far, without a task identifier"""
    scores = linear @ mean.T
    if quad is not None and quad_mean is not None:
        scores = scores + quad @ quad_mean.T

    shifted = scores - np.max(scores, axis=1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    predictions = np.argmax(scores, axis=1)

    result = {
        "accuracy": float(np.mean(predictions == labels)),
        "nll": float(-np.mean(log_probs[np.arange(len(labels)), labels])),
        "n": int(len(labels)),
    }

    # Each new task introduces two classes. All earlier classes are "old".
    n_old = mean.shape[0] - 2
    if n_old <= 0:
        result.update(old_to_old=None, old_to_new=None, new_to_old=None)
        return result

    old = labels < n_old
    new = labels >= n_old
    result.update(
        old_to_old=float(np.mean((predictions[old] < n_old) & (predictions[old] != labels[old]))),
        old_to_new=float(np.mean(predictions[old] >= n_old)),
        new_to_old=float(np.mean(predictions[new] < n_old)))
    return result

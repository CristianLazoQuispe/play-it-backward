"""Standard recognition metrics, computed from saved validation logits."""

from __future__ import annotations

import numpy as np

# Student's t two-sided 95% multipliers, indexed by the NUMBER OF OBSERVATIONS (so the entry for n
# is t(n-1)). A shorter version of this table once lived in `evaluation/pairs.py` and fell back to
# 1.96 -- the normal quantile -- for any n it did not list, silently. It stopped at 5, so a six-seed
# experiment would have been handed 1.96
# where t(5) is 2.571: an interval 31% too narrow, with no message. Every published run here is three
# seeds, so nothing is invalidated; the next experiment that adds seeds is the one this protects.
_T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306,
        10: 2.262, 11: 2.228, 12: 2.201, 13: 2.179, 14: 2.160, 15: 2.145, 16: 2.131,
        17: 2.120, 18: 2.110, 19: 2.101, 20: 2.093, 21: 2.086, 22: 2.080, 23: 2.074,
        24: 2.069, 25: 2.064, 26: 2.060, 27: 2.056, 28: 2.052, 29: 2.048, 30: 2.045}


def t95(n: int) -> float:
    """The two-sided 95% Student's t multiplier for `n` observations, i.e. t(n-1)."""
    if n < 2:
        raise ValueError(f"a t interval needs at least 2 observations; got {n}")
    return _T95.get(n, 1.96)


def top_k_accuracy(logits: np.ndarray, labels: np.ndarray, k: int = 1) -> float:
    if k == 1:
        return float((logits.argmax(1) == labels).mean())
    # argsort, not argpartition. `argpartition` returns an ARBITRARY member of a tied set, so a clip
    # whose true class ties for k-th place counted or did not depending on an implementation
    # detail. The cached dumps are quantised to multiples of 2^-9 by AMP, so exact ties are common:
    # measured on B2/2731/seed42 val, top-5 read 0.9671972 with argpartition and 0.9672943 with
    # argsort -- one clip, and which arm gains it is arbitrary.
    top = np.argsort(-logits, axis=1, kind="stable")[:, :k]
    return float((top == labels[:, None]).any(axis=1).mean())


def macro_f1(logits: np.ndarray, labels: np.ndarray) -> float:
    """Unweighted mean F1 over the classes that actually appear in the labels."""
    pred = logits.argmax(1)
    scores = []
    for c in np.unique(labels):
        tp = int(((pred == c) & (labels == c)).sum())
        fp = int(((pred == c) & (labels != c)).sum())
        fn = int(((pred != c) & (labels == c)).sum())
        denom = 2 * tp + fp + fn
        scores.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(scores))


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def mean_reciprocal_rank(logits: np.ndarray, labels: np.ndarray) -> float:
    """Mean of 1 / rank of the true class, ties counted against it. 1.0 = always top-1."""
    true = logits[np.arange(len(labels)), labels][:, None]
    rank = (logits >= true).sum(axis=1)
    return float((1.0 / rank).mean())


def mean_max_confidence(logits: np.ndarray) -> float:
    """Mean of the largest softmax probability: how sure the model says it is, right or wrong."""
    return float(softmax(logits).max(axis=1).mean())


def predictive_entropy(logits: np.ndarray) -> float:
    """Mean entropy of the softmax, divided by log C so 1.0 is uniform and 0.0 is one-hot."""
    p = softmax(logits)
    entropy = -(p * np.log(np.clip(p, 1e-12, None))).sum(axis=1)
    return float(entropy.mean() / np.log(logits.shape[1]))


def expected_calibration_error(logits: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    """|accuracy - confidence| averaged over equal-width confidence bins, weighted by bin mass."""
    p = softmax(logits)
    confidence = p.max(axis=1)
    correct = p.argmax(axis=1) == labels
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        inside = (confidence > lo) & (confidence <= hi)
        if inside.any():
            ece += inside.mean() * abs(correct[inside].mean() - confidence[inside].mean())
    return float(ece)

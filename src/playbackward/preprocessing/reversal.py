"""C-004 — the canonical reversal operator R."""

from __future__ import annotations

import numpy as np


def reverse_time(P: np.ndarray) -> np.ndarray:
    """Reverse a pose sequence in time. [T, V, C] -> [T, V, C]."""
    P = np.asarray(P)
    if P.ndim != 3:
        raise ValueError(f"pose must be [T, V, C]; got shape {P.shape}")
    return np.ascontiguousarray(P[::-1])


def reverse_confidence(W: np.ndarray) -> np.ndarray:
    """Reverse a per-frame per-joint confidence/validity array. [T, V] -> [T, V]."""
    W = np.asarray(W)
    if W.ndim != 2:
        raise ValueError(f"confidence must be [T, V]; got shape {W.shape}")
    return np.ascontiguousarray(W[::-1])


def reverse_view(P: np.ndarray, W: np.ndarray | None = None):
    """Reverse a whole view: the pose and everything indexed by the same frame axis."""
    P = np.asarray(P)
    if W is None:
        return reverse_time(P)
    W = np.asarray(W)
    if W.shape[:2] != P.shape[:2]:
        raise ValueError(
            f"confidence {W.shape} does not share the pose's [T, V] axes {P.shape[:2]}"
        )
    return reverse_time(P), reverse_confidence(W)


def same_frame_multiset(a: np.ndarray, b: np.ndarray) -> bool:
    """True when `a` and `b` hold exactly the same frames, in any order."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.ndim < 1:
        return False
    rows_a = a.reshape(a.shape[0], -1)
    rows_b = b.reshape(b.shape[0], -1)
    order_a = np.lexsort(rows_a.T)
    order_b = np.lexsort(rows_b.T)
    return bool(np.array_equal(rows_a[order_a], rows_b[order_b]))

"""The ranking term (L_rank of docs/paper/protocol.md) — numpy reference implementation."""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine between two [N, D] embedding batches -> [N]."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError(f"expected two [N, D] arrays of equal shape; got {a.shape} and {b.shape}")
    num = (a * b).sum(axis=1)
    # Clamp EACH norm, which is what `F.cosine_similarity(eps=...)` does. Clamping the PRODUCT --
    # what an earlier version did -- only moved the disagreement one decade instead
    # of removing it, and the docstring's "this makes them agree everywhere" was false: two
    # identical vectors of norm 1e-7 gave numpy 0.0100 against torch's correct 1.0.
    den = (np.maximum(np.linalg.norm(a, axis=1), EPS)
           * np.maximum(np.linalg.norm(b, axis=1), EPS))
    # CLAMP the denominator, do not offset it. `den + EPS` biases every result by exactly
    # `EPS/(||a||*||b||)`, which is invisible at unit norm and ruinous below it: two IDENTICAL
    # vectors of norm 1e-3 returned 0.999999, of norm 1e-5 returned 0.990099, and of norm 1e-6
    # returned 0.500000 where the truth is 1.0 -- and a cosine is scale-free by definition, so the
    # oracle was wrong, not merely imprecise. `view_commitment(a, a)` at norm 1e-5 then reported
    # total 3.9e-4 instead of 0. The torch twin already clamps; this makes them agree everywhere.
    return num / den


def softplus(x: np.ndarray) -> np.ndarray:
    """log(1 + exp(x)), computed as logaddexp so large margins do not overflow."""
    return np.logaddexp(0.0, np.asarray(x, dtype=np.float64))


def ranking_term(s_pos: np.ndarray, s_neg: np.ndarray, gamma: float, tau: float) -> float:
    """The ranking loss over a batch. Returns a scalar; an empty batch returns 0.0."""
    s_pos = np.asarray(s_pos, dtype=np.float64)
    s_neg = np.asarray(s_neg, dtype=np.float64)
    if s_pos.shape != s_neg.shape or s_pos.ndim != 1:
        raise ValueError(
            f"s_pos and s_neg must be 1-D and the same length; got {s_pos.shape}, {s_neg.shape}")
    if tau <= 0:
        raise ValueError(f"tau must be > 0; got {tau}")
    if s_pos.size == 0:
        return 0.0
    return float(softplus((s_neg - s_pos + gamma) / tau).mean())


def odd_budget_floor(q: np.ndarray, q_rev: np.ndarray, kappa: float) -> dict:
    """A MARGINAL floor on how much of the representation is odd. `-> dict of components`."""
    a = np.asarray(q, dtype=np.float64)
    b = np.asarray(q_rev, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError(f"expected two matching [N, D] arrays; got {a.shape} and {b.shape}")
    if not 0.0 <= kappa <= 1.0:
        raise ValueError(f"kappa is an energy FRACTION and must lie in [0, 1]; got {kappa}")

    e, o = (a + b) / 2.0, (a - b) / 2.0
    en_e = (e ** 2).sum(axis=1)
    en_o = (o ** 2).sum(axis=1)
    # Neither offset nor clamped: BRANCHED on whether there is any energy at all. The fraction is
    # scale-free by construction and both guards break that -- `+ EPS` gave mean_f 0.4915 at scale 1
    # and 0.0017 at 1e-8, and a clamp still binds once the SQUARES fall below it, two decades before
    # the norms do. Zero total energy means `q = q_rev = 0`, where the documented value is 0.
    total = en_o + en_e
    f = np.where(total > 0.0, en_o / np.where(total > 0.0, total, 1.0), 0.0)
    mean_f = float(f.mean())
    return {"mean_f": mean_f, "total": float(max(0.0, kappa - mean_f) ** 2)}


def view_commitment(q: np.ndarray, q_other: np.ndarray) -> dict:
    """Charge the model for being UNDECIDED about a transformed view. `-> dict of components`."""
    a = np.asarray(q, dtype=np.float64)
    b = np.asarray(q_other, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError(f"expected two matching [N, D] arrays; got {a.shape} and {b.shape}")

    c = cosine_similarity(a, b)
    return {"mean_cos": float(c.mean()), "mean_abs_cos": float(np.abs(c).mean()),
            "total": float(((1.0 - c ** 2) ** 2).mean())}

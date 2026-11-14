"""Why a model keeps its answer when the video runs backwards — decomposed, in numpy."""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def even_odd(forward: np.ndarray, reversed_: np.ndarray, center: bool = False):
    """Split a pair of `[N, D]` arrays into their R-even and R-odd parts. `-> (e, o)`."""
    a = np.asarray(forward, dtype=np.float64)
    b = np.asarray(reversed_, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError(f"expected two matching [N, D] arrays; got {a.shape} and {b.shape}")
    if center:
        a = a - a.mean(1, keepdims=True)
        b = b - b.mean(1, keepdims=True)
    return (a + b) / 2.0, (a - b) / 2.0


def odd_energy_fraction(forward: np.ndarray, reversed_: np.ndarray,
                        center: bool = False) -> np.ndarray:
    """Per-sample `f = ||o||^2 / (||o||^2 + ||e||^2)` in [0, 1]. `-> [N]`."""
    e, o = even_odd(forward, reversed_, center=center)
    en, on = (e ** 2).sum(1), (o ** 2).sum(1)
    return on / (on + en + EPS)


def cosine_forward_reversed(forward: np.ndarray, reversed_: np.ndarray,
                            center: bool = False) -> np.ndarray:
    """Per-sample `cos(a, a_R)`. `-> [N]`. Reported next to `f` as the cheap cross-check."""
    a = np.asarray(forward, dtype=np.float64)
    b = np.asarray(reversed_, dtype=np.float64)
    if center:
        a = a - a.mean(1, keepdims=True)
        b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + EPS)


def margin_deficit_ratio(logits: np.ndarray, rev_logits: np.ndarray) -> np.ndarray:
    """`rho`: the largest fraction of a decision margin that the R-odd part consumes. `-> [N]`."""
    lo = np.asarray(logits, dtype=np.float64)
    lr = np.asarray(rev_logits, dtype=np.float64)
    if lo.shape != lr.shape or lo.ndim != 2:
        raise ValueError(f"expected two matching [N, K] arrays; got {lo.shape} and {lr.shape}")
    n = lo.shape[0]
    top = lo.argmax(1)
    rows = np.arange(n)
    _, o = even_odd(lo, lr)
    margin = lo[rows, top][:, None] - lo                    # [N, K], zero at the top class
    gain = o[rows, top][:, None] - o                        # what reversal hands to each rival
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = 2.0 * gain / margin
    # A zero margin is a tie, not a safe prediction: any positive gain flips it outright.
    ratio = np.where(margin > 0, ratio, np.where(gain > 0, np.inf, -np.inf))
    ratio[rows, top] = -np.inf
    return ratio.max(1)


def keeps_forward_answer_under_amplification(rho: np.ndarray, factors) -> dict:
    """`{k: rate}` — blindness if the odd part were scaled by `k`, everything else held fixed."""
    rho = np.asarray(rho, dtype=np.float64)
    return {float(k): float(np.mean(rho <= 1.0 / k)) for k in factors}


def routing_report(logits: np.ndarray, rev_logits: np.ndarray,
                   cls: np.ndarray | None = None,
                   rev_cls: np.ndarray | None = None) -> dict:
    """Everything above in one dict, plus the CLS-to-logit transfer when embeddings are given."""
    f_logit = odd_energy_fraction(logits, rev_logits, center=True)
    rho = margin_deficit_ratio(logits, rev_logits)
    out = {
        "n": int(len(rho)),
        "logit_odd_energy_fraction": float(f_logit.mean()),
        "cos_forward_reversed_logits": float(
            cosine_forward_reversed(logits, rev_logits, center=True).mean()),
        "flip_rate_from_rho": float(np.mean(rho > 1.0)),
        "median_margin_deficit_ratio": float(np.median(rho[np.isfinite(rho)])),
        "keeps_forward_answer_under_amplification":
            keeps_forward_answer_under_amplification(rho, (1, 2, 3, 5, 10, 30)),
    }
    if cls is not None and rev_cls is not None:
        f_cls = odd_energy_fraction(cls, rev_cls)
        out["cls_odd_energy_fraction"] = float(f_cls.mean())
        out["cos_forward_reversed_cls"] = float(cosine_forward_reversed(cls, rev_cls).mean())
        out["transfer_logit_over_cls"] = float(f_cls.mean() and f_logit.mean() / f_cls.mean())
        # Per-clip odd/even amplitude ratio, logit relative to CLS: how much of the order the
        # representation holds actually reaches the decision, clip by clip.
        ratio_logit = np.sqrt(f_logit / (1.0 - f_logit + EPS))
        ratio_cls = np.sqrt(f_cls / (1.0 - f_cls + EPS))
        out["routing_gain"] = float(np.mean(ratio_logit / (ratio_cls + EPS)))
    return out


def mcnemar_exact(a_correct: np.ndarray, b_correct: np.ndarray) -> dict:
    """Exact paired test on the same clips. `-> {b, c, p_two_sided}`."""
    from math import exp, inf, lgamma, log, log1p

    a = np.asarray(a_correct, dtype=bool)
    b = np.asarray(b_correct, dtype=bool)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"expected two matching [N] boolean arrays; got {a.shape} and {b.shape}")
    n_b = int((a & ~b).sum())
    n_c = int((~a & b).sum())
    n = n_b + n_c
    if n == 0:
        return {"b": 0, "c": 0, "n_discordant": 0, "p_two_sided": 1.0}
    k = min(n_b, n_c)
    # In LOG space, and floored. `sum(comb(n,i)) / 2**n` underflows to exactly 0.0 for large
    # discordant counts -- `topk_2731_test.json` stores `"p_two_sided": 0.0` for every reversed
    # comparison, n_discordant 7128 to 7543 -- and a p-value of literally zero is not a reportable
    # number. `p_log10` carries the magnitude where the float cannot, so "p < 1e-308" can be written
    # as what it is.
    log_tail = -inf
    for i in range(k + 1):
        term = float(lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1)) - n * log(2.0)
        log_tail = term if log_tail == -inf else max(log_tail, term) + log1p(
            exp(min(log_tail, term) - max(log_tail, term)))
    p_log10 = (log_tail + log(2.0)) / log(10.0)
    return {"b": n_b, "c": n_c, "n_discordant": n,
            "p_two_sided": float(min(1.0, 2.0 * exp(log_tail))) if log_tail > -700 else 0.0,
            "p_log10": float(min(0.0, p_log10)),
            "p_underflowed": bool(log_tail <= -700)}

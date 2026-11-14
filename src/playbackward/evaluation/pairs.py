"""The reversal pairs: how a clip of A, played backwards, is scored against its mate B."""

from __future__ import annotations

import numpy as np

from .metrics import t95


def pair_restricted_accuracy(logits: np.ndarray, labels: np.ndarray,
                             a: int, b: int) -> tuple[float, int]:
    """Accuracy on the clips of classes `a` and `b`, with the decision restricted to those two."""
    sel = (labels == a) | (labels == b)
    n = int(sel.sum())
    if n == 0:
        return float("nan"), 0
    two = logits[sel][:, [a, b]]
    # An exact tie is split by the LABEL, i.e. counted as half a hit, rather than resolved to `a`.
    # `pairs` come from a sorted list, so `a` is always the
    # alphabetically earlier gloss and `>=` gave every tie to the same side -- a systematic bias
    # rather than a coin flip. The dumps are quantised to multiples of 2^-9 by AMP, so exact ties
    # are far more frequent here than plain float32 would suggest.
    tie = two[:, 0] == two[:, 1]
    predicted = np.where(two[:, 0] > two[:, 1], a, b)
    hits = (predicted == labels[sel]).astype(np.float64)
    hits[tie] = 0.5
    return float(hits.mean()), n


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 10000, seed: int = 379,
                     per_seed: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
    """Paired bootstrap over PAIRS for the difference b - a. Both arrays are per-pair scores."""
    if a.shape != b.shape:
        raise ValueError(f"arms must be scored on the same pairs; got {a.shape} and {b.shape}")
    rng = np.random.default_rng(seed)
    diffs = np.array([(b[i] - a[i]).mean()
                      for i in (rng.integers(0, len(a), len(a)) for _ in range(n))])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    delta = float((b - a).mean())
    out = {"delta": delta, "ci": (float(lo), float(hi)),
           "excludes_zero": bool(lo > 0 or hi < 0)}
    if per_seed is not None:
        pa, pb = np.asarray(per_seed[0]), np.asarray(per_seed[1])
        if pa.shape != pb.shape or pa.ndim != 2:
            raise ValueError(f"per_seed must be two matching [n_seeds, n_pairs] arrays; "
                             f"got {pa.shape} and {pb.shape}")
        by_seed = (pb - pa).mean(axis=1)
        if len(by_seed) > 1:
            t = t95(len(by_seed))
            half = float(t * by_seed.std(ddof=1) / np.sqrt(len(by_seed)))
            out["ci_seeds"] = (delta - half, delta + half)
            out["excludes_zero_seeds"] = bool((delta - half) > 0 or (delta + half) < 0)
            out["n_seeds"] = int(len(by_seed))
    return out


# --- Reversal within a declared pair -------------------------------------------------------------
#
# The question the reviewers asked: reverse OPEN, does CLOSE come up? Asked as "is the mate in the
# reversed top-5" it is unanswerable at this vocabulary size — the base rate is 5/2731, and the
# antonym rank averaged over 2,731 classes sits at chance (measured on the 2,731-gloss runs: 946-1226).
# The same question asked WITHIN the pair is answerable with the ~25 test clips a pair has.


def mate_rank(logits: np.ndarray, labels: np.ndarray, source: int, mate: int) -> np.ndarray:
    """Rank of `mate` over every class, 1 = highest logit, one value per clip of `source`."""
    rows = logits[labels == source]
    return (rows >= rows[:, [mate]]).sum(axis=1)


def mate_top1(logits: np.ndarray, labels: np.ndarray, source: int, mate: int) -> np.ndarray:
    """One boolean per clip of `source`: the argmax over every class is `mate`."""
    rows = logits[labels == source]
    return rows.argmax(axis=1) == mate


def pair_both_ways(fn, logits: np.ndarray, labels: np.ndarray, a: int, b: int) -> np.ndarray:
    """`fn` from both sides of the pair: clips of `a` scored toward `b`, then clips of `b` toward `a`."""
    return np.concatenate([fn(logits, labels, a, b), fn(logits, labels, b, a)])


# --------------------------------------------------------------------------------------------
# Chiral accuracy for a fine-tuned CiA host: one binary problem per chiral group, the decision
# restricted to the group's two polarities -- the authors' number, read off a classifier's logits
# instead of a per-group probe. Chance is 0.5. On the reversed logits, below 0.5 means the model
# flips with the arrow of time (a reversed "opening" IS a "closing"); near the forward value means
# it is blind to it. The bootstrap unit is the group, as in the CiA paper's probe.
# --------------------------------------------------------------------------------------------

def chiral_groups(classes: list[str]) -> dict[str, tuple[int, int]]:
    """`{group: (index of polarity 0, index of polarity 1)}` from `"group:polarity"` class names, the names
    `playbackward.datasets.cia.class_name` writes. A group with one polarity is a ValueError: it is not a
    binary problem and its accuracy would be a made-up number."""
    found: dict[str, dict[int, int]] = {}
    for i, name in enumerate(classes):
        group, _, polarity = name.rpartition(":")
        if not group or polarity not in ("0", "1"):
            raise ValueError(f"class {name!r} is not 'group:polarity'")
        found.setdefault(group, {})[int(polarity)] = i
    lonely = sorted(g for g, p in found.items() if set(p) != {0, 1})
    if lonely:
        raise ValueError(f"{len(lonely)} chiral group(s) carry one polarity only, first "
                         f"{lonely[0]!r}; chiral accuracy is a binary problem per group")
    return {g: (p[0], p[1]) for g, p in found.items()}


def level_accuracies(logits: np.ndarray, labels: np.ndarray, classes: list[str],
                     verbs: dict[str, tuple[str, str]]) -> dict:
    """One set of logits over the `"group:polarity"` classes, read at the three levels a CiA class has.
    `n_way`: the class itself (verb + noun + direction; 56 ways on Charades). `verb`: the directed verb with
    the noun collapsed (open, close, take, put, ...: 8 ways on Charades), the logits of the classes that
    share a directed verb pooled by log-sum-exp. `chiral`: the direction alone, the group given --
    `chiral_accuracy`, the authors' number, chance 0.5. `verb_opposite` is the rate of answering the
    OPPOSITE verb of the true pair, which is what a model that reads the arrow of time does on a reversed
    clip. `verbs` is `playbackward.datasets.cia.group_verbs`."""
    directed, opposite = [], []
    for name in classes:
        group, _, polarity = name.rpartition(":")
        pair = verbs[group]
        directed.append(pair[int(polarity)])
        opposite.append(pair[1 - int(polarity)])
    names = sorted(set(directed))
    index = {v: i for i, v in enumerate(names)}
    verb_of = np.array([index[v] for v in directed])
    opposite_of = np.array([index[v] for v in opposite])
    top = logits.max(axis=1, keepdims=True)
    pooled = np.stack([np.log(np.exp(logits[:, verb_of == k] - top).sum(axis=1)) for k in range(len(names))],
                      axis=1)
    answer = pooled.argmax(axis=1)
    return {"n_way": float((logits.argmax(axis=1) == labels).mean()), "n_classes": len(classes),
            "verb": float((answer == verb_of[labels]).mean()), "n_verbs": len(names),
            "verb_opposite": float((answer == opposite_of[labels]).mean()),
            "chiral": chiral_accuracy(logits, labels, classes, resamples=1)["mean"]}


def chiral_accuracy(logits: np.ndarray, labels: np.ndarray, classes: list[str],
                    seed: int = 379, resamples: int = 10000) -> dict:
    """`{mean, ci95, n_groups, per_group}`: pair-restricted accuracy per chiral group and its mean, with a
    percentile bootstrap over GROUPS. A group with no clip in `labels` is left out of the mean and listed
    under `skipped`, never scored."""
    per_group, skipped = {}, []
    for group, (a, b) in sorted(chiral_groups(classes).items()):
        accuracy, n = pair_restricted_accuracy(logits, labels, a, b)
        if n == 0:
            skipped.append(group)
        else:
            per_group[group] = accuracy
    scores = np.asarray(list(per_group.values()), dtype=np.float64)
    if len(scores) == 0:
        raise ValueError("no chiral group has a clip in these labels")
    draws = np.random.default_rng(seed).integers(0, len(scores), size=(resamples, len(scores)))
    low, high = np.percentile(scores[draws].mean(axis=1), [2.5, 97.5])
    return {"mean": float(scores.mean()), "ci95": [float(low), float(high)],
            "n_groups": int(len(scores)), "per_group": per_group, "skipped": skipped}

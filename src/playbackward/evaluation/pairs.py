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


# --------------------------------------------------------------------------------------------
# Temporally symmetric glosses and the pooled readout of the reversal test.
#
# Two glosses of the exact stratum look like themselves when played backward (KICK1 and ERUPT1, marked
# `Simetrico` in the `sym_a` / `sym_b` columns of configs/asl/pairs_certified.csv). Their pairs
# (CANNOT/KICK1, ERUPT1/MISSING) are exact in one direction only: CANNOT played backward reads as KICK1,
# but KICK1 played backward still reads as KICK1. The paper's rules:
#
#   one-sided (rule A, primary)  score CANNOT->KICK1 and MISSING->ERUPT1, skip the reversed clips of
#                                KICK1 and ERUPT1: 19 pairs, N' = 442 scored clips.
#   drop      (rule B)           drop both pairs: 17 pairs, 419 clips.
#   both      (as submitted)     every clip of both glosses is a source: 19 pairs, 467 clips.
#
# Everything is pooled over the scored clips, as in the paper's tables.
# --------------------------------------------------------------------------------------------

SYMMETRIC_RULES = ("one-sided", "drop", "both")


def scored_directions(pairs: list[tuple[str, str]], symmetric: set[str] | frozenset[str],
                      rule: str = "one-sided") -> list[tuple[int, list[tuple[str, str]]]]:
    """`[(pair index, [(source, mate), ...]), ...]`: the directions of each pair that are scored under
    `rule`, for pairs that keep at least one. `symmetric` is the set of temporally symmetric glosses."""
    if rule not in SYMMETRIC_RULES:
        raise ValueError(f"unknown symmetric-gloss rule {rule!r}; expected one of {SYMMETRIC_RULES}")
    out = []
    for i, (a, b) in enumerate(pairs):
        if rule == "drop" and (a in symmetric or b in symmetric):
            continue
        directions = [(src, mate) for src, mate in ((a, b), (b, a))
                      if not (rule == "one-sided" and src in symmetric)]
        if directions:
            out.append((i, directions))
    return out


def binary_choice(logits: np.ndarray, want: int, other: int) -> np.ndarray:
    """Per clip, the decision restricted to two glosses: 1 if `want` beats `other`, 0.5 on an exact tie
    (AMP-quantised dumps tie often), else 0. Chance is 0.5."""
    w, o = logits[:, want], logits[:, other]
    return np.where(w > o, 1.0, np.where(w == o, 0.5, 0.0))


def pooled_reversal_scores(forward: np.ndarray, reversed_: np.ndarray, block: np.ndarray,
                           labels: np.ndarray, directions: list[tuple[int, int]],
                           n_split: int | None = None) -> dict:
    """The reversal test on the scored clips, pooled over clips. `directions` are class-index
    `(source, mate)` pairs; every clip of `source` is read three times (forward, reversed, block-shuffled).

    `fwd_top1` / `rev_top1` / `blk_top1`: top-1 over the whole vocabulary against the clip's own label
    (`fwd_top1` is the paper's `Rev38` column). `rev_mate` / `blk_mate`: top-1 is the mate. `bin_fwd`:
    binary choice of the own gloss over the mate on the forward clip; `bin_rev_mate` / `bin_blk_mate`: of
    the mate over the own gloss on the reversed / block-shuffled clip (ties 0.5). `agree_rev` /
    `agree_blk`: same top-1 forward and reversed / block-shuffled. `fwd_errors` (E'): forward errors on
    the scored clips; `bound_points` = 100 E' / `n_split`, the most that correcting all of them could
    add to global top-1. `rev_mate_hits` is the per-clip reversed->mate hit vector (for McNemar)."""
    cols: dict[str, list[np.ndarray]] = {k: [] for k in (
        "fwd_top1", "rev_top1", "blk_top1", "rev_mate", "blk_mate", "bin_fwd", "bin_rev_mate",
        "bin_blk_mate", "agree_rev", "agree_blk")}
    for src, mate in directions:
        sel = np.flatnonzero(labels == src)
        pf, pr, pb = forward[sel].argmax(1), reversed_[sel].argmax(1), block[sel].argmax(1)
        cols["fwd_top1"].append(pf == src)
        cols["rev_top1"].append(pr == src)
        cols["blk_top1"].append(pb == src)
        cols["rev_mate"].append(pr == mate)
        cols["blk_mate"].append(pb == mate)
        cols["bin_fwd"].append(binary_choice(forward[sel], src, mate))
        cols["bin_rev_mate"].append(binary_choice(reversed_[sel], mate, src))
        cols["bin_blk_mate"].append(binary_choice(block[sel], mate, src))
        cols["agree_rev"].append(pf == pr)
        cols["agree_blk"].append(pf == pb)
    cat = {k: np.concatenate(v).astype(np.float64) if v else np.zeros(0) for k, v in cols.items()}
    n = int(len(cat["fwd_top1"]))
    if n == 0:
        raise ValueError("no scored clip: none of the source glosses has a clip in these labels")
    out: dict = {"n_clips": n}
    out.update({k: float(v.mean()) for k, v in cat.items()})
    out["fwd_errors"] = int(n - cat["fwd_top1"].sum())
    n_split = int(len(labels)) if n_split is None else int(n_split)
    out["n_split"] = n_split
    out["bound_points"] = 100.0 * out["fwd_errors"] / n_split
    out["rev_mate_hits"] = cat["rev_mate"].astype(bool)
    return out

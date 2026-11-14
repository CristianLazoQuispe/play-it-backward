#!/usr/bin/env python3
"""Your own list of pairs, scored the way the paper scores them, for one model or for all of them.

    python inference/example_02_pair_table.py --pairs inference/pairs_template.csv
    python inference/example_02_pair_table.py --pairs my_pairs.csv --models baseline-379,revneg-379
    python inference/example_02_pair_table.py --pairs my_pairs.csv --split val --csv out.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import playbackward_inference as M  # noqa: E402


def read_pairs(path: Path, vocabulary: list[str]) -> list[tuple[str, str]]:
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(line for line in fh if not line.lstrip().startswith("#")))
    if not rows or "gloss_a" not in rows[0]:
        raise ValueError(f"{path}: needs a header line `gloss_a,gloss_b`")
    pairs = [(r["gloss_a"].strip().upper(), r["gloss_b"].strip().upper()) for r in rows]
    missing = sorted({g for pair in pairs for g in pair if g not in vocabulary})
    if missing:
        raise KeyError(f"{path}: not glosses of ASLCitizen2731: {', '.join(missing)}")
    return pairs


def pair_accuracy(probs, labels, a: int, b: int) -> tuple[float, int]:
    """Accuracy on the clips of `a` and `b` with the decision restricted to those two glosses."""
    import torch

    sel = (labels == a) | (labels == b)
    n = int(sel.sum())
    if n == 0:
        return float("nan"), 0
    two = probs[sel][:, [a, b]]
    predicted = torch.where(two[:, 0] >= two[:, 1], a, b)
    return float((predicted == labels[sel]).float().mean()), n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=Path, required=True, help="CSV with header gloss_a,gloss_b")
    parser.add_argument("--models", default="baseline-379,revneg-379",
                        help=f"comma-separated; one of: {', '.join(sorted(M.MODELS))}")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--csv", type=Path, help="also write the table here")
    parser.add_argument("--device", default="cuda:0", help="cuda:N or cpu")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

    import torch

    vocab = M._vocabulary()
    pairs = read_pairs(args.pairs, vocab)
    glosses = sorted({g for pair in pairs for g in pair})
    clips = M.load_clips(split=args.split, glosses=glosses, device=args.device)

    # The shuffle control. A fixed seed, so the number is the same every time you run this.
    generator = torch.Generator().manual_seed(11)
    lengths = (~clips.mask).sum(dim=1)
    shuffled = clips.keypoints.clone()
    for i, length in enumerate(lengths.tolist()):
        shuffled[i, :length] = shuffled[i, torch.randperm(length, generator=generator)]
    shuffled_clips = M.Clips(shuffled, clips.mask, clips.labels, clips.names)

    rows = []
    for name in args.models.split(","):
        net, _ = M.load_model(name.strip(), device=args.device)
        views = {"fwd": M.predict(net, clips),
                 "rev": M.predict(net, M.reverse(clips)),
                 "shuf": M.predict(net, shuffled_clips)}
        for gloss_a, gloss_b in pairs:
            a, b = vocab.index(gloss_a), vocab.index(gloss_b)
            scores = {k: pair_accuracy(v, clips.labels, a, b)[0] for k, v in views.items()}
            _, n = pair_accuracy(views["fwd"], clips.labels, a, b)
            mate_rank = torch.cat([
                M.rank_of(views["rev"][clips.labels == a], vocab, gloss_b),
                M.rank_of(views["rev"][clips.labels == b], vocab, gloss_a)]).float().mean()
            rows.append({"model": name.strip(), "pair": f"{gloss_a}/{gloss_b}", "n_clips": n,
                         "fwd": scores["fwd"], "rev": scores["rev"], "shuf": scores["shuf"],
                         "mate_rank_reversed": float(mate_rank)})

    print(f"\n{args.split} split, chance = 0.50, BELOW 0.50 means the model answers the pair-mate\n")
    print(f"{'model':16s}{'pair':24s}{'n':>4s}{'fwd':>7s}{'rev':>7s}{'shuf':>7s}{'rankB':>8s}")
    for r in rows:
        print(f"{r['model']:16s}{r['pair']:24s}{r['n_clips']:4d}{r['fwd']:7.3f}"
              f"{r['rev']:7.3f}{r['shuf']:7.3f}{r['mate_rank_reversed']:8.0f}")

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwrote {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

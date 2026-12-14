#!/usr/bin/env python3
"""Visual reversal pairs: reverse a clip of A, does the model answer B over the whole vocabulary?

    python scripts/eval/eval_visual_pairs.py --split val              # scored Exact stratum, 19 pairs
    python scripts/eval/eval_visual_pairs.py --split val --stratum almost
    python scripts/eval/eval_visual_pairs.py --split test --tag _rerun --json $PIB_OUTPUT_ROOT/probe/p.json
    python scripts/eval/eval_visual_pairs.py --split test --tag _rerun --symmetric drop   # rule B

Temporally symmetric glosses (KICK1, ERUPT1; `sym_a` / `sym_b` = Simetrico in the pair file) follow
`--symmetric`: `one-sided` (rule A, the paper's primary rule, default) scores CANNOT->KICK1 and
MISSING->ERUPT1 and skips the reversed clips of KICK1 and ERUPT1 (N' = 442 clips); `drop` (rule B)
drops both pairs (17 pairs, 419 clips); `both` reads every clip of both glosses (467 clips, the
submission's convention). The pooled block printed per run is what the paper's tables report.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from playbackward.evaluation.blindness import mcnemar_exact  # noqa: E402
from playbackward.evaluation.dumps import (  # noqa: E402
    load_vocabulary,
    read_pairs,
    read_symmetric,
    resolve_stem,
    vocabulary_from_split_table,
)
from playbackward.evaluation.pairs import (  # noqa: E402
    SYMMETRIC_RULES,
    binary_choice,
    mate_rank,
    mate_top1,
    paired_bootstrap,
    pooled_reversal_scores,
    scored_directions,
)

log = logging.getLogger("eval_visual_pairs")
DEFAULT_PAIRS = REPO_ROOT / "configs" / "asl" / "pairs_certified.csv"
COLUMNS = ("mate_top1_reversed", "mate_top1_shuffled", "mate_top1_block_shuffled",
           "log10_mate_rank_forward", "pair_accuracy_reversed")


def outcomes(logits: np.ndarray, labels: np.ndarray, a: int, b: int,
             skip: frozenset[int] | set[int] = frozenset()) -> np.ndarray:
    """Where the reversed clips of one pair go, both sides pooled: [mate, keeps the original sign, another
    gloss] as fractions of the pair's scored clips. The three sum to one by construction. A source in
    `skip` (a temporally symmetric gloss under the one-sided rule) is not read."""
    parts = []
    for src, mate in ((a, b), (b, a)):
        if src in skip:
            continue
        pred = logits[labels == src].argmax(axis=1)
        parts.append(np.stack([pred == mate, pred == src, (pred != mate) & (pred != src)], axis=1))
    return np.concatenate(parts).mean(axis=0)


def forward_confusions(forward: np.ndarray, labels: np.ndarray, pairs: list[tuple[int, int]],
                       skip: frozenset[int] | set[int] = frozenset()) -> tuple[int, int, int]:
    """Over the clips whose gloss belongs to one of `pairs` (minus the sources in `skip`): (clips,
    forward errors, forward errors whose argmax is the mate). Counts, not rates, so the reader can put
    them over the split size."""
    mate: dict[int, int] = {}
    for a, b in pairs:
        for src, other in ((a, b), (b, a)):
            if src not in skip:
                mate[src] = other
    sel = np.isin(labels, list(mate))
    pred = forward[sel].argmax(axis=1)
    truth = labels[sel]
    wrong = pred != truth
    to_mate = np.array([m == mate[t] for m, t in zip(pred, truth, strict=True)], dtype=bool)
    return int(sel.sum()), int(wrong.sum()), int((wrong & to_mate).sum())


def score_run(dumps: dict[str, Path], pairs: list[tuple[str, str]],
              gloss_to_idx: dict[str, int], all_pairs: list[tuple[str, str]] | None = None,
              symmetric: set[str] | frozenset[str] = frozenset(), rule: str = "both",
              n_split: int | None = None) -> dict:
    """Per-pair table for one run, plus the per-clip reversed hits for the paired test, the pooled
    readout of the paper's tables (`pooled`, see `pooled_reversal_scores`), the outcome decomposition
    of the reversed clips (mean over pairs, pair = unit) and the forward confusion counts: on the
    stratum's clips, and over the whole split against `all_pairs` (the certified list; defaults to
    `pairs`).

    `symmetric` and `rule` apply the symmetric-gloss rule (`playbackward.evaluation.pairs.
    scored_directions`): the pairs must already be the ones `rule` keeps (`main` filters them); under
    `one-sided` the clips of a symmetric gloss are not a source. The default reads both sides of every
    pair. `n_split` is the denominator of the top-1 bound (default: the number of dumped clips; pass the
    split size, 32,941, when the dumps are a subset)."""
    forward = np.load(dumps["forward"])
    reversed_ = np.load(dumps["reversed"])
    shuffled = np.load(dumps["shuffled"])
    block = np.load(dumps["block"])
    labels = np.load(dumps["labels"])
    kept = scored_directions(pairs, symmetric, rule)
    if len(kept) != len(pairs):
        raise ValueError(f"rule {rule!r} drops {len(pairs) - len(kept)} of these pairs; filter them first")
    skip = {gloss_to_idx[g] for g in symmetric if g in gloss_to_idx} if rule == "one-sided" else set()
    per_pair, hits, fates, directions = [], [], [], []
    for (gloss_a, gloss_b), (_, scored) in zip(pairs, kept, strict=True):
        a, b = gloss_to_idx[gloss_a], gloss_to_idx[gloss_b]
        dirs = [(gloss_to_idx[s], gloss_to_idx[m]) for s, m in scored]
        directions.extend(dirs)
        fates.append(outcomes(reversed_, labels, a, b, skip=skip))

        def each_way(fn, logits, dirs=dirs):
            return np.concatenate([fn(logits, labels, s, m) for s, m in dirs])

        rank_fwd = each_way(mate_rank, forward)
        rank_rev = each_way(mate_rank, reversed_)
        hit_rev = each_way(mate_top1, reversed_)
        hit_shuf = each_way(mate_top1, shuffled)
        hit_block = each_way(mate_top1, block)
        sel = np.isin(labels, [s for s, _ in dirs])
        n = int(sel.sum())
        # the binary choice within the pair, against the clip's own gloss (ties 0.5)
        acc_fwd = float(np.concatenate([binary_choice(forward[labels == s], s, m) for s, m in dirs]).mean())
        acc_rev = float(np.concatenate([binary_choice(reversed_[labels == s], s, m) for s, m in dirs]).mean())
        per_pair.append({
            "pair": f"{gloss_a}/{gloss_b}", "n_clips": n,
            "sources": [s for s, _ in scored],
            "top1_forward": float((forward[sel].argmax(1) == labels[sel]).mean()),
            # the same 2731-way top-1 against the clip's own label, on the perturbed clips
            "top1_reversed": float((reversed_[sel].argmax(1) == labels[sel]).mean()),
            "top1_block_shuffled": float((block[sel].argmax(1) == labels[sel]).mean()),
            "mate_rank_forward_median": float(np.median(rank_fwd)),
            "mate_rank_reversed_median": float(np.median(rank_rev)),
            "log10_mate_rank_forward": float(np.log10(rank_fwd).mean()),
            "mate_top1_reversed": float(hit_rev.mean()),
            "mate_top1_shuffled": float(hit_shuf.mean()),
            "mate_top1_block_shuffled": float(hit_block.mean()),
            "pair_accuracy_forward": acc_fwd,
            "pair_accuracy_reversed": acc_rev,
            # the paper's `bin` column on the reversed clip: the mate chosen over the own gloss
            "bin_reversed_mate": 1.0 - acc_rev,
        })
        hits.append(hit_rev)
    pooled = pooled_reversal_scores(forward, reversed_, block, labels, directions, n_split=n_split)
    pooled.pop("rev_mate_hits")
    pf = forward.argmax(axis=1)
    pooled["agree_rev_all"] = float((pf == reversed_.argmax(axis=1)).mean())
    pooled["agree_blk_all"] = float((pf == block.argmax(axis=1)).mean())
    pooled["n_dumped"] = int(len(labels))
    fate = np.mean(fates, axis=0)
    idx = [(gloss_to_idx[a], gloss_to_idx[b]) for a, b in pairs]
    idx_all = [(gloss_to_idx[a], gloss_to_idx[b]) for a, b in (all_pairs or pairs)]
    n_stratum, fwd_errors, fwd_to_mate = forward_confusions(forward, labels, idx, skip=skip)
    _, _, split_to_mate = forward_confusions(forward, labels, idx_all)
    split_errors = int((forward.argmax(axis=1) != labels).sum())
    return {"per_pair": per_pair, "reversed_hits": np.concatenate(hits), "pooled": pooled,
            "outcomes": {"outcome_mate": float(fate[0]), "outcome_keeps": float(fate[1]),
                         "outcome_other": float(fate[2]), "n": n_stratum,
                         "fwd_errors": fwd_errors, "fwd_errors_to_mate": fwd_to_mate,
                         "fwd_errors_split": split_errors, "fwd_mate_confusions_split": split_to_mate,
                         "n_split": int(len(labels)), "n_pairs_split": len(idx_all)}}


def per_pair_matrix(runs: dict[str, dict], column: str) -> np.ndarray:
    """[runs, pairs] of one per-pair column, in list order."""
    return np.array([[p[column] for p in r["per_pair"]] for r in runs.values()])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--stratum", choices=["exact", "almost", "all"], default="exact",
                        help="which stratum of the instrument to read; the primary contrast is exact")
    parser.add_argument("--symmetric", choices=SYMMETRIC_RULES, default="one-sided",
                        help="rule for the pairs with a temporally symmetric gloss: one-sided (rule A, "
                             "the paper's primary rule), drop (rule B) or both (both sides scored)")
    parser.add_argument("--vocab", choices=["hdf5", "split-table"], default="hdf5",
                        help="where the class order comes from: the Train pose HDF5 (default) or, for "
                             "--split test, the released data/splits/asl_citizen_test.csv (no pose needed)")
    parser.add_argument("--n-split", type=int, default=None,
                        help="denominator of the top-1 bound; default the number of dumped clips. Pass "
                             "32941 when the dumps cover only the Rev38 clips")
    parser.add_argument("--control", default="M0", help="the arm the treatment is paired against")
    parser.add_argument("--treatment", default="M4s")
    parser.add_argument("--seeds", default="379,500,42")
    parser.add_argument("--model", default="signert")
    parser.add_argument("--control-model", default=None,
                        help="the control's model token when it differs from --model (the published "
                             "I3D, `official`, beside a treatment under another --model); default: --model")
    parser.add_argument("--dataset", default="ASLCitizen2731")
    parser.add_argument("--split", choices=["val", "test"], default="val",
                        help="test is a protocol event: read once per checkpoint (docs/paper/protocol.md)")
    parser.add_argument("--runs-dir", type=Path,
                        help="where the dumps are. Default is <outputs_dir>/runs_slr; the video "
                             "arms write the same four names into <outputs_dir>/runs_video")
    parser.add_argument("--tag", default="",
                        help="the run's --tag, concatenated onto the stem with NO separator, as "
                             "both trainers build it. Accepts a comma-separated list of candidates "
                             "tried in order; if none matches, that run is a hard error and not a "
                             "silent drop")
    parser.add_argument("--json", type=Path, help="write the full table here")
    parser.add_argument("--outcomes", type=Path,
                        help="write the outcome decomposition of the reversed clips here: one record "
                             "per run with the share answered as the mate, as the original sign and "
                             "as another gloss (mean over pairs, pair = unit), plus the forward "
                             "confusion counts (stratum and whole split, the latter against every "
                             "pair of --pairs); used by the paper's example figures")
    args = parser.parse_args(argv)
    tags = args.tag.split(",")
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.vocab == "split-table":
        if args.split != "test":
            parser.error("--vocab split-table reads the test-split table; use it with --split test")
        classes = vocabulary_from_split_table(REPO_ROOT / "data" / "splits" / "asl_citizen_test.csv")
    else:
        classes = load_vocabulary(args.dataset, args.split)
    gloss_to_idx = {g: i for i, g in enumerate(classes)}
    pairs = read_pairs(args.pairs, gloss_to_idx, stratum=args.stratum, scored_only=False)
    every_pair = read_pairs(args.pairs, gloss_to_idx, stratum="all", scored_only=False)
    if not pairs:
        parser.error(f"no pair of {args.pairs} is in stratum {args.stratum!r}")
    symmetric = read_symmetric(args.pairs)
    n_listed = len(pairs)
    pairs = [pairs[i] for i, _ in scored_directions(pairs, symmetric, args.symmetric)]
    log.info("symmetric glosses %s, rule %s: %d of %d pairs scored", sorted(symmetric) or "none",
             args.symmetric, len(pairs), n_listed)
    seeds = [int(s) for s in args.seeds.split(",")]
    log.info("%d pairs (stratum %s) over %d glosses, %s split of %s (%d classes, chance 1/%d)\n",
             len(pairs), args.stratum, 2 * len(pairs),
             args.split, args.dataset, len(classes), len(classes))

    runs: dict[str, dict[str, dict]] = {}
    model_of = {args.control: args.control_model or args.model, args.treatment: args.model}
    for arm in (args.control, args.treatment):
        runs[arm] = {}
        for seed in seeds:
            stem, dumps = resolve_stem(arm, model_of[arm], args.dataset, seed, tags,
                                       args.split, args.runs_dir)
            runs[arm][stem] = score_run(dumps, pairs, gloss_to_idx, all_pairs=every_pair,
                                        symmetric=symmetric, rule=args.symmetric, n_split=args.n_split)

    # Per-pair means over seeds, then the paired comparison with the pair as the unit.
    means = {arm: {c: per_pair_matrix(runs[arm], c).mean(axis=0) for c in COLUMNS}
             for arm in runs}
    # Both intervals: the pair bootstrap (about these trained models) and Student's t over the
    # per-seed mean differences (about the recipe). Reporting only the first overstates what the
    # design supports -- on 2731 test one starred column, log10_mate_rank_forward, excludes zero on
    # the pair interval and includes it on the seed interval, because the effect varies 2.6x across
    # seeds and averaging them before resampling hides that.
    comparison = {c: paired_bootstrap(
        means[args.control][c], means[args.treatment][c],
        per_seed=(per_pair_matrix(runs[args.control], c), per_pair_matrix(runs[args.treatment], c)))
        for c in COLUMNS}
    better = {c: int((means[args.treatment][c] > means[args.control][c]).sum()) for c in COLUMNS}

    # Per clip, within seed: an exact McNemar on "the reversed clip's argmax is the mate".
    mcnemar = {}
    for seed in seeds:
        c_stem, _ = resolve_stem(args.control, model_of[args.control], args.dataset, seed, tags,
                                 args.split, args.runs_dir)
        t_stem, _ = resolve_stem(args.treatment, args.model, args.dataset, seed, tags,
                                 args.split, args.runs_dir)
        mcnemar[f"seed{seed}"] = mcnemar_exact(runs[args.treatment][t_stem]["reversed_hits"],
                                               runs[args.control][c_stem]["reversed_hits"])

    log.info("%-26s %8s %8s %8s %8s %8s %8s", "pair", "n", "rankFwd", "revTop1", "shufTop1",
             "blkTop1", "accRev")
    # The header names the arms actually read (--control / --treatment), whatever they are.
    pair_hdr = f"{args.control}/{args.treatment}"
    log.info("%-26s %8s %8s %8s %8s %8s %8s", "", "", pair_hdr, pair_hdr, pair_hdr, pair_hdr,
             pair_hdr)
    order = np.argsort(-means[args.treatment]["mate_top1_reversed"])
    n_clips = [p["n_clips"] for p in next(iter(runs[args.control].values()))["per_pair"]]
    for i in order:
        a, b = pairs[i]
        cell = {c: (means[args.control][c][i], means[args.treatment][c][i]) for c in COLUMNS}
        log.info("%-26s %8d %3.0f/%-4.0f %.2f/%.2f %.2f/%.2f %.2f/%.2f %.2f/%.2f", f"{a}/{b}",
                 n_clips[i],
                 10 ** cell["log10_mate_rank_forward"][0], 10 ** cell["log10_mate_rank_forward"][1],
                 *cell["mate_top1_reversed"], *cell["mate_top1_shuffled"],
                 *cell["mate_top1_block_shuffled"], *cell["pair_accuracy_reversed"])
    log.info("\nmean over %d pairs (pair = unit), %s -> %s, paired bootstrap 95%% CI:",
             len(pairs), args.control, args.treatment)
    for c in COLUMNS:
        r = comparison[c]
        seeds_ci = r.get("ci_seeds")
        seed_txt = (f"  seed[{seeds_ci[0]:+.3f}, {seeds_ci[1]:+.3f}]"
                    f"{'*' if r.get('excludes_zero_seeds') else ' '}") if seeds_ci else ""
        log.info("  %-26s %.3f -> %.3f   delta %+.3f [%+.3f, %+.3f]%s%s   pairs up: %d/%d", c,
                 means[args.control][c].mean(), means[args.treatment][c].mean(), r["delta"],
                 *r["ci"], " *" if r["excludes_zero"] else "  ", seed_txt, better[c], len(pairs))
    log.info("\n  the first interval resamples PAIRS over seed-averaged scores: it is about these "
             "%d trained models per arm.\n  the `seed[...]` interval is Student's t over the "
             "per-seed mean differences, t(%d) -- it is about the RECIPE, and it is the wider and "
             "more honest of the two.\n  %d columns are tested here; a star is not a p-value.",
             len(seeds), max(len(seeds) - 1, 1), len(COLUMNS))
    # Pooled over clips: the numbers of the paper's tables (mate, bin, agree, E' and the top-1 bound).
    log.info("\npooled over the scored clips (rule %s), per run:", args.symmetric)
    log.info("  %-46s %5s %6s %6s %6s %6s %6s %6s %6s %4s %6s", "stem", "N", "fwd", "binF", "rev",
             "mate", "binR", "agreeR", "blkMate", "E'", "bound")
    for arm in runs:
        for stem, r in runs[arm].items():
            p = r["pooled"]
            log.info("  %-46s %5d %.3f  %.3f  %.3f  %.3f  %.3f  %.3f  %.3f  %4d %.2f", stem, p["n_clips"],
                     p["fwd_top1"], p["bin_fwd"], p["rev_top1"], p["rev_mate"], p["bin_rev_mate"],
                     p["agree_rev"], p["blk_mate"], p["fwd_errors"], p["bound_points"])
    pooled_over_seeds = {}
    for arm in runs:
        stats = {}
        for key in ("fwd_top1", "rev_mate", "bin_rev_mate", "blk_mate", "bound_points"):
            v = np.array([r["pooled"][key] for r in runs[arm].values()])
            stats[key] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None}
        pooled_over_seeds[arm] = stats
        if len(seeds) > 1:
            log.info("  %s over %d seeds: mate %.3f +- %.3f, bin %.3f +- %.3f, blk mate %.3f +- %.3f, "
                     "bound %.2f +- %.2f points", arm, len(seeds),
                     *(x for k in ("rev_mate", "bin_rev_mate", "blk_mate", "bound_points")
                       for x in (stats[k]["mean"], stats[k]["sd"])))
    log.info("\nper clip, reversed argmax is the mate, %s vs %s within seed (McNemar exact):",
             args.treatment, args.control)
    for seed, m in mcnemar.items():
        log.info("  %s  b=%d c=%d  p=%.2e", seed, m["b"], m["c"], m["p_two_sided"])

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pairs": [list(p) for p in pairs], "split": args.split, "pairs_file": str(args.pairs),
            "stratum": args.stratum, "scored_only": False, "n_pairs": len(pairs),
            "symmetric_rule": args.symmetric, "symmetric_glosses": sorted(symmetric),
            "runs": {stem: {"per_pair": r["per_pair"], "pooled": r["pooled"]}
                     for arm in runs for stem, r in runs[arm].items()},
            "pooled_over_seeds": pooled_over_seeds,
            "per_pair_mean_over_seeds": {arm: {c: means[arm][c].tolist() for c in COLUMNS}
                                         for arm in runs},
            "paired_over_pairs": comparison, "pairs_treatment_above_control": better,
            "mcnemar_per_clip_within_seed": mcnemar,
        }
        args.json.write_text(json.dumps(payload, indent=2))
        log.info("\nwrote %s", args.json)
    if args.outcomes:
        args.outcomes.parent.mkdir(parents=True, exist_ok=True)
        records = []
        for arm in runs:
            for stem, r in runs[arm].items():
                seed = next((int(t[4:]) for t in stem.split("_") if t.startswith("seed")), None)
                records.append({"host": args.model, "arm": arm, "seed": seed, "split": args.split,
                                "stratum": args.stratum, "scored_only": False,
                                "symmetric_rule": args.symmetric,
                                "n_pairs": len(pairs), "stem": stem, **r["outcomes"]})
        args.outcomes.write_text(json.dumps(records, indent=2))
        log.info("wrote %s (%d records)", args.outcomes, len(records))
        for rec in records:
            log.info("  %-44s mate %.3f  keeps %.3f  other %.3f", rec["stem"], rec["outcome_mate"],
                     rec["outcome_keeps"], rec["outcome_other"])
            log.info("  %-44s forward: %d errors on %d clips, %d name the mate; whole split: "
                     "%d of %d errors are a confusion within one of %d pairs", "", rec["fwd_errors"],
                     rec["n"], rec["fwd_errors_to_mate"], rec["fwd_mate_confusions_split"],
                     rec["fwd_errors_split"], rec["n_pairs_split"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

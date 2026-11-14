#!/usr/bin/env python3
"""Why the trained models stay time-blind, and whether the accuracy headline is decidable at all.

    python scripts/eval/probe_blindness.py --split val
    python scripts/eval/probe_blindness.py --split test --tag _rerun --dump-logits --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "train"))

from train_slr import build_model, features  # noqa: E402

from playbackward.config import asl_citizen  # noqa: E402

log = logging.getLogger("probe_blindness")
RUNS = asl_citizen().outputs_dir / "runs_slr"
PROBE = asl_citizen().outputs_dir / "probe"
FULL_SPLITS = asl_citizen().pose96_split_dir

SHUFFLE_SEEDS = (11, 22, 33)
BLOCK = 4          # the block length every trained arm used (`train_slr.py --shuffle-block`)
AMPLIFICATION = (1, 2, 3, 5, 10, 30, 100)


def build_loaders(dataset: str, num_classes: int, batch_size: int, device, split_dir: Path,
                  num_workers: int = 2, model: str = "signert"):
    """The exact evaluation pipeline training used — filters on, augmentation off, shuffle off."""
    import torch

    from playbackward.slr import dataloader as slr_loader

    # `model_name` decides the loader's padding: the fixed 50-frame window TGCN and GCN-BERT take
    # by name, ragged sequences for the transformers -- exactly as the trainer built it.
    ns = SimpleNamespace(
        model_name=model, num_classes=num_classes, epochs=1, batch_size=batch_size,
        num_workers=num_workers,
        training_set_path=str(split_dir / f"{dataset}_96-Train.hdf5"),
        validation_set_path=str(split_dir / f"{dataset}_96-Val.hdf5"),
        testing_set_path=str(split_dir / f"{dataset}_96-Test.hdf5"),
        lr=1e-3, weight_decay=1e-3, optimizer="adamw", scheduler="cosine",
        label_smoothing=0.2, loss_weighted_factor=0, clip_grad_max_norm=0.5, dropout=0.3,
        train_augmentation=0, val_augmentation=0, test_augmentation=0,
        n_spatial_aug=0, n_temporal_aug=0, allow_flip=0, drophand_first=0,
        gaussian_mean=0.0, gaussian_std=0.0, use_mixup=0, use_normalization=0, use_clamp=0,
        use_filter_hands=1, hand_threshold=0.25, use_filter_zeros=1, zero_threshold=0.75,
        use_filter_mov=1, mov_threshold=0.0005,
        train_balance=0, train_factor_balance=1, val_balance=0, val_factor_balance=1,
        test_balance=0, test_factor_balance=1, use_curriculum=0, curriculum_inv=0,
    )
    g = torch.Generator().manual_seed(379)
    _, _, _, val_loader, _, eval_loader, _ = slr_loader.prepare_datasets(ns, g=g, device=device)
    return {"val": val_loader, "test": eval_loader}


def collect_views(model, loader, device, num_classes: int, name: str = "signert") -> dict:
    """Forward, reversed, uniform-shuffled and block-shuffled logits plus the CLS vectors, for one
    checkpoint."""
    import torch

    from playbackward.preprocessing.reversal_torch import reverse_padded_batch
    from playbackward.preprocessing.shuffle_torch import block_shuffle_padded_batch, shuffle_padded_batch

    out = {k: [] for k in ("logits", "rev_logits", "block_logits", "cls", "rev_cls", "labels")}
    out.update({f"shuf_logits_{s}": [] for s in SHUFFLE_SEEDS})
    model.eval()
    with torch.no_grad():
        for batch_i, (inputs, masks, labels, _, _) in enumerate(loader):
            inputs, masks = inputs.to(device), masks.to(device)
            # The vector the classifier decides from, on every host: the CLS on SignERT / SPOTER /
            # the pooled feature on TGCN and GCN-BERT (`train_slr.features`).
            logits, feat = features(model, name, inputs, masks)
            rev_logits, rev_feat = features(model, name, reverse_padded_batch(inputs, masks), masks)
            out["logits"].append(logits.float().cpu().numpy())
            out["rev_logits"].append(rev_logits.float().cpu().numpy())
            out["cls"].append(feat.float().cpu().numpy())
            out["rev_cls"].append(rev_feat.float().cpu().numpy())
            out["labels"].append(labels.numpy())
            blocked = block_shuffle_padded_batch(inputs, masks, block=BLOCK,
                                                 seed=SHUFFLE_SEEDS[0] + batch_i)
            out["block_logits"].append(model(blocked, masks).float().cpu().numpy())
            for s in SHUFFLE_SEEDS:
                # `+ batch_i`, as `train_slr.evaluate` does. Without
                # it every batch drew the SAME permutation, so the 32,941-clip shuffled control on
                # the test split rested on `batch_size` distinct orderings -- 32 of them -- and not
                # on 32,941. It is paired across arms, so no published comparison is wrong; the
                # control was simply thinner than the clip count made it look. Three seeds x per
                # batch is what makes "destroying order" a family of orderings rather than one.
                shuffled = shuffle_padded_batch(inputs, masks, seed=s + batch_i)
                out[f"shuf_logits_{s}"].append(model(shuffled, masks).float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def dump_views(stem: str, split: str, views: dict) -> list[Path]:
    """Write the forward, reversed, uniform- and block-shuffled logits and the labels, so later analyses
    reuse them."""
    # The names depend on the split, and the asymmetry is deliberate.
    #
    # TEST: the un-prefixed `{stem}_test_*` names ARE the reader contract. `playbackward.evaluation.
    # dumps.dump_paths` and, through it, eval_topk / eval_visual_pairs open exactly these, no
    # trainer ever writes them, and the 24 test dumps of the 2,731-gloss runs carry them. A `probe_`
    # prefix here makes every downstream evaluation
    # report the run as MISSING rather than misread, and defeats the guard below against the files
    # that already exist.
    #
    # VAL: prefixed, because there the trainer owns the namespace. Two of the four collided with
    # `train_slr.py`'s (`_val_logits`, `_val_labels`) and two did not (`_val_rev_logits` against the
    # trainer's `_rev_logits`), so the guard fired on the colliding pair and hid that the other pair
    # went to names nothing opens. The probe's val views are NOT interchangeable with the trainer's
    # -- different shuffle seed, different selection point -- so they get their own namespace and
    # the filename says so.
    prefix = "" if split == "test" else "probe_"
    arrays = {f"{prefix}{split}_logits": views["logits"],
              f"{prefix}{split}_rev_logits": views["rev_logits"],
              f"{prefix}{split}_shuf_logits": views[f"shuf_logits_{SHUFFLE_SEEDS[0]}"],
              f"{prefix}{split}_blockshuf_logits": views["block_logits"],
              f"{prefix}{split}_labels": views["labels"]}
    paths = [RUNS / f"{stem}_{name}.npy" for name in arrays]
    existing = [p.name for p in paths if p.exists()]
    if existing:
        raise FileExistsError(
            f"refusing to overwrite {existing}; these dumps are not interchangeable with the "
            f"trainer's (different shuffle seed, different selection point). Move them aside first.")
    for name, array in arrays.items():
        np.save(RUNS / f"{stem}_{name}.npy", array)
    return paths


def shuffle_report(views: dict) -> dict:
    """The control the reversal number is meaningless without."""
    top = views["logits"].argmax(1)
    labels = views["labels"]
    keeps = np.stack([views[f"shuf_logits_{s}"].argmax(1) == top for s in SHUFFLE_SEEDS])
    correct = np.stack([views[f"shuf_logits_{s}"].argmax(1) == labels for s in SHUFFLE_SEEDS])
    keeps_rev = float((views["rev_logits"].argmax(1) == top).mean())
    return {
        "shuffled_keeps_the_forward_answer": float(keeps.mean()),
        "shuffled_still_correct": float(correct.mean()),
        "reversed_keeps_the_forward_answer": keeps_rev,
        "direction_specificity_shuffled_minus_reversed": float(keeps.mean()) - keeps_rev,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arms", default="M0,M4s,M25,M26",
                        help="comma-separated; seeds are discovered from the checkpoints on disk")
    parser.add_argument("--model", default="signert")
    parser.add_argument("--dataset", default="ASLCitizen2731")
    parser.add_argument("--num-classes", type=int, default=2731)
    parser.add_argument("--tag", default="",
                        help="run-record suffix to probe, e.g. _m2. Default probes the untagged "
                             "runs only — a tagged re-run is a different training, never a seed of "
                             "the same one.")
    parser.add_argument("--seeds", default="",
                        help="comma-separated allow-list. Default probes every seed with a "
                             "checkpoint on disk -- INCLUDING a run that is still training, whose "
                             "_best.pth is the best epoch SO FAR. Name the seeds when a run of the "
                             "same arm is live.")
    parser.add_argument("--split", default="val", choices=["val", "test"],
                        help="test is a protocol event: read once per checkpoint (docs/paper/protocol.md)")
    parser.add_argument("--split-dir", type=Path, default=FULL_SPLITS,
                        help="where the {dataset}_96-{split}.hdf5 files live")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2,
                        help="dataloader workers; 2 is the bottleneck on a 32,941-clip test split")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dump-logits", action="store_true",
                        help="also write the forward/reversed/shuffled logits and labels per run, "
                             "so later analyses do not have to re-run inference")
    parser.add_argument("--out", type=Path, default=PROBE / "blindness_probe.json")
    parser.add_argument("--dry-run", action="store_true", help="report, write nothing")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    from playbackward.evaluation.blindness import (
        keeps_forward_answer_under_amplification,
        margin_deficit_ratio,
        routing_report,
    )

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    wanted = {int(x) for x in args.seeds.split(",") if x.strip()}
    stem_of = lambda arm, seed: f"{arm}_{args.model}_{args.dataset}_seed{seed}{args.tag}"  # noqa: E731
    runs = []
    for arm in arms:
        # Exact, not a wildcard on the seed. `seed*_best.pth` also matches a TAGGED re-run
        # (`seed379_m2_best.pth`), which then arrives as a second entry for the same (arm, seed) and
        # is silently averaged into the original — two different trainings reported as one.
        for ckpt in sorted(RUNS.glob(f"{arm}_{args.model}_{args.dataset}_seed*_best.pth")):
            rest = ckpt.name.split("_seed")[1][: -len("_best.pth")]
            # The seed and the tag are concatenated with NO separator by both trainers
            # (`..._seed379commit40_best.pth`), so `partition("_")` returned seed = "379commit40"
            # and `int()` raised. 112 of the 376 files in runs_video have that shape.
            m = re.match(r"^(\d+)(.*)$", rest)
            if m is None:
                log.warning("  cannot read a seed from %s; skipping", ckpt.name)
                continue
            seed, tag = m.group(1), m.group(2)
            if tag != args.tag:
                continue
            if wanted and int(seed) not in wanted:
                log.info("  skipping %s/s%s (not in --seeds)", arm, seed)
                continue
            # A _best.pth exists from the first epoch that improves, so its presence says nothing
            # about whether the run finished. train_slr.py writes the run record last, after the
            # final epoch, so the record is the completion marker. Probing a live run would score
            # its best epoch SO FAR as if it were the selected model -- silently, and at whatever
            # point the probe happened to start.
            record = RUNS / f"{stem_of(arm, seed)}.json"
            if not record.exists():
                log.warning("  SKIPPING %s/s%s: no run record, so it has not finished training",
                            arm, seed)
                if wanted and int(seed) in wanted:
                    parser.error(f"--seeds asked for {arm}/s{seed} and it is still training")
                continue
            # The record's PRESENCE is not enough: a run that trained nothing writes one too, with
            # `epochs: 0` and `best.top1: 0.0`. Stubs like that come from a capability check
            # using `--epochs 0`, and each one read here as a finished run.
            # `train_slr.py` refuses `--epochs 0`; this is the second lock.
            blob = json.loads(record.read_text())
            if not blob.get("epochs") or not blob.get("best", {}).get("top1"):
                log.warning("  SKIPPING %s/s%s: its record says epochs=%s, best top-1=%s -- that is "
                            "not a trained run", arm, seed, blob.get("epochs"),
                            blob.get("best", {}).get("top1"))
                if wanted and int(seed) in wanted:
                    parser.error(f"--seeds asked for {arm}/s{seed} and its record is a stub")
                continue
            runs.append((arm, int(seed)))
    if not runs:
        parser.error(f"no checkpoints matching {arms} for {args.dataset} under {RUNS}")
    missing = wanted - {s for _, s in runs}
    if missing:
        parser.error(f"--seeds asked for {sorted(missing)} and no checkpoint carries them; a seed "
                     f"that was requested and not probed would read as a seed that was")
    log.info("%d runs: %s", len(runs), ", ".join(f"{a}/s{s}" for a, s in runs))

    report: dict = {"dataset": args.dataset, "arms": arms, "runs": {}}

    # ---- Part 1: the saved validation logits alone. No GPU, no checkpoints. ----
    log.info("\n== saved val logits: the even/odd decomposition ==")
    log.info("%-14s %8s %9s %10s %8s   amplification of the odd part ->",
             "run", "f_logit", "flip(rho)", "flip(meas)", "med rho")
    for arm, seed in runs:
        stem = stem_of(arm, seed)
        paths = [RUNS / f"{stem}_val_logits.npy", RUNS / f"{stem}_rev_logits.npy"]
        if not all(p.exists() for p in paths):
            continue
        lo, lr = (np.load(p) for p in paths)
        r = routing_report(lo, lr)
        measured = float((lo.argmax(1) != lr.argmax(1)).mean())
        # The identity, not an estimate. If this ever disagrees the decomposition is wrong and
        # every routing number below is void, so it is checked rather than assumed. The tolerance is
        # 1e-3 or one clip, whichever is larger: an argmax tie moves one clip, which on a 338-clip
        # split (WLASL100 val) is 0.003 and would void a decomposition that is right.
        if abs(r["flip_rate_from_rho"] - measured) > max(1e-3, 1.0 / len(lo)) + 1e-12:
            raise AssertionError(
                f"{stem}: P(rho>1)={r['flip_rate_from_rho']:.4f} != measured flip rate "
                f"{measured:.4f}. The even/odd decomposition disagrees with the argmax."
            )
        curve = keeps_forward_answer_under_amplification(margin_deficit_ratio(lo, lr), AMPLIFICATION)
        r["keeps_forward_answer_under_amplification"] = curve
        report["runs"].setdefault(stem, {})["saved_val_logits"] = r
        log.info("%-14s %8.4f %9.4f %10.4f %8.3f   %s", f"{arm}/s{seed}",
                 r["logit_odd_energy_fraction"], r["flip_rate_from_rho"], measured,
                 r["median_margin_deficit_ratio"],
                 " ".join(f"k{k}:{curve[float(k)]:.3f}" for k in AMPLIFICATION))

    # ---- Part 2: the checkpoints. CLS vectors, the shuffle control, the test split. ----
    import torch

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    loaders = build_loaders(args.dataset, args.num_classes, args.batch_size, device,
                            args.split_dir, args.num_workers, args.model)
    for split in [args.split]:
        log.info("\n== %s split: %d clips ==", split.upper(), len(loaders[split].dataset))
        views: dict[tuple[str, int], dict] = {}
        for arm, seed in runs:
            ckpt = torch.load(RUNS / f"{stem_of(arm, seed)}_best.pth", map_location=device,
                              weights_only=True)
            # The host as the trainer builds it (`train_slr.build_model`), whatever --model names.
            model = build_model(args.model, args.num_classes, 0.3)
            model.load_state_dict(ckpt["model"])
            views[(arm, seed)] = collect_views(model.to(device).eval(), loaders[split], device,
                                               args.num_classes, args.model)
            log.info("  %s/s%d  epoch %d  top1 %.4f", arm, seed, ckpt["epoch"],
                     float((views[(arm, seed)]["logits"].argmax(1)
                            == views[(arm, seed)]["labels"]).mean()))
            if args.dump_logits and not args.dry_run:
                written = dump_views(stem_of(arm, seed), split, views[(arm, seed)])
                log.info("    dumped %d arrays (shuffle draw seed=%d)", len(written),
                         SHUFFLE_SEEDS[0])

        log.info("\n  %-14s %7s %8s %8s | %7s %8s %8s", "run", "top1", "keep_rev",
                 "keep_shuf", "f_cls", "transfer", "routing")
        for (arm, seed), v in views.items():
            rr = routing_report(v["logits"], v["rev_logits"], cls=v["cls"], rev_cls=v["rev_cls"])
            sr = shuffle_report(v)
            report["runs"].setdefault(stem_of(arm, seed), {})[split] = {"routing": rr, "shuffle": sr}
            log.info("  %-14s %7.4f %8.4f %8.4f | %7.4f %8.4f %8.4f",
                     f"{arm}/s{seed}", float((v["logits"].argmax(1) == v["labels"]).mean()),
                     sr["reversed_keeps_the_forward_answer"], sr["shuffled_keeps_the_forward_answer"],
                     rr["cls_odd_energy_fraction"], rr["transfer_logit_over_cls"],
                     rr["routing_gain"])

    return _write(report, args)


def _write(report: dict, args) -> int:
    if args.dry_run:
        log.info("\n(dry run — nothing written)")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    log.info("\nprobe -> %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

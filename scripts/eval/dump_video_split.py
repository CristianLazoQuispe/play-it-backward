#!/usr/bin/env python3
"""Run a trained video checkpoint over one split and leave the same logit dumps the trainer leaves.

    python scripts/eval/dump_video_split.py --split Val --dry-run
    python scripts/eval/dump_video_split.py --split Val --device cuda:0
    python scripts/eval/dump_video_split.py --split Test --device cuda:0 --models videomae_base
    python scripts/eval/dump_video_split.py --split Val --manifest ssv2 --tag _cia --models videomae_base
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "train"))

from train_video import (  # noqa: E402
    ARMS,
    IMAGENET_MEAN,
    MANIFESTS,
    OUT,
    SHUFFLE_EVAL_SEED,
    SPLIT_DIR,
    VideoClips,
    _head_commit,
    block_shuffle,
    build_model,
    clips_for,
    collate,
    views,
)

from playbackward.config import VideoDataConfig, load_config  # noqa: E402
from playbackward.datasets.cia import group_verbs  # noqa: E402
from playbackward.evaluation.pairs import chiral_accuracy, level_accuracies  # noqa: E402

log = logging.getLogger("dump_video_split")

MODELS = ("videomae_base",)   # the video hosts of the matrix
FIELDS = ("top1", "top5", "reversed_top1", "same_top1_rate", "block_shuffled_top1")
TOLERANCE = 5e-5   # Val: largest allowed |recomputed - recorded|; the records are 4 dp


def geometry(report: Path) -> dict:
    """frames / size / block / batch / model from the run's record. Any missing field is an error."""
    rec = json.loads(report.read_text())
    try:
        return {"frames": int(rec["frames"]), "size": int(rec["size"]),
                "block": int(rec["shuffle_block"]), "batch": int(rec["recipe"]["batch"]),
                "model": str(rec["model"]), "best": rec["best"], "report": rec}
    except KeyError as e:
        raise KeyError(f"{report}: field {e} is missing; the geometry cannot be inferred") from e


def outputs(stem: str, split: str, out: Path) -> dict[str, Path]:
    """Where one run's arrays go. Val is the verification pass and must not touch the trainer's files, so it
    writes `valcheck`; Test carries the split in every name."""
    prefix = "valcheck" if split == "Val" else split.lower()
    names = {"forward": f"{prefix}_logits", "reversed": f"{prefix}_rev_logits",
             "shuffled": f"{prefix}_shuf_logits", "block": f"{prefix}_blockshuf_logits",
             "labels": f"{prefix}_labels"}
    paths = {k: out / f"{stem}_{v}.npy" for k, v in names.items()}
    paths["record"] = out / f"{stem}_{prefix}_dump.json"
    return paths


def aggregate(f, r, s, b, y) -> dict[str, float]:
    """The trainer's five numbers plus the two shuffle rates."""
    top = f.argmax(1)
    order = np.argsort(-f, axis=1, kind="stable")[:, :5]
    return {"top1": float((top == y).mean()),
            "top5": float((order == y[:, None]).any(1).mean()),
            "reversed_top1": float((r.argmax(1) == y).mean()),
            "same_top1_rate": float((r.argmax(1) == top).mean()),
            "same_top1_rate_shuffled": float((s.argmax(1) == top).mean()),
            "block_shuffled_top1": float((b.argmax(1) == y).mean()),
            "same_top1_rate_block_shuffled": float((b.argmax(1) == top).mean())}


def infer(ckpt: Path, geo: dict, sources: list, ys: np.ndarray, classes: list[str],
          workers: int, device_str: str):
    """The trainer's `evaluate` loop, verbatim in what matters: seed per batch, autocast, order."""
    import torch
    from torch.utils.data import DataLoader

    device = torch.device(device_str)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    if state.get("model_name") != geo["model"]:
        raise SystemExit(f"{ckpt.name} records model {state.get('model_name')!r}; the report says "
                         f"{geo['model']!r}")
    model = build_model(geo["model"], len(classes), geo["frames"])
    model.load_state_dict(state["model"])
    model.to(device).eval()
    axis = 1
    loader = DataLoader(VideoClips(sources, ys, geo["frames"], geo["size"], pad_value=IMAGENET_MEAN),
                        batch_size=geo["batch"], shuffle=False, num_workers=workers,
                        collate_fn=collate, pin_memory=True, drop_last=False)

    info: dict = {"epoch": state.get("epoch"), "n_clips": len(ys), "n_classes": len(classes)}
    fwd, rev_l, shuf_l, block_l, labels = [], [], [], [], []
    t0 = time.time()
    with torch.no_grad():
        for batch_i, (x, y) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            eval_seed = SHUFFLE_EVAL_SEED + batch_i
            r, s = views(x, eval_seed, axis)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                fwd.append(model(x).float().cpu().numpy())
                rev_l.append(model(r).float().cpu().numpy())
                shuf_l.append(model(s.to(device)).float().cpu().numpy())
                block_l.append(model(block_shuffle(x, eval_seed, axis, geo["block"]))
                               .float().cpu().numpy())
            labels.append(y.numpy())
            if batch_i % 50 == 0:
                log.info("    batch %d / %d  (%.0f s)", batch_i, -(-len(ys) // geo["batch"]),
                         time.time() - t0)
    arrays = tuple(np.concatenate(a) for a in (fwd, rev_l, shuf_l, block_l, labels))
    info.update(minutes=(time.time() - t0) / 60,
                gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else device_str)
    return arrays, info


def save(path: Path, array: np.ndarray) -> None:
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, array)
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["Val", "Test"], required=True)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--dataset", default="ASLCitizen2731")
    p.add_argument("--split-dir", type=Path, default=SPLIT_DIR,
                   help="directory holding {dataset}_96-{split}.hdf5")
    p.add_argument("--manifest", choices=MANIFESTS, default=None,
                   help="a CiA run: the stem carries cia_{name}, Val is the authors' validation "
                        "split, and the record gains the per-group chiral accuracy")
    p.add_argument("--seeds", default="379")
    p.add_argument("--tag", default="_full16", help="the run's --tag, as the matrix builds the stem")
    p.add_argument("--runs-dir", type=Path, default=OUT, help="where the checkpoints and reports are")
    p.add_argument("--out", type=Path, default=OUT, help="where the dumps go (default: beside them)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

    if a.manifest:
        if a.split == "Test":
            raise SystemExit(f"--manifest {a.manifest}: CiA publishes no test split; its read is "
                             f"the validation number, labelled as such (--split Val)")
        a.dataset = f"cia_{a.manifest}"
    stems = [f"{arm}_{model}_{a.dataset}_seed{seed}{a.tag}"
             for model in a.models.split(",") for arm in a.arms.split(",")
             for seed in a.seeds.split(",")]
    if not a.manifest:
        hdf5 = a.split_dir / f"{a.dataset}_96-{a.split}.hdf5"
        if not hdf5.exists():
            raise SystemExit(f"split file not found: {hdf5}")
    plan = []
    for stem in stems:
        ckpt, report = a.runs_dir / f"{stem}_best.pth", a.runs_dir / f"{stem}_report.json"
        for f in (ckpt, report):
            if not f.exists():
                raise SystemExit(f"{stem}: {f} is absent")
        geo = geometry(report)
        outs = outputs(stem, a.split, a.out)
        if a.split == "Test" and outs["forward"].exists():
            if a.dry_run:
                log.warning("  %s exists: a real run would refuse", outs["forward"].name)
            else:
                raise SystemExit(f"{outs['forward']} exists. A declared dump is not silently redone; "
                                 f"move it aside first.")
        plan.append((stem, ckpt, geo, outs))
        log.info("%-48s %-14s frames %d size %d block %d batch %d -> %s", stem, geo["model"],
                 geo["frames"], geo["size"], geo["block"], geo["batch"], outs["forward"].name)
    if a.dry_run:
        log.info("DRY RUN: %d runs resolved on %s %s, nothing written", len(plan), a.dataset, a.split)
        return 0

    commit = _head_commit()
    sources, ys, classes, dropped = clips_for(a, a.split)
    if dropped:
        log.info("  dropped %d %s rows on %d absent videos", len(dropped), a.split,
                 len({d.path for d in dropped}))
    failures = []
    for stem, ckpt, geo, outs in plan:
        log.info("\n%s", stem)
        (f, r, s, b, y), info = infer(ckpt, geo, sources, ys, classes, a.workers, a.device)
        got = aggregate(f, r, s, b, y)
        for key, arr in (("forward", f), ("reversed", r), ("shuffled", s), ("block", b)):
            save(outs[key], arr.astype(np.float32))
        save(outs["labels"], y.astype(np.int64))
        record = {"stem": stem, "split": a.split, "dataset": a.dataset, "git_commit": commit,
                  "device": a.device,
                  "geometry": {k: geo[k] for k in ("frames", "size", "block", "batch", "model")},
                  "checkpoint_epoch": info["epoch"], "metrics": got, **info}
        if a.manifest:
            # The CiA number, read off the four passes. Reversed below 0.5 is the model flipping
            # with the arrow of time, which the forward labels score as wrong.
            record["chiral"] = {name: chiral_accuracy(arr, y, classes) for name, arr in
                                (("forward", f), ("reversed", r), ("shuffled", s), ("block", b))}
            record["n_dropped"] = len(dropped)
            # The same logits at the three levels of a CiA class: the class (verb + noun + direction),
            # the directed verb with the noun pooled, and the direction alone (chiral).
            cia = load_config(REPO_ROOT / "configs" / "cia" / f"{a.manifest}.yaml", VideoDataConfig)
            verbs = group_verbs(cia.splits_dir, a.manifest)
            record["levels"] = {name: level_accuracies(arr, y, classes, verbs) for name, arr in
                                (("forward", f), ("reversed", r), ("shuffled", s), ("block", b))}
            log.info("  chiral accuracy over %d groups: forward %.4f  reversed %.4f  shuffled %.4f  "
                     "block %.4f  (chance 0.5)", record["chiral"]["forward"]["n_groups"],
                     *(record["chiral"][k]["mean"] for k in ("forward", "reversed", "shuffled", "block")))
        original = a.runs_dir / f"{stem}_val_logits.npy"
        if a.split == "Val" and original.exists():
            record["max_abs_logit_diff_vs_original"] = float(np.abs(np.load(original) - f).max())
        if a.split == "Val":
            record["recorded_best"] = {k: geo["best"][k] for k in FIELDS}
            record["reproduces"] = all(abs(got[k] - float(geo["best"][k])) <= TOLERANCE
                                       for k in FIELDS)
            # Identical logits are the reproduction itself. The trainer's top-5 breaks ties with a
            # plain argsort and this script with a stable one, so on AMP-quantised logits one clip
            # can sit on either side of the fifth place (evaluation/metrics.py says why): a run
            # whose val logits match to the last bit reproduces, whatever the tie rule prints.
            if record.get("max_abs_logit_diff_vs_original") == 0.0 and not record["reproduces"]:
                off = {k: (got[k], float(geo["best"][k])) for k in FIELDS
                       if abs(got[k] - float(geo["best"][k])) > TOLERANCE}
                log.info("  logits identical to the run's own dump; %s differ only by the top-k tie "
                         "rule -> reproduces", ", ".join(off))
                record["reproduces"] = True
                record["reproduces_by"] = "identical logits; top-k tie rule differs on " + ", ".join(off)
            line = "  ".join(f"{k} {got[k]:.4f}/{float(geo['best'][k]):.4f}" for k in FIELDS)
            log.info("  recomputed/recorded: %s  |  max|dlogit| %s  |  %s", line,
                     record.get("max_abs_logit_diff_vs_original", "n/a"),
                     "REPRODUCES" if record["reproduces"] else "DOES NOT REPRODUCE")
            if not record["reproduces"]:
                failures.append(stem)
        else:
            log.info("  %s: %s  (%d clips, %.1f min)", a.split.lower(),
                     "  ".join(f"{k} {got[k]:.4f}" for k in FIELDS), info["n_clips"],
                     info["minutes"])
        outs["record"].write_text(json.dumps(record, indent=1, default=str))
    if failures:
        raise SystemExit(f"{len(failures)} run(s) do not reproduce their recorded best: {failures}")
    log.info("\n%d runs dumped on %s %s", len(plan), a.dataset, a.split)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

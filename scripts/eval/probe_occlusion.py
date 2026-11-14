#!/usr/bin/env python3
"""Temporal occlusion: how much of a recogniser's answer survives when parts of the clip are hidden.

A reader of the pose runs: the border check (docs/paper/protocol.md, Checks). Restored
from f057679^ for the WLASL100 / ASLCitizen100 exploration and widened from SignERT to every host
`train_slr.build_model` knows.

The reversal test asks what a model answers when the frames run backwards. This probe asks the
complementary question, the one Huang et al. (2018) and Sevilla-Lara et al. (2021) asked of action
benchmarks: how much of the FORWARD accuracy rests on the borders of the clip, or on its first
frames, before the trajectory exists. Citation clips run rest -> sign -> rest, so a model that keeps
its answer with the borders alone is reading the recording protocol, not the sign.

Windows (all defined on each clip's VALID frames, padding untouched):

    full        every valid frame, the reference pass
    inner       drop the first and last 15% (the H5 border ablation)
    borders     keep ONLY the first and last 15%
    first:K     keep only the first K% (K in 10, 20, 30, 50)
    decile:I    hide the I-th tenth of the clip, I in 1..10 (an occlusion-importance profile)

Hidden frames are replaced by the NEAREST kept frame, never by zeros: a run of zeros would be a
border cue of the kind this probe exists to detect. Each window is scored forward and reversed, so
the output carries top-1 and the same-answer rate under reversal per window, per arm and seed.

    python scripts/eval/probe_occlusion.py --dry-run
    python scripts/eval/probe_occlusion.py --model signert --dataset WLASL100 --num-classes 100 \
        --arms M0,M4s --seeds 379,42,500 --tag _wlasl100 --split val --device cuda:3
    python scripts/eval/probe_occlusion.py --windows full,inner,borders,first:20 --deciles

Reading the TEST split is a protocol event: it is refused unless `--allow-test` is passed, and it
belongs inside a declared test read (docs/paper/protocol.md, The test read).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "eval"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "train"))

from playbackward.config import asl_citizen  # noqa: E402

log = logging.getLogger("probe_occlusion")
RUNS = asl_citizen().outputs_dir / "runs_slr"
PROBE = asl_citizen().outputs_dir / "probe"
FULL_SPLITS = asl_citizen().pose96_split_dir
BORDER = 0.15
DEFAULT_WINDOWS = "full,inner,borders,first:20,first:50"


def keep_mask(lengths: np.ndarray, t: int, window: str) -> np.ndarray:
    """Boolean `[N, T]`: True where a valid frame is KEPT under `window`. Padding is always False.

    Pure numpy so it can be tested without torch. `lengths` holds the number of valid frames per
    sequence; frames at index >= length are padding and are never kept.
    """
    lengths = np.asarray(lengths, dtype=np.int64)
    if lengths.ndim != 1 or (lengths < 1).any() or (lengths > t).any():
        raise ValueError(f"lengths must be 1-D with 1 <= length <= T={t}; got {lengths}")
    pos = np.arange(t)[None, :]
    valid = pos < lengths[:, None]
    lo = np.floor(BORDER * lengths).astype(np.int64)[:, None]        # first inner index
    hi = np.ceil((1.0 - BORDER) * lengths).astype(np.int64)[:, None]  # one past the last inner index
    if window == "full":
        keep = valid
    elif window == "inner":
        keep = (pos >= lo) & (pos < hi)
    elif window == "borders":
        keep = valid & ((pos < lo) | (pos >= hi))
    elif window.startswith("first:"):
        pct = int(window.split(":", 1)[1])
        if not 0 < pct <= 100:
            raise ValueError(f"first:K needs 0 < K <= 100; got {window}")
        n_keep = np.maximum(1, np.ceil(pct / 100.0 * lengths)).astype(np.int64)[:, None]
        keep = pos < n_keep
    elif window.startswith("decile:"):
        i = int(window.split(":", 1)[1])
        if not 1 <= i <= 10:
            raise ValueError(f"decile:I needs 1 <= I <= 10; got {window}")
        start = np.floor((i - 1) / 10.0 * lengths).astype(np.int64)[:, None]
        stop = np.floor(i / 10.0 * lengths).astype(np.int64)[:, None]
        keep = valid & ~((pos >= start) & (pos < stop))
    else:
        raise ValueError(f"unknown window {window!r}")
    # A window that would keep nothing for a very short clip keeps its first frame instead of
    # producing an empty sequence; that clip is then a constant frame, which is the honest limit.
    empty = ~keep.any(axis=1)
    keep[empty, 0] = True
    return keep


def source_index(keep: np.ndarray) -> np.ndarray:
    """For each position, the index of the NEAREST kept frame (ties go to the earlier one).

    `[N, T]` int64. Kept positions map to themselves; hidden positions read the closest kept frame,
    which is what "replace by the nearest kept frame" means. Padding positions (never kept) also
    receive a source, but the caller keeps the padding mask, so the model never attends to them.
    """
    n, t = keep.shape
    pos = np.arange(t)
    out = np.empty((n, t), dtype=np.int64)
    for r in range(n):
        kept = pos[keep[r]]
        # index of the first kept position >= p, clipped, and the last kept position <= p
        nxt = np.searchsorted(kept, pos, side="left")
        nxt = np.minimum(nxt, len(kept) - 1)
        prv = np.maximum(nxt - 1, 0)
        cand_next, cand_prev = kept[nxt], kept[prv]
        has_prev = kept[prv] <= pos
        d_next = np.abs(cand_next - pos)
        d_prev = np.where(has_prev, np.abs(pos - cand_prev), np.iinfo(np.int64).max)
        out[r] = np.where(d_prev <= d_next, cand_prev, cand_next)
    return out


def apply_window(inputs, padding_mask, window: str):
    """Occlude a padded batch `[N, T, D]` under `window`. Padding positions keep their PAD values:
    the GCN hosts read all 50 frames of their fixed window with no mask, so a padding slot filled
    with the nearest valid frame changed their input even under `full` (caught on WLASL100 val:
    TGCN `full` sat 2-5 points under its record while SignERT matched)."""
    import torch

    lengths = (~padding_mask).sum(dim=1).cpu().numpy()
    keep = keep_mask(lengths, inputs.shape[1], window)
    src = torch.as_tensor(source_index(keep), device=inputs.device)
    occluded = torch.gather(inputs, 1, src.unsqueeze(-1).expand_as(inputs))
    return torch.where(padding_mask.unsqueeze(-1), inputs, occluded)


def score(model, loader, device, windows: list[str], name: str = "signert") -> dict:
    """Per window: forward top-1 and same-answer rate under reversal of the occluded clip."""
    import torch
    from train_slr import features

    from playbackward.preprocessing.reversal_torch import reverse_padded_batch

    hits = {w: 0 for w in windows}
    same = {w: 0 for w in windows}
    n = 0
    model.eval()
    with torch.no_grad():
        for inputs, masks, labels, _, _ in loader:
            inputs, masks = inputs.to(device), masks.to(device)
            labels = labels.to(device)
            for w in windows:
                x = apply_window(inputs, masks, w)
                fwd = features(model, name, x, masks)[0].argmax(1)
                rev = features(model, name, reverse_padded_batch(x, masks), masks)[0].argmax(1)
                hits[w] += int((fwd == labels).sum())
                same[w] += int((fwd == rev).sum())
            n += int(labels.numel())
    return {w: {"top1": hits[w] / n, "same_top1_reversed": same[w] / n, "n": n} for w in windows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arms", default="M0,M4s")
    parser.add_argument("--seeds", default="379", help="comma-separated; every seed must exist")
    parser.add_argument("--model", default="signert")
    parser.add_argument("--dataset", default="ASLCitizen2731")
    parser.add_argument("--num-classes", type=int, default=2731)
    parser.add_argument("--tag", default="",
                        help="the run's --tag, concatenated onto the stem with no separator (the "
                             "twelve published pose checkpoints carry _rerun)")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--allow-test", action="store_true",
                        help="reading TEST is a protocol event; pass this only inside a declared read")
    parser.add_argument("--split-dir", type=Path, default=FULL_SPLITS)
    parser.add_argument("--windows", default=DEFAULT_WINDOWS,
                        help=f"comma-separated windows (default {DEFAULT_WINDOWS})")
    parser.add_argument("--deciles", action="store_true", help="also hide each tenth in turn")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, default=None,
                        help=f"JSON report (default {PROBE}/occlusion_<model>_<dataset><tag>_<split>.json); "
                             f"a CSV with the same stem is written beside it")
    parser.add_argument("--dry-run", action="store_true", help="list runs and windows, run nothing")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

    if args.split == "test" and not args.allow_test:
        parser.error("--split test is a protocol event; pass --allow-test inside a declared read")
    windows = [w.strip() for w in args.windows.split(",") if w.strip()]
    if args.deciles:
        windows += [f"decile:{i}" for i in range(1, 11)]
    for w in windows:  # validate the names before touching a GPU
        keep_mask(np.array([20]), 20, w)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    runs = []
    for arm in arms:
        for seed in seeds:
            stem = f"{arm}_{args.model}_{args.dataset}_seed{seed}{args.tag}"
            ckpt = RUNS / f"{stem}_best.pth"
            if not ckpt.exists():
                parser.error(f"no checkpoint for {arm} seed {seed}: {ckpt}")
            runs.append((arm, seed, stem, ckpt))
    out = args.out or PROBE / f"occlusion_{args.model}_{args.dataset}{args.tag}_{args.split}.json"
    if out.exists():
        parser.error(f"{out} exists; pass a new --out rather than overwrite a reading")
    log.info("%d runs x %d windows on %s/%s -> %s", len(runs), len(windows), args.dataset,
             args.split, out)
    log.info("windows: %s", ", ".join(windows))
    if args.dry_run:
        log.info("(dry run: nothing executed)")
        return 0

    import torch
    from probe_blindness import build_loaders
    from train_slr import build_model

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    loader = build_loaders(args.dataset, args.num_classes, args.batch_size, device,
                           args.split_dir, args.num_workers, args.model)[args.split]
    report = {"model": args.model, "dataset": args.dataset, "split": args.split, "windows": windows,
              "border_fraction": BORDER, "runs": {}}
    for arm, seed, stem, ckpt_path in runs:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model = build_model(args.model, args.num_classes, 0.3)
        model.load_state_dict(ckpt["model"])
        res = score(model.to(device), loader, device, windows, args.model)
        report["runs"][stem] = {"arm": arm, "seed": seed, "epoch": int(ckpt["epoch"]),
                                "windows": res}
        ref = res["full"]["top1"] if "full" in res else float("nan")
        for w in windows:
            log.info("  %-4s s%-4d %-10s top1 %.4f (%.0f%% of full)  same-rev %.4f", arm, seed, w,
                     res[w]["top1"], 100 * res[w]["top1"] / ref if ref else float("nan"),
                     res[w]["same_top1_reversed"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    with out.with_suffix(".csv").open("w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["arm", "seed", "window", "top1", "same_top1_reversed", "n"])
        for r in report["runs"].values():
            for w, v in r["windows"].items():
                wr.writerow([r["arm"], r["seed"], w, f"{v['top1']:.6f}",
                             f"{v['same_top1_reversed']:.6f}", v["n"]])
    log.info("wrote %s and %s", out, out.with_suffix(".csv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

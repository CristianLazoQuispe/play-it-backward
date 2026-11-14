#!/usr/bin/env python
"""Videos -> 96-keypoint pose HDF5, in the layout the pose trainers read.

Reproduces the pose released with the authors' WholeBodyPose framework (Lazo-Quispe et al., ICMV
2025), which every pose model of the paper reads: RTMPose/RTMW whole-body through rtmlib.

    python scripts/data/extract_pose96.py \
        --video-dir  $PIB_DATA_ROOT/ASL_Citizen/videos \
        --split-csv  $PIB_DATA_ROOT/ASL_Citizen/splits/test.csv \
        --out        $PIB_DATA_ROOT/pose96/ASLCitizen2731_96-Test.hdf5

Pipeline (see `playbackward.pose96`): rtmlib `Wholebody(mode='performance')` on onnxruntime ->
score filtering with `kpt_thr=2.5` -> COCO-WholeBody 133 -> 96 points, divided by frame size.

Output layout, one group per clip, keys "0", "1", ...:
    <i>/data        float64 [T, 2, 96]   x row then y row, frame units, undetected = 0
    <i>/label       bytes                gloss (the split CSV's `Gloss` column, as is)
    <i>/video_name  bytes                path of the source video
The trainers (`playbackward.slr.dataset`) apply the frame filters and the -0.5 centring at load time.

Without `--split-csv` every video in `--video-dir` is processed and the label is taken from the
file name (`<id>-<GLOSS>.mp4` -> `GLOSS`, spaces removed, upper-cased).

Needs the `pose` extra: rtmlib, onnxruntime, opencv-python. Use `--device cuda` with
onnxruntime-gpu for a full dataset; CPU works but is slow in `performance` mode.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def list_jobs(video_dir: Path, split_csv: Path | None, limit: int | None):
    """`[(video_path, gloss)]` in split-CSV order (or sorted file order)."""
    jobs = []
    if split_csv is not None:
        with split_csv.open(newline="") as fh:
            for row in csv.DictReader(fh):
                jobs.append((video_dir / row["Video file"], row["Gloss"]))
    else:
        for p in sorted(video_dir.iterdir()):
            if p.suffix.lower() in VIDEO_EXT:
                gloss = p.stem.split("-", 1)[-1].replace(" ", "").upper()
                jobs.append((p, gloss))
    return jobs[:limit] if limit else jobs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--video-dir", type=Path, required=True)
    ap.add_argument("--split-csv", type=Path, default=None,
                    help="ASL-Citizen style CSV with 'Video file' and 'Gloss' columns")
    ap.add_argument("--out", type=Path, required=True, help="output .hdf5")
    ap.add_argument("--mode", default="performance", choices=["performance", "balanced", "lightweight"],
                    help="rtmlib Wholebody mode (paper: performance)")
    ap.add_argument("--device", default="cpu", help="cpu | cuda")
    ap.add_argument("--kpt-thr", type=float, default=None,
                    help="score threshold (default: per mode, 2.5 for performance as in the paper)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N videos")
    ap.add_argument("--dry-run", action="store_true", help="list what would be done and exit")
    args = ap.parse_args(argv)

    jobs = list_jobs(args.video_dir, args.split_csv, args.limit)
    missing = [p for p, _ in jobs if not p.exists()]
    print(f"{len(jobs)} videos, {len(missing)} missing, mode={args.mode}, device={args.device}")
    if args.dry_run:
        for p, g in jobs[:10]:
            print(f"  {g:<20s} {p}{'  [MISSING]' if not p.exists() else ''}")
        if len(jobs) > 10:
            print(f"  ... {len(jobs) - 10} more")
        print(f"would write {args.out}")
        return 0

    import h5py
    from rtmlib import Wholebody

    from playbackward import pose96

    model = Wholebody(mode=args.mode, backend="onnxruntime", device=args.device, to_openpose=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    written = 0
    with h5py.File(args.out, "w") as h5:
        for i, (path, gloss) in enumerate(jobs):
            if not path.exists():
                print(f"[skip] missing {path}", file=sys.stderr)
                continue
            try:
                pts, _ = pose96.estimate_video(path, mode=args.mode, model=model,
                                                kpt_thr=args.kpt_thr)
            except Exception as exc:  # noqa: BLE001 -- one bad video must not stop a dataset
                print(f"[skip] {path}: {exc}", file=sys.stderr)
                continue
            grp = h5.create_group(str(written))
            grp["video_name"] = str(path)
            grp["label"] = gloss
            grp["data"] = pose96.to_hdf5_layout(pts)
            written += 1
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(jobs)}  {time.time() - t0:.0f}s")
    print(f"wrote {written} clips to {args.out} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

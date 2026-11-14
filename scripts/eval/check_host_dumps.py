#!/usr/bin/env python3
"""Check a host's test dumps before any reader runs: five arrays with the right shapes, labels in
the order of data/splits/asl_citizen_test.csv, four views that differ, and a record JSON that names
the stem. Exit 1 at the first failure, naming it.

    python scripts/eval/check_host_dumps.py --stem I3D_official_ASLCitizen2731_seed0_ext
    python scripts/eval/check_host_dumps.py --stem MyModel_official_ASLCitizen2731_seed0_ext \\
        --runs-dir $PIB_OUTPUT_ROOT/runs_external
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from playbackward.config import asl_citizen  # noqa: E402
from playbackward.evaluation.dumps import dump_paths  # noqa: E402
from playbackward.evaluation.metrics import top_k_accuracy  # noqa: E402

RUNS = asl_citizen().outputs_dir / "runs_external"
CSV = REPO_ROOT / "data" / "splits" / "asl_citizen_test.csv"


def labels_of(csv_path: Path) -> np.ndarray:
    with csv_path.open(newline="") as fh:
        rows = list(csv.DictReader(ln for ln in fh if not ln.startswith("#")))
    return np.asarray([int(r["label"]) for r in rows], dtype=np.int64)


def check(stem: str, runs: Path, csv_path: Path, num_classes: int) -> list[str]:
    """Every problem found, in order; an empty list is a pass."""
    problems: list[str] = []
    paths = dump_paths(stem, "test", runs)
    missing = [k for k, p in paths.items() if not p.exists()]
    if missing:
        return [f"missing dumps: {missing} (expected {paths['forward'].name} and its four siblings)"]
    want = labels_of(csv_path)
    n = len(want)
    labels = np.load(paths["labels"])
    if labels.shape != (n,):
        problems.append(f"labels: shape {labels.shape}, expected ({n},) = the rows of {csv_path.name}")
    elif not np.array_equal(labels.astype(np.int64), want):
        first = int(np.flatnonzero(labels != want)[0])
        problems.append(f"labels: differ from {csv_path.name} first at row {first} "
                        f"({int(labels[first])} vs {int(want[first])}); the rows are not in the dump order")
    views = {}
    for k in ("forward", "reversed", "shuffled", "block"):
        x = np.load(paths[k], mmap_mode="r")
        if x.shape != (n, num_classes):
            problems.append(f"{k}: shape {x.shape}, expected ({n}, {num_classes})")
            continue
        if x.dtype != np.float32:
            problems.append(f"{k}: dtype {x.dtype}, expected float32")
        if not np.isfinite(x).all():
            problems.append(f"{k}: non-finite logits")
        views[k] = x
    if "forward" in views:
        for k in ("reversed", "shuffled", "block"):
            if k in views and np.array_equal(views[k], views["forward"]):
                problems.append(f"{k}: identical to forward; the view was not applied")
    record = runs / f"{stem}_test_record.json"
    if not record.exists():
        problems.append(f"record: {record.name} missing")
    else:
        rec = json.loads(record.read_text())
        if rec.get("stem") != stem:
            problems.append(f"record: stem {rec.get('stem')!r} != {stem!r}")
        if rec.get("n_clips") != n:
            problems.append(f"record: n_clips {rec.get('n_clips')} != {n}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stem", required=True, help="e.g. I3D_official_ASLCitizen2731_seed0_ext")
    ap.add_argument("--runs-dir", type=Path, default=RUNS)
    ap.add_argument("--csv", type=Path, default=CSV, help="the test split CSV the rows must follow")
    ap.add_argument("--num-classes", type=int, default=2731)
    a = ap.parse_args(argv)
    problems = check(a.stem, a.runs_dir, a.csv, a.num_classes)
    if problems:
        print(f"{a.stem}: FAIL")
        for p in problems:
            print(f"  {p}")
        return 1
    paths = dump_paths(a.stem, "test", a.runs_dir)
    logits, labels = np.load(paths["forward"]), np.load(paths["labels"])
    top1 = top_k_accuracy(logits, labels, 1)
    line = f"{a.stem}: ok  {len(labels)} clips, forward top-1 {top1:.4f}"
    rec = json.loads((a.runs_dir / f"{a.stem}_test_record.json").read_text())
    if rec.get("published_top1") is not None:
        gap = abs(top1 - float(rec["published_top1"]))
        verdict = "PASSED" if gap <= 0.01 else "FAILED"
        line += f"  (published {float(rec['published_top1']):.4f}, gate {verdict} at +-1 point)"
    print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

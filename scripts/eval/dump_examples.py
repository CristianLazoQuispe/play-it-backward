#!/usr/bin/env python3
"""The one-clip illustrations of the gallery figure of the submitted version (it contains ASL-Citizen
frames and is not in the camera-ready or on the project page): what two models answer to six test clips
played backwards, read from the cached test logits. No model runs.

    python scripts/eval/dump_examples.py --dry-run
    python scripts/eval/dump_examples.py --out examples.json   # the gallery's six glosses
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from playbackward.config import asl_citizen  # noqa: E402
from playbackward.evaluation.dumps import load_vocabulary, resolve_stem  # noqa: E402

log = logging.getLogger("dump_examples")
PAIRS = REPO_ROOT / "configs" / "asl" / "pairs_certified.csv"
GALLERY = ("TAN", "LEND", "JOIN", "ERUPT1", "SUNRISE", "ALONE")   # the submitted version's gallery
ROLES = {"M0": "ce", "M4s": "reverse"}


def certified_mates(path: Path = PAIRS) -> dict[str, dict]:
    """{gloss: {"mate", "symmetric"}} from both sides of every certified pair."""
    out = {}
    with path.open(newline="") as fh:
        for r in csv.DictReader(ln for ln in fh if not ln.startswith("#")):
            sides = ((r["gloss_a"], r["gloss_b"], r["sym_a"]), (r["gloss_b"], r["gloss_a"], r["sym_b"]))
            for g, mate, sym in sides:
                out[g.strip().upper()] = {"mate": mate.strip().upper(),
                                          "symmetric": sym.strip().lower().startswith("sim")}
    return out


def test_clips(split_dir: Path, dataset: str, labels: np.ndarray, classes: list[str]) -> list[str]:
    """Video basename per logit row, in loader order, checked against the labels array."""
    import h5py

    with h5py.File(split_dir / f"{dataset}_96-Test.hdf5", "r") as fh:
        keys = list(fh.keys())
        if len(keys) != len(labels):
            raise ValueError(f"{len(keys)} HDF5 entries vs {len(labels)} logit rows: not the same read")
        names, glosses = [], []
        for k in keys:
            names.append(os.path.basename(fh[k]["video_name"][()].decode()))
            glosses.append(fh[k]["label"][()].decode())
    wrong = [i for i, (g, lab) in enumerate(zip(glosses, labels, strict=True)) if classes[int(lab)] != g]
    if wrong:
        raise ValueError(f"{len(wrong)} rows whose HDF5 label is not the labels array's class "
                         f"(first: row {wrong[0]}): the loader order is not the key order")
    return names


def signers(splits_dir: Path, split_file: str) -> dict[str, str]:
    with (splits_dir / split_file).open(newline="") as fh:
        return {r["Video file"]: r["Participant ID"] for r in csv.DictReader(fh)}


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()


def choose(gloss: str, idx: int, labels, forward_ce, clips, signer_of, taken: set[str]) -> int | None:
    rows = np.flatnonzero(labels == idx)
    ok = [i for i in rows if forward_ce[i].argmax() == idx and signer_of.get(clips[i], "?") not in taken]
    if not ok:
        log.warning("%s: no test clip recognised forward by CE with an unused signer; skipped", gloss)
        return None
    return min(ok, key=lambda i: clips[i])


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glosses", default=",".join(GALLERY),
                    help="comma-separated gallery glosses (default: the paper's six)")
    ap.add_argument("--model", default="signert")
    ap.add_argument("--arms", default="M0,M4s", help="the CE arm and the + reverse arm, in that order")
    ap.add_argument("--seed", type=int, default=379)
    ap.add_argument("--dataset", default="ASLCitizen2731")
    ap.add_argument("--tag", default="_rerun", help="the runs' --tag, as eval_visual_pairs.py takes it")
    ap.add_argument("--runs-dir", type=Path, help="where the test dumps are (default <outputs_dir>/runs_slr)")
    ap.add_argument("--out", type=Path, default=Path("examples.json"))
    ap.add_argument("--dry-run", action="store_true", help="print the rows, write nothing")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = asl_citizen()
    classes = load_vocabulary(args.dataset, "test")
    gloss_to_idx = {g: i for i, g in enumerate(classes)}
    mates = certified_mates()
    glosses = [g.strip().upper() for g in args.glosses.split(",") if g.strip()]
    missing = [g for g in glosses if g not in mates]
    if missing:
        raise SystemExit(f"not in configs/asl/pairs_certified.csv: {missing}")
    arms = args.arms.split(",")
    if len(arms) != 2 or any(a not in ROLES for a in arms):
        raise SystemExit(f"--arms must be a CE arm and a + reverse arm (one of {sorted(ROLES)}), got {arms}")
    dumps, stems = {}, {}
    for arm in arms:
        stems[arm], dumps[arm] = resolve_stem(arm, args.model, args.dataset, args.seed, args.tag.split(","),
                                              "test", args.runs_dir)
    labels = np.load(dumps[arms[0]]["labels"])
    if not np.array_equal(labels, np.load(dumps[arms[1]]["labels"])):
        raise SystemExit("the two arms were read on different label arrays")
    forward_ce = np.load(dumps[arms[0]]["forward"])
    rev = {arm: np.load(dumps[arm]["reversed"]) for arm in arms}
    clips = test_clips(Path(cfg.pose96_split_dir), args.dataset, labels, classes)
    signer_of = signers(Path(cfg.splits_dir), cfg.split_files["test"])

    rows, taken = [], set()
    for g in glosses:
        i = choose(g, gloss_to_idx[g], labels, forward_ce, clips, signer_of, taken)
        if i is None:
            continue
        taken.add(signer_of.get(clips[i], "?"))
        row = {"gloss": g, "mate": mates[g]["mate"], "symmetric": mates[g]["symmetric"],
               "clip": clips[i], "signer": signer_of.get(clips[i], ""), "row": int(i), "seed": args.seed}
        for arm in arms:
            p = softmax(rev[arm][i].astype(np.float64))
            top = np.argsort(-p)[:3]
            row[ROLES[arm]] = [classes[int(top[0])], round(float(p[top[0]]), 4)]
            row[f"{ROLES[arm]}_top3"] = [[classes[int(k)], round(float(p[k]), 4)] for k in top]
        rows.append(row)
        log.info("%-10s clip %-40s signer %-4s  CE %-12s %.2f   + reverse %-12s %.2f  (expected %s)",
                 g, row["clip"], row["signer"], *row["ce"], *row["reverse"],
                 g if row["symmetric"] else row["mate"])
    payload = {"generated_by": "scripts/eval/dump_examples.py", "git": git_sha(),
               "date": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "split": "test",
               "stems": [stems[a] for a in arms], "rule": "forward-correct under CE, one signer per row, "
               "first by video name; answers = argmax of the cached reversed logits",
               "strips": {"pair": "DEMOTE/PROMOTE"},
               "gallery": {"host": args.model, "seed": args.seed, "rows": rows}}
    if args.dry_run:
        print(f"[dry-run] would write {args.out} ({len(rows)} rows)")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    log.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

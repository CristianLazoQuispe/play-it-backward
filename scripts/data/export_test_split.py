#!/usr/bin/env python3
"""Write data/splits/asl_citizen_test.csv: the ASL-Citizen test split in the row order every logit
dump uses, with the label index, the signer and the certified-pair membership. No machine path is
written: `video_name` is the file name of the official release.

    python scripts/data/export_test_split.py            # dry: counts, checks, and the diff against the file
    python scripts/data/export_test_split.py --write    # write the CSV
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "train"))

from train_video import clip_list  # noqa: E402

from playbackward.config import asl_citizen  # noqa: E402

OUT = REPO_ROOT / "data" / "splits" / "asl_citizen_test.csv"
PAIRS = REPO_ROOT / "configs" / "asl" / "pairs_certified.csv"
COLUMNS = ("row", "video_name", "gloss", "label", "signer", "pair_id", "mate_gloss", "stratum", "scored")
HEADER = ("The official ASL-Citizen test split in the row order of every logit dump "
          "(scripts/data/export_test_split.py).",
          "row = position in {stem}_test_*.npy; label = index into the Train-sorted gloss list; "
          "pair columns from configs/asl/pairs_certified.csv (empty when the gloss is in no certified pair).")


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(ln for ln in fh if not ln.startswith("#")))


def pair_membership(pairs_path: Path = PAIRS) -> dict[str, dict]:
    """{gloss: {pair_id, mate_gloss, stratum, scored}} from both sides of every certified pair."""
    out: dict[str, dict] = {}
    for r in read_csv(pairs_path):
        for g, mate in ((r["gloss_a"], r["gloss_b"]), (r["gloss_b"], r["gloss_a"])):
            if g in out:
                raise ValueError(f"gloss {g} appears in two certified pairs")
            out[g] = {"pair_id": r["pair_id"], "mate_gloss": mate, "stratum": r["stratum"],
                      "scored": r["scored"]}
    return out


def signers(splits_dir: Path, split_files: dict[str, str]) -> dict[str, dict[str, str]]:
    """{split: {video file: participant}} from the official CSVs."""
    out = {}
    for split, name in split_files.items():
        out[split] = {r["Video file"]: r["Participant ID"] for r in read_csv(splits_dir / name)}
    return out


def build_rows(pose96_split_dir: Path, splits_dir: Path, split_files: dict[str, str],
               pairs_path: Path = PAIRS, dataset: str = "ASLCitizen2731") -> list[dict]:
    paths, labels, classes = clip_list(dataset, "Test", pose96_split_dir)
    by_split = signers(splits_dir, split_files)
    test_signers = by_split["test"]
    pairs = pair_membership(pairs_path)
    rows = []
    for i, (path, label) in enumerate(zip(paths, labels, strict=True)):
        name = Path(path).name
        if name not in test_signers:
            raise KeyError(f"row {i}: {name} is not in the official test.csv")
        gloss = classes[int(label)]
        member = pairs.get(gloss, {})
        rows.append({"row": i, "video_name": name, "gloss": gloss, "label": int(label),
                     "signer": test_signers[name], "pair_id": member.get("pair_id", ""),
                     "mate_gloss": member.get("mate_gloss", ""), "stratum": member.get("stratum", ""),
                     "scored": member.get("scored", "")})
    if len(rows) != len(test_signers):
        raise ValueError(f"{len(rows)} HDF5 clips against {len(test_signers)} rows of test.csv")
    if len(classes) != len({r["label"] for r in rows}):
        raise ValueError(f"{len(classes)} classes in Train, {len({r['label'] for r in rows})} seen in Test")
    seen = {r["signer"] for r in rows}
    for other in ("train", "val"):
        shared = seen & set(by_split[other].values())
        if shared:
            raise ValueError(f"test shares signers with {other}: {sorted(shared)}")
    return rows


def write(rows: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        for ln in HEADER:
            fh.write(f"# {ln}\n")
        w = csv.DictWriter(fh, fieldnames=list(COLUMNS))
        w.writeheader()
        w.writerows(rows)


def summary(rows: list[dict]) -> str:
    scored = [r for r in rows if r["scored"] == "1" and r["stratum"] == "exact"]
    described = [r for r in rows if r["pair_id"]]
    n_gloss, n_signer = len({r["label"] for r in rows}), len({r["signer"] for r in rows})
    return (f"{len(rows)} clips, {n_gloss} glosses, {n_signer} signers; certified pairs: "
            f"{len({r['pair_id'] for r in described})} pairs / {len(described)} clips described, "
            f"{len({r['pair_id'] for r in scored})} scored exact pairs / {len(scored)} clips")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--write", action="store_true", help="write the CSV (default: dry run)")
    a = ap.parse_args(argv)
    cfg = asl_citizen()
    rows = build_rows(cfg.pose96_split_dir, cfg.splits_dir, cfg.split_files)
    print(summary(rows))
    if a.out.exists():
        old = read_csv(a.out)
        same = [{k: str(v) for k, v in r.items()} for r in rows] == old
        print(f"{a.out}: {'identical' if same else 'DIFFERS'} ({len(old)} rows on disk)")
    if not a.write:
        print("dry run: nothing written (--write)")
        return 0
    write(rows, a.out)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

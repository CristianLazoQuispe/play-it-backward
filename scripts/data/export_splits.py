#!/usr/bin/env python3
"""Export the id/gloss/label tables of the ASL-Citizen-Rev38 dataset release (no video, no pose).

Reads the 96-point pose HDF5 files only for their clip ids and gloss labels (the pose arrays are never
read or written), the official ASL-Citizen split CSVs for the participant ids, and the pair annotation
layer of this repo. Writes, under --out-dir:

    splits/{asl_citizen_2731,wlasl100,aslcitizen100}/{train,val,test}.csv
    label_maps/{asl_citizen_2731,wlasl100,aslcitizen100}.json
    pairs/pairs_certified.csv, pairs/pairs_dropped.csv      (comment-free, public column names)
    rev38/rev38_test_clips.csv                              (every test clip of the 19 Exact pairs)
    layouts/points_96.csv, layouts/connections_96.csv

Rules (the same as the trainer, src/playbackward/evaluation/dumps.py::load_vocabulary):
    label_idx = position of the gloss in sorted(set(Train glosses)) of that HDF5 vocabulary;
    row       = position of the clip in the HDF5 iteration order, i.e. the row of every logit dump.

Paths come from CLI flags or the environment, never from code:
    --pose-dir    or $PIB_POSE96_DIR,        else $PIB_DATA_ROOT/pose96
    --splits-dir  or $PIB_ASLC_SPLITS_DIR,   else $PIB_DATA_ROOT/ASL_Citizen/splits

    python scripts/data/export_splits.py --out-dir /tmp/rev38 --dry-run   # read + validate, write nothing
    python scripts/data/export_splits.py --out-dir /tmp/rev38             # write the tree
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS = (("train", "Train"), ("val", "Val"), ("test", "Test"))

# name in the release -> (HDF5 stem, has official ASL-Citizen participant ids, expected clip counts)
DATASETS = {
    "asl_citizen_2731": ("ASLCitizen2731", True, {"train": 40154, "val": 10304, "test": 32941}),
    "wlasl100": ("WLASL100", False, {"train": 1442, "val": 338, "test": 258}),
    "aslcitizen100": ("ASLCitizen100", True, {"train": 1707, "val": 393, "test": 1444}),
}
EXPECTED_VOCAB = {"asl_citizen_2731": 2731, "wlasl100": 100, "aslcitizen100": 100}

N_CERTIFIED, N_EXACT, N_ALMOST, N_DROPPED = 38, 19, 19, 12
N_REV38_EXACT_CLIPS, N_REV38_ALL_CLIPS = 467, 927

SYM = {"No": "no", "Casi": "almost", "Simetrico": "yes"}
CANDIDATE_ORIGIN = ("proposed by PocketSign trained with the reverse negative (arm M4s), "
                    "seeds 379/500/42, on ASL-Citizen test clips; reciprocal consensus")
PAIR_COLUMNS = ("pair_id", "gloss_a", "gloss_b", "stratum", "scored", "symmetric_gloss", "grade_annotators",
                "grade_final", "grade_changed_by_reviewer", "a_reversal_symmetric", "b_reversal_symmetric",
                "seed_agreement_ab", "seed_agreement_ba", "reviewer_comment", "reviewer_dialect_note",
                "n_test_clips_a", "n_test_clips_b", "candidate_origin", "expected_behaviour")
DROPPED_COLUMNS = ("dropped_id", "gloss_a", "gloss_b", "grade_annotators", "drop_reason")
REV38_COLUMNS = ("row", "video_name", "gloss", "label_idx", "mate_gloss", "mate_label_idx", "pair_id",
                 "stratum", "symmetric_gloss", "participant_id")


def fail(msg: str) -> None:
    raise SystemExit(f"export_splits: ERROR: {msg}")


def check(cond: bool, msg: str) -> None:
    if not cond:
        fail(msg)


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        fail(f"file not found: {path}")
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(ln for ln in fh if not ln.startswith("#")))


def env_path(flag: str | None, var: str, root_sub: str) -> Path | None:
    if flag:
        return Path(flag)
    if os.environ.get(var):
        return Path(os.environ[var])
    if os.environ.get("PIB_DATA_ROOT"):
        return Path(os.environ["PIB_DATA_ROOT"]) / root_sub
    return None


def read_hdf5_ids(path: Path) -> list[tuple[str, str]]:
    """[(video file name, gloss)] in the HDF5 iteration order; reads only the two scalar fields."""
    import h5py

    if not path.is_file():
        fail(f"HDF5 not found: {path}")
    out = []
    with h5py.File(path, "r") as fh:
        for key in fh:
            grp = fh[key]
            name = grp["video_name"][()]
            gloss = grp["label"][()]
            name = name.decode() if isinstance(name, bytes) else str(name)
            gloss = gloss.decode() if isinstance(gloss, bytes) else str(gloss)
            out.append((Path(name).name, gloss))
    return out


def official_participants(splits_dir: Path) -> dict[str, dict[str, tuple[str, str]]]:
    """{split: {video file: (participant id, gloss)}} from the official ASL-Citizen CSVs."""
    out = {}
    for split, _ in SPLITS:
        rows = read_csv(splits_dir / f"{split}.csv")
        for col in ("Participant ID", "Video file", "Gloss"):
            check(bool(rows) and col in rows[0], f"{splits_dir / f'{split}.csv'} lacks column {col!r}")
        out[split] = {r["Video file"]: (r["Participant ID"], r["Gloss"]) for r in rows}
    return out


def export_dataset(name: str, pose_dir: Path, official: dict | None) -> tuple[dict, list[str]]:
    stem, with_participants, expected = DATASETS[name]
    per_split = {split: read_hdf5_ids(pose_dir / f"{stem}_96-{hsplit}.hdf5") for split, hsplit in SPLITS}
    classes = sorted({g for _, g in per_split["train"]})
    check(len(classes) == EXPECTED_VOCAB[name], f"{name}: {len(classes)} Train glosses, "
          f"expected {EXPECTED_VOCAB[name]}")
    idx = {g: i for i, g in enumerate(classes)}
    tables = {}
    for split, _ in SPLITS:
        clips = per_split[split]
        check(len(clips) == expected[split],
              f"{name}/{split}: {len(clips)} clips, expected {expected[split]}")
        names = [n for n, _ in clips]
        check(len(set(names)) == len(names), f"{name}/{split}: duplicate video names")
        unknown = sorted({g for _, g in clips} - set(idx))
        check(not unknown, f"{name}/{split}: glosses absent from Train, e.g. {unknown[:3]}")
        rows = []
        for i, (video, gloss) in enumerate(clips):
            row = {"row": i, "video_name": video, "gloss": gloss, "label_idx": idx[gloss]}
            if with_participants:
                ref = official[split].get(video)
                check(ref is not None,
                      f"{name}/{split} row {i}: {video} not in the official {split}.csv")
                check(ref[1] == gloss, f"{name}/{split} row {i}: gloss {gloss} vs official {ref[1]}")
                row["participant_id"] = ref[0]
            rows.append(row)
        if with_participants and name == "asl_citizen_2731":
            check(len(rows) == len(official[split]), f"{name}/{split}: {len(rows)} clips vs "
                  f"{len(official[split])} official rows")
        tables[split] = rows
    if with_participants:
        signers = {s: {r["participant_id"] for r in tables[s]} for s, _ in SPLITS}
        check(not (signers["train"] & signers["test"] or signers["val"] & signers["test"]
                   or signers["train"] & signers["val"]), f"{name}: signer overlap between splits")
    return tables, classes


def grade(g: str) -> str:
    return "almost_exact" if g == "almost" else g


def clean_pairs(certified: list[dict]) -> list[dict]:
    out = []
    for r in certified:
        stratum = r["stratum"]
        check(stratum in ("exact", "almost"), f"pair {r['pair_id']}: stratum {stratum!r}")
        check(r["sym_a"] in SYM and r["sym_b"] in SYM, f"pair {r['pair_id']}: unknown symmetry mark")
        symmetric = int(r["symmetric_side"] == "1")
        out.append({
            "pair_id": int(r["pair_id"]), "gloss_a": r["gloss_a"], "gloss_b": r["gloss_b"],
            "stratum": "almost_exact" if stratum == "almost" else "exact",
            # Paper rule: all 19 Exact pairs are scored (the two symmetric ones included); Almost Exact
            # pairs are described, not scored.
            "scored": int(stratum == "exact"), "symmetric_gloss": symmetric,
            "grade_annotators": grade(r["grade_annotators"]),
            "grade_final": grade(r["grade_final"]),
            "grade_changed_by_reviewer": int(r["grade_changed"]),
            "a_reversal_symmetric": SYM[r["sym_a"]], "b_reversal_symmetric": SYM[r["sym_b"]],
            "seed_agreement_ab": r["seed_agreement_ab"], "seed_agreement_ba": r["seed_agreement_ba"],
            "reviewer_comment": " ".join(r["validator_comment_raw"].split()),
            "reviewer_dialect_note": int(r["validator_dialect_note"]),
            "n_test_clips_a": int(r["n_test_clips_a"]), "n_test_clips_b": int(r["n_test_clips_b"]),
            "candidate_origin": CANDIDATE_ORIGIN, "expected_behaviour": r["expected_behaviour"],
        })
    check(len(out) == N_CERTIFIED, f"{len(out)} certified pairs, expected {N_CERTIFIED}")
    strata = Counter(r["stratum"] for r in out)
    check(strata == {"exact": N_EXACT, "almost_exact": N_ALMOST}, f"strata {dict(strata)}")
    glosses = [g for r in out for g in (r["gloss_a"], r["gloss_b"])]
    check(len(set(glosses)) == 2 * N_CERTIFIED, "a gloss appears in two certified pairs")
    return out


def rev38_clips(pairs: list[dict], test_rows: list[dict], classes: list[str]) -> list[dict]:
    idx = {g: i for i, g in enumerate(classes)}
    member = {}
    for p in pairs:
        for g, mate in ((p["gloss_a"], p["gloss_b"]), (p["gloss_b"], p["gloss_a"])):
            check(g in idx, f"pair {p['pair_id']}: gloss {g} not in the 2731 vocabulary")
            member[g] = (p, mate)
    out, n_all = [], 0
    clips_per_gloss = Counter(r["gloss"] for r in test_rows)
    for p in pairs:
        check(clips_per_gloss[p["gloss_a"]] == p["n_test_clips_a"]
              and clips_per_gloss[p["gloss_b"]] == p["n_test_clips_b"],
              f"pair {p['pair_id']}: clip counts differ from n_test_clips_a/b")
    for r in test_rows:
        if r["gloss"] not in member:
            continue
        n_all += 1
        p, mate = member[r["gloss"]]
        if p["stratum"] != "exact":
            continue
        out.append({"row": r["row"], "video_name": r["video_name"], "gloss": r["gloss"],
                    "label_idx": r["label_idx"], "mate_gloss": mate, "mate_label_idx": idx[mate],
                    "pair_id": p["pair_id"], "stratum": p["stratum"], "symmetric_gloss": p["symmetric_gloss"],
                    "participant_id": r["participant_id"]})
    check(n_all == N_REV38_ALL_CLIPS, f"{n_all} test clips in the 38 pairs, expected {N_REV38_ALL_CLIPS}")
    check(len(out) == N_REV38_EXACT_CLIPS, f"{len(out)} Exact-pair clips, expected {N_REV38_EXACT_CLIPS}")
    return out


def cross_check_test_csv(path: Path, test_rows: list[dict]) -> None:
    """Row order and label index against the repo's data/splits/asl_citizen_test.csv (logit order)."""
    ref = read_csv(path)
    check(len(ref) == len(test_rows), f"{path.name}: {len(ref)} rows vs {len(test_rows)}")
    for a, b in zip(ref, test_rows, strict=True):
        check(int(a["row"]) == b["row"] and a["video_name"] == b["video_name"] and a["gloss"] == b["gloss"]
              and int(a["label"]) == b["label_idx"], f"{path.name}: row {a['row']} disagrees")


def write_csv(path: Path, rows: list[dict], columns: tuple[str, ...] | list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(columns), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True, help="root of the dataset tree to write")
    ap.add_argument("--pose-dir",
                    help="dir with {WLASL100,ASLCitizen100,ASLCitizen2731}_96-{Train,Val,Test}.hdf5")
    ap.add_argument("--splits-dir", help="official ASL-Citizen splits dir with train/val/test.csv")
    ap.add_argument("--pairs-certified", default=str(REPO_ROOT / "configs/asl/pairs_certified.csv"))
    ap.add_argument("--pairs-dropped", default=str(REPO_ROOT / "configs/asl/pairs_dropped.csv"))
    ap.add_argument("--layouts-dir", default=str(REPO_ROOT / "data/layouts"))
    ap.add_argument("--test-csv", default=str(REPO_ROOT / "data/splits/asl_citizen_test.csv"),
                    help="logit-order test CSV to cross-check against ('' to skip)")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--dry-run", action="store_true", help="read and validate everything, write nothing")
    a = ap.parse_args(argv)

    pose_dir = env_path(a.pose_dir, "PIB_POSE96_DIR", "pose96")
    splits_dir = env_path(a.splits_dir, "PIB_ASLC_SPLITS_DIR", "ASL_Citizen/splits")
    check(pose_dir is not None, "no pose dir: pass --pose-dir or set PIB_POSE96_DIR / PIB_DATA_ROOT")
    check(splits_dir is not None,
          "no splits dir: pass --splits-dir or set PIB_ASLC_SPLITS_DIR / PIB_DATA_ROOT")
    check(pose_dir.is_dir(), f"pose dir not found: {pose_dir}")
    check(splits_dir.is_dir(), f"splits dir not found: {splits_dir}")
    out = Path(a.out_dir)

    pairs = clean_pairs(read_csv(Path(a.pairs_certified)))
    dropped_raw = read_csv(Path(a.pairs_dropped))
    check(len(dropped_raw) == N_DROPPED, f"{len(dropped_raw)} dropped pairs, expected {N_DROPPED}")
    check(all(r["drop_reason"].strip() and r["drop_reason"] != "reason_not_recorded" for r in dropped_raw),
          "a dropped pair has no reviewer reason")
    dropped = [{"dropped_id": i + 1, "gloss_a": r["gloss_a"], "gloss_b": r["gloss_b"],
                "grade_annotators": grade(r["grade_annotators"]),
                "drop_reason": r["drop_reason"]} for i, r in enumerate(dropped_raw)]

    official = official_participants(splits_dir)
    plan: list[tuple[Path, int]] = []
    results = {}
    for name in a.datasets:
        tables, classes = export_dataset(name, pose_dir, official)
        results[name] = (tables, classes)
        print(f"{name}: vocab {len(classes)}, " + ", ".join(f"{s} {len(t)}" for s, t in tables.items()))

    rev38 = None
    if "asl_citizen_2731" in results:
        tables, classes = results["asl_citizen_2731"]
        if a.test_csv:
            cross_check_test_csv(Path(a.test_csv), tables["test"])
            print(f"cross-check vs {Path(a.test_csv).name}: row order and label_idx identical")
        rev38 = rev38_clips(pairs, tables["test"], classes)
        print(f"rev38: {len(rev38)} Exact-pair test clips ({N_REV38_ALL_CLIPS} in all 38 pairs)")

    layouts = Path(a.layouts_dir)
    for f in ("points_96.csv", "connections_96.csv"):
        check((layouts / f).is_file(), f"layout file not found: {layouts / f}")

    plan.append((out / "pairs/pairs_certified.csv", len(pairs)))
    plan.append((out / "pairs/pairs_dropped.csv", len(dropped)))
    if rev38 is not None:
        plan.append((out / "rev38/rev38_test_clips.csv", len(rev38)))
    for name, (tables, classes) in results.items():
        for split, rows in tables.items():
            plan.append((out / f"splits/{name}/{split}.csv", len(rows)))
        plan.append((out / f"label_maps/{name}.json", len(classes)))
    for f in ("points_96.csv", "connections_96.csv"):
        plan.append((out / "layouts" / f, len(read_csv(layouts / f))))

    if a.dry_run:
        print("dry run: would write")
        for p, n in plan:
            print(f"  {p}  ({n} rows)")
        return 0

    write_csv(out / "pairs/pairs_certified.csv", pairs, PAIR_COLUMNS)
    write_csv(out / "pairs/pairs_dropped.csv", dropped, DROPPED_COLUMNS)
    if rev38 is not None:
        write_csv(out / "rev38/rev38_test_clips.csv", rev38, REV38_COLUMNS)
    for name, (tables, classes) in results.items():
        cols = ["row", "video_name", "gloss", "label_idx"] + (["participant_id"] if DATASETS[name][1] else [])
        for split, rows in tables.items():
            write_csv(out / f"splits/{name}/{split}.csv", rows, cols)
        lm = out / f"label_maps/{name}.json"
        lm.parent.mkdir(parents=True, exist_ok=True)
        lm.write_text(json.dumps({
            "dataset": name, "num_classes": len(classes),
            "rule": "label_idx = position of the gloss in sorted(set(Train glosses))",
            "idx_to_gloss": classes, "gloss_to_idx": {g: i for i, g in enumerate(classes)},
        }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "layouts").mkdir(parents=True, exist_ok=True)
    for f in ("points_96.csv", "connections_96.csv"):
        shutil.copyfile(layouts / f, out / "layouts" / f)
    for p, n in plan:
        print(f"wrote {p}  ({n} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

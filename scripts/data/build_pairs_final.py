#!/usr/bin/env python3
"""The final reversal-pair instrument: the annotators' sheet after the reviewer's pass (a Deaf native
ASL signer, one of the authors (L.U.), who took no part in developing the models).

    python scripts/data/build_pairs_final.py            # dry: reproduce the counts, write nothing
    python scripts/data/build_pairs_final.py --write    # writes pairs_certified.csv + pairs_dropped.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from playbackward.config import asl_citizen  # noqa: E402

log = logging.getLogger("build_pairs_final")


def clean(value: object) -> str:
    """Glosses in the sheet carry a warning emoji and stray spaces; the vocabulary does not."""
    return str(value).replace("\u26a0\ufe0f", "").replace("\u26a0", "").strip()

FINAL = REPO_ROOT / "data" / "pairs" / "reviewer_sheet.csv"
SHEET50 = REPO_ROOT / "data" / "pairs" / "annotators_sheet.csv"
# The reviewer's own feedback, one row per graded pair not confirmed.
DROP_REASONS_CSV = REPO_ROOT / "data" / "pairs" / "reviewer_drop_reasons.csv"
TEST_CSV = asl_citizen().split_path("test")
OUT = REPO_ROOT / "configs" / "asl"
EXPECTED = {"pairs": 38, "exact": 19, "almost": 19, "changed": 8, "symmetric_side": 2,
            "glosses": 76, "dropped": 12}
GRADE = {"exact pair": "exact", "almost exact pair": "almost"}
SYM = {"simetrico": "Simetrico", "simétrico": "Simetrico", "casi": "Casi", "no": "No"}
ORIGIN = ("PocketSign + reverse negative (arm M4s), seeds 379/500/42, ASL-Citizen test clips, "
          "reciprocal consensus")


def read_final(path: Path) -> list[dict]:
    """Positional parse: the header row repeats `par` and `Simetria en el tiempo`, so DictReader would
    collapse columns. Layout: #, 'A / B', A, sym_A, B, sym_B, agree A->B, agree B->A, initial grade,
    reviewer feedback, final grade."""
    lines = path.read_text(encoding="utf-8").splitlines()
    header_at = next(i for i, ln in enumerate(lines) if ln.startswith("#,par"))
    rows = []
    for r in csv.reader(lines[header_at + 1:]):
        if len(r) < 11 or not r[1].strip():
            continue
        raw_a, raw_b = r[2].strip(), r[4].strip()
        sym_a, sym_b = SYM.get(clean(r[3]).lower()), SYM.get(clean(r[5]).lower())
        g0, g1 = GRADE.get(clean(r[8]).lower()), GRADE.get(clean(r[10]).lower())
        if sym_a is None or sym_b is None or g0 is None or g1 is None:
            raise ValueError(f"row {r[0]!r} ({r[1]!r}): cannot read symmetry or grade {r[3]!r}/"
                             f"{r[5]!r}/{r[8]!r}/{r[10]!r}")
        rows.append({"source_row": int(r[0]), "gloss_a": clean(raw_a), "gloss_b": clean(raw_b),
                     "sym_a": sym_a, "sym_b": sym_b, "seed_agreement_ab": r[6].strip(),
                     "seed_agreement_ba": r[7].strip(), "grade_annotators": g0,
                     "validator_comment_raw": r[9].strip(), "grade_final": g1,
                     "flag_a": "⚠" in raw_a, "flag_b": "⚠" in raw_b})
    return rows


def read_sheet50(path: Path) -> dict[int, tuple[str, str, str]]:
    """{source_row: (gloss_a, gloss_b, tipo)} of the 50 graded rows of the annotators' sheet."""
    lines = path.read_text(encoding="utf-8").splitlines()
    header_at = next(i for i, ln in enumerate(lines) if ln.startswith("#,par"))
    out = {}
    for r in csv.reader(lines[header_at + 1:]):
        if len(r) < 9 or not r[1].strip():
            continue
        tipo = clean(r[8]).lower()
        if tipo.startswith("par"):
            out[int(r[0])] = (clean(r[2]), clean(r[4]), "exact" if tipo == "par exacto" else "almost")
    return out


def finish(rows: list[dict], sheet50: dict,
           test_counts: Counter | None) -> tuple[list[dict], list[dict]]:
    """Add the derived fields and check the contract. `-> (certified rows, dropped rows)`."""
    for r in rows:
        r["grade_changed"] = r["grade_annotators"] != r["grade_final"]
        r["stratum"] = r["grade_final"]
        r["symmetric_side"] = "Simetrico" in (r["sym_a"], r["sym_b"])
        r["scored"] = int(r["stratum"] == "exact")  # the paper scores every Exact pair, no Almost Exact one
        txt = r["validator_comment_raw"].lower()
        r["validator_dialect_note"] = ("we sign" in txt or "differently than the signer" in txt)
        r["flag"] = ",".join(g for g, f in ((r["gloss_a"], r["flag_a"]), (r["gloss_b"], r["flag_b"])) if f)
        r["flag_reason"] = "unrecorded" if r["flag"] else ""
        r["n_test_clips_a"] = test_counts[r["gloss_a"]] if test_counts else ""
        r["n_test_clips_b"] = test_counts[r["gloss_b"]] if test_counts else ""
        r["candidate_origin"] = ORIGIN
        r["expected_behaviour"] = ("keeps its answer under reversal (a symmetric gloss)"
                                   if r["symmetric_side"] else
                                   "answers the mate under reversal; keeps its answer under the shuffle")
    kept = {r["source_row"] for r in rows}
    with open(DROP_REASONS_CSV, newline="") as f:
        DROP_REASONS = {int(d["source_row"]): d["drop_reason"] for d in csv.DictReader(f)}
    dropped = [{"source_row": k, "gloss_a": a, "gloss_b": b, "grade_annotators": g,
                "drop_reason": DROP_REASONS[k]}
               for k, (a, b, g) in sorted(sheet50.items()) if k not in kept]
    glosses = {r["gloss_a"] for r in rows} | {r["gloss_b"] for r in rows}
    got = {"pairs": len(rows), "exact": sum(r["grade_final"] == "exact" for r in rows),
           "almost": sum(r["grade_final"] == "almost" for r in rows),
           "changed": sum(r["grade_changed"] for r in rows),
           "symmetric_side": sum(r["symmetric_side"] for r in rows),
           "glosses": len(glosses), "dropped": len(dropped)}
    if got != EXPECTED:
        raise ValueError(f"the reviewer's file no longer reads as the released one.\n  expected "
                         f"{EXPECTED}\n  got      {got}\nIf it was revised, update EXPECTED here and "
                         f"document the change.")
    missing = [(r["source_row"], r["gloss_a"], r["gloss_b"]) for r in rows if r["source_row"] not in sheet50]
    if missing:
        raise ValueError(f"rows of the final file that are not graded pairs of the sheet: {missing}")
    return rows, dropped


HEAD = """\
# ASL-Citizen-Rev38: the reversal-pair annotation layer on the official ASL-Citizen test split, the
# instrument the paper reads. Built by scripts/data/build_pairs_final.py from data/pairs/reviewer_sheet.csv
# (and the annotators' sheet data/pairs/annotators_sheet.csv for the dropped pairs): candidates
# proposed by PocketSign + reverse negative on test clips (a lower bound, not a census), graded in
# consensus by two annotators, verified pair by pair by a Deaf native ASL signer, one of the authors
# (L.U.), who took no part in developing the models and changed 8 of 38 grades. 19 exact + 19 almost exact.
# `scored` = 1 for all 19 exact pairs (467 test clips, the stratum the paper scores) and 0 for the 19
# almost exact pairs (described, not scored). `symmetric_side` = 1 marks the two exact pairs with a
# temporally symmetric gloss (`sym_a`/`sym_b` = Simetrico: KICK1, ERUPT1); the paper's rule A scores
# them one-sided (CANNOT->KICK1, MISSING->ERUPT1), which leaves 442 scored clips.
# `seed_agreement_*` is the agreement between the three generator seeds, NOT annotator agreement;
# there is no inter-annotator kappa. Gloss names only: no video or pose is redistributed.
# Licence: CC BY 4.0 for this annotation layer; the clips stay under the ASL-Citizen terms.
# Never a training signal. The reverse gets no label, and neither does a mate.
"""
COLUMNS = ["pair_id", "source_row", "gloss_a", "gloss_b", "stratum", "scored", "symmetric_side",
           "grade_annotators",
           "grade_final", "grade_changed", "sym_a", "sym_b", "seed_agreement_ab", "seed_agreement_ba",
           "validator_comment_raw", "validator_dialect_note", "flag", "flag_reason",
           "n_test_clips_a", "n_test_clips_b", "candidate_origin", "expected_behaviour"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--final", type=Path, default=FINAL)
    p.add_argument("--sheet50", type=Path, default=SHEET50)
    p.add_argument("--test-csv", type=Path, default=TEST_CSV,
                   help="the official test split, for the clip counts; '' to skip")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--write", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

    rows = read_final(a.final)
    sheet50 = read_sheet50(a.sheet50)
    counts = None
    if str(a.test_csv) and a.test_csv.exists():
        with a.test_csv.open() as fh:
            counts = Counter(r["Gloss"].strip() for r in csv.DictReader(fh))
    rows, dropped = finish(rows, sheet50, counts)
    rows.sort(key=lambda r: (r["stratum"] != "exact", r["gloss_a"]))
    for i, r in enumerate(rows, 1):
        r["pair_id"] = i
    log.info("%d pairs (%d exact, %d almost), %d grades changed by the reviewer, %d with a symmetric "
             "side, %d glosses; %d graded pairs dropped", len(rows), EXPECTED["exact"],
             EXPECTED["almost"], EXPECTED["changed"], EXPECTED["symmetric_side"],
             EXPECTED["glosses"], len(dropped))
    if counts:
        for st in ("exact", "almost"):
            n = sum(r["n_test_clips_a"] + r["n_test_clips_b"] for r in rows if r["stratum"] == st)
            log.info("  %s: %d test clips", st, n)
    changed = [f"{r['gloss_a']}/{r['gloss_b']} {r['grade_annotators']}->{r['grade_final']}"
               for r in rows if r["grade_changed"]]
    log.info("  changed: %s", ", ".join(changed))
    log.info("  flagged (⚠, reason unrecorded): %s", ", ".join(r["flag"] for r in rows if r["flag"]))
    if not a.write:
        log.info("dry run; --write puts pairs_certified.csv and pairs_dropped.csv under %s", a.out)
        return 0
    cert = a.out / "pairs_certified.csv"
    with cert.open("w", newline="", encoding="utf-8") as fh:
        fh.write(HEAD)
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (int(v) if isinstance(v, bool) else v) for k, v in r.items()})
    drop = a.out / "pairs_dropped.csv"
    with drop.open("w", newline="", encoding="utf-8") as fh:
        fh.write("# The 12 graded pairs of the annotators' sheet that the reviewer did not confirm as\n"
                 "# pairs. `drop_reason` is the reviewer's own feedback\n"
                 "# (data/pairs/reviewer_drop_reasons.csv), cleaned for typos; nothing is invented.\n")
        w = csv.DictWriter(fh, fieldnames=["source_row", "gloss_a", "gloss_b", "grade_annotators",
                                           "drop_reason"], lineterminator="\n")
        w.writeheader()
        w.writerows(dropped)
    log.info("wrote %s (%d rows) and %s (%d rows)", cert, len(rows), drop, len(dropped))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

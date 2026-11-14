#!/usr/bin/env python3
"""The cells of configs/matrix.yaml, their commands and their status, read from the records under
PIB_OUTPUT_ROOT.

    python scripts/experiment_board.py --summary
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MATRIX = REPO_ROOT / "configs" / "matrix.yaml"
STATUSES = ("todo", "inprogress", "done")
STALE_MINUTES = 90
FAMILY_ORDER = ("pose", "video", "external")
ARM_ORDER = ("M0", "M4s", "M25", "M26", "official")

log = logging.getLogger("experiment_board")


def load_matrix(path: Path) -> dict:
    import yaml

    with path.open() as fh:
        return yaml.safe_load(fh)


def short_host(host: str) -> str:
    return host.replace("_base", "")


def cells(matrix: dict) -> list[dict]:
    """Every (family, host, corpus, arm, seed) the matrix names, as card dicts without status."""
    out = []
    for family, spec in matrix["families"].items():
        for host in spec["hosts"]:
            arms = spec.get("arms_by_host", {}).get(host, spec["arms"])
            for corpus, cspec in spec["corpora"].items():
                # A corpus may run fewer seeds than its family: CiA fine-tune is decided at 379 only.
                seeds = cspec.get("seeds", spec.get("seeds", matrix["seeds"]))
                for arm in arms:
                    # ...and a host's arm fewer still: SPOTER's auxiliary arms run at the body seed.
                    for seed in spec.get("seeds_by_host_arm", {}).get(host, {}).get(arm, seeds):
                        out.append(card(matrix, family, spec, host, corpus, cspec, arm, seed))
    ids = [c["id"] for c in out]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise ValueError(f"duplicate card ids: {sorted(dup)}")
    return out


def card(matrix: dict, family: str, spec: dict, host: str, corpus: str, cspec: dict,
         arm: str, seed: int) -> dict:
    fields = {"arm": arm, "host": host, "short_host": short_host(host),
              "short_host_lower": short_host(host).lower(), "dataset": cspec["dataset"],
              "seed": seed, "tag": cspec.get("tag", ""),
              "variant": spec.get("host_variant", {}).get(host, ""),
              "host_key": spec.get("host_key", {}).get(host, host)}
    stem = spec["stem"].format(**fields)
    fields["stem"] = stem
    runs_dir = Path(spec["runs_dir"])
    args = cspec.get("args", "").format(**fields)
    host_args = spec.get("host_args", {}).get(host, "")
    tag_arg = f" --tag {fields['tag']}" if fields["tag"] and family != "external" else ""
    # A host may run through its own script (`host_trainer`), the family's trainer otherwise.
    trainer = spec.get("host_trainer", {}).get(host, spec["trainer"])
    if family == "external":
        command = f"{matrix['python']} {trainer} {args} --device cuda:{{gpu}}"
    else:
        command = (f"{matrix['python']} {trainer} --arm {arm} --seed {seed} {args} "
                   f"{host_args}{tag_arg} --device cuda:{{gpu}}").replace("  ", " ")
    blocked = (spec.get("blocked", {}).get(arm) or spec.get("blocked_hosts", {}).get(host)
               or cspec.get("blocked"))
    log_tpl = cspec.get("log", spec.get("log"))          # a corpus may name its own log file
    logs = [log_tpl.format(**fields)] if log_tpl else []
    if spec.get("legacy_log") and host == spec["hosts"][0]:
        logs.append(spec["legacy_log"].format(**fields))
    return {
        "id": f"{family}-{host}-{corpus}-{arm}-s{seed}",
        "family": family, "host": host, "corpus": corpus, "dataset": cspec["dataset"],
        "arm": arm, "seed": seed, "priority": cspec.get("priority", 9),
        "stem": stem, "command": command,
        "outputs": {"report": str(runs_dir / spec["done_file"].format(**fields)),
                    "partial": (str(runs_dir / spec["partial_file"].format(**fields))
                                if spec.get("partial_file") else None),
                    "logs": logs},
        "blocked_on": blocked, "status": "todo", "started": None, "finished": None,
        "registry": None, "notes": spec.get("notes"),
    }


def status_of(c: dict, root: Path, now: float | None = None) -> tuple[str, str | None]:
    """(status, note) from the disk. `root` is where the output paths live (PIB_OUTPUT_ROOT)."""
    now = time.time() if now is None else now
    report = root / c["outputs"]["report"]
    if report.exists():
        if c["family"] in ("pose", "video"):
            try:
                rec = json.loads(report.read_text())
            except json.JSONDecodeError:
                return "inprogress", "report unreadable"
            if "best" not in rec:
                return "inprogress", "report without `best`"
        return "done", None
    partial = c["outputs"]["partial"]
    if partial and (root / partial).exists():
        return "inprogress", None
    fresh, stale = False, False
    for lg in c["outputs"]["logs"]:
        p = root / lg
        if p.exists():
            if now - p.stat().st_mtime < STALE_MINUTES * 60:
                fresh = True
            else:
                stale = True
    if fresh:
        return "inprogress", None
    if stale:
        return "todo", "crashed: a log exists with no checkpoint and no record"
    return "todo", None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--matrix", type=Path, default=MATRIX)
    p.add_argument("--root", type=Path, default=None,
                   help="where the output paths resolve (default: PIB_OUTPUT_ROOT)")
    p.add_argument("--summary", action="store_true", help="status per family and seed (the default)")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    from collections import Counter

    if a.root is None:
        sys.path.insert(0, str(REPO_ROOT / "src"))
        from playbackward.config import output_root

        a.root = output_root()

    matrix = load_matrix(a.matrix)
    cells_ = cells(matrix)
    for c in cells_:
        c["status"], c["note"] = status_of(c, a.root)
    by = Counter((c["family"], c["seed"], c["status"]) for c in cells_)
    for family in FAMILY_ORDER:
        for seed in [0] + list(matrix["seeds"]):
            row = {st: by.get((family, seed, st), 0) for st in STATUSES}
            if sum(row.values()):
                log.info("  %-11s seed %-4s todo %3d  inprogress %3d  done %3d", family, seed,
                         row["todo"], row["inprogress"], row["done"])
    log.info("  total %d cells: %s", len(cells_),
             ", ".join(f"{st} {sum(1 for c in cells_ if c['status'] == st)}" for st in STATUSES))
    for c in cells_:
        if c["status"] != "done":
            log.info("    %-48s %-10s %s", c["id"], c["status"], c["note"] or last_epoch_line(c, a.root))
    return 0


def last_epoch_line(c: dict, root: Path) -> str:
    """The newest `epoch` line of the card's freshest log, or why there is none. Read-only."""
    logs = [root / lg for lg in c["outputs"]["logs"] if (root / lg).exists()]
    if not logs:
        return "(no log)"
    newest = max(logs, key=lambda p: p.stat().st_mtime)
    lines = [ln.strip() for ln in newest.read_text(errors="replace").splitlines() if "epoch" in ln.lower()]
    when = time.strftime("%m-%d %H:%M", time.localtime(newest.stat().st_mtime))
    return f"{when}  {lines[-1][:70] if lines else '(no epoch line yet)'}"


if __name__ == "__main__":
    raise SystemExit(main())

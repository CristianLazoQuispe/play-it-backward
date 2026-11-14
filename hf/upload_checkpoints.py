"""Stage, upload and verify the paper's checkpoints and readouts in the Hugging Face model repo.

The inventory is written down below (``_inventory`` and ``_cells``): which run of which host, arm and
seed backs which cell of which paper table. Everything the submitted PDF prints sits at the top of
the repo; trained checkpoints and readouts the PDF does not print sit under ``supplementary/``
(``paper_table`` = "supplementary (not reported in the paper)" in ``MANIFEST.csv``). SPOTER at
2,731 glosses (its CE run collapsed) and every readout of a pre-BatchNorm-fix TGCN / GCN-BERT
auxiliary arm are not released. The script

1. resolves every inventory entry to a file under ``--source-root`` (``$PIB_OUTPUT_ROOT``) and
   checks that every table cell maps to exactly one checkpoint;
2. builds a staging tree with *hard links* (``os.link``; the staging dir must be on the same
   filesystem as the outputs) -- JSON records that contain absolute paths and test-read summaries
   with rows of unreleased pre-fix arms are written as cleaned copies instead;
3. writes ``MANIFEST.csv`` (sha256, sizes, val / test top-1), the model card ``README.md`` and
   ``supplementary/README.md``;
4. uploads: ``--upload`` creates the repo (always ``private=True``) and pushes the whole tree with
   ``upload_large_folder``; ``--sync`` brings an existing remote to the staged layout in ONE commit,
   copying files that only moved (``CommitOperationCopy``, no LFS re-upload), adding new or changed
   files and deleting the rest;
5. ``--verify`` checks the remote against the inventory alone (no source tree needed): the
   checkpoint paths, the paper readouts, the remote ``MANIFEST.csv`` and every sha256 / size.

Nothing from ASL-Citizen itself is staged: no video, no pose, no frame, no logits. The HF token is
read from ``$HF_TOKEN`` / ``$HUGGINGFACE_TOKEN`` or ``--env-file`` and is never printed.

    python hf/upload_checkpoints.py --dry-run
    python hf/upload_checkpoints.py --build --clean --split-dir $PIB_POSE_SPLIT_DIR
    python hf/upload_checkpoints.py --sync --dry-run      # print the commit plan
    python hf/upload_checkpoints.py --sync
    python hf/upload_checkpoints.py --verify
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import glob
import hashlib
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ID = "CristianLazoQuispe/play-it-backward-models"
DATASET_REPO = "CristianLazoQuispe/ASL-Citizen-Rev38"

# repo name -> (paper name, folder slug, params at the paper's vocabulary)
HOSTS = {
    "signert": ("PocketSign", "pocketsign"),
    "pose_tgcn_v2": ("TGCN", "tgcn"),
    "gcn_bert": ("GCN-BERT", "gcn_bert"),
    "spoter": ("SPOTER", "spoter"),
    "spoter_pe": ("SPOTER+PE", "spoter_pe"),
    "bigru": ("BiGRU", "bigru"),
    "videomae_base": ("VideoMAE-B", "videomae_base"),
}
ARMS = ("M0", "M4s", "M25", "M26")
ARM_NAMES = {
    "M0": "CE (reference)",
    "M4s": "+ reverse negative",
    "M25": "+ shuffle negative",
    "M26": "+ reversal invariance",
}
S3 = (379, 42, 500)
BNFIX_HOSTS = ("pose_tgcn_v2", "gcn_bert")  # auxiliary arms released only as the BatchNorm-fixed re-run
SUPP = "supplementary"
EXTRA_FILES = ("README.md", "MANIFEST.csv", ".gitattributes", f"{SUPP}/README.md")


@dataclass
class Entry:
    """One checkpoint of the inventory."""

    dataset: str  # ASLCitizen2731 | WLASL100 | ASLCitizen100 | cia_ssv2 | cia_charades | cia_epic
    host: str  # repo host name
    arm: str
    seed: int
    tag: str  # e.g. _rerun, _rerun_bnfix, _wlasl100_bnfix, _full16, _cia
    family: str  # runs_slr | runs_video
    folder: str  # repo folder
    tables: list[str] = field(default_factory=list)

    @property
    def stem(self) -> str:
        return f"{self.arm}_{self.host}_{self.dataset}_seed{self.seed}{self.tag}"

    @property
    def ckpt_name(self) -> str:
        return f"{self.stem}_best.pth"

    @property
    def key(self) -> tuple:
        return (self.dataset, self.host, self.arm, self.seed)

    @property
    def supplementary(self) -> bool:
        return not self.tables

    @property
    def prefix(self) -> str:
        return f"{SUPP}/" if self.supplementary else ""

    @property
    def repo_path(self) -> str:
        return f"{self.prefix}{self.folder}/{self.ckpt_name}"

    @property
    def paper_table(self) -> str:
        return "; ".join(sorted(set(self.tables))) or T_SUPP


def _inventory() -> list[Entry]:
    inv: list[Entry] = []

    def add(dataset, host, arm, seed, tag, family, folder):
        inv.append(Entry(dataset, host, arm, seed, tag, family, folder))

    # ASL-Citizen, 2,731 glosses, pose. PocketSign: 4 arms x 3 seeds (379 in the paper; 500 and 42
    # are supplementary, and 42 was never read on the test split).
    for arm in ARMS:
        for s in (379, 500, 42):
            add("ASLCitizen2731", "signert", arm, s, "_rerun", "runs_slr", "pose_aslcitizen2731/pocketsign")
    # TGCN / GCN-BERT: CE at 379 and 500; the arms only as the BatchNorm-fixed re-run at 379
    # (the pre-fix `_rerun` arms are invalid and are not released).
    for host in ("pose_tgcn_v2", "gcn_bert"):
        for s in (379, 500):
            add(
                "ASLCitizen2731", host, "M0", s, "_rerun", "runs_slr", f"pose_aslcitizen2731/{HOSTS[host][1]}"
            )
        for arm in ARMS[1:]:
            add(
                "ASLCitizen2731",
                host,
                arm,
                379,
                "_rerun_bnfix",
                "runs_slr",
                f"pose_aslcitizen2731/{HOSTS[host][1]}",
            )
    # SPOTER at 2,731 glosses is not released: its seed-379 CE run collapsed (val top-1 0.08) and
    # the paper reports SPOTER only on the 100-gloss vocabularies.
    # VideoMAE-B on ASL-Citizen (3 seeds) and on Chirality in Action (seed 379).
    for arm in ARMS:
        for s in S3:
            add(
                "ASLCitizen2731",
                "videomae_base",
                arm,
                s,
                "_full16",
                "runs_video",
                "video_aslcitizen2731/videomae_base",
            )
        for corpus in ("ssv2", "charades", "epic"):
            add(f"cia_{corpus}", "videomae_base", arm, 379, "_cia", "runs_video", f"video_cia/{corpus}")
    # The 100-gloss vocabularies, 3 seeds.
    for dataset, tag, folder in (
        ("WLASL100", "_wlasl100", "pose_wlasl100"),
        ("ASLCitizen100", "_aslc100", "pose_aslcitizen100"),
    ):
        for s in S3:
            for arm in ARMS:
                for host in ("signert", "spoter_pe", "bigru"):
                    add(dataset, host, arm, s, tag, "runs_slr", f"{folder}/{HOSTS[host][1]}")
                for host in ("pose_tgcn_v2", "gcn_bert"):
                    t = tag if arm == "M0" else f"{tag}_bnfix"
                    add(dataset, host, arm, s, t, "runs_slr", f"{folder}/{HOSTS[host][1]}")
            add(dataset, "spoter", "M0", s, tag, "runs_slr", f"{folder}/spoter")
    return inv


# Table numbers as printed in the submitted PDF (body: 1 datasets, 2 models, 3 reversal test;
# appendix: 4 datasets, 5 CiA, 6 WLASL100, 7 ASL-Citizen-100). The generator sources are
# tables/tab_02_reversal_test, tab_A6_cia, tab_04_wlasl100 and tab_05_aslc100.
T_REV = "Table 3 (reversal test)"
T_CIA = "Table 5 (CiA)"
T_WLASL = "Table 6 (WLASL100)"
T_ASLC = "Table 7 (ASL-Citizen-100)"
T_SUPP = "supplementary (not reported in the paper)"


def _cells() -> list[tuple[str, str, str, str, int]]:
    """(table, dataset, host, arm, seed) for every trained-here number the paper prints."""
    cells = []
    for host in ("signert", "pose_tgcn_v2", "gcn_bert", "videomae_base"):
        for arm in ARMS:
            cells.append((T_REV, "ASLCitizen2731", host, arm, 379))
    for table, dataset in ((T_WLASL, "WLASL100"), (T_ASLC, "ASLCitizen100")):
        for host in ("signert", "spoter_pe", "pose_tgcn_v2", "gcn_bert", "bigru"):
            for arm in ARMS:
                for s in S3:
                    cells.append((table, dataset, host, arm, s))
        for s in S3:
            cells.append((table, dataset, "spoter", "M0", s))
    for corpus in ("ssv2", "charades", "epic"):
        for arm in ARMS:
            cells.append((T_CIA, f"cia_{corpus}", "videomae_base", arm, 379))
    return cells


EXTERNAL = [  # published checkpoints read in Table 3, not redistributed here
    ("I3D (RGB)", "https://github.com/microsoft/ASL-citizen-code/releases/tag/checkpoints_v1"),
    ("ST-GCN (MediaPipe pose)", "https://github.com/microsoft/ASL-citizen-code/releases/tag/checkpoints_v1"),
    ("SignCLIP (MediaPipe pose)", "https://github.com/J22Melody/fairseq/tree/main/examples/MMPT"),
]


def paper_readouts() -> dict[str, str]:
    """readout stem -> paper table, for every ``topk_*`` readout a printed table is generated from."""
    out = {"topk_external_test": T_REV, "topk_external_signclip_test": T_REV}
    for arm in ARMS[1:]:
        out[f"topk_pose_test_s379_signert_M0_{arm}_redump"] = T_REV
        for host in BNFIX_HOSTS:
            out[f"topk_pose_test_s379_{host}_M0_{arm}_bnfix"] = T_REV
        out[f"topk_video_test_videomae_base_M0_{arm}"] = T_REV
    for dataset, table in (("WLASL100", T_WLASL), ("ASLCitizen100", T_ASLC)):
        for scope in ("3seeds", "s379"):
            for host in ("signert", "spoter_pe", "bigru", *BNFIX_HOSTS):
                for arm in ARMS[1:]:
                    sfx = "_bnfix" if host in BNFIX_HOSTS else ""
                    out[f"topk_small_test_{scope}_{host}_{dataset}_M0_{arm}{sfx}"] = table
            out[f"topk_small_test_{scope}_spoter_{dataset}_M0_M4s"] = table
    return out


def supplementary_topk() -> set[str]:
    """``topk_*`` readouts of released supplementary checkpoints (2,731 glosses, seeds 500 / 42)."""
    out = set()
    for arm in ARMS[1:]:
        out.add(f"topk_pose_test_s500_signert_M0_{arm}")
        for s in (42, 500):
            out.add(f"topk_video_test_s{s}_videomae_base_M0_{arm}")
    return out


# A run stem as the readouts write it: {arm}_{host}_{dataset}_seed{seed}{tag}.
_STEM = re.compile(
    r"(M0|M4s|M25|M26)_(videomae_base|pose_tgcn_v2|spoter_pe|gcn_bert|signert|spoter|bigru)_"
    r"([A-Za-z0-9]+)_seed(\d+)([A-Za-z0-9_]*)"
)


def stem_dropped(stem: str) -> str | None:
    """Why a run must not appear in a released readout (None if it may)."""
    m = _STEM.fullmatch(stem) or _STEM.match(stem)
    if not m:
        return None
    arm, host, dataset, _seed, tag = m.groups()
    if host in BNFIX_HOSTS and arm != "M0" and "bnfix" not in tag:
        return "pre-BatchNorm-fix auxiliary arm"
    if host == "spoter" and dataset == "ASLCitizen2731":
        return "SPOTER at 2,731 glosses"
    return None


def readout_stems(path: Path) -> list[str]:
    """The run stems a readout file reports."""
    if path.name == "summary.csv":
        with open(path, newline="") as fh:
            return [row.get("stem", "") for row in csv.DictReader(fh)]
    try:
        d = json.loads(path.read_text())
    except Exception:
        return []
    if path.name.startswith("topk_") and isinstance(d, dict) and isinstance(d.get("per_run"), dict):
        host = next((h for h in sorted(HOSTS, key=len, reverse=True) if f"_{h}_" in path.stem), None)
        if host is None:
            return []
        tag = "_bnfix" if "_bnfix" in path.stem else ""
        return [
            f"{arm}_{host}_{d.get('dataset')}_seed{seed}{tag}"
            for arm, seeds in d["per_run"].items()
            for seed in (seeds or {})
        ]
    return sorted({m.group(0) for m in _STEM.finditer(json.dumps(d))})


def filter_summary(path: Path) -> tuple[str, int]:
    """A test-read summary without the rows of unreleased runs; returns (csv text, n dropped)."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
        fields = list(rows[0].keys()) if rows else []
    keep = [r for r in rows if not stem_dropped(r.get("stem", ""))]
    import io

    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    w.writerows(keep)
    return buf.getvalue(), len(rows) - len(keep)


# ---------------------------------------------------------------------------------------------
# Sanitizing: no absolute path of the machine the runs were trained on may leave it.
# ---------------------------------------------------------------------------------------------
_ABS = re.compile(r"(?:/data|/home|/mnt|/scratch|/tmp|/media|/nfs)/[^\s\"',;]*")
_RULES = [
    (re.compile(r"^.*?/outputs/(?:store/)?"), "${PIB_OUTPUT_ROOT}/"),
    (re.compile(r"^.*?/(SL_ConnectingPoints/.*)$"), r"${PIB_DATA_ROOT}/\1"),
    (re.compile(r"^.*?/(ASL[-_]Citizen.*)$"), r"${PIB_DATA_ROOT}/\1"),
    (re.compile(r"^.*?/(cia/.*|CiA/.*)$"), r"${PIB_DATA_ROOT}/\1"),
]
# Extra machine- or person-specific strings (user names, host names) come from $PIB_LEAK_PATTERNS
# (a regex) so that they are not written into the repository themselves.
_LEAK = re.compile(
    "|".join(filter(None, [r"/data/|/home/|hf_[A-Za-z0-9]{10}", os.environ.get("PIB_LEAK_PATTERNS")])),
    re.IGNORECASE,
)


def _clean_path(path: str) -> str:
    for rx, rep in _RULES:
        if rx.search(path):
            return rx.sub(rep, path, count=1)
    return "${PIB_DATA_ROOT}/" + Path(path).name


def sanitize_text(text: str) -> tuple[str, int]:
    """Replace every absolute path in ``text``; returns (text, n_replaced)."""
    n = 0

    def sub(m):
        nonlocal n
        n += 1
        return _clean_path(m.group(0))

    return _ABS.sub(sub, text), n


# ---------------------------------------------------------------------------------------------
# Metrics for the manifest.
# ---------------------------------------------------------------------------------------------
def _val_top1(record: Path) -> float | None:
    try:
        d = json.loads(record.read_text())
        return float(d["best"]["top1"])
    except Exception:
        return None


def _test_lookup(probe_files: list[Path], summaries: list[Path]) -> dict:
    """(dataset, host, arm, seed, bnfix) -> test top-1, from the readouts the tables are built from."""
    out: dict = {}
    for f in summaries:
        with open(f) as fh:
            for row in csv.DictReader(fh):
                with contextlib.suppress(KeyError, ValueError):
                    out[("stem", row["stem"])] = float(row["test_top1"])
    for f in sorted(probe_files):
        if not f.name.startswith("topk_") or "external" in f.name:
            continue
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        dataset = d.get("dataset")
        bnfix = "_bnfix" in f.stem
        host = None
        for h in sorted(HOSTS, key=len, reverse=True):
            if f"_{h}_" in f.stem:
                host = h
                break
        if host is None or not isinstance(d.get("per_run"), dict):
            continue
        for arm, seeds in d["per_run"].items():
            for seed, views in (seeds or {}).items():
                try:
                    top1 = float(views["forward"]["top1"])
                except Exception:
                    continue
                if host in ("pose_tgcn_v2", "gcn_bert") and arm != "M0" and not bnfix:
                    continue  # pre-BatchNorm-fix arms: not the released checkpoints
                out.setdefault((dataset, host, arm, int(seed)), top1)
    return out


# ---------------------------------------------------------------------------------------------
def sha256(path: Path, cache: dict) -> str:
    st = path.stat()
    key = f"{path}:{st.st_size}:{int(st.st_mtime)}"
    if key in cache:
        return cache[key]
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    cache[key] = h.hexdigest()
    return cache[key]


def _link(src: Path, dst: Path, dry: bool) -> None:
    if dry:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if os.path.samefile(src, dst):
            return
        dst.unlink()
    os.link(src, dst)


def _write(dst: Path, text: str, dry: bool) -> None:
    if dry:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()  # never write through a hard link into the source tree
    dst.write_text(text)


def _stage_text(src: Path, dst: Path, dry: bool, notes: list[str]) -> None:
    """Hard link if the file is clean, else a sanitized copy."""
    text = src.read_text()
    clean, n = sanitize_text(text)
    if n:
        notes.append(f"sanitized {n} path(s): {src.name}")
        _write(dst, clean, dry)
    else:
        _link(src, dst, dry)


def _vocab(split_dir: Path | None, src_root: Path, staging: Path, dry: bool, rows: list, notes: list) -> None:
    """vocab/*.json: gloss lists in each model's column order (sorted Train glosses for pose)."""
    vocab: dict[str, list[str]] = {}
    if split_dir is not None:
        import h5py

        for ds, name in (
            ("ASLCitizen2731", "aslcitizen2731"),
            ("WLASL100", "wlasl100"),
            ("ASLCitizen100", "aslcitizen100"),
        ):
            p = split_dir / f"{ds}_96-Train.hdf5"
            if not p.exists():
                notes.append(f"vocab: missing {p.name}")
                continue
            with h5py.File(p, "r") as fh:
                vocab[f"pose_{name}"] = sorted({fh[k]["label"][()].decode() for k in fh})
    else:
        notes.append("vocab: --split-dir not given, pose vocabularies skipped")
    for corpus in ("ssv2", "charades", "epic"):
        hits = sorted(
            glob.glob(
                str(src_root / "runs_video" / f"M0_videomae_base_cia_{corpus}_seed379_cia_classes.json")
            )
        )
        if hits:
            vocab[f"video_cia_{corpus}"] = json.loads(Path(hits[0]).read_text())
    hits = sorted(
        glob.glob(str(src_root / "runs_video" / "M0_videomae_base_ASLCitizen2731_seed*_full16_classes.json"))
    )
    if hits:
        vocab["video_aslcitizen2731"] = json.loads(Path(hits[0]).read_text())
        if "pose_aslcitizen2731" in vocab and vocab["pose_aslcitizen2731"] != vocab["video_aslcitizen2731"]:
            notes.append("vocab: video and pose 2731 gloss orders DIFFER (both written)")
    for name, glosses in vocab.items():
        dst = staging / "vocab" / f"{name}.json"
        _write(dst, json.dumps(glosses, indent=0, ensure_ascii=False) + "\n", dry)
        rows.append(
            {
                "kind": "vocab",
                "repo_path": f"vocab/{name}.json",
                "original_name": f"{name}.json",
                "local_path": f"vocab/{name}.json",
                "_src": None,
                "_len": len(glosses),
            }
        )


def inventory_with_tables() -> tuple[list[Entry], list[str]]:
    """The inventory with each entry's paper tables filled in; plus the cells that do not map to
    exactly one entry (must be empty)."""
    inv = _inventory()
    by_key: dict = {}
    for e in inv:
        by_key.setdefault(e.key, []).append(e)
    bad = []
    for table, dataset, host, arm, seed in _cells():
        hits = by_key.get((dataset, host, arm, seed), [])
        if len(hits) != 1:
            bad.append(
                f"{table}: {HOSTS[host][0]} {arm} seed {seed} {dataset} -> {len(hits)} inventory entries"
            )
            continue
        hits[0].tables.append(table)
    return inv, bad


def _record_names(e: Entry) -> list[str]:
    if e.family == "runs_slr":
        return [f"{e.stem}.json"]
    return [f"{e.stem}_report.json", f"{e.stem}_classes.json"]


def build(args) -> dict:
    src = Path(args.source_root)
    staging = Path(args.staging)
    dry = args.dry_run
    notes: list[str] = []
    inv, missing_cells = inventory_with_tables()

    # 1. every cell -> exactly one checkpoint, present on disk
    for e in inv:
        if e.tables and not (src / e.family / e.ckpt_name).exists():
            missing_cells.append(f"{e.paper_table}: file missing {e.ckpt_name}")

    rows: list[dict] = []
    missing_files = []
    for e in inv:
        ck = src / e.family / e.ckpt_name
        if not ck.exists():
            missing_files.append(e.ckpt_name)
            continue
        recs = [src / e.family / n for n in _record_names(e)]
        rows.append(
            {
                "kind": "checkpoint",
                "repo_path": e.repo_path,
                "original_name": e.ckpt_name,
                "local_path": f"{e.family}/{e.ckpt_name}",
                "paper_table": e.paper_table,
                "dataset": e.dataset,
                "host_repo": e.host,
                "host_paper": HOSTS[e.host][0],
                "arm": e.arm,
                "seed": e.seed,
                "tag": e.tag,
                "val_top1": _val_top1(recs[0]) if recs[0].exists() else None,
                "_src": ck,
                "_entry": e,
            }
        )
        # run records travel with their checkpoint
        for r in recs:
            if not r.exists():
                if r.name.endswith("_classes.json"):
                    continue  # the first VideoMAE campaign wrote no class file; vocab/ covers it
                notes.append(f"no run record for {e.stem}: {r.name}")
                continue
            rows.append(
                {
                    "kind": "record",
                    "repo_path": f"{e.prefix}results/{e.family}/{r.name}",
                    "original_name": r.name,
                    "local_path": f"{e.family}/{r.name}",
                    "paper_table": e.paper_table,
                    "dataset": e.dataset,
                    "host_repo": e.host,
                    "host_paper": HOSTS[e.host][0],
                    "arm": e.arm,
                    "seed": e.seed,
                    "tag": e.tag,
                    "_src": r,
                }
            )

    # 2. readouts. topk_*: the ones the printed tables are generated from (top level) and those of the
    # released supplementary checkpoints; blindness_*: every probe of a released recipe
    # (supplementary). A readout reporting any pre-BatchNorm-fix auxiliary arm or SPOTER at 2,731
    # glosses is dropped.
    probe = src / "probe"
    paper = paper_readouts()
    if args.paper_tables:  # cross-check the hard-coded list against the tables' `% stem:` lines
        cited: set[str] = set()
        for name in ("tab_02_reversal_test", "tab_04_wlasl100", "tab_05_aslc100"):
            t = Path(args.paper_tables) / f"{name}.tex"
            if t.exists():
                cited |= {
                    ln.split()[2] for ln in t.read_text().splitlines() if ln.startswith("% stem: topk_")
                }
        for x in sorted(cited - set(paper)):
            notes.append(f"a printed table cites {x}, not released as a paper readout")
        for x in sorted(set(paper) - cited):
            notes.append(f"paper readout {x} is not cited by a printed table")
    wanted = set(paper) | supplementary_topk()
    excl = re.compile(r"nopos|_rpe|border|sx3nf|openhands|s3d|kaggle|sstan|jointmix|classsweep|spoterpaper")
    candidates = [probe / f"{x}.json" for x in sorted(wanted)]
    candidates += [f for f in sorted(probe.glob("blindness_*.json")) if not excl.search(f.name)]
    dropped: dict[str, str] = {}
    probe_files = []
    for f in candidates:
        if not f.exists():
            notes.append(f"readout missing on disk: {f.name}")
            continue
        why = next(filter(None, (stem_dropped(x) for x in readout_stems(f))), None)
        if why:
            dropped[f"probe/{f.name}"] = why
            continue
        probe_files.append(f)
        table = paper.get(f.stem)
        rows.append(
            {
                "kind": "readout",
                "repo_path": f"results/probe/{f.name}" if table else f"{SUPP}/results/probe/{f.name}",
                "original_name": f.name,
                "local_path": f"probe/{f.name}",
                "paper_table": table or T_SUPP,
                "_src": f,
            }
        )
    released = {r["_entry"].stem for r in rows if r["kind"] == "checkpoint"}
    summaries = []
    for d in sorted(src.glob("test_read_*")):
        s = d / "summary.csv"
        if not s.exists():
            continue
        with open(s) as fh:
            if not any(row.get("stem") in released for row in csv.DictReader(fh)):
                continue
        summaries.append(s)
        text, n_drop = filter_summary(s)
        if n_drop:
            dropped[f"{d.name}/summary.csv"] = f"{n_drop} row(s) of unreleased runs removed"
        rows.append(
            {
                "kind": "readout",
                "repo_path": f"{SUPP}/results/test_read/{d.name}/summary.csv",
                "original_name": "summary.csv",
                "local_path": f"{d.name}/summary.csv",
                "paper_table": T_SUPP,
                "_src": s,
                "_text": text if n_drop else None,
            }
        )

    # The seed-500 CE test top-1 of TGCN / GCN-BERT is read from a readout that is not released (it
    # also reports a pre-fix arm, which _test_lookup skips); only its M0 column is used.
    lookup = probe_files + [probe / f"topk_pose_test_s500_{h}_M0_M4s.json" for h in BNFIX_HOSTS]
    tl = _test_lookup([f for f in lookup if f.exists()], summaries)
    for r in rows:
        if r["kind"] == "checkpoint":
            e = r["_entry"]
            r["test_top1"] = tl.get(("stem", e.stem), tl.get(e.key))

    # 3. stage
    if not dry:
        if args.clean:
            for sub in (
                "pose_aslcitizen2731",
                "video_aslcitizen2731",
                "video_cia",
                "pose_wlasl100",
                "pose_aslcitizen100",
                "results",
                "vocab",
                SUPP,
            ):
                p = staging / sub
                if p.exists():
                    shutil.rmtree(p)
        staging.mkdir(parents=True, exist_ok=True)
    for r in rows:
        dst = staging / r["repo_path"]
        if r["kind"] == "checkpoint":
            _link(r["_src"], dst, dry)
        elif r.get("_text") is not None:
            clean, n = sanitize_text(r["_text"])
            _write(dst, clean, dry)
            if n:
                notes.append(f"sanitized {n} path(s): {r['repo_path']}")
        else:
            _stage_text(r["_src"], dst, dry, notes)
    _vocab(Path(args.split_dir) if args.split_dir else None, src, staging, dry, rows, notes)

    # 4. sha256 + manifest
    cache_path = staging.parent / f".{staging.name}_sha256_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    total = 0
    for r in rows:
        p = staging / r["repo_path"] if not dry else (r["_src"] or None)
        if p is None or not Path(p).exists():
            r["size_bytes"], r["sha256"] = "", ""
            continue
        r["size_bytes"] = Path(p).stat().st_size
        total += r["size_bytes"]
        r["sha256"] = "" if (dry and not args.hash) else sha256(Path(p), cache)
    if not dry:
        cache_path.write_text(json.dumps(cache))
        with open(staging / "MANIFEST.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=MANIFEST_COLS, extrasaction="ignore")
            w.writeheader()
            for r in sorted(rows, key=lambda x: x["repo_path"]):
                rr = dict(r)
                for k in ("val_top1", "test_top1"):
                    if isinstance(rr.get(k), float):
                        rr[k] = f"{rr[k]:.4f}"
                w.writerow(rr)
        for card, dst in (
            (HERE / "model_card.md", "README.md"),
            (HERE / "models_supplementary_README.md", f"{SUPP}/README.md"),
        ):
            if card.exists():
                _write(staging / dst, card.read_text(), dry)
            else:
                notes.append(f"missing {card.name}")

        # 5. leak scan over everything that is not a checkpoint
        for r in rows:
            if r["kind"] == "checkpoint":
                continue
            p = staging / r["repo_path"]
            if _LEAK.search(p.read_text()):
                raise SystemExit(f"leak check failed in {r['repo_path']}")
        for name in ("MANIFEST.csv", "README.md", f"{SUPP}/README.md"):
            p = staging / name
            if p.exists() and _LEAK.search(p.read_text()):
                raise SystemExit(f"leak check failed in {name}")

    kinds: dict[str, int] = {}
    for r in rows:
        k = f"{r['kind']} ({'supplementary' if r['repo_path'].startswith(SUPP + '/') else 'paper/top'})"
        kinds[k] = kinds.get(k, 0) + 1
    return {
        "rows": len(rows),
        "by_kind": kinds,
        "total_bytes": total,
        "total_gb": round(total / 1e9, 2),
        "missing_cells": missing_cells,
        "missing_files": missing_files,
        "dropped_readouts": dropped,
        "notes": notes,
        "external_not_uploaded": [n for n, _ in EXTERNAL],
        "staging": str(staging),
    }


MANIFEST_COLS = [
    "repo_path",
    "original_name",
    "paper_table",
    "dataset",
    "host_repo",
    "host_paper",
    "arm",
    "seed",
    "size_bytes",
    "sha256",
    "val_top1",
    "test_top1",
    "kind",
    "tag",
    "local_path",
]


def _token(env_file: str | None) -> str:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if not tok and env_file and Path(env_file).exists():
        for ln in Path(env_file).read_text().splitlines():
            for k in ("HUGGINGFACE_TOKEN=", "HF_TOKEN="):
                if ln.strip().startswith(k):
                    tok = ln.split("=", 1)[1].strip().strip('"').strip("'")
    if not tok:
        raise SystemExit("no HF_TOKEN / HUGGINGFACE_TOKEN in the environment or --env-file")
    return tok


def _api(args):
    from huggingface_hub import HfApi

    return HfApi(token=_token(args.env_file))


def _require_private(api, repo_id: str) -> None:
    if not api.repo_info(repo_id, repo_type="model").private:
        raise SystemExit(f"{repo_id} is PUBLIC; refusing to write before the paper is accepted")


def upload(args) -> None:
    api = _api(args)
    api.create_repo(args.repo_id, repo_type="model", private=True, exist_ok=True)
    _require_private(api, args.repo_id)
    api.upload_large_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=args.staging,
        ignore_patterns=[".cache/**", ".*"],
        num_workers=args.workers,
        print_report_every=120,
    )


def _read_manifest(path: str | Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _remote_files(api, repo_id: str) -> dict[str, tuple[int | None, str | None]]:
    """repo path -> (size, sha256 for LFS files)."""
    info = api.repo_info(repo_id, repo_type="model", files_metadata=True)
    out = {}
    for s in info.siblings:
        lfs = getattr(s, "lfs", None)
        sha = getattr(lfs, "sha256", None) if lfs is not None else None
        if sha is None and isinstance(lfs, dict):
            sha = lfs.get("sha256")
        out[s.rfilename] = (s.size, sha)
    return out


def sync(args) -> None:
    """Bring the remote to the staged layout in one commit (copy what moved, add what changed)."""
    from huggingface_hub import (
        CommitOperationAdd,
        CommitOperationCopy,
        CommitOperationDelete,
        hf_hub_download,
    )

    staging = Path(args.staging)
    api = _api(args)
    _require_private(api, args.repo_id)
    want = {r["repo_path"]: r for r in _read_manifest(staging / "MANIFEST.csv")}
    remote = _remote_files(api, args.repo_id)
    old = {
        r["repo_path"]: r
        for r in _read_manifest(hf_hub_download(args.repo_id, "MANIFEST.csv", token=api.token))
    }
    by_sha: dict[str, str] = {}
    for path, r in old.items():
        if path in remote and r.get("sha256"):
            by_sha.setdefault(r["sha256"], path)
    ops, plan = [], {"keep": 0, "copy": [], "add": [], "delete": []}
    for path, r in sorted(want.items()):
        o = old.get(path)
        if path in remote and o and o.get("sha256") == r["sha256"]:
            plan["keep"] += 1
            continue
        src = by_sha.get(r["sha256"])
        if src and src != path:
            ops.append(CommitOperationCopy(src_path_in_repo=src, path_in_repo=path))
            plan["copy"].append(f"{src} -> {path}")
        else:
            ops.append(CommitOperationAdd(path_in_repo=path, path_or_fileobj=str(staging / path)))
            plan["add"].append(path)
    for name in EXTRA_FILES:
        if (staging / name).exists():
            ops.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(staging / name)))
            plan["add"].append(name)
    for path in sorted(set(remote) - set(want) - set(EXTRA_FILES)):
        ops.append(CommitOperationDelete(path_in_repo=path))
        plan["delete"].append(path)
    print(
        json.dumps(
            {k: (v if isinstance(v, int) else {"n": len(v), "items": v}) for k, v in plan.items()},
            indent=1,
        )
    )
    if args.dry_run:
        print("dry run: nothing committed")
        return
    info = api.create_commit(
        repo_id=args.repo_id,
        repo_type="model",
        operations=ops,
        commit_message="Supplementary layout: non-paper runs under supplementary/, drop SPOTER-2731 "
        "and pre-BatchNorm-fix readouts, new model card",
    )
    print("committed", info.oid)


def verify(args) -> None:
    """Remote vs the inventory and the remote MANIFEST.csv; exits 1 on any mismatch."""
    from huggingface_hub import hf_hub_download

    api = _api(args)
    info = api.repo_info(args.repo_id, repo_type="model")
    remote = _remote_files(api, args.repo_id)
    man = {
        r["repo_path"]: r
        for r in _read_manifest(hf_hub_download(args.repo_id, "MANIFEST.csv", token=api.token))
    }
    inv, bad_cells = inventory_with_tables()
    exp_ckpt = {e.repo_path: e for e in inv}
    man_ckpt = {p for p, r in man.items() if r["kind"] == "checkpoint"}
    problems: dict[str, list] = {
        "cells_not_one_entry": bad_cells,
        "inventory_ckpt_missing_in_manifest": sorted(set(exp_ckpt) - man_ckpt),
        "manifest_ckpt_not_in_inventory": sorted(man_ckpt - set(exp_ckpt)),
        "paper_table_mismatch": sorted(
            p for p, e in exp_ckpt.items() if p in man and man[p]["paper_table"] != e.paper_table
        ),
        "missing_remote": sorted(set(man) - set(remote)),
        "unexpected_remote": sorted(set(remote) - set(man) - set(EXTRA_FILES)),
        "missing_extra_files": sorted(set(EXTRA_FILES) - set(remote)),
        "sha_or_size_mismatch": [],
        "paper_readouts_missing": [],
        "top_level_readout_not_in_paper": [],
        "dropped_run_released": [],
    }
    for p, r in man.items():
        if p not in remote:
            continue
        size, sha = remote[p]
        if (sha and sha != r["sha256"]) or (size is not None and str(size) != str(r["size_bytes"])):
            problems["sha_or_size_mismatch"].append(p)
        if r["kind"] in ("checkpoint", "record"):
            why = stem_dropped(r["original_name"])
            if why:
                problems["dropped_run_released"].append(f"{p}: {why}")
    paper = paper_readouts()
    for stem, table in paper.items():
        p = f"results/probe/{stem}.json"
        if p not in man or man[p]["paper_table"] != table:
            problems["paper_readouts_missing"].append(p)
    for p, r in man.items():
        if r["kind"] == "readout" and not p.startswith(f"{SUPP}/") and Path(p).stem not in paper:
            problems["top_level_readout_not_in_paper"].append(p)
        if p.startswith(f"{SUPP}/") != (r["paper_table"] == T_SUPP) and r["kind"] != "vocab":
            problems["top_level_readout_not_in_paper"].append(f"{p}: paper_table {r['paper_table']!r}")
    if args.staging and (Path(args.staging) / "MANIFEST.csv").exists():
        local = {r["repo_path"]: r for r in _read_manifest(Path(args.staging) / "MANIFEST.csv")}
        problems["staging_manifest_differs"] = sorted(
            p for p in set(local) | set(man) if local.get(p, {}).get("sha256") != man.get(p, {}).get("sha256")
        )
    kinds: dict[str, int] = {}
    for p, r in man.items():
        k = f"{r['kind']} ({'supplementary' if p.startswith(SUPP + '/') else 'paper/top'})"
        kinds[k] = kinds.get(k, 0) + 1
    ok = info.private and not any(problems.values())
    print(
        json.dumps(
            {
                "repo": args.repo_id,
                "sha": info.sha,
                "private": info.private,
                "remote_files": len(remote),
                "manifest_rows": len(man),
                "by_kind": kinds,
                "remote_gb": round(sum((s or 0) for s, _ in remote.values()) / 1e9, 2),
                **{k: v for k, v in problems.items()},
                "ok": ok,
            },
            indent=1,
        )
    )
    if not ok:
        raise SystemExit(1)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--source-root",
        default=os.environ.get("PIB_OUTPUT_ROOT"),
        help="the training outputs (runs_slr/, runs_video/, probe/, test_read_*/); $PIB_OUTPUT_ROOT",
    )
    ap.add_argument(
        "--staging",
        default=os.environ.get("PIB_HF_STAGING"),
        help="staging dir, same filesystem as --source-root; $PIB_HF_STAGING",
    )
    ap.add_argument(
        "--split-dir",
        default=os.environ.get("PIB_POSE_SPLIT_DIR"),
        help="dir with {dataset}_96-Train.hdf5, for the pose vocabularies; $PIB_POSE_SPLIT_DIR",
    )
    ap.add_argument(
        "--paper-tables",
        default=os.environ.get("PIB_PAPER_TABLES"),
        help="the paper's tables/ dir (optional): cross-checks the paper readouts against the "
        "`% stem:` lines of Tables 3, 6 and 7; $PIB_PAPER_TABLES",
    )
    ap.add_argument("--repo-id", default=REPO_ID)
    ap.add_argument(
        "--env-file", default=os.environ.get("PIB_ENV_FILE", ".env"), help="file with HUGGINGFACE_TOKEN="
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--dry-run", action="store_true", help="resolve and report (or print the --sync plan); write nothing"
    )
    ap.add_argument("--hash", action="store_true", help="with --dry-run: compute sha256 too")
    ap.add_argument("--build", action="store_true", help="build the staging tree and MANIFEST.csv")
    ap.add_argument("--clean", action="store_true", help="with --build: remove the staged subtrees first")
    ap.add_argument(
        "--upload", action="store_true", help="create the private repo and upload the staging tree"
    )
    ap.add_argument(
        "--sync", action="store_true", help="one commit: copy moved files, add changed ones, delete the rest"
    )
    ap.add_argument(
        "--verify", action="store_true", help="check the remote against the inventory and its MANIFEST.csv"
    )
    args = ap.parse_args(argv)
    needs_source = (
        args.build or (args.dry_run and not args.sync) or not (args.upload or args.sync or args.verify)
    )
    if needs_source and (not args.source_root or not args.staging):
        ap.error("--source-root and --staging (or $PIB_OUTPUT_ROOT / $PIB_HF_STAGING) are required")
    if (args.upload or args.sync) and not args.staging:
        ap.error("--staging (or $PIB_HF_STAGING) is required")
    if not (args.dry_run or args.build or args.upload or args.sync or args.verify):
        args.dry_run = True
    if args.build or (args.dry_run and not args.sync):
        rep = build(args)
        print(json.dumps(rep, indent=1))
        if rep["missing_files"] or rep["missing_cells"]:
            print("WARNING: missing files or cells, see above", file=sys.stderr)
    if args.upload and not args.dry_run:
        upload(args)
    if args.sync:
        sync(args)
    if args.verify:
        verify(args)


if __name__ == "__main__":
    main()

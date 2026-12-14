"""Download the paper's checkpoints and readouts from Hugging Face, verify sha256, and place them
under ``$PIB_OUTPUT_ROOT`` with the ORIGINAL file names the evaluation scripts expect:

    $PIB_OUTPUT_ROOT/runs_slr/{arm}_{host}_{dataset}_seed{seed}{tag}_best.pth   (+ {stem}.json)
    $PIB_OUTPUT_ROOT/runs_video/{stem}_best.pth          (+ _report.json, _classes.json)
    $PIB_OUTPUT_ROOT/probe/topk_*.json, blindness_*.json
    $PIB_OUTPUT_ROOT/test_read_*/summary.csv
    $PIB_OUTPUT_ROOT/vocab/*.json

Selection works on ``MANIFEST.csv`` of the model repo; every filter accepts several values and
host names may be given as in the code (``signert``) or as in the paper (``PocketSign``).

    python scripts/download_checkpoints.py --list --table "reversal test"
    python scripts/download_checkpoints.py --host pocketsign --arm M0 M4s --seed 379 --dataset ASLCitizen2731
    python scripts/download_checkpoints.py --table WLASL100             # WLASL100, all hosts / arms / seeds
    python scripts/download_checkpoints.py --kind readout record vocab  # rebuild tables without a GPU
    python scripts/download_checkpoints.py --all

A checkpoint's run record (``{stem}.json`` / ``{stem}_report.json``) is fetched with it unless
``--no-records``: ``inference/playbackward_inference.load_model`` warns when it is missing.
The repo is private until the paper is public: set ``HF_TOKEN`` (or ``HUGGINGFACE_TOKEN``).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import sys
from pathlib import Path

REPO_ID = "CristianLazoQuispe/play-it-backward-models"

HOST_ALIASES = {
    "pocketsign": "signert",
    "signert": "signert",
    "tgcn": "pose_tgcn_v2",
    "pose_tgcn_v2": "pose_tgcn_v2",
    "gcn-bert": "gcn_bert",
    "gcn_bert": "gcn_bert",
    "gcnbert": "gcn_bert",
    "spoter": "spoter",
    "spoter+pe": "spoter_pe",
    "spoter_pe": "spoter_pe",
    "spoter-pe": "spoter_pe",
    "bigru": "bigru",
    "videomae-b": "videomae_base",
    "videomae_base": "videomae_base",
    "videomae": "videomae_base",
}
DATASET_ALIASES = {
    "aslcitizen2731": "ASLCitizen2731",
    "asl-citizen": "ASLCitizen2731",
    "2731": "ASLCitizen2731",
    "wlasl100": "WLASL100",
    "aslcitizen100": "ASLCitizen100",
    "aslc100": "ASLCitizen100",
    "cia_ssv2": "cia_ssv2",
    "ssv2": "cia_ssv2",
    "cia_charades": "cia_charades",
    "charades": "cia_charades",
    "cia_epic": "cia_epic",
    "epic": "cia_epic",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _token() -> str | None:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if tok:
        return tok
    for env in (Path(".env"), Path(__file__).resolve().parents[1] / ".env"):
        if not env.is_file():
            continue
        for ln in env.read_text().splitlines():
            for k in ("HF_TOKEN=", "HUGGINGFACE_TOKEN="):
                if ln.strip().startswith(k):
                    return ln.split("=", 1)[1].strip().strip('"').strip("'")
    return None  # falls back to the cached `huggingface-cli login`


def _default_output_root() -> str | None:
    """`$PIB_OUTPUT_ROOT` from the environment or `<repo>/.env`, else `<repo>/outputs`."""
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from playbackward.config import output_root

        return str(output_root())
    except Exception:  # playbackward not importable: fall back to the plain environment
        return os.environ.get("PIB_OUTPUT_ROOT")


def _norm(values, aliases):
    if not values:
        return None
    out = set()
    for v in values:
        key = v.lower()
        if key not in aliases:
            raise SystemExit(f"unknown value {v!r}; choose from {sorted(set(aliases))}")
        out.add(aliases[key])
    return out


def select(rows: list[dict], args) -> list[dict]:
    hosts = _norm(args.host, HOST_ALIASES)
    datasets = _norm(args.dataset, DATASET_ALIASES)
    arms = set(args.arm) if args.arm else None
    seeds = {str(s) for s in args.seed} if args.seed else None
    kinds = set(args.kind) if args.kind else ({"checkpoint"} if not args.all else None)
    tables = [t.lower() for t in args.table] if args.table else None

    def ok(r):
        if kinds and r["kind"] not in kinds:
            return False
        if hosts and r["host_repo"] not in hosts:
            return False
        if datasets and r["dataset"] not in datasets:
            return False
        if arms and r["arm"] not in arms:
            return False
        if seeds and r["seed"] not in seeds:
            return False
        if tables:
            cell = (r.get("paper_table") or "").lower()
            if not any(t in cell for t in tables):
                return False
        return True

    picked = [r for r in rows if ok(r)]
    if not args.no_records:
        stems = {r["original_name"][: -len("_best.pth")] for r in picked if r["kind"] == "checkpoint"}
        have = {r["repo_path"] for r in picked}
        for r in rows:
            if r["kind"] != "record" or r["repo_path"] in have:
                continue
            name = r["original_name"]
            for suffix in (".json", "_report.json", "_classes.json"):
                if name.endswith(suffix) and name[: -len(suffix)] in stems:
                    picked.append(r)
                    break
    return picked


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-id", default=REPO_ID)
    ap.add_argument("--revision", default=None)
    ap.add_argument(
        "--output-root",
        default=None,
        help="where to write (default $PIB_OUTPUT_ROOT from the environment or .env, else <repo>/outputs)",
    )
    ap.add_argument(
        "--table",
        nargs="+",
        help='a substring of the MANIFEST.csv `paper_table` label: "reversal test", "CiA", "WLASL100", '
        '"ASL-Citizen-100", or "supplementary" (seeds 500 and 42 and the other extra runs)',
    )
    ap.add_argument("--host", nargs="+", help="pocketsign tgcn gcn_bert spoter spoter_pe bigru videomae_base")
    ap.add_argument(
        "--dataset", nargs="+", help="ASLCitizen2731 WLASL100 ASLCitizen100 cia_ssv2 cia_charades cia_epic"
    )
    ap.add_argument("--arm", nargs="+", choices=["M0", "M4s", "M25", "M26"])
    ap.add_argument("--seed", nargs="+", type=int)
    ap.add_argument(
        "--kind",
        nargs="+",
        choices=["checkpoint", "record", "readout", "vocab"],
        help="default: checkpoint (plus its run records)",
    )
    ap.add_argument("--all", action="store_true", help="every file of the manifest")
    ap.add_argument("--no-records", action="store_true", help="do not add the run records of the checkpoints")
    ap.add_argument("--list", action="store_true", help="print the selection and exit")
    ap.add_argument("--force", action="store_true", help="re-download files that already verify")
    args = ap.parse_args(argv)

    from huggingface_hub import hf_hub_download

    token = _token()
    manifest = hf_hub_download(args.repo_id, "MANIFEST.csv", revision=args.revision, token=token)
    with open(manifest, newline="") as fh:
        rows = list(csv.DictReader(fh))
    picked = select(rows, args)
    if not picked:
        raise SystemExit("nothing matches the filters")
    total = sum(int(r["size_bytes"] or 0) for r in picked)
    if args.list:
        for r in sorted(picked, key=lambda x: x["repo_path"]):
            where = r.get("paper_table") or r["kind"]
            print(f"{int(r['size_bytes'] or 0) / 1e6:9.1f} MB  {r['repo_path']}  [{where}]")
        print(f"{len(picked)} files, {total / 1e9:.2f} GB")
        return
    if not args.output_root:
        args.output_root = _default_output_root()
    if not args.output_root:
        ap.error("--output-root or $PIB_OUTPUT_ROOT is required")
    root = Path(args.output_root).expanduser()
    print(f"{len(picked)} files, {total / 1e9:.2f} GB -> {root}")

    failed = []
    for i, r in enumerate(sorted(picked, key=lambda x: x["repo_path"]), 1):
        dst = root / r["local_path"]
        if dst.exists() and not args.force and r["sha256"] and _sha256(dst) == r["sha256"]:
            print(f"[{i}/{len(picked)}] ok (present) {r['local_path']}")
            continue
        src = Path(hf_hub_download(args.repo_id, r["repo_path"], revision=args.revision, token=token))
        got = _sha256(src)
        if r["sha256"] and got != r["sha256"]:
            failed.append(r["repo_path"])
            print(f"[{i}/{len(picked)}] SHA256 MISMATCH {r['repo_path']}", file=sys.stderr)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        shutil.copyfile(src, tmp)
        tmp.replace(dst)
        print(f"[{i}/{len(picked)}] ok {r['local_path']}")
    if failed:
        raise SystemExit(f"{len(failed)} file(s) failed sha256: {failed}")


if __name__ == "__main__":
    main()

"""Upload the ASL-Citizen-Rev38 tables, the dataset card and the licence to the HF dataset repo.

The repo is created PRIVATE if missing, and nothing is written if it exists and is public.

The staged tree (``--staging``) is the output of ``scripts/data/export_splits.py --out-dir``, with
``pairs/``, ``rev38/``, ``splits/``, ``label_maps/`` and ``layouts/``. The card (``hf/dataset_card.md``)
is uploaded as ``README.md`` and the licence (``hf/dataset_LICENSE.md``) as ``LICENSE``.

The token comes from ``$HF_TOKEN`` / ``$HUGGINGFACE_TOKEN``, or from ``HUGGINGFACE_TOKEN=`` in
``--env-file``. It is never printed.

    python scripts/data/export_splits.py --out-dir "$PIB_HF_DATASET_STAGING"
    python hf/upload_dataset.py --staging "$PIB_HF_DATASET_STAGING" --dry-run
    python hf/upload_dataset.py --staging "$PIB_HF_DATASET_STAGING"
    python hf/upload_dataset.py --cards-only            # README.md + LICENSE only
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ID = "CristianLazoQuispe/ASL-Citizen-Rev38"
TABLE_DIRS = ("pairs", "rev38", "splits", "label_maps", "layouts")


def _token(env_file: str | None) -> str:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if not tok and env_file and Path(env_file).is_file():
        for ln in Path(env_file).read_text().splitlines():
            for key in ("HUGGINGFACE_TOKEN=", "HF_TOKEN="):
                if ln.strip().startswith(key):
                    tok = ln.split("=", 1)[1].strip().strip('"').strip("'")
    if not tok:
        raise SystemExit("no HF_TOKEN / HUGGINGFACE_TOKEN in the environment or --env-file")
    return tok


def _check_card(card: Path) -> None:
    from huggingface_hub import DatasetCard

    data = DatasetCard(card.read_text()).data.to_dict()
    if data.get("license") != "other" or data.get("license_link") != "LICENSE":
        raise SystemExit(f"{card}: YAML must say license: other / license_link: LICENSE")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--staging", default=os.environ.get("PIB_HF_DATASET_STAGING"),
                    help="exported dataset tree; $PIB_HF_DATASET_STAGING")
    ap.add_argument("--card", default=str(HERE / "dataset_card.md"))
    ap.add_argument("--license", default=str(HERE / "dataset_LICENSE.md"))
    ap.add_argument("--repo-id", default=REPO_ID)
    ap.add_argument("--env-file", default=os.environ.get("PIB_ENV_FILE", ".env"),
                    help="file with HUGGINGFACE_TOKEN= (used only if the environment has no token)")
    ap.add_argument("--cards-only", action="store_true", help="upload README.md and LICENSE only")
    ap.add_argument("--dry-run", action="store_true", help="list what would be uploaded; no network")
    a = ap.parse_args(argv)

    card, lic = Path(a.card), Path(a.license)
    for p in (card, lic):
        if not p.is_file():
            raise SystemExit(f"missing {p}")
    _check_card(card)
    files: list[tuple[Path, str]] = [(card, "README.md"), (lic, "LICENSE")]
    if not a.cards_only:
        if not a.staging:
            ap.error("--staging (or $PIB_HF_DATASET_STAGING) is required unless --cards-only")
        root = Path(a.staging)
        for sub in TABLE_DIRS:
            if not (root / sub).is_dir():
                raise SystemExit(f"{root / sub} is missing: run scripts/data/export_splits.py first")
            found = sorted(p for p in (root / sub).rglob("*") if p.is_file())
            files += [(p, p.relative_to(root).as_posix()) for p in found]
    for src, dst in files:
        print(f"{src.stat().st_size:>10}  {dst}")
    print(f"{len(files)} files -> {a.repo_id} (dataset, private)")
    if a.dry_run:
        print("dry run: nothing uploaded")
        return

    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=_token(a.env_file))
    api.create_repo(a.repo_id, repo_type="dataset", private=True, exist_ok=True)
    if not api.dataset_info(a.repo_id).private:
        raise SystemExit(f"{a.repo_id} exists and is PUBLIC; refusing to upload")
    ops = [CommitOperationAdd(path_in_repo=dst, path_or_fileobj=str(src)) for src, dst in files]
    info = api.create_commit(a.repo_id, repo_type="dataset", operations=ops,
                             commit_message="ASL-Citizen-Rev38: card, licence and tables (no video, no pose)")
    print("committed", info.oid, "private:", api.dataset_info(a.repo_id).private)


if __name__ == "__main__":
    sys.exit(main())

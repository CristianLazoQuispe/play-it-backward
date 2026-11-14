"""Reading the CiA meta-dataset: one row of the authors' CSVs becomes one clip to featurise."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from playbackward.datasets.video import ClipSource

# The column that identifies a clip uniquely, per dataset. See the note above on why this is not
# `id` for Charades or `video_id` for EPIC.
CLIP_ID_COLUMN = {"ssv2": "id", "charades": "item_id", "epic": "narration_id"}

SPLITS = ("train", "validation")


def sources_for(splits_dir: Path, dataset: str, split: str, clip_dir: Path) -> list[ClipSource]:
    """Read `cia-{dataset}-{split}.csv` into `ClipSource`s. Raises on an unknown dataset or split."""
    import pandas as pd

    if dataset not in CLIP_ID_COLUMN:
        raise KeyError(f"unknown CiA dataset {dataset!r}; known: {sorted(CLIP_ID_COLUMN)}")
    if split not in SPLITS:
        raise KeyError(f"CiA publishes {SPLITS}; got {split!r}")

    path = Path(splits_dir) / f"cia-{dataset}-{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"CiA split not found: {path}")
    frame = pd.read_csv(path)
    clip_dir = Path(clip_dir)

    sources = []
    for row in frame.to_dict("records"):
        clip_id = str(row[CLIP_ID_COLUMN[dataset]])
        if dataset == "ssv2":
            # One atomic file per row, and SSv2 publishes nothing that identifies a person, a scene
            # or a camera. `subject` stays empty rather than invented; the manifest records the
            # clip id in its place, which says "no grouping information exists".
            source = ClipSource(clip_id, clip_dir / f"{clip_id}.webm", "video", None, None,
                                "", str(row["chiral_triplet_id"]), int(row["chiral_label"]))
        elif dataset == "charades":
            source = ClipSource(clip_id, clip_dir / f"{row['id']}.mp4", "video",
                                float(row["start_time"]), float(row["end_time"]),
                                str(row["subject"]), str(row["chiral_triplet_id"]),
                                int(row["chiral_label"]))
        else:
            source = ClipSource(clip_id, clip_dir / f"{row['video_id']}.MP4", "video",
                                float(row["start_sec"]), float(row["stop_sec"]),
                                str(row["participant_id"]), str(row["chiral_triplet_id"]),
                                int(row["chiral_label"]))
        sources.append(source)
    return sources


def groups_for(sources: list[ClipSource]) -> dict[str, dict[int, list[str]]]:
    """`{chiral_triplet_id: {polarity: [clip_id]}}` — one binary problem per chiral group."""
    groups: dict[str, dict[int, list[str]]] = {}
    for source in sources:
        groups.setdefault(source.group, {0: [], 1: []})[source.polarity].append(source.clip_id)
    return groups



def group_verbs(splits_dir: Path, dataset: str) -> dict[str, tuple[str, str]]:
    """`{chiral group id: (verb of polarity 0, verb of polarity 1)}` from the authors'
    `chiral_groups-{dataset}-train.csv`. A group is a pair of opposite verbs plus a noun ("open / close" +
    "door"); `chiral_label` 1 is `verb_forward` and 0 is `verb_reverse` (checked on all three
    corpora). The verb is the level above the class: Charades has 56 classes, 28 groups and 8 directed
    verbs (open, close, take, put, ...)."""
    import csv

    if dataset not in CLIP_ID_COLUMN:
        raise KeyError(f"unknown CiA dataset {dataset!r}")
    path = Path(splits_dir) / f"chiral_groups-{dataset}-train.csv"
    with path.open(newline="") as fh:
        return {r["triplet_id"]: (r["verb_reverse"], r["verb_forward"]) for r in csv.DictReader(fh)}


def class_name(group: str, polarity: int) -> str:
    """The fine-tuning class of a clip: its chiral group and its polarity, e.g. `"a9be73ec:1"`."""
    return f"{group}:{polarity}"


def clip_list(cfg, split: str) -> tuple[list[ClipSource], np.ndarray, list[str], list[ClipSource]]:
    """`(sources, labels, classes, dropped)` of one split, for the video trainer."""
    train = sources_for(cfg.splits_dir, cfg.dataset, "train", cfg.clip_dir)
    classes = sorted({class_name(s.group, s.polarity) for s in train})
    index = {c: i for i, c in enumerate(classes)}
    sources = train if split == "train" else sources_for(cfg.splits_dir, cfg.dataset, split,
                                                         cfg.clip_dir)
    kept: list[ClipSource] = []
    dropped: list[ClipSource] = []
    labels: list[int] = []
    # Memoised per file: EPIC's 27k rows point at 619 videos, and Charades' clips share sources too.
    present: dict[Path, bool] = {}
    for s in sources:
        name = class_name(s.group, s.polarity)
        if name not in index:
            raise KeyError(f"{cfg.dataset} {split}: clip {s.clip_id} has class {name!r}, which "
                           f"train does not carry; the classifier has no column for it")
        if s.path not in present:
            present[s.path] = s.path.exists()
        if not present[s.path]:
            dropped.append(s)
            continue
        kept.append(s)
        labels.append(index[name])
    empty = sorted(set(range(len(classes))) - set(labels))
    if empty:
        raise ValueError(f"{cfg.dataset} {split}: {len(empty)} class(es) have no clip left after "
                         f"dropping absent files, first {classes[empty[0]]!r}; the chiral read is "
                         f"undefined for them")
    return kept, np.asarray(labels, dtype=np.int64), classes, dropped

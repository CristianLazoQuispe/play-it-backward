"""The logit dumps a run leaves behind, and how the readers find them."""

from __future__ import annotations

import csv
from pathlib import Path

from playbackward.config import asl_citizen

RUNS_SLR = asl_citizen().outputs_dir / "runs_slr"
SPLIT_DIR = asl_citizen().pose96_split_dir


def dump_paths(stem: str, split: str, runs: Path | None = None) -> dict[str, Path]:
    """The five arrays a run leaves behind, for `split` (`val` or `test`)."""
    d = RUNS_SLR if runs is None else runs
    if split == "val":
        return {"forward": d / f"{stem}_val_logits.npy",
                "reversed": d / f"{stem}_rev_logits.npy",
                "shuffled": d / f"{stem}_shuf_logits.npy",
                "block": d / f"{stem}_blockshuf_logits.npy",
                "labels": d / f"{stem}_val_labels.npy"}
    return {"forward": d / f"{stem}_test_logits.npy",
            "reversed": d / f"{stem}_test_rev_logits.npy",
            "shuffled": d / f"{stem}_test_shuf_logits.npy",
            "block": d / f"{stem}_test_blockshuf_logits.npy",
            "labels": d / f"{stem}_test_labels.npy"}


def resolve_stem(arm: str, model: str, dataset: str, seed: int, tags: list[str],
                 split: str, runs: Path | None = None) -> tuple[str, dict[str, Path]]:
    """The first `tag` for which all five dumps exist, with its paths. `-> (stem, dumps)`."""
    tried = []
    for tag in tags:
        stem = f"{arm}_{model}_{dataset}_seed{seed}{tag}"
        dumps = dump_paths(stem, split, runs)
        if all(p.exists() for p in dumps.values()):
            return stem, dumps
        tried.append(stem)
    raise FileNotFoundError(f"no complete dump set for {arm} seed {seed}; tried {tried}")


def load_vocabulary(dataset: str, split: str, split_dir: Path | None = None) -> list[str]:
    """The gloss list in the order the trainer encoded it: `sorted(set(labels))` of the TRAIN split."""
    import h5py

    def glosses_of(which: str) -> set[str]:
        path = (SPLIT_DIR if split_dir is None else split_dir) / f"{dataset}_96-{which}.hdf5"
        if not path.exists():
            raise FileNotFoundError(f"split file not found: {path}")
        with h5py.File(path, "r") as fh:
            return {fh[k]["label"][()].decode() for k in fh}

    train = glosses_of("Train")
    here = glosses_of(split.capitalize())
    if train != here:
        raise ValueError(
            f"{split} carries a different gloss set from Train "
            f"(-{len(train - here)} / +{len(here - train)}); the class indices would not line up")
    return sorted(train)


def read_pairs(path: Path, gloss_to_idx: dict[str, int], stratum: str = "all",
               scored_only: bool = False) -> list[tuple[str, str]]:
    """Pairs from a `gloss_a,gloss_b` CSV. A gloss that is not in the vocabulary is an error."""
    with path.open(newline="") as fh:
        rows = [r for r in csv.DictReader(line for line in fh if not line.startswith("#"))]
    if stratum != "all":
        rows = [r for r in rows if r.get("stratum", stratum) == stratum]
    if scored_only:
        rows = [r for r in rows if r.get("scored", "1") == "1"]
    pairs = [(r["gloss_a"].strip().upper(), r["gloss_b"].strip().upper()) for r in rows]
    missing = sorted({g for pair in pairs for g in pair if g not in gloss_to_idx})
    if missing:
        raise KeyError(f"{path}: glosses absent from the vocabulary: {missing}")
    return pairs


def read_symmetric(path: Path) -> set[str]:
    """The temporally symmetric glosses of a pair file: those whose `sym_a` / `sym_b` cell reads
    `Simetrico` (the annotators' "looks like itself played backward"; `Casi`, near-symmetric, is not).
    A file without those columns (a user's own pair list) has none."""
    with path.open(newline="") as fh:
        rows = [r for r in csv.DictReader(line for line in fh if not line.startswith("#"))]
    out = set()
    for r in rows:
        for gloss, flag in (("gloss_a", "sym_a"), ("gloss_b", "sym_b")):
            if (r.get(flag) or "").strip().lower().startswith("sim"):
                out.add(r[gloss].strip().upper())
    return out


def vocabulary_from_split_table(path: Path) -> list[str]:
    """The class list from the released test-split table (data/splits/asl_citizen_test.csv), where
    `label` is the index into the Train-sorted gloss list: the same order as `load_vocabulary`, without
    the pose HDF5s. Every index from 0 to the largest must be present exactly once."""
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(line for line in fh if not line.startswith("#")))
    index: dict[int, str] = {}
    for r in rows:
        label, gloss = int(r["label"]), r["gloss"].strip().upper()
        if index.setdefault(label, gloss) != gloss:
            raise ValueError(f"{path}: label {label} names two glosses ({index[label]}, {gloss})")
    n = max(index) + 1
    missing = [i for i in range(n) if i not in index]
    if missing:
        raise ValueError(f"{path}: {len(missing)} class indices carry no clip, first {missing[0]}")
    return [index[i] for i in range(n)]

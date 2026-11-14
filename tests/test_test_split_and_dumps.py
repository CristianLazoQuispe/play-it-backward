"""The test-split CSV is the dump order, and a host's dumps are checked against it before any reader
runs: a wrong row count, a wrong label order, an unapplied view or a record that names another stem
each fail by name."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import check_host_dumps
import export_test_split
import numpy as np
import pytest

GLOSSES = ["BORROW", "LEND", "TAN", "ZEBRA"]           # Train-sorted order is the label index
TEST = [("P1", "1-LEND.mp4", "LEND"), ("P1", "2-TAN.mp4", "TAN"), ("P2", "3-BORROW.mp4", "BORROW"),
        ("P2", "4-ZEBRA.mp4", "ZEBRA"), ("P3", "5-LEND.mp4", "LEND"), ("P3", "6-BORROW.mp4", "BORROW")]


def write_hdf5(path: Path, items, videos: Path):
    import h5py

    with h5py.File(path, "w") as fh:
        for i, (_, name, gloss) in enumerate(items):
            g = fh.create_group(str(i))
            g["data"] = np.zeros((3, 2, 96))
            g["label"] = gloss.encode()
            g["video_name"] = str(videos / name).encode()
            (videos / name).touch()


def write_split(path: Path, items):
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Participant ID", "Video file", "Gloss", "ASL-LEX Code"])
        for signer, name, gloss in items:
            w.writerow([signer, name, gloss, ""])


@pytest.fixture
def corpus(tmp_path: Path):
    videos = tmp_path / "videos"
    videos.mkdir()
    pose = tmp_path / "pose"
    pose.mkdir()
    train = [("P9", f"9{i}-{g}.mp4", g) for i, g in enumerate(GLOSSES)]
    write_hdf5(pose / "ASLCitizen2731_96-Train.hdf5", train, videos)
    write_hdf5(pose / "ASLCitizen2731_96-Test.hdf5", TEST, videos)
    splits = tmp_path / "splits"
    splits.mkdir()
    write_split(splits / "train.csv", train)
    write_split(splits / "val.csv", [("P8", "80-TAN.mp4", "TAN")])
    write_split(splits / "test.csv", TEST)
    pairs = tmp_path / "pairs.csv"
    pairs.write_text("pair_id,gloss_a,gloss_b,stratum,scored\n1,LEND,BORROW,exact,1\n")
    return pose, splits, pairs


def test_the_split_csv_is_the_dump_order_with_labels_signers_and_pairs(corpus, tmp_path: Path):
    pose, splits, pairs = corpus
    files = {"train": "train.csv", "val": "val.csv", "test": "test.csv"}
    rows = export_test_split.build_rows(pose, splits, files, pairs)
    assert [r["row"] for r in rows] == list(range(6))
    assert [r["gloss"] for r in rows] == [g for _, _, g in TEST]            # h5py key order 0..5
    assert [r["label"] for r in rows] == [GLOSSES.index(g) for _, _, g in TEST]
    assert [r["signer"] for r in rows] == [s for s, _, _ in TEST]
    lend = next(r for r in rows if r["gloss"] == "LEND")
    assert (lend["pair_id"], lend["mate_gloss"], lend["stratum"], lend["scored"]) == \
        ("1", "BORROW", "exact", "1")
    assert next(r for r in rows if r["gloss"] == "TAN")["pair_id"] == ""
    out = tmp_path / "test.csv"
    export_test_split.write(rows, out)
    back = export_test_split.read_csv(out)
    assert [r["video_name"] for r in back] == [n for _, n, _ in TEST]
    # a signer shared with train is refused
    write_split(splits / "train.csv", [("P1", "90-TAN.mp4", "TAN")])
    with pytest.raises(ValueError, match="shares signers"):
        export_test_split.build_rows(pose, splits, files, pairs)


def dumps(runs: Path, stem: str, labels, n_classes=4, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(len(labels), n_classes)).astype(np.float32)
    for k, arr in (("logits", base), ("rev_logits", base[:, ::-1].copy()), ("shuf_logits", -base),
                   ("blockshuf_logits", base + 1)):
        np.save(runs / f"{stem}_test_{k}.npy", arr)
    np.save(runs / f"{stem}_test_labels.npy", np.asarray(labels, dtype=np.int64))
    (runs / f"{stem}_test_record.json").write_text(json.dumps({"stem": stem, "n_clips": len(labels)}))


def test_the_dump_checker_passes_a_good_stem_and_names_each_defect(tmp_path: Path):
    csv_path = tmp_path / "split.csv"
    rows = [{"row": i, "label": lab} for i, lab in enumerate([1, 2, 0, 3, 1, 0])]
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["row", "label"])
        w.writeheader()
        w.writerows(rows)
    runs = tmp_path / "runs"
    runs.mkdir()
    dumps(runs, "Good_official_X_seed0_ext", [1, 2, 0, 3, 1, 0])
    assert check_host_dumps.check("Good_official_X_seed0_ext", runs, csv_path, 4) == []
    assert check_host_dumps.main(["--stem", "Good_official_X_seed0_ext", "--runs-dir", str(runs),
                                  "--csv", str(csv_path), "--num-classes", "4"]) == 0
    def problems(stem):
        return check_host_dumps.check(stem, runs, csv_path, 4)

    dumps(runs, "Short_official_X_seed0_ext", [1, 2, 0])
    assert any(p.startswith("labels: shape") for p in problems("Short_official_X_seed0_ext"))
    dumps(runs, "Order_official_X_seed0_ext", [2, 1, 0, 3, 1, 0])
    assert any("first at row 0" in p for p in problems("Order_official_X_seed0_ext"))
    same = "Same_official_X_seed0_ext"
    dumps(runs, same, [1, 2, 0, 3, 1, 0])
    np.save(runs / f"{same}_test_rev_logits.npy", np.load(runs / f"{same}_test_logits.npy"))
    assert any(p.startswith("reversed: identical") for p in problems(same))
    (runs / f"{same}_test_record.json").write_text(json.dumps({"stem": "Other", "n_clips": 6}))
    assert any(p.startswith("record: stem") for p in problems(same))
    assert problems("Nothing_official_X_seed0_ext")[0].startswith("missing dumps")
    assert check_host_dumps.main(["--stem", "Order_official_X_seed0_ext", "--runs-dir", str(runs),
                                  "--csv", str(csv_path), "--num-classes", "4"]) == 1


@pytest.mark.assets
def test_the_committed_split_csv_is_what_the_data_says():
    from playbackward.config import asl_citizen

    cfg = asl_citizen()
    rows = export_test_split.build_rows(cfg.pose96_split_dir, cfg.splits_dir, cfg.split_files)
    assert len(rows) == 32941 and len({r["label"] for r in rows}) == 2731
    assert len({r["signer"] for r in rows}) == 11
    scored = {r["pair_id"] for r in rows if r["scored"] == "1" and r["stratum"] == "exact"}
    assert len(scored) == 19 and sum(r["pair_id"] in scored for r in rows) == 467
    on_disk = export_test_split.read_csv(export_test_split.OUT)
    assert [{k: str(v) for k, v in r.items()} for r in rows] == on_disk

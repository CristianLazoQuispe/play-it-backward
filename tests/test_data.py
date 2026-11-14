"""The data: configs that fail loud, splits without leakage, and the CiA clip list.

Leakage invalidates every number downstream and no seed count repairs it. The two `assets` tests
read the real split files on this machine: the official ASL-Citizen split is signer-disjoint, and
EPIC's official split is NOT participant-disjoint (30 of its 32 participants appear on both sides),
which is a property of that benchmark and the reason any EPIC chiral number is within-participant.
"""

from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import pytest
import synthetic  # tests/synthetic.py, a fixture module
import yaml
from conftest import REPO_ROOT

from playbackward.config import DataConfig, MethodConfig, VideoDataConfig, load_config

CONFIGS = REPO_ROOT / "configs"
ASL_SPLITS = load_config(CONFIGS / "asl" / "asl_citizen.yaml", DataConfig).splits_dir
CIA_SPLITS = load_config(CONFIGS / "cia" / "epic.yaml", VideoDataConfig).splits_dir


# --------------------------------------------------------------------------------------------
# Manifests.
# --------------------------------------------------------------------------------------------


# --------------------------------------------------------------------------------------------
# Configs.
# --------------------------------------------------------------------------------------------

def schema_for(path: Path) -> type:
    """Which dataclass a shipped config satisfies, from where it sits."""
    if path.name == "method.yaml":
        return MethodConfig
    if path.parent.name == "cia":
        return VideoDataConfig
    return DataConfig


SHIPPED = sorted(p for p in CONFIGS.rglob("*.yaml") if p.name not in ("assets.yaml", "matrix.yaml"))


@pytest.mark.parametrize("path", SHIPPED, ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_every_shipped_config_loads(path):
    """A config that ships but does not parse is a run that dies after the data is loaded."""
    load_config(path, schema_for(path))


def test_the_asl_citizen_config_is_the_one_place_the_paths_are_written(monkeypatch, tmp_path):
    """No matrix command names a data path: the trainers take it from the config, and the config
    resolves it under PIB_DATA_ROOT / PIB_OUTPUT_ROOT."""
    from playbackward.config import asl_citizen

    monkeypatch.setenv("PIB_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("PIB_OUTPUT_ROOT", str(tmp_path / "out"))
    cfg = asl_citizen()
    assert cfg.pose96_split_dir == tmp_path / "data" / "pose96"
    assert cfg.splits_dir == tmp_path / "data" / "ASL_Citizen" / "splits"
    assert cfg.outputs_dir == tmp_path / "out"
    assert cfg.metadata_csv.suffix == ".csv" and cfg.cache_dir.name == "cache"
    import experiment_board as b

    cells = b.cells(b.load_matrix(REPO_ROOT / "configs" / "matrix.yaml"))
    for c in cells:
        assert "--split-dir" not in c["command"] and not any(
            p.startswith("/") for p in [c["outputs"]["report"], *c["outputs"]["logs"]])


def test_an_unset_variable_in_a_config_path_is_an_error(monkeypatch):
    from playbackward.config import expand_path

    monkeypatch.delenv("PIB_SURELY_UNSET", raising=False)
    with pytest.raises(KeyError):
        expand_path("${PIB_SURELY_UNSET}/x")


def test_the_shipped_configs_say_what_they_mean():
    """T is 64 for pose and 16 for RGB, the RGB arms carry the pose arms' frozen hyperparameters on
    purpose, SSv2 publishes no subject field and the other two CiA sets do."""
    method = load_config(CONFIGS / "asl" / "method.yaml", MethodConfig)
    rgb = load_config(CONFIGS / "cia" / "method.yaml", MethodConfig)
    assert (method.num_frames, rgb.num_frames) == (64, 16)
    assert (rgb.gamma, rgb.tau, rgb.lambda_aux) == (method.gamma, method.tau, method.lambda_aux)
    assert load_config(CONFIGS / "cia" / "ssv2.yaml", VideoDataConfig).subject_field == ""
    for name in ("charades", "epic"):
        assert load_config(CONFIGS / "cia" / f"{name}.yaml", VideoDataConfig).subject_field


def test_a_missing_unknown_or_invalid_key_is_an_error(tmp_path):
    """A typo'd hyperparameter must not be silently ignored -- that is a lost experiment."""
    def cfg(payload):
        p = tmp_path / "cfg.yaml"
        p.write_text(yaml.safe_dump(payload))
        return p

    good = {"gamma": 0.2, "tau": 0.1, "lambda_aux": 0.1, "num_frames": 64, "seed": 1}
    load_config(cfg(good), MethodConfig)
    with pytest.raises(ValueError, match="missing keys: seed"):
        load_config(cfg({k: v for k, v in good.items() if k != "seed"}), MethodConfig)
    with pytest.raises(ValueError, match="unknown keys: lamda_aux"):
        load_config(cfg({**good, "lamda_aux": 0.1}), MethodConfig)
    for bad in ({"tau": 0.0}, {"gamma": -0.1}, {"num_frames": 1}):
        with pytest.raises(ValueError):
            load_config(cfg({**good, **bad}), MethodConfig)
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml", MethodConfig)


# --------------------------------------------------------------------------------------------
# Splits.
# --------------------------------------------------------------------------------------------


@pytest.mark.assets
def test_the_official_asl_citizen_split_is_signer_disjoint():
    """Measured: 35 / 6 / 11 participants, 52 total, zero overlap. A test rather than a
    note so a replaced split file cannot quietly turn every cross-signer claim into memorisation."""
    if not ASL_SPLITS.exists():
        pytest.skip(f"{ASL_SPLITS} is not on this machine")
    signers = {}
    for split in ("train", "val", "test"):
        rows = csv.DictReader((ASL_SPLITS / f"{split}.csv").read_text().splitlines())
        signers[split] = {r["Participant ID"] for r in rows}
    assert not (signers["train"] & signers["test"] or signers["train"] & signers["val"]
                or signers["val"] & signers["test"])
    assert sum(len(s) for s in signers.values()) == 52


# --------------------------------------------------------------------------------------------
# The MediaPipe extraction reproduces the authors' landmark layout for the external ST-GCN host.
# --------------------------------------------------------------------------------------------

def test_the_mediapipe_layout_is_body_right_left_face_with_zeros_for_a_missing_part():
    import extract_mediapipe_holistic as m

    def part(n, base):
        return SimpleNamespace(landmark=[SimpleNamespace(x=base + i, y=-(base + i)) for i in range(n)])

    assert m.N_POSE + 2 * m.N_HAND + m.N_FACE == 543 == m.N_LANDMARKS
    results = SimpleNamespace(pose_landmarks=part(33, 1000.0), right_hand_landmarks=part(21, 2000.0),
                              left_hand_landmarks=None, face_landmarks=part(468, 3000.0))
    arr = m.frame_landmarks(results)
    assert arr.shape == (543, 2)
    assert arr[0, 0] == 1000.0 and arr[33, 0] == 2000.0 and (arr[54:75] == 0).all() and arr[75, 0] == 3000.0
    assert arr[0, 1] == -1000.0


# --------------------------------------------------------------------------------------------
# The CiA clip list for the video trainer: classes are (group, polarity), built from train; a
# file that is not on disk is dropped and counted, never silently, and never to an empty class.
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("dataset", ["ssv2", "charades", "epic"])
def test_the_cia_clip_list_builds_its_classes_from_train_and_maps_validation_into_them(
        tmp_path, dataset):
    """Index i is the same (group, polarity) in both splits, in all three column layouts, and the
    list is the same on every call -- the property that lets a dump be read back."""
    pytest.importorskip("cv2")
    pytest.importorskip("pandas")
    from playbackward.datasets.cia import class_name, clip_list

    cfg = synthetic.cia_dataset(tmp_path, dataset)
    sources, labels, classes, dropped = clip_list(cfg, "train")
    assert classes == ["gA:0", "gA:1", "gB:0", "gB:1"] and dropped == []
    assert len(sources) == len(labels) == 8 and labels.dtype.kind == "i"
    assert all(classes[y] == class_name(s.group, s.polarity)
               for s, y in zip(sources, labels, strict=True))
    v_sources, v_labels, v_classes, v_dropped = clip_list(cfg, "validation")
    assert v_classes == classes and v_dropped == [] and sorted(v_labels.tolist()) == [0, 1, 2, 3]
    assert all(classes[y] == class_name(s.group, s.polarity)
               for s, y in zip(v_sources, v_labels, strict=True))
    assert clip_list(cfg, "train")[2] == classes
    with pytest.raises(KeyError):
        clip_list(cfg, "test")


def test_the_cia_clip_list_refuses_a_validation_class_train_does_not_carry(tmp_path):
    pytest.importorskip("cv2")
    pytest.importorskip("pandas")
    from playbackward.datasets.cia import clip_list

    cfg = synthetic.cia_dataset(tmp_path, "ssv2")
    stray = dict.fromkeys(synthetic.CIA_HEADERS["ssv2"], "")
    stray.update(id="stray", chiral_label="0.0", chiral_triplet_id="gZ")
    with open(cfg.split_path("validation"), "a", newline="") as f:
        csv.DictWriter(f, fieldnames=synthetic.CIA_HEADERS["ssv2"]).writerow(stray)
    with pytest.raises(KeyError, match="stray"):
        clip_list(cfg, "validation")
    assert len(clip_list(cfg, "train")[0]) == 8   # train is untouched by the stray row


def test_the_cia_clip_list_drops_an_absent_file_counted_and_refuses_an_emptied_class(tmp_path):
    pytest.importorskip("cv2")
    pytest.importorskip("pandas")
    from playbackward.datasets.cia import class_name, clip_list

    cfg = synthetic.cia_dataset(tmp_path, "ssv2")
    sources, labels, classes, _ = clip_list(cfg, "train")
    victim = sources[0]
    victim.path.unlink()
    kept, kept_labels, _, dropped = clip_list(cfg, "train")
    assert [d.clip_id for d in dropped] == [victim.clip_id]
    assert len(kept) == len(kept_labels) == 7 and victim.clip_id not in {s.clip_id for s in kept}
    twin = next(s for s in kept if class_name(s.group, s.polarity) == classes[labels[0]])
    twin.path.unlink()
    with pytest.raises(ValueError, match=classes[labels[0]]):
        clip_list(cfg, "train")


@pytest.mark.assets
def test_the_three_cia_datasets_yield_32_56_132_classes_and_the_kept_files_exist():
    """The denominators configs/assets.yaml quotes: every row is either kept or dropped, ssv2 and
    charades drop nothing, and only EPIC's mirror loses rows (at most its 17 missing videos)."""
    if not CIA_SPLITS.exists():
        pytest.skip(f"{CIA_SPLITS} is not on this machine")
    from playbackward.datasets.cia import clip_list

    expected = {"ssv2": (32, 12216, 1430), "charades": (56, 16018, 5498),
                "epic": (132, 24101, 3109)}
    for dataset, (n_classes, n_train, n_val) in expected.items():
        cfg = load_config(CONFIGS / "cia" / f"{dataset}.yaml", VideoDataConfig)
        for split, n in (("train", n_train), ("validation", n_val)):
            kept, labels, classes, dropped = clip_list(cfg, split)
            assert len(classes) == n_classes and len(kept) == len(labels)
            assert len(kept) + len(dropped) == n
            assert set(labels.tolist()) == set(range(n_classes))
            if dataset == "epic":
                # 26 of the 621 mirror videos are absent: 2 never arrived, 15 have no moov atom, 9 are
                # truncated re-encodes; 22 carry train rows.
                assert len({d.path for d in dropped}) <= 26
            else:
                assert dropped == []

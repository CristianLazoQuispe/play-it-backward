"""`playbackward.pose96` on synthetic whole-body arrays (NumPy only, no rtmlib, no data)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from playbackward import pose96

LAYOUT = Path(__file__).resolve().parents[1] / "data" / "layouts" / "points_96.csv"


def _coco_wholebody_names():
    body = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder",
            "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist"]
    fingers = ["hand_root"] + [f"{f}{i}" for f in ("thumb", "forefinger", "middle_finger",
                                                 "ring_finger", "pinky_finger") for i in range(1, 5)]
    names = {i: n for i, n in enumerate(body)}
    for i in range(68):
        names[23 + i] = f"face-{i}"
    for j, f in enumerate(fingers):
        names[91 + j] = f"left_{f}"
        names[112 + j] = f"right_{f}"
    return names


def test_index_map_matches_layout_names():
    rows = list(csv.DictReader(LAYOUT.open()))
    names = _coco_wholebody_names()
    assert len(pose96.INDEX_96) == 96 == len(rows)
    for slot, (idx, row) in enumerate(zip(pose96.INDEX_96, rows, strict=True)):
        if idx == -1:
            assert row["Key"] == "chest_middle_up" and slot == pose96.CHEST_SLOT
        else:
            assert names[idx] == row["Key"], (slot, idx, row["Key"])
    left = [i for i, r in enumerate(rows) if r["Section"] == "leftHand" or r["Key"] == "left_wrist"]
    right = [i for i, r in enumerate(rows) if r["Section"] == "rightHand" or r["Key"] == "right_wrist"]
    assert sorted(pose96.LEFT_HAND_96) == left and sorted(pose96.RIGHT_HAND_96) == right


def test_wholebody_to_96_normalises_and_builds_chest():
    rng = np.random.default_rng(0)
    t, w, h = 7, 640.0, 480.0
    kp = np.stack([rng.uniform(0, w, (t, 133)), rng.uniform(0, h, (t, 133))], axis=-1)
    out = pose96.wholebody_to_96(kp, w, h)
    assert out.shape == (t, 96, 2)
    for slot, idx in enumerate(pose96.INDEX_96):
        if idx >= 0:
            np.testing.assert_allclose(out[:, slot], kp[:, idx] / [w, h])
    np.testing.assert_allclose(out[:, pose96.CHEST_SLOT], (kp[:, 5] + kp[:, 6]) / 2 / [w, h])
    assert pose96.to_hdf5_layout(out).shape == (t, 2, 96)


def test_threshold_drops_hand_without_confident_chain():
    kp = np.ones((133, 2)) * 10
    sc = np.full(133, 5.0)
    sc[8] = 1.0  # right elbow unsure -> the whole right hand and the right wrist go
    out, s = pose96.threshold_wholebody(kp, sc)
    assert np.all(out[112:133] == 0) and np.all(out[10] == 0) and np.all(out[8] == 0)
    assert np.all(out[91:112] == 10) and s[91] == 1
    assert sc[8] == 1.0  # input untouched


def test_preprocess_filters_centres_and_flattens():
    rng = np.random.default_rng(1)
    t = 20
    seq = rng.uniform(0.3, 0.7, (t, 96, 2))
    seq[0] = 0.0                     # nothing detected -> dropped by the hand filter
    seq[5] = seq[4]                  # no motion -> dropped by the motion filter
    x, keep = pose96.preprocess(seq)
    assert x.dtype == np.float32 and x.shape[1] == 192
    assert 0 not in keep and 5 not in keep and len(keep) == len(x)
    np.testing.assert_allclose(x[0], (seq[keep[0]] - 0.5).reshape(-1), atol=1e-6)
    # interleaved: column 2k is x of point k, 2k+1 its y
    np.testing.assert_allclose(pose96.as_joints(x)[:, 3], seq[keep, 3] - 0.5, atol=1e-6)
    np.testing.assert_array_equal(pose96.reverse(x), x[::-1])


def test_missing_points_become_sentinel():
    seq = np.full((4, 96, 2), 0.5)
    seq += np.arange(4)[:, None, None] * 0.01
    seq[:, 70] = 0.0
    x, _ = pose96.preprocess(seq)
    assert np.allclose(pose96.as_joints(x)[:, 70], pose96.SENTINEL)

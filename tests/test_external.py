"""The external hosts (I3D and ST-GCN, the published ASL-Citizen checkpoints): their frame selection
is the authors' loader exactly, the four passes share frames and differ only in order, and the
padding follows the reordered sequence. Nothing is trained; the checkpoints are read with the test."""

from __future__ import annotations

import eval_external_checkpoint as m
import numpy as np
import pytest


def official_i3d_selection(total_frames: int, max_frames: int = 64) -> tuple[list[int], int]:
    """The authors' loop, transcribed independently of the module under test."""
    frameskip = 1
    if total_frames >= 96:
        frameskip = 2
    if total_frames >= 160:
        frameskip = 3
    if frameskip == 3:
        start = int(np.clip((total_frames - 192) // 2, 0, 160))
    elif frameskip == 2:
        start = int(np.clip((total_frames - 128) // 2, 0, 96))
    else:
        start = int(np.clip((total_frames - 64) // 2, 0, 64))
    idx = [start + o for o in range(0, min(max_frames * frameskip, total_frames - start))
           if o % frameskip == 0]
    return idx, frameskip


def official_stgcn_downsample(total: int, max_frames: int = 128) -> list[int]:
    """The ST-GCN loader's `downsample`, transcribed independently, applied to frame indices."""
    if total <= max_frames:
        return list(range(total))
    increment, curr_increment, curr_frame, out = max_frames / total, 0, 0, []
    for f in range(total):
        curr_increment += increment
        if curr_increment > curr_frame:
            curr_frame += 1
            out.append(f)
    return out[:max_frames]


@pytest.mark.parametrize("total", [1, 63, 64, 95, 96, 159, 160, 193, 1000])
def test_frame_selection_matches_the_authors_loaders(total):
    got_idx, got_skip = m.i3d_selection(total)
    want_idx, want_skip = official_i3d_selection(total)
    assert got_skip == want_skip and got_idx == want_idx[:64]
    assert len(got_idx) <= 64 and all(0 <= i < total for i in got_idx)
    assert m.stgcn_selection(total) == official_stgcn_downsample(total)


def test_the_four_orders_are_permutations_of_the_same_frames_and_the_padding_follows_them():
    o = m.orders(40, seed=m.clip_seed(3), block=4)
    assert set(o) == {"forward", "reversed", "shuffled", "block"}
    for k, perm in o.items():
        assert sorted(perm.tolist()) == list(range(40)), k
    assert o["reversed"].tolist() == list(range(39, -1, -1)) and o["forward"].tolist() == list(range(40))
    assert o["shuffled"].tolist() != o["forward"].tolist() != o["block"].tolist()
    assert all((row[1:] - row[:-1] == 1).all() for row in o["block"].reshape(10, 4))
    assert m.orders(30, seed=m.clip_seed(7), block=4)["shuffled"].tolist() == \
        m.orders(30, seed=m.clip_seed(7), block=4)["shuffled"].tolist()

    rev = np.arange(10)[::-1].copy()
    assert m.pad_order(rev, 16, pad_with_first=False).tolist() == rev.tolist() + [0] * 6
    assert m.pad_order(rev, 16, pad_with_first=True).tolist() == rev.tolist() + [9] * 6


def test_the_stgcn_input_is_the_authors_27_keypoints_normalised_by_the_shoulders():
    """Zeros padded AFTER the reordered sequence and the shoulder statistics computed over all 128
    frames, zeros included, as the authors' loader does."""
    assert len(m.STGCN_KEYPOINTS) == 27 == m.STGCN_GRAPH["num_nodes"]
    assert len(m.STGCN_GRAPH["inward_edges"]) == 26 and m.STGCN_KEYPOINTS[:7] == [0, 2, 5, 11, 12, 13, 14]
    rng = np.random.default_rng(0)
    t = 20
    sel = rng.random((t, 543, 2))
    sel[:, 11, :] = [0.4, 0.5]                # left shoulder
    sel[:, 12, :] = [0.6, 0.5]                # right shoulder, distance 0.2 every frame
    fwd = m.stgcn_input(sel, np.arange(t), 128)
    rev = m.stgcn_input(sel, np.arange(t)[::-1].copy(), 128)
    assert fwd.shape == (2, 128, 27)
    assert np.allclose(fwd[:, t:, :], fwd[:, t:, :][:, :1, :])
    assert np.allclose(rev[:, :t, :], fwd[:, :t, :][:, ::-1, :]) and np.allclose(rev[:, t:, :], fwd[:, t:, :])
    center = np.array([0.5, 0.5]) * t / 128
    assert np.allclose(fwd[:, 0, 3], (np.array([0.4, 0.5]) - center) / (0.2 * t / 128))


def test_the_host_table_names_the_published_number_and_its_split():
    for name, spec in m.HOSTS.items():
        assert 0.0 < spec["published_top1"] < 1.0 and spec["published_split"] in ("Val", "Test"), name
        assert {"arm", "model", "frames", "size", "batch", "block", "checkpoint", "code"} <= set(spec)





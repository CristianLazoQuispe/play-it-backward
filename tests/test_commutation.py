"""F(R(P)) == R(F(P)): the reverse view holds the positive's frames and nothing else (the border cue).

The reverse view is built from the OUTPUT of preprocessing, so a step that treats the start of a
clip differently from its end writes a first/last-frame artifact into the negative, and the encoder
can then separate the positive from the reverse without representing order at all. It would look
like success until the no-borders ablation ran.

Two inverted counter-examples live here and neither is to be "fixed": the pose motion filter of the
vendored pipeline, which does not commute and is safe only because it runs before reversal; and the
reference RGB frame sampler, which truncates its linspace and would hand a re-decoded reverse view a
different set of frames. Around them: the operators R and S themselves, on a clip and on a padded
batch, the block shuffle of the M25 control, and the occlusion windows of the border probe.
"""

from __future__ import annotations

import numpy as np
import pytest
import synthetic  # tests/synthetic.py, a fixture module

torch = pytest.importorskip("torch")


from probe_occlusion import BORDER, apply_window, keep_mask, source_index  # noqa: E402

from playbackward.preprocessing import frames, reversal  # noqa: E402
from playbackward.preprocessing.reversal_torch import reverse_padded_batch  # noqa: E402
from playbackward.preprocessing.shuffle import (  # noqa: E402
    block_shuffle_permutation,
    normalized_kendall_tau_to_identity,
    shuffle_permutation,
)
from playbackward.preprocessing.shuffle_torch import shuffle_padded_batch  # noqa: E402

SEED = 379


# --------------------------------------------------------------------------------------------
# The pose path: the live filters and augmentations must not mark an end of the clip.
# --------------------------------------------------------------------------------------------

def test_the_motion_filter_the_pose_trainer_actually_runs_does_not_commute():
    """The counter-example, imported from the code the trainer runs rather than reproduced.

    `train_slr.py`'s RECIPE sets `use_filter_mov=1`, so `FilteringPose` runs on every pose clip.
    It does not commute, and that is SAFE: it runs BEFORE reversal, so both views see the identical
    filtered clip. If someone moves the filter after reversal, this fails on the real code.
    """
    from playbackward.slr.filtering import FilteringPose

    P = synthetic.static(T=12, V=3, C=2)
    P[6:] += 0.3                                          # one burst of motion in the middle
    flt = FilteringPose()
    forward = flt.filter_frames_by_motion(torch.tensor(P), motion_threshold=0.01)[0].numpy()
    reversed_first = flt.filter_frames_by_motion(
        torch.tensor(np.ascontiguousarray(P[::-1])), motion_threshold=0.01)[0].numpy()
    assert not np.array_equal(reversed_first, forward[::-1]), (
        "the live filter started commuting — if it was fixed, document it and "
        "move it out of the 'runs before reversal, therefore safe' argument"
    )


def test_no_temporal_augmentation_leaves_a_constant_run_at_one_border():
    """The failure that was live for months: an augmentation that pads a clip's FRONT with copies
    of frame 0 leaves the reversal negative separable by "which end holds the flat run"."""
    import random

    from playbackward.slr.augmentations.dispatcher import Augmentation
    from playbackward.slr.augmentations.temporal import AugmentationTemporal

    def registry(border_augs):
        a = Augmentation.__new__(Augmentation)
        a.aug_temporal, a.device = AugmentationTemporal(), "cpu"
        temporal = [a._repeat_frames]
        if border_augs:
            temporal += [a._repeat_first_frame, a._repeat_last_frame]
        temporal += [a._scale_up, a._scale_down, a._shift_forward, a._shift_backward,
                     a._cut_frames, a._select_ordered, a._start_frames]
        return dict(enumerate(temporal))

    def one_sided_run_rate(border_augs, trials=1500):
        reg = registry(border_augs)
        rng, hits = random.Random(379), 0
        np.random.seed(379)
        for _ in range(trials):
            clip = torch.arange(60, dtype=torch.float32).view(60, 1, 1).repeat(1, 5, 2)
            if rng.random() > 0.5:
                for i in rng.sample(range(len(reg)), 3):
                    clip = reg[i](clip)
            x = clip[:, 0, 0].numpy()
            if len(x) < 10:
                continue
            k = max(3, len(x) // 5)
            head = int((np.diff(x[:k]) == 0).sum())
            tail = int((np.diff(x[-k:]) == 0).sum())
            if max(head, tail) >= 3 and min(head, tail) == 0:
                hits += 1
        return hits / trials

    # The vendored set carries it; the default set must not.
    assert one_sided_run_rate(True) > 0.05, "the counter-example stopped reproducing"
    assert one_sided_run_rate(False) < 0.01
    names = {f.__name__ for f in registry(False).values()}
    assert "_repeat_first_frame" not in names and "_repeat_last_frame" not in names


def test_the_live_pose_filters_do_not_favour_one_border():
    """A filter may reorder or drop frames; it may not mark an end. Measured on random walks, which
    are their own reverse in distribution, so a head faster than the tail on far more (or far fewer)
    than half of them is a border cue written into the negative."""
    from playbackward.slr.filtering import FilteringPose

    flt = FilteringPose()
    rng = np.random.default_rng(379)
    head_faster, trials = 0, 200
    for _ in range(trials):
        walk = np.cumsum(rng.normal(scale=0.05, size=(60, 8, 2)), axis=0) + 0.5
        kept = flt.filter_frames_by_motion(torch.tensor(walk), motion_threshold=0.01)[0].numpy()
        if len(kept) < 10:
            continue
        k = max(3, len(kept) // 10)
        speed = np.linalg.norm(np.diff(kept, axis=0), axis=-1).mean(axis=1)
        head_faster += int(speed[:k].mean() > speed[-k:].mean())
        x = kept[:, 0, 0]
        runs = [int((np.diff(x[:k]) == 0).sum()), int((np.diff(x[-k:]) == 0).sum())]
        assert not (max(runs) >= 3 and min(runs) == 0), (
            f"the live filter left a constant run at exactly one border: head {runs[0]}, tail "
            f"{runs[1]}")
    rate = head_faster / trials
    assert 0.3 < rate < 0.7, f"a faster head than tail on {rate:.0%} of symmetric clips"


# --------------------------------------------------------------------------------------------
# The RGB path: frame selection is the one step that looks at the clip as a whole.
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("num_frames", [2, 16, 17, 30, 45, 129])
@pytest.mark.parametrize("count", [8, 16, 32])
def test_frame_sampler_mirrors_onto_itself(num_frames, count):
    """Sampling the reversed clip must pick the same frames as reversing the sampled clip."""
    indices = frames.linspace_indices(num_frames, count)
    assert np.array_equal(np.sort(indices), np.sort(num_frames - 1 - indices))
    assert indices.min() == 0 and indices.max() == num_frames - 1
    assert np.all(np.diff(indices) >= 0)


def test_the_reference_sampler_does_not_commute_and_must_not_be_fixed():
    """LiFT (`bpiyush/LiFT @ 1d28901`) samples with `np.linspace(0, T-1, n).astype(int)`, and the
    truncation biases every index towards the start. A reversed view built by re-decoding would
    hold a different set of frames. The reproduction check uses their sampler verbatim, so a
    version that quietly started commuting would stop matching their published numbers."""
    disagreeing = [T for T in range(16, 400)
                   if not np.array_equal(np.sort(frames.linspace_indices(T, 16)),
                                         np.sort((T - 1) - frames.reference_indices(T, 16)))]
    assert len(disagreeing) > 300, f"expected wide disagreement; got {len(disagreeing)}"
    assert 30 in disagreeing, "T=30 is the worked example in the module docstring"


def test_reversing_the_sampled_sequence_keeps_every_frame():
    """The reverse view is built from the cached feature sequence, so the positive and its reverse
    hold literally the same vectors in the opposite order, whatever the sampler did upstream."""
    cached = synthetic.linear(T=32, V=1, C=384, speed=0.01)
    window = cached[frames.linspace_indices(32, 16)]
    assert reversal.same_frame_multiset(window, reversal.reverse_time(window))


# --------------------------------------------------------------------------------------------
# R itself: an involution over the same frames, and the confidence array travels with the pose.
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("T", [2, 5, 17])
def test_r_is_an_involution_over_the_same_frames(T):
    rng = np.random.default_rng(T)
    P = rng.normal(size=(T, 7, 3))
    R = reversal.reverse_time(P)
    assert np.array_equal(reversal.reverse_time(R), P)
    assert np.array_equal(R[0], P[-1]) and reversal.same_frame_multiset(P, R)
    assert R.flags["C_CONTIGUOUS"], "a negative-stride view leaks into HDF5 writes and torch"


def test_the_same_frames_guard_rejects_a_changed_frame_and_a_scrambled_one():
    """The guard must fail when the content changes, not only when the order does."""
    P = synthetic.linear(T=12, V=4, C=2, speed=0.1)
    other = P.copy()
    other[3, 0, 0] += 1.0
    assert not reversal.same_frame_multiset(P, other)
    scrambled = P.copy()
    scrambled[0, 0, 0], scrambled[1, 0, 0] = P[1, 0, 0], P[0, 0, 0]
    assert not reversal.same_frame_multiset(P, scrambled)


def test_confidence_travels_with_the_pose():
    """Un-reversed W pairs frame t's coordinates with frame T-1-t's validity."""
    P = synthetic.linear(T=9, V=5, C=2, speed=0.1)
    P, W = synthetic.with_missing(P, joint=1, frames=slice(0, 3))
    P_rev, W_rev = reversal.reverse_view(P, W)
    assert np.array_equal(W_rev, W[::-1])
    assert W_rev[-3:, 1].sum() == 0 and W_rev[:-3, 1].min() == 1
    assert np.array_equal(np.all(P_rev == 0, axis=2)[:, 1], W_rev[:, 1] == 0)


# --------------------------------------------------------------------------------------------
# R and S on a right-padded batch. The failures here do not raise; they misalign.
# --------------------------------------------------------------------------------------------

def padded_batch():
    """Two sequences of length 5 and 3 in a [2, 5, 1] batch, right-padded with zeros."""
    x = torch.tensor([[[1.0], [2.0], [3.0], [4.0], [5.0]],
                      [[10.0], [20.0], [30.0], [0.0], [0.0]]])
    mask = torch.tensor([[False, False, False, False, False],
                         [False, False, False, True, True]])
    return x, mask


def test_reversal_of_a_padded_batch_reverses_the_valid_prefix_only():
    """A plain flip moves the padding to the front, which is the whole reason the function exists."""
    x, mask = padded_batch()
    out = reverse_padded_batch(x, mask)
    assert out[0, :, 0].tolist() == [5.0, 4.0, 3.0, 2.0, 1.0]
    assert out[1, :, 0].tolist() == [30.0, 20.0, 10.0, 0.0, 0.0]
    assert torch.flip(x, dims=[1])[1, :, 0].tolist() == [0.0, 0.0, 30.0, 20.0, 10.0]
    assert torch.equal(reverse_padded_batch(out, mask), x)


def test_shuffle_of_a_padded_batch_permutes_the_valid_prefix_among_itself():
    """A plain randperm scatters padding into the clip; the seeded draw is repeatable."""
    x, mask = padded_batch()
    out = shuffle_padded_batch(x, mask, seed=SEED)
    assert out[1, 3:, 0].tolist() == [0.0, 0.0]
    assert sorted(out[1, :3, 0].tolist()) == [10.0, 20.0, 30.0]
    assert sorted(out[0, :, 0].tolist()) == [1.0, 2.0, 3.0, 4.0, 5.0]
    torch.manual_seed(1)
    assert 0.0 in x[:, torch.randperm(5), :][1, :3, 0].tolist()
    assert torch.equal(out, shuffle_padded_batch(x, mask, seed=SEED))
    assert not torch.equal(out, shuffle_padded_batch(x, mask, seed=SEED + 1))


def test_the_shuffle_never_touches_the_global_rng():
    """`augment.py` draws from the global stream. If S drew from it too, adding a shuffled view
    would shift every later augmentation and B4s would stop reproducing at its own seed."""
    x, mask = padded_batch()
    torch.manual_seed(SEED)
    expected = torch.rand(4)
    torch.manual_seed(SEED)
    shuffle_padded_batch(x, mask, seed=SEED)
    shuffle_padded_batch(x, mask, seed=SEED + 1)
    assert torch.equal(torch.rand(4), expected)
    with pytest.raises(ValueError, match="exactly one"):
        shuffle_padded_batch(x, mask)


# --------------------------------------------------------------------------------------------
# S is the control that separates "reads direction" from "reads order at all".
# --------------------------------------------------------------------------------------------

def test_s_is_seeded_and_does_not_commute_with_r():
    P = np.arange(16 * 4 * 3, dtype=np.float64).reshape(16, 4, 3)
    perm = shuffle_permutation(16, SEED)
    assert np.array_equal(perm, shuffle_permutation(16, SEED))
    assert not np.array_equal(perm, shuffle_permutation(16, SEED + 1))
    assert reversal.same_frame_multiset(P, P[perm]) and not np.array_equal(P, P[perm])
    assert not np.array_equal(reversal.reverse_time(P)[perm], reversal.reverse_time(P[perm]))


def test_kendall_tau_to_identity_reads_the_disorder():
    """0 for the identity, 1 for the reversal, near a half for a uniform draw: the sanity bound on
    the reported CTRL_shuffle number."""
    assert normalized_kendall_tau_to_identity(np.arange(10)) == 0.0
    assert normalized_kendall_tau_to_identity(np.arange(10)[::-1]) == 1.0
    taus = [normalized_kendall_tau_to_identity(shuffle_permutation(64, s)) for s in range(50)]
    assert 0.35 < float(np.mean(taus)) < 0.65


# --------------------------------------------------------------------------------------------
# The block shuffle of M25 / B13: order destroyed, local continuity kept, identity ruled out.
# --------------------------------------------------------------------------------------------

LENGTHS = (32, 50)      # the 50-frame pose crop and the 32-frame video sampler
BLOCK = 4


def local_jump(P):
    return float(np.linalg.norm(np.diff(P, axis=0), axis=-1).mean())


@pytest.mark.parametrize("length", LENGTHS)
def test_the_block_shuffle_destroys_order_and_keeps_local_continuity(length):
    """Kendall distance near the uniform shuffle's; adjacent-frame displacement well below it, where
    the REVERSAL runs at exactly 1.0x because reversing preserves every adjacent distance."""
    block = np.mean([normalized_kendall_tau_to_identity(block_shuffle_permutation(length, BLOCK, s))
                     for s in range(200)])
    uniform = np.mean([normalized_kendall_tau_to_identity(shuffle_permutation(length, s))
                       for s in range(200)])
    assert block > 0.40 and block > 0.85 * uniform, (block, uniform)

    P = synthetic.ballistic(T=length, V=8, speed=0.05, peak=0.45)
    fwd = local_jump(P)
    blk = np.mean([local_jump(P[block_shuffle_permutation(length, BLOCK, s)]) for s in range(40)])
    uni = np.mean([local_jump(P[shuffle_permutation(length, s)]) for s in range(40)])
    assert local_jump(P[::-1]) == pytest.approx(fwd)
    assert blk < 0.75 * uni, f"block {blk / fwd:.2f}x vs uniform {uni / fwd:.2f}x of forward"


@pytest.mark.parametrize("length", LENGTHS)
def test_the_block_negative_is_never_the_positive(length):
    """The reason the default is 4 and not 8: at T = 32 a block of 8 leaves four blocks, and one
    draw in 24 is the identity."""
    for s in range(500):
        p = block_shuffle_permutation(length, BLOCK, s)
        assert sorted(p.tolist()) == list(range(length))
        assert not (p == np.arange(length)).all(), f"draw {s} at T={length} was the identity"
    for short in (1, 4, 7):
        assert (block_shuffle_permutation(short, BLOCK, 0) == np.arange(short)).all()


# --------------------------------------------------------------------------------------------
# The occlusion windows of the border probe partition the VALID frames the way the paper says.
# --------------------------------------------------------------------------------------------

OCC_LENGTHS = np.array([7, 20, 33, 50, 1, 3])
T = 50


def valid():
    return np.arange(T)[None, :] < OCC_LENGTHS[:, None]


def test_inner_and_borders_partition_the_valid_frames():
    inner, borders = keep_mask(OCC_LENGTHS, T, "inner"), keep_mask(OCC_LENGTHS, T, "borders")
    long_enough = OCC_LENGTHS >= 7      # below that the 15% border rounds to nothing on one side
    assert np.array_equal((inner | borders)[long_enough], valid()[long_enough])
    assert not (inner & borders)[long_enough].any()
    for r, L in enumerate(OCC_LENGTHS):
        if L >= 7:
            lo, hi = int(np.floor(BORDER * L)), int(np.ceil((1 - BORDER) * L))
            assert inner[r].sum() == hi - lo
    for w in ("full", "inner", "borders", "first:10", "decile:1", "decile:10"):
        keep = keep_mask(OCC_LENGTHS, T, w)
        assert not (keep & ~valid()).any() and keep.any(axis=1).all()


def test_deciles_cover_every_valid_frame_exactly_once():
    hidden = np.zeros((len(OCC_LENGTHS), T), dtype=int)
    for i in range(1, 11):
        hidden += valid() & ~keep_mask(OCC_LENGTHS, T, f"decile:{i}")
    assert np.array_equal(hidden[OCC_LENGTHS >= 10], valid()[OCC_LENGTHS >= 10].astype(int))


def test_source_index_is_identity_on_kept_frames_and_nearest_elsewhere():
    keep = np.zeros((1, 10), dtype=bool)
    keep[0, [2, 7]] = True
    src = source_index(keep)[0]
    assert src[2] == 2 and src[7] == 7
    assert list(src[:2]) == [2, 2] and list(src[3:5]) == [2, 2]
    assert src[5] == 7 and list(src[8:]) == [7, 7]


def test_full_window_is_the_identity_and_padding_is_never_touched():
    """The GCN hosts read padding slots as input, so `full` must return the batch bit for bit and
    no window may write into a padded position."""
    x = torch.randn(3, 12, 4)
    mask = torch.zeros(3, 12, dtype=torch.bool)
    mask[0, 9:] = True
    mask[1, 5:] = True
    x[mask] = 0.0
    assert torch.equal(apply_window(x, mask, "full"), x)
    for w in ("inner", "borders", "first:20", "decile:3"):
        assert torch.equal(apply_window(x, mask, w)[mask], x[mask])

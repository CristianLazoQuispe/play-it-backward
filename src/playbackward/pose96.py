"""The 96-keypoint pose representation every pose model of the paper reads, from a whole-body estimate.

The paper's pose is the 2D whole-body pose released with the authors' WholeBodyPose framework
(Lazo Quispe et al., ICMV 2025): RTMPose/RTMW whole-body through rtmlib, cut to 96 points. This module
reproduces it (99.93% agreement on the detected points of a test clip). Three stages, each a port of
the WholeBodyPose pipeline that produced the paper's HDF5 files:

1. `threshold_wholebody` -- the score filtering of the extractor (RTMPose/RTMW through rtmlib,
   `Wholebody(mode='performance')`, onnxruntime, `kpt_thr=2.5`, `filter_noise=True`): a hand whose
   wrist chain (shoulder, elbow, wrist, hand root) is not fully confident is dropped as a whole, and
   every keypoint below the threshold is written as (0, 0).
2. `wholebody_to_96` -- the 133-point COCO-WholeBody -> 96-point selection of the dataset builder
   (`create_datasets.py` of the original SignLanguageRecognition code): 11 body points, 2 x 21 hand
   points, a synthetic `chest_middle_up` (mean of the shoulders), and 42 face points (lips, eyes,
   eyebrows), divided by the frame width / height so detected points lie in [0, 1]. The order is
   `data/layouts/points_96.csv`. This is the array stored in the HDF5 files, as `[T, 2, 96]`.
3. `preprocess` -- what the training dataloader does to a clip before the model reads it
   (`playbackward.slr.dataset` / `playbackward.slr.filtering` / `playbackward.slr.dataloader`):
   drop frames without a visible hand (0.25), frames with >= 75% missing points, frames without
   motion (0.0005); centre by -0.5 (so a missing point becomes (-0.5, -0.5)); flatten to `[T, 192]`
   interleaved (x0, y0, x1, y1, ...); keep at most 300 frames.

NumPy only: the pose estimator (rtmlib, onnxruntime, OpenCV) is imported inside `estimate_video`,
so `import playbackward.pose96` costs nothing.
"""

from __future__ import annotations

import numpy as np

# --- 1. Extractor score filtering (wholebodypose RTMPoseModel, filter_noise + thresholding) -------

KPT_THR = 2.5
# rtmlib's SimCC scores are NOT on one scale across modes: the 384x288 RTMW-x of 'performance' emits
# scores around 6-8 for confident points, the 256x192 models of 'balanced' / 'lightweight' around 1.
# 2.5 is the paper's threshold (performance). The two others were calibrated here to the threshold
# that best reproduces performance@2.5's detected/undetected mask over the 96 points (6 ASL-Citizen
# test clips, 2026-11-14: agreement 0.941 balanced@0.5, 0.945 lightweight@0.4). A deviation, used
# only for the CPU demo; the paper's data is performance@2.5.
KPT_THR_BY_MODE = {"performance": 2.5, "balanced": 0.5, "lightweight": 0.4}
_FOOT_LEFT = ([11, 13, 15], range(17, 20), [15])
_FOOT_RIGHT = ([12, 14, 16], range(20, 23), [16])
_HAND_RIGHT = ([6, 8, 10, 112], range(112, 133), [10])
_HAND_LEFT = ([5, 7, 9, 91], range(91, 112), [9])


def threshold_wholebody(keypoints, scores, kpt_thr: float = KPT_THR, filter_noise: bool = True):
    """`([133, 2], [133]) -> ([133, 2], [133])` for ONE person in ONE frame, as the extractor did.

    `filter_noise`: if any id of a limb chain scores <= `kpt_thr`, the scores of the whole limb
    (and of its anchor) are zeroed. Then every keypoint scoring < `kpt_thr` is set to (0, 0) and
    scores become 0/1. Inputs are copied, never modified.
    """
    kp = np.array(keypoints, dtype=np.float64, copy=True)
    sc = np.array(scores, dtype=np.float64, copy=True)
    if filter_noise:
        for ids, body, remove in (_FOOT_LEFT, _FOOT_RIGHT, _HAND_RIGHT, _HAND_LEFT):
            if int(np.sum(sc[ids] > kpt_thr)) != len(ids):
                sc[list(body)] = 0
                sc[remove] = 0
    low = sc < kpt_thr
    kp[low] = 0
    sc[low] = 0
    sc[~low] = 1
    return kp, sc


# --- 2. 133 -> 96 selection (create_datasets.py @ b626bf3) -----------------------------------------

_BODY_HANDS_53 = list(range(0, 11)) + list(range(91, 133))
_FACE_42 = (list(range(71, 91))            # lips: face-48 .. face-67
            + [65, 66, 68, 70, 67, 69]      # left eye:  face-42 43 45 47 44 46
            + [59, 61, 62, 63, 60, 64]      # right eye: face-36 38 39 40 37 41
            + list(range(45, 50))           # left eyebrow:  face-22 .. 26
            + list(range(40, 45)))          # right eyebrow: face-17 .. 21
SELECTED_95 = _BODY_HANDS_53 + _FACE_42
"""COCO-WholeBody indices of the 95 measured points, in the order the builder concatenated them."""

LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6   # positions inside SELECTED_95 (body indices are unchanged)
CHEST_SLOT = 53                         # where `chest_middle_up` ends up in the 96-point layout

# The 96-point layout as COCO-WholeBody indices; -1 marks the synthetic chest point.
# Equivalent to: SELECTED_95 + [chest], then swap positions 53 and 95 (what the builder does).
INDEX_96 = SELECTED_95[:53] + [-1] + SELECTED_95[54:] + [SELECTED_95[53]]

LEFT_HAND_96 = [9] + list(range(11, 32))    # pose_left_wrist + leftHand block (dataset.py)
RIGHT_HAND_96 = [10] + list(range(32, 53))  # pose_right_wrist + rightHand block


def wholebody_to_96(keypoints, width: float, height: float):
    """`[T, >=133, 2]` pixel coordinates -> `[T, 96, 2]` in frame units (undetected = (0, 0)).

    Exactly the builder's arithmetic: select, divide x by width and y by height, append the mean
    of the two shoulders, swap that point into slot 53.
    """
    kp = np.asarray(keypoints, dtype=np.float64)
    if kp.ndim != 3 or kp.shape[1] < 133 or kp.shape[2] != 2:
        raise ValueError(f"expected [T, 133, 2] whole-body keypoints; got {kp.shape}")
    sel = kp[:, SELECTED_95, :].copy()
    sel[:, :, 0] /= float(width)
    sel[:, :, 1] /= float(height)
    chest = (sel[:, LEFT_SHOULDER, :] + sel[:, RIGHT_SHOULDER, :]) / 2
    out = np.concatenate([sel, chest[:, None, :]], axis=1)
    aux = out[:, -1].copy()
    out[:, -1] = out[:, CHEST_SLOT]
    out[:, CHEST_SLOT] = aux
    return out


def to_hdf5_layout(points96):
    """`[T, 96, 2] -> [T, 2, 96]`, the `data` array of one HDF5 group."""
    return np.transpose(np.asarray(points96), (0, 2, 1))


# --- 3. Dataloader preprocessing (filters + centring + flatten) -----------------------------------

HAND_THRESHOLD = 0.25
ZERO_THRESHOLD = 0.75
MOTION_THRESHOLD = 0.0005
MAX_FRAMES = 300
SENTINEL = -0.5


def _keep_two(seq, mask):
    if int(mask.sum()) < 2:
        mask = np.zeros(len(seq), dtype=bool)
        mask[:2] = True
    return mask


def filter_visible_hands(seq, threshold: float = HAND_THRESHOLD):
    """Keep frames where either hand block (with its wrist) has mean |coord| > threshold."""
    left = np.abs(seq[:, LEFT_HAND_96]).mean(axis=(1, 2)) > threshold
    right = np.abs(seq[:, RIGHT_HAND_96]).mean(axis=(1, 2)) > threshold
    mask = _keep_two(seq, left | right)
    return seq[mask], mask


def filter_invalid_frames(seq, threshold: float = ZERO_THRESHOLD):
    """Keep frames whose fraction of (<=0, <=0) points is below `threshold`."""
    zero_ratio = np.all(seq <= 0, axis=-1).mean(axis=1)
    mask = zero_ratio < threshold
    if not mask.any():
        mask = np.zeros(len(seq), dtype=bool)
        mask[:2] = True
    return seq[mask], mask


def filter_motion(seq, threshold: float = MOTION_THRESHOLD):
    """Keep frames whose mean per-point displacement from the previous frame exceeds `threshold`."""
    t = seq.shape[0]
    if t < 2:
        return seq, np.ones(t, dtype=bool)
    motion = np.linalg.norm(seq[1:] - seq[:-1], axis=-1).mean(axis=1)
    mask = np.zeros(t, dtype=bool)
    mask[1:] = motion > threshold
    mask = _keep_two(seq, mask)
    return seq[mask], mask


def preprocess(points96, max_frames: int = MAX_FRAMES):
    """`[T, 96, 2]` (frame units, missing = 0) -> `(x [T', 192] float32, kept_frame_indices [T'])`.

    The same steps, thresholds and order as the evaluation loader of the paper's pose models.
    """
    seq = np.asarray(points96, dtype=np.float64)
    if seq.ndim != 3 or seq.shape[1:] != (96, 2):
        raise ValueError(f"expected [T, 96, 2]; got {seq.shape}")
    if seq.shape[0] == 0:
        raise ValueError("empty clip")
    keep = np.arange(seq.shape[0])
    for step in (filter_visible_hands, filter_invalid_frames, filter_motion):
        seq, mask = step(seq)
        keep = keep[mask]
    seq = seq - 0.5
    x = seq.reshape(seq.shape[0], 192)[:max_frames].astype(np.float32)
    return x, keep[:max_frames]


def reverse(x):
    """Time reversal of one unpadded clip `[T, ...]` (the operator R of the paper)."""
    return np.ascontiguousarray(np.asarray(x)[::-1])


def as_joints(x):
    """`[T, 192] -> [T, 96, 2]`."""
    return np.asarray(x).reshape(len(x), 96, 2)


# --- Video -> whole-body keypoints (the only part that needs rtmlib / OpenCV) ----------------------

def estimate_video(path, mode: str = "performance", device: str = "cpu", backend: str = "onnxruntime",
                   kpt_thr: float | None = None, max_frames: int | None = None, model=None):
    """Run rtmlib Wholebody on every frame. `-> (points96 [T, 96, 2], meta dict)`.

    `mode='performance'` is what produced the paper's data. The first detected person is used, as in
    the original extractor; a frame with no person contributes all-zero keypoints.
    Pass a prebuilt `rtmlib.Wholebody` as `model` to avoid reloading the ONNX sessions (then `mode`
    must still name its mode, since it selects the score threshold). `kpt_thr=None` takes
    `KPT_THR_BY_MODE[mode]`.
    """
    import cv2

    if kpt_thr is None:
        kpt_thr = KPT_THR_BY_MODE[mode]

    if model is None:
        from rtmlib import Wholebody
        model = Wholebody(mode=mode, backend=backend, device=device, to_openpose=False)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video {path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        height, width = frame.shape[:2]  # decoded size (honours rotation metadata)
        # The original passed an RGB frame to rtmlib (whose models expect BGR); kept for fidelity.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        kps, scs = model(rgb)
        kps, scs = np.asarray(kps), np.asarray(scs)
        if kps.ndim == 3 and kps.shape[0] > 0:
            kp, _ = threshold_wholebody(kps[0, :133], scs[0, :133], kpt_thr=kpt_thr)
        else:
            kp = np.zeros((133, 2))
        frames.append(kp)
        if max_frames is not None and len(frames) >= max_frames:
            break
    cap.release()
    if not frames:
        raise ValueError(f"no frames decoded from {path}")
    raw = np.stack(frames)
    meta = {"width": width, "height": height, "fps": fps, "n_frames": len(frames), "mode": mode,
            "kpt_thr": kpt_thr}
    return wholebody_to_96(raw, width, height), meta

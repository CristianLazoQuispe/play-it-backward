"""Synthetic fixtures for the tests: trajectories whose direction is known by construction, and toy
CiA corpora. Test-only; nothing under `src/` imports this file.

Real clips have no ground truth about how directional they are, so the losses and the readers are
asserted on constructed motions: static, one-directional, symmetric out-and-back, jitter, and strong
motion seen with low confidence.

`ballistic` and `oscillation` were added later, and they are the two that matter most. The original
four all happen to be cases where "runs differently backwards" and "has a direction" coincide, so a
statistic can satisfy the whole 8.7 table while being inert — or inverted — on real motion. These two
separate the properties:

  * `ballistic` — a dead-straight, monotone, never-reversing stroke whose *speed profile* is
    asymmetric, which is what every real human movement looks like. Unambiguously directional.
  * `oscillation` — a sign performed two or three times, the canonical cyclic action whose reverse
    is not a valid negative.

Every generator takes a seed and uses `default_rng`, so a failing test reproduces exactly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def static(T: int = 32, V: int = 5, C: int = 2, value: float = 0.5) -> np.ndarray:
    """A clip that does not move. Its reverse is itself."""
    return np.full((T, V, C), value, dtype=np.float64)


def linear(T: int = 32, V: int = 5, C: int = 2, speed: float = 0.1,
           direction: np.ndarray | None = None, offset: float = 0.5) -> np.ndarray:
    """Constant motion in one direction. Maximally unlike its reverse: g_asym ~ 1.

    `offset` keeps the trajectory away from the origin. Without it the first frame would sit exactly
    at (0, 0), which is the estimator's *undetected* sentinel — the fixture would then look like a
    clip with a missing joint and quietly break any test about validity masks.
    """
    d = np.ones(C) if direction is None else np.asarray(direction, dtype=np.float64)
    d = d / (np.linalg.norm(d) + 1e-12)
    t = np.arange(T, dtype=np.float64)[:, None, None]
    return offset + t * speed * d[None, None, :] * np.ones((1, V, 1))


def out_and_back(T: int = 32, V: int = 5, C: int = 2, speed: float = 0.1,
                 direction: np.ndarray | None = None, offset: float = 0.5) -> np.ndarray:
    """Out then back along the same path — an exact palindrome. Moves a lot, yet g_asym ~ 0.

    The case that makes the gate necessary: energy alone would call this a fine hard negative, and
    it is not one, because its reverse traces the same motion. Built as a triangle wave, so
    `reverse_time(out_and_back(...))` equals the input frame for frame rather than approximately.
    """
    d = np.ones(C) if direction is None else np.asarray(direction, dtype=np.float64)
    d = d / (np.linalg.norm(d) + 1e-12)
    t = np.arange(T)
    ramp = np.minimum(t, (T - 1) - t).astype(np.float64)[:, None, None]
    return offset + ramp * speed * d[None, None, :] * np.ones((1, V, 1))


def ballistic(T: int = 32, V: int = 5, C: int = 2, speed: float = 0.1, peak: float = 0.3,
              direction: np.ndarray | None = None, offset: float = 0.5) -> np.ndarray:
    """A straight stroke with an ASYMMETRIC speed profile: fast early, decelerating.

    Geometrically identical to `linear` — one direction, never reversing — but the velocity peaks at
    `peak * T` instead of being constant. This is what a real reach or a real sign stroke looks like,
    and any gate worth having must score it HIGH: its reverse is a different movement.

    It is the fixture that exposed what the falsified gate's `asymmetry` statistic measured. That statistic
    reduces to (1 + rho)/2 with rho = sum_t <Delta_t, Delta_{T-t}> / sum_t ||Delta_t||^2, so it asks
    whether the *velocity sequence is a palindrome*, not whether the motion has a direction. Make the
    speed profile asymmetric and rho collapses to ~0 — the statistic lands at its null, 0.5, on a
    perfectly directional stroke.
    """
    d = np.ones(C) if direction is None else np.asarray(direction, dtype=np.float64)
    d = d / (np.linalg.norm(d) + 1e-12)
    t = np.arange(T, dtype=np.float64)
    # Gamma-shaped speed: rises to `peak * T`, then decays. Always positive, so the path never turns.
    tau = max(peak * T, 1.0)
    v = (t / tau) * np.exp(-t / tau)
    v = v / (v.sum() + 1e-12) * (speed * T)
    pos = np.cumsum(v)[:, None, None]
    return offset + pos * d[None, None, :] * np.ones((1, V, 1))


def oscillation(T: int = 32, V: int = 5, C: int = 2, amplitude: float = 0.5, cycles: int = 2,
                direction: np.ndarray | None = None, offset: float = 0.5) -> np.ndarray:
    """A sign performed `cycles` times — periodic motion with no single direction.

    Cyclic clips are why a negative-validity gate exists: their reverse is a valid
    rendering, so it is a FALSE negative and must be weighted down. CORRECTED: this
    docstring used to justify the size of that stratum with "~45% of the lexicon is
    `RepeatedMovement = 1`". RepeatedMovement counts REPETITION, not
    symmetry: of that 44.6%, only 13% is cyclic (Circular or BackAndForth) and the rest repeat a
    directional movement, whose reverse is a different sign. The genuinely reverse-symmetric stratum
    is 2.6-10.3% of the lexicon. See docs/paper/protocol.md § The symmetric stratum.

    A gate must score it LOW. The falsified gate's `asymmetry` scored it 1.0 — its maximum — because for a
    periodic signal Delta_{T-t} = Delta_t exactly, so rho = 1. That is not weak signal; it is the
    sign inverted on the largest stratum of the vocabulary.
    """
    d = np.ones(C) if direction is None else np.asarray(direction, dtype=np.float64)
    d = d / (np.linalg.norm(d) + 1e-12)
    t = np.arange(T, dtype=np.float64)
    pos = amplitude * np.sin(2.0 * np.pi * cycles * t / T)[:, None, None]
    return offset + pos * d[None, None, :] * np.ones((1, V, 1))


def jitter(T: int = 32, V: int = 5, C: int = 2, scale: float = 0.01, seed: int = 0) -> np.ndarray:
    """Small noise around a fixed point — motion with no direction. Low energy, unstable g_asym."""
    rng = np.random.default_rng(seed)
    return 0.5 + rng.normal(0.0, scale, size=(T, V, C))


def with_missing(P: np.ndarray, joint: int = 0, frames: slice = slice(0, 8)) -> tuple:
    """Blank a joint over a frame range, returning `(pose, W)` with the sentinel and the mask set.

    Reproduces what the ASL-Citizen estimator actually writes: exact zeros, no confidence channel.
    """
    P = np.array(P, dtype=np.float64, copy=True)
    W = np.ones(P.shape[:2], dtype=np.float64)
    P[frames, joint, :] = 0.0
    W[frames, joint] = 0.0
    return P, W


# --------------------------------------------------------------------------------------------
# Video: a tiny clip whose frames can be told apart after the codec, and CiA CSVs over it.
# --------------------------------------------------------------------------------------------

FRAME_BASE, FRAME_STEP = 16, 28


def write_video(path, frames: int = 8, size: int = 32, fps: float = 4.0) -> None:
    """A solid-gray clip where frame t has value `FRAME_BASE + FRAME_STEP * t`, so `frame_ids`
    recovers t through a lossy codec. `.webm` is written as VP8 (SSv2's container), anything else
    as mp4v; decord reads both at `num_threads=1`."""
    import cv2

    if FRAME_BASE + FRAME_STEP * (frames - 1) > 255:
        raise ValueError(f"at most {(255 - FRAME_BASE) // FRAME_STEP + 1} frames fit in uint8 "
                         f"with a distinct value each; got {frames}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = "VP80" if path.suffix == ".webm" else "mp4v"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, (size, size))
    if not writer.isOpened():
        raise RuntimeError(f"cv2 could not open {path} for writing with {fourcc}")
    for t in range(frames):
        writer.write(np.full((size, size, 3), FRAME_BASE + FRAME_STEP * t, dtype=np.uint8))
    writer.release()


def frame_ids(frames: np.ndarray) -> np.ndarray:
    """The frame numbers a `[T, H, W, 3]` array of `write_video` frames was sampled from."""
    return np.rint((frames.mean(axis=(1, 2, 3)) - FRAME_BASE) / FRAME_STEP).astype(int)


# The header of each authors' CSV, verbatim; only the columns `cia.sources_for` reads get values.
CIA_HEADERS = {
    "ssv2": ["id", "label", "template", "placeholders", "target", "chiral_label",
             "chiral_triplet_id", "noun"],
    "charades": ["id", "subject", "scene", "quality", "relevance", "verified", "length", "cls_id",
                 "cls_name", "start_time", "end_time", "object_id", "noun", "verb_id", "verb",
                 "label", "item_id", "chiral_label", "chiral_triplet_id"],
    "epic": ["narration_id", "participant_id", "video_id", "narration_timestamp",
             "start_timestamp", "stop_timestamp", "start_frame", "stop_frame", "narration", "verb",
             "verb_class", "noun", "noun_class", "all_nouns", "all_noun_classes", "start_sec",
             "stop_sec", "path_id", "chiral_label", "chiral_triplet_id"],
}
CIA_GROUPS = ("gA", "gB")
SPAN = (0.5, 1.5)   # seconds inside the 8-frame, 4 fps clip: frames 2..6


def cia_rows(dataset: str, split: str, per_class: int) -> list[dict]:
    """`per_class` rows for each (group, polarity), in the dataset's own column layout."""
    rows = []
    for group in CIA_GROUPS:
        for polarity in (0, 1):
            for k in range(per_class):
                clip = f"{split}_{group}_{polarity}_{k}"
                row = dict.fromkeys(CIA_HEADERS[dataset], "")
                row.update(chiral_label=f"{polarity}.0", chiral_triplet_id=group)
                if dataset == "ssv2":
                    row["id"] = clip
                elif dataset == "charades":
                    # Several clips of one recording, as Charades' `id` is shared by its spans.
                    row.update(id=f"vid_{split}_{group}", subject=f"S{polarity}", item_id=clip,
                               start_time=str(SPAN[0]), end_time=str(SPAN[1]))
                else:
                    row.update(narration_id=clip, participant_id=f"P{polarity:02d}",
                               video_id=f"P{polarity:02d}_{split}_{group}",
                               start_sec=str(SPAN[0]), stop_sec=str(SPAN[1]))
                rows.append(row)
    return rows


def cia_dataset(root, dataset: str, per_class: tuple[int, int] = (2, 1)):
    """A complete miniature of one CiA dataset under `root`: the two split CSVs, every video they
    reference, and a `VideoDataConfig` pointing at them. `-> cfg`."""
    import csv

    from playbackward.config import VideoDataConfig
    from playbackward.datasets.cia import sources_for

    root = Path(root)
    splits, clips = root / "splits", root / "clips"
    splits.mkdir(parents=True, exist_ok=True)
    for split, n in zip(("train", "validation"), per_class, strict=True):
        rows = cia_rows(dataset, split, n)
        with open(splits / f"cia-{dataset}-{split}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CIA_HEADERS[dataset])
            writer.writeheader()
            writer.writerows(rows)
    cfg = VideoDataConfig(dataset=dataset, clip_dir=clips, splits_dir=splits, num_frames=1, subject_field="")
    for split in ("train", "validation"):
        for source in sources_for(splits, dataset, split, clips):
            if not source.path.exists():
                write_video(source.path)
    return cfg

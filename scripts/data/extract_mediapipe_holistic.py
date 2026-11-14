#!/usr/bin/env python3
"""MediaPipe Holistic keypoints for the official ASL-Citizen ST-GCN, in the authors' layout.

    python scripts/data/extract_mediapipe_holistic.py --split Test --dry-run
    python scripts/data/extract_mediapipe_holistic.py --split Test --workers 16 --execute
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "train"))

from playbackward.config import asl_citizen  # noqa: E402

log = logging.getLogger("extract_mediapipe_holistic")

SPLIT_DIR = asl_citizen().pose96_split_dir
OUT = asl_citizen().cache_dir / "pose" / "mediapipe_holistic"
N_POSE, N_HAND, N_FACE = 33, 21, 468
N_LANDMARKS = N_POSE + 2 * N_HAND + N_FACE            # 543


def frame_landmarks(results) -> np.ndarray:
    """`[543, 2]` for one frame from a Holistic result, in the authors' order and with their zeros."""
    out = np.zeros((N_LANDMARKS, 2), dtype=np.float64)
    parts = ((results.pose_landmarks, 0, N_POSE),
             (results.right_hand_landmarks, N_POSE, N_HAND),
             (results.left_hand_landmarks, N_POSE + N_HAND, N_HAND),
             (results.face_landmarks, N_POSE + 2 * N_HAND, N_FACE))
    for landmarks, offset, n in parts:
        if landmarks is None:
            continue
        pts = landmarks.landmark
        for i in range(n):
            out[offset + i, 0] = pts[i].x
            out[offset + i, 1] = pts[i].y
    return out


def extract_clip(path: str) -> np.ndarray:
    """`[T, 543, 2]` over every decoded frame of one clip, one fresh tracker per clip."""
    import cv2
    import mediapipe as mp

    holistic = mp.solutions.holistic
    cap = cv2.VideoCapture(path)
    frames = []
    with holistic.Holistic(static_image_mode=False, min_detection_confidence=0.5) as tracker:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            results = tracker.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            frames.append(frame_landmarks(results))
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames decoded from {path}")
    return np.stack(frames)


def target(out: Path, split: str, video_path: str) -> Path:
    return out / split.lower() / (Path(video_path).stem + ".npy")


def work(job: tuple[str, str]) -> tuple[str, int, float]:
    """One clip -> (video path, frames, seconds). Writes atomically; skips an existing target."""
    video_path, dest = job
    dest_p = Path(dest)
    if dest_p.exists():
        return video_path, -1, 0.0
    t0 = time.time()
    arr = extract_clip(video_path)
    dest_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest_p.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    tmp.replace(dest_p)
    return video_path, arr.shape[0], time.time() - t0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="ASLCitizen2731")
    p.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    p.add_argument("--split", default="Test", choices=["Train", "Val", "Test"])
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--execute", action="store_true", help="write; without it this is a plan")
    p.add_argument("--dry-run", action="store_true", help="extract two clips to a temp dir and stop")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

    from train_video import clip_list  # noqa: PLC0415

    paths, y, classes = clip_list(a.dataset, a.split, split_dir=a.split_dir)
    order = np.arange(len(paths))
    if a.limit:
        order = order[:a.limit]
    jobs = [(paths[i], str(target(a.out, a.split, paths[i]))) for i in order]
    done = sum(Path(d).exists() for _, d in jobs)
    log.info("%s %s: %d clips, %d already extracted, out %s, %d workers", a.dataset, a.split,
             len(jobs), done, a.out, a.workers)

    if a.dry_run:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            for video_path, _ in jobs[:2]:
                _, n, sec = work((video_path, str(Path(tmp) / (Path(video_path).stem + ".npy"))))
                arr = np.load(Path(tmp) / (Path(video_path).stem + ".npy"))
                log.info("  %s: %d frames in %.1f s, array %s, non-zero body %.2f hands %.2f/%.2f",
                         Path(video_path).name, n, sec, arr.shape,
                         float((arr[:, :N_POSE] != 0).any(-1).mean()),
                         float((arr[:, N_POSE:N_POSE + N_HAND] != 0).any(-1).mean()),
                         float((arr[:, N_POSE + N_HAND:N_POSE + 2 * N_HAND] != 0).any(-1).mean()))
        log.info("(dry run -- nothing kept)")
        return 0
    if not a.execute:
        log.info("(plan only: pass --execute to extract)")
        return 0

    from multiprocessing import Pool

    t0 = time.time()
    n_done = n_skip = 0
    with Pool(a.workers) as pool:
        for k, (_path, n, _) in enumerate(pool.imap_unordered(work, jobs, chunksize=4), 1):
            if n < 0:
                n_skip += 1
            else:
                n_done += 1
            if k % 200 == 0 or k == len(jobs):
                el = (time.time() - t0) / 60
                log.info("  %d / %d  (%d new, %d skipped)  %.1f min  ~%.1f min left", k, len(jobs),
                         n_done, n_skip, el, el / k * (len(jobs) - k))
    log.info("done: %d extracted, %d skipped, %.1f min", n_done, n_skip, (time.time() - t0) / 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

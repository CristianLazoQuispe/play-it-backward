"""Decoding a span of a clip into a fixed number of frames. The only place pixels are read."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from playbackward.preprocessing.frames import linspace_indices, reference_indices

# EPIC-KITCHENS names its frames `frame_%010d.jpg`. The reference pipeline calls this an assumption
# and verifies it against the first clip; so does `read_frame_dir`, which raises rather than
# silently returning a clip of blank frames — the reference's own fallback, and the reason a
# corrupted run there looks like a successful one.
EPIC_FRAME_PATTERN = "frame_{:010d}.jpg"

# Extensions a corpus directory is scanned for. webm is SSv2's, mp4 everything else's.
VIDEO_SUFFIXES = (".mp4", ".webm", ".avi", ".mkv")


@dataclass(frozen=True)
class ClipSource:
    """Where one clip's pixels are, and which span of them is the clip."""

    clip_id: str
    path: Path
    kind: str
    start: float | None
    stop: float | None
    subject: str
    group: str
    polarity: int


SAMPLERS = {"mirror": linspace_indices, "reference": reference_indices}


def read_video(path, count: int, start: float | None = None, stop: float | None = None,
               sampler: str = "mirror") -> np.ndarray:
    """`count` frames spread over `[start, stop]` seconds of a video. `-> [count, H, W, 3]` uint8."""
    import decord

    decord.bridge.set_bridge("native")
    reader = decord.VideoReader(str(path), num_threads=1)
    total = len(reader)
    if total < 1:
        raise ValueError(f"{path}: decoded zero frames")

    fps = reader.get_avg_fps()
    first = 0 if start is None else max(int(start * fps), 0)
    if first > total - 1:
        # The span begins after the file ends: a truncated video, not a clip. Clamping here would
        # hand the model one repeated frame and call it the action (nine EPIC files are like this);
        # the clip is named so the file is checked, not the clip invented.
        raise ValueError(f"{path}: span starts at {start:.1f} s but the file holds {total} frames "
                         f"({total / fps:.1f} s at {fps:.2f} fps)")
    last = total - 1 if stop is None else min(int(stop * fps), total - 1)
    if last < first:
        # A span that inverts after rounding is a one-frame clip, not an error: Charades records
        # start_time == end_time for a handful of segments.
        last = first

    span = last - first + 1
    indices = first + SAMPLERS[sampler](span, count)
    frames = reader.get_batch(indices).asnumpy()
    del reader
    return frames


def read_frame_dir(path, count: int, start: float, stop: float,
                   sampler: str = "mirror") -> np.ndarray:
    """`count` frames spread over frame numbers `[start, stop]` of a JPEG directory."""
    from pathlib import Path

    import PIL.Image

    path = Path(path)
    first, last = int(start), int(stop)
    if last < first:
        last = first

    span = last - first + 1
    numbers = first + SAMPLERS[sampler](span, count)
    files = [path / EPIC_FRAME_PATTERN.format(n) for n in numbers]

    missing = [f for f in files if not f.exists()]
    if missing:
        # Loud, because the alternative is what the reference pipeline does: return blank frames and
        # let a run of black rectangles look like a successful extraction.
        raise FileNotFoundError(
            f"{path}: {len(missing)} of {count} frames absent, first is {missing[0].name}. "
            f"If the naming differs from {EPIC_FRAME_PATTERN!r}, fix it here rather than downstream")

    return np.stack([np.asarray(PIL.Image.open(f).convert("RGB")) for f in files])


def read_clip(source, count: int, sampler: str = "mirror") -> np.ndarray:
    """Dispatch one `datasets.cia.ClipSource` to its reader. `-> [count, H, W, 3]` uint8."""
    if sampler not in SAMPLERS:
        raise KeyError(f"unknown sampler {sampler!r}; known: {sorted(SAMPLERS)}")
    if source.kind == "video":
        return read_video(source.path, count, source.start, source.stop, sampler)
    if source.kind == "frames":
        return read_frame_dir(source.path, count, source.start, source.stop, sampler)
    raise ValueError(f"unknown clip kind {source.kind!r}")

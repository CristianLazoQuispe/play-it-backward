"""Choosing which frames of a clip to keep — the one step on the RGB path that can
introduce the border cue (docs/paper/protocol.md, the border check)."""

from __future__ import annotations

import numpy as np


def linspace_indices(num_frames: int, count: int) -> np.ndarray:
    """`count` frame indices spread over a clip of `num_frames`, symmetric under reversal."""
    if num_frames < 1:
        raise ValueError(f"num_frames must be at least 1; got {num_frames}")
    if count < 1:
        raise ValueError(f"count must be at least 1; got {count}")
    if num_frames == 1:
        return np.zeros(count, dtype=int)

    exact = np.linspace(0, num_frames - 1, count)
    half = (count + 1) // 2
    front = np.floor(exact[:half] + 0.5).astype(int)
    indices = np.empty(count, dtype=int)
    indices[:half] = front
    # The tail is the mirror of the head, so the invariant holds by construction rather than by
    # arithmetic luck. For odd `count` the middle index is written twice, with the same value only
    # when num_frames - 1 is even; the explicit assignment order makes the mirror authoritative.
    indices[count - half:] = (num_frames - 1) - front[::-1]
    return indices


def reference_indices(num_frames: int, count: int) -> np.ndarray:
    """The reference implementation's sampler, truncation included. For the reproduction check only."""
    return np.linspace(0, num_frames - 1, count, endpoint=True).astype(int)


def inner_window(num_frames: int, drop: float) -> tuple[int, int]:
    """The `[lo, hi)` span left after removing `drop` of the clip from each end."""
    if not 0.0 <= drop < 0.5:
        raise ValueError(f"drop must be in [0, 0.5); got {drop}")
    cut = int(num_frames * drop)
    lo, hi = cut, num_frames - cut
    if hi - lo < 1:
        raise ValueError(f"dropping {drop} from each end of {num_frames} frames leaves nothing")
    return lo, hi

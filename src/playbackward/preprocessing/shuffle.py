"""The temporal shuffle operator S — the control that separates order from direction."""

from __future__ import annotations

import numpy as np


def shuffle_permutation(length: int, seed: int) -> np.ndarray:
    """The permutation S applies to a sequence of `length` frames. `-> [length]` int64."""
    if length < 0:
        raise ValueError(f"length must be >= 0; got {length}")
    return np.random.default_rng(seed).permutation(length).astype(np.int64)


def block_shuffle_permutation(length: int, block: int, seed: int) -> np.ndarray:
    """Shuffle CONTIGUOUS BLOCKS of `block` frames. `-> [length]` index array."""
    if block < 1:
        raise ValueError(f"block must be >= 1; got {block}")
    idx = np.arange(int(length))
    if length < 2 * block:
        return idx
    blocks = [idx[i:i + block] for i in range(0, len(idx), block)]
    order = np.random.default_rng(seed).permutation(len(blocks))
    return np.concatenate([blocks[i] for i in order])


def normalized_kendall_tau_to_identity(permutation: np.ndarray) -> float:
    """How far a permutation actually moved the order. 0 = identity, 1 = exact reversal."""
    p = np.asarray(permutation)
    if p.ndim != 1:
        raise ValueError(f"permutation must be 1-D; got shape {p.shape}")
    n = p.shape[0]
    if n < 2:
        return 0.0
    discordant = int((p[:, None] > p[None, :])[np.triu_indices(n, k=1)].sum())
    return discordant / (n * (n - 1) / 2)

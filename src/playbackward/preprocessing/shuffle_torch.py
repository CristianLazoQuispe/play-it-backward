"""The shuffle operator S on a padded batch — the twin of `reversal_torch.py`."""

from __future__ import annotations


def shuffle_padded_batch(x, padding_mask=None, *, seed=None, generator=None):
    """Permute time within each sequence's valid region. `[N, T, D] -> [N, T, D]`."""
    import torch

    if x.dim() != 3:
        raise ValueError(f"expected [N, T, D]; got {tuple(x.shape)}")
    if (seed is None) == (generator is None):
        raise ValueError("pass exactly one of seed= or generator= — the draw must be explicit")
    if generator is not None and generator.device.type != "cpu":
        raise ValueError(
            f"generator is on {generator.device}. Draw on the CPU: a device draw advances the "
            "global stream that preprocessing/augment.py samples from, and the published runs "
            "stop reproducing at the same seed."
        )
    if padding_mask is not None and padding_mask.shape != x.shape[:2]:
        raise ValueError(
            f"padding mask {tuple(padding_mask.shape)} does not match the batch's [N, T] "
            f"{tuple(x.shape[:2])}"
        )

    n, t, _ = x.shape
    if generator is None:
        generator = torch.Generator()          # CPU, private: the global stream does not move
        generator.manual_seed(int(seed))

    keys = torch.rand(n, t, generator=generator)
    if padding_mask is not None:
        # Padded positions all carry +inf, so the stable sort below leaves them in place.
        keys = keys.masked_fill(padding_mask.cpu(), float("inf"))
    source = torch.argsort(keys, dim=1, stable=True).to(x.device)
    return torch.gather(x, 1, source.unsqueeze(-1).expand_as(x))


def block_shuffle_padded_batch(x, padding_mask=None, *, block: int = 4, seed=None,
                               return_skipped: bool = False):
    """Torch twin of `shuffle.block_shuffle_permutation`, applied per clip over its VALID frames."""
    import torch

    from .shuffle import block_shuffle_permutation

    out = x.clone()
    n, t = (x.shape[0], x.shape[1]) if padding_mask is None else padding_mask.shape
    skipped = 0
    for i in range(n):
        valid = t if padding_mask is None else int((~padding_mask[i]).sum())
        if valid < 2 * block:
            # Too short to permute: the clip is returned UNCHANGED, so it enters any
            # `same_top1_rate_block_shuffled` as "kept the forward answer" with certainty, because
            # the block-shuffled view IS the forward view. The uniform shuffle never skips, so the
            # two disorder controls that `direction_specificity_block` differences had different
            # denominators. The count is returned now instead of being silently absorbed.
            skipped += 1
            continue
        # A per-clip seed that cannot collide across batches. `(seed or 0) + i` gave clip i of batch
        # b and clip i+1 of batch b-1 the identical permutation, because callers pass
        # `SHUFFLE_EVAL_SEED + batch_i`; over a 10k-clip split the "independent per-clip draw" was a
        # band of ~n_batches distinct seeds reused N times, so the metric's epoch-to-epoch stability
        # overstated its precision. Mixing with a large odd multiplier decorrelates the two indices.
        perm = block_shuffle_permutation(valid, block, ((seed or 0) * 1_000_003 + i) % (2 ** 31))
        # An identity DRAW is the same failure as a skipped clip: the "shuffled" negative is the
        # forward view, and it enters `same_top1_rate_block_shuffled` as "kept the answer" with
        # certainty. Counting only the too-short clips undercounted it by more than half. Measured
        # over one training epoch of ASLCitizen100 at block 4: 8 counted skips (0.47%) against 21
        # uncounted identity draws (1.23%); at block 8, 102 against 37. Both go into the count now,
        # because the metric cannot tell them apart either.
        order = perm.tolist() if hasattr(perm, "tolist") else list(perm)
        if order == list(range(valid)):
            skipped += 1
            continue
        out[i, :valid] = x[i, torch.as_tensor(perm, device=x.device)]
    if return_skipped:
        return out, skipped
    return out


def shuffle_source_indices(padding_mask, n: int, t: int, *, seed=None, generator=None):
    """The permutation `shuffle_padded_batch` would apply. `-> [N, T]` int64 on the CPU."""
    import torch

    if (seed is None) == (generator is None):
        raise ValueError("pass exactly one of seed= or generator= — the draw must be explicit")
    if generator is None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
    keys = torch.rand(n, t, generator=generator)
    if padding_mask is not None:
        keys = keys.masked_fill(padding_mask.cpu(), float("inf"))
    return torch.argsort(keys, dim=1, stable=True)

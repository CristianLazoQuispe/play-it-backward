"""Time reversal on a padded batch — the operator R, where the sequences have different lengths."""

from __future__ import annotations


def reverse_padded_batch(x, padding_mask=None):
    """Reverse time within each sequence's valid region. `[N, T, D] -> [N, T, D]`."""
    import torch

    if x.dim() != 3:
        raise ValueError(f"expected [N, T, D]; got {tuple(x.shape)}")
    if padding_mask is None:
        return torch.flip(x, dims=[1])
    if padding_mask.shape != x.shape[:2]:
        raise ValueError(
            f"padding mask {tuple(padding_mask.shape)} does not match the batch's [N, T] "
            f"{tuple(x.shape[:2])}"
        )

    n, t, _ = x.shape
    lengths = (~padding_mask).sum(dim=1)                       # [N] valid frames per sequence
    positions = torch.arange(t, device=x.device).unsqueeze(0).expand(n, t)
    # Within the valid prefix, position i reads from length-1-i; padding positions read themselves.
    source = torch.where(positions < lengths.unsqueeze(1), lengths.unsqueeze(1) - 1 - positions,
                         positions)
    return torch.gather(x, 1, source.unsqueeze(-1).expand_as(x))


def symmetric_indices(length: int, num: int):
    """`num` frame indices spread over `length` frames, with index k and index num-1-k mirror images
    (`i[num-1-k] == length-1-i[k]`), so choosing frames commutes with reversal. Repeats frames when
    the clip is shorter than `num`. A plain `linspace(...).long()` is not its own mirror."""
    import torch

    pos = torch.linspace(0, length - 1, num, dtype=torch.float64)
    half = (num + 1) // 2
    first = torch.round(pos[:half]).long()
    return torch.cat([first, (length - 1) - first[: num - half].flip(0)])

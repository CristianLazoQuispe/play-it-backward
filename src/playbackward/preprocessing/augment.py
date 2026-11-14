"""Spatial augmentations for the two forward views, A1 and A2."""

from __future__ import annotations


def augment_pose(x, scale: float = 0.1, rotation: float = 0.1, translation: float = 0.05,
                 noise: float = 0.01, joint_dropout: float = 0.0):
    """Apply one random spatial transform per sample. `[N, T, V, C] -> [N, T, V, C]`."""
    import torch

    n, t, v, c = x.shape
    dev, dtype = x.device, x.dtype
    out = x

    if scale:
        s = 1.0 + (torch.rand(n, 1, 1, 1, device=dev, dtype=dtype) * 2 - 1) * scale
        out = out * s
    if rotation and c >= 2:
        theta = (torch.rand(n, device=dev, dtype=dtype) * 2 - 1) * rotation
        cos, sin = torch.cos(theta), torch.sin(theta)
        xy = out[..., :2]
        rx = xy[..., 0] * cos[:, None, None] - xy[..., 1] * sin[:, None, None]
        ry = xy[..., 0] * sin[:, None, None] + xy[..., 1] * cos[:, None, None]
        out = torch.cat([torch.stack([rx, ry], dim=-1), out[..., 2:]], dim=-1)
    if translation:
        out = out + (torch.rand(n, 1, 1, c, device=dev, dtype=dtype) * 2 - 1) * translation
    if noise:
        out = out + torch.randn_like(out) * noise
    if joint_dropout:
        # Whole joints for the whole clip, so the mask is a known, clip-level fact — not a per-frame
        # flicker that would look like motion.
        keep = (torch.rand(n, 1, v, 1, device=dev, dtype=dtype) > joint_dropout).to(dtype)
        out = out * keep
    return out

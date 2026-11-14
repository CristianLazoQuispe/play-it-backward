"""Augmentations, vendored from SLR_2024 @ b626bf3.

Seven spatial (rotate ±20°, shear perspective, shear squeeze, arm-joint rotate, zoom, flip, drop
random region) and ten temporal (repeat frames, repeat first, repeat last, scale up/down, shift
forward/back, cut, select ordered, start frames). The recipe samples 3 of each, each group behind a
0.5 coin flip. Together they are worth roughly 0.16 top-1 in their own ablations — the single
largest ingredient we were missing.
"""

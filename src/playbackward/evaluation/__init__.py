"""The readers: where a run's dumps are, and what may be computed from them.

`dumps` spells the file names every trainer writes and every reader opens (forward, reversed,
uniform-shuffled, block-shuffled logits and the labels); `pairs` is the reversal-pair statistic the
headline claim is read from; `blindness` the even/odd decomposition and the routing report;
`metrics` top-k and calibration; `splits` the integrity check that comes before any of it -- a
signer in both train and test turns a cross-signer claim into a memorisation result, and no amount
of seeds or bootstrap fixes it after the fact.
"""

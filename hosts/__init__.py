"""Pose hosts that live in their own folder, one per model (hosts/README.md).

Docstring only, like `playbackward.models.slr`: every host imports torch at module scope, and nothing here
is reachable from `import playbackward`. `scripts/train/train_slr.py` finds a host by its folder having an
`adapter.py` and calls `adapter.build(num_classes, dropout)`; the training loop, the auxiliary losses,
the reversal and the dump format stay the ones every other host uses, so the four arms are the same
objective on every row.
"""

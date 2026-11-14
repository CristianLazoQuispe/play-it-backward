"""Clip bookkeeping for the RGB and CiA line: the manifest schema, the authors' CiA splits and
chiral groups, and the video reader that samples the frames the features are built from.

Nothing here decides anything scientific. Its job is that a run can be reconstructed — which clips,
which split, which layout — because a result whose inputs cannot be named again is not a result.
The pose family reads its HDF5s through the vendored `playbackward.slr` pipeline, not through here; the
synthetic fixtures the tests use live in `tests/synthetic.py`.
"""

"""What a folder host does that the shared encoder tests do not see: the input mapping each adapter
owns. The shared contract (builds, padding, batch-mates, determinism, moves under reversal) is
`tests/test_encoders.py`, parametrised over every name `train_slr.MODELS` accepts, folder hosts
included.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from train_slr import FOLDER_HOSTS  # noqa: E402

from playbackward.preprocessing.reversal_torch import reverse_padded_batch, symmetric_indices  # noqa: E402

NUM = 128


def test_every_folder_host_is_found():
    """A folder whose adapter is misnamed would silently leave the trainer's model list; name them."""
    assert set(FOLDER_HOSTS) >= {"stgcn"}


@pytest.mark.parametrize("length", [1, 2, 7, 50, 127, 128, 129, 300])
def test_frame_selection_is_its_own_mirror(length):
    """Index k and index N-1-k are mirror images, so choosing frames commutes with reversal and the
    reverse negative carries no edge cue. A plain `linspace(...).long()` fails this."""
    idx = symmetric_indices(length, NUM)
    assert idx.shape == (NUM,) and int(idx.min()) >= 0 and int(idx.max()) <= length - 1
    assert torch.equal(idx.flip(0), (length - 1) - idx)
    original = torch.linspace(0, length - 1, NUM).long()
    if length == 300:                # the counter-example: plain linspace is not its own mirror
        assert not torch.equal(original.flip(0), (length - 1) - original)


def test_frame_selection_commutes_with_reversal_on_a_padded_batch():
    """select(R(x)) == R(select(x)) clip by clip, on a ragged batch."""
    x = torch.randn(3, 60, 4)
    mask = torch.zeros(3, 60, dtype=torch.bool)
    mask[1, 33:], mask[2, 9:] = True, True
    rx = reverse_padded_batch(x, mask)
    for i, n in enumerate((~mask).sum(1).tolist()):
        idx = symmetric_indices(n, NUM)
        assert torch.equal(rx[i][idx], x[i][idx].flip(0))

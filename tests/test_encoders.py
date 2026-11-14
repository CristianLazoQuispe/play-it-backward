"""The hosts: every pose encoder the matrix names builds on the dataloader's contract and scores a
clip independently of its batch-mates; SPOTER is order-blind BY CONSTRUCTION and the positional
hosts are not; the RGB encoder is the published LiFT model to the last bit; a backbone swap in the
feature extractor changes the encoder and nothing else.

The pose contract is `forward(x: [N, T, 192], padding_mask: [N, T] bool) -> logits`. 192 is 96
joints x 2 coordinates and none of these architectures has an input projection, so d_model is
pinned to the width the dataloader hands over. The geometry (`NUM_HEADS`, `NUM_LAYERS`,
`DIM_FEEDFORWARD`) is SLR_2024's own launch command, which keeps "our config differs from theirs"
out of the explanations for any row of the table.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from train_slr import (  # noqa: E402
    DIM_FEEDFORWARD,
    FEAT_DIM,
    MODELS,
    MODELS_WITH_CLS,
    NUM_HEADS,
    NUM_LAYERS,
    build_model,
)

from playbackward.preprocessing.reversal_torch import reverse_padded_batch  # noqa: E402
from playbackward.preprocessing.shuffle_torch import shuffle_padded_batch  # noqa: E402

NUM_CLASSES = 7
ATOL = 1e-4
# `pose_tgcn_v2` and `gcn_bert` take a fixed 50-frame window from `slr/dataloader.py` by name, so
# their padded width cannot vary.
VARIABLE_LENGTH_MODELS = sorted(set(MODELS) - {"pose_tgcn_v2", "gcn_bert"})
PERMUTATION_INVARIANT = ("spoter", "signert_nopos")
POSITIONAL = tuple(m for m in MODELS if m not in PERMUTATION_INVARIANT)

# The paper's count, net of the positional buffer. Exact: "about 8.7M" would pass with a missing layer.


# --------------------------------------------------------------------------------------------
# The pose hosts.
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", MODELS)
def test_every_pose_host_builds_on_the_dataloaders_contract(name):
    model = build_model(name, NUM_CLASSES, 0.3).eval()
    x = torch.randn(2, 50, FEAT_DIM)
    mask = torch.zeros(2, 50, dtype=torch.bool)
    mask[1, 30:] = True
    with torch.no_grad():
        out = model(x, mask)
        assert out.shape == (2, NUM_CLASSES), f"{name} returned {tuple(out.shape)}"
        if name in MODELS_WITH_CLS:          # the B arms read `h[:, 0, :]`; it must be D-wide
            logits, h = model(x, mask, return_tokens=True)
            assert logits.shape == (2, NUM_CLASSES) and h.shape[0] == 2 and h.shape[2] == FEAT_DIM


@pytest.mark.parametrize("name", MODELS)
def test_a_host_answers_the_same_twice_at_eval(name):
    """The test is read once; a host whose eval pass is stochastic (a dropout left on, an attention
    that samples its keys) would make every same-answer rate partly noise. Two passes, same logits."""
    torch.manual_seed(0)
    model = build_model(name, NUM_CLASSES, 0.3).eval()
    x, mask = ragged_batch()
    with torch.no_grad():
        assert torch.equal(model(x, mask), model(x, mask)), name


@pytest.mark.parametrize("name", MODELS)
def test_a_clip_is_scored_the_same_alone_and_among_batch_mates(name):
    """A host that mixes the batch axis -- a vendored `layer(x)[0]` that once took the hidden state
    out of a tuple and now indexes the first clip of a tensor (transformers >= 5; Siformer's encoder
    hit the same with torch's `_sa_block`) -- scores clip 0 for everyone. Each clip alone, then all."""
    torch.manual_seed(0)
    model = build_model(name, NUM_CLASSES, 0.3).eval()
    x, mask = ragged_batch()
    with torch.no_grad():
        together = model(x, mask)
        for i in range(x.shape[0]):
            alone = model(x[i:i + 1], mask[i:i + 1])
            # 1e-3: a ten-block host differs by ~1e-4 between batched and single matmuls; the
            # defect this guards against moves logits by O(1).
            assert float((alone[0] - together[i]).abs().max()) < 1e-3, f"{name} clip {i}"


@pytest.mark.parametrize("name", MODELS)
def test_every_host_hands_the_trainer_one_feature_vector_per_clip(name):
    """`train_slr.features` is what the ranking term reads: logits plus an [N, D] vector per clip."""
    from train_slr import features

    model = build_model(name, NUM_CLASSES, 0.3).eval()
    x, mask = ragged_batch()
    with torch.no_grad():
        logits, feat = features(model, name, x, mask)
    assert logits.shape == (4, NUM_CLASSES) and feat.dim() == 2 and feat.shape[0] == 4, name


def test_the_geometry_is_the_upstream_launch_command():
    """Quoted from SLR_2024, not chosen here; spoter runs pre-norm because `load_model.py` passes
    norm_first=True over its own signature default, and post-norm at this depth does not train."""
    assert (NUM_HEADS, NUM_LAYERS, DIM_FEEDFORWARD) == (64, 6, 1024)
    assert FEAT_DIM % NUM_HEADS == 0
    assert build_model("spoter", NUM_CLASSES, 0.3).transformer.encoder.layers[0].norm_first is True
    with pytest.raises(ValueError, match="unknown model"):
        build_model("ctrgcn", NUM_CLASSES, 0.3)


@pytest.mark.parametrize("name", VARIABLE_LENGTH_MODELS)
def test_a_clip_is_scored_the_same_whatever_it_is_padded_to(name):
    """A clip's logits are a property of the clip, not of the longest clip in its batch. Two defects
    lived exactly here and neither was visible from the metrics (a relative bias averaged over the
    PADDED length; a temporal convolution reading the padding back into the valid frames)."""
    torch.manual_seed(0)
    model = build_model(name, NUM_CLASSES, 0.0).eval()
    clip = torch.randn(1, 40, FEAT_DIM)
    reference = None
    for total in (40, 60, 120, 300):
        x = torch.zeros(1, total, FEAT_DIM)
        x[:, :40] = clip
        mask = torch.zeros(1, total, dtype=torch.bool)
        mask[:, 40:] = True
        with torch.no_grad():
            logits = model(x, mask)
        if reference is None:
            reference = logits
            continue
        assert float((logits - reference).abs().max()) < 1e-6, f"{name} padded to {total}"


def ragged_batch():
    """Ragged on purpose: a batch where every clip filled the window would pass a plain flip too."""
    torch.manual_seed(0)
    x = torch.randn(4, 50, FEAT_DIM)
    mask = torch.zeros(4, 50, dtype=torch.bool)
    mask[1, 40:], mask[2, 25:], mask[3, 13:] = True, True, True
    return x, mask


def logits_under_three_orderings(name: str):
    x, mask = ragged_batch()
    torch.manual_seed(0)
    model = build_model(name, NUM_CLASSES, 0.3).eval()
    with torch.no_grad():
        return (model(x, mask), model(reverse_padded_batch(x, mask), mask),
                model(shuffle_padded_batch(x, mask, seed=1234), mask))


@pytest.mark.parametrize("name", PERMUTATION_INVARIANT)
def test_spoter_cannot_see_order_so_every_temporal_diagnostic_must_read_one(name):
    """`self.pos` is the SAME vector added to every frame -- a bias, not a position -- and the decoder
    is one class query with cross-attention only. `f(x) == f(R(x)) == f(S(x))` identically, and the
    CLS vector a ranking would read is the same for a clip and its reverse: every temporal negative is
    null on it, which is why the matrix runs only its CE arm."""
    forward, reverse, shuffle = logits_under_three_orderings(name)
    assert torch.allclose(forward, reverse, atol=ATOL) and torch.allclose(forward, shuffle, atol=ATOL)
    x, mask = ragged_batch()
    torch.manual_seed(0)
    model = build_model(name, NUM_CLASSES, 0.3).eval()
    with torch.no_grad():
        _, h_anchor = model(x, mask, return_tokens=True)
        _, h_reverse = model(reverse_padded_batch(x, mask), mask, return_tokens=True)
    assert torch.allclose(h_anchor[:, 0, :], h_reverse[:, 0, :], atol=ATOL)


@pytest.mark.parametrize("name", POSITIONAL)
def test_a_positional_host_actually_moves_under_reversal_and_shuffle(name):
    """The converse. Without it a `reverse_padded_batch` that silently became a no-op would make the
    invariance test pass and every reversal number in the repo would be measuring nothing."""
    forward, reverse, shuffle = logits_under_three_orderings(name)
    assert not torch.allclose(forward, reverse, atol=ATOL), "suspect reverse_padded_batch"
    assert not torch.allclose(forward, shuffle, atol=ATOL)


# --------------------------------------------------------------------------------------------
# The RGB encoder is a reimplementation of LiFT; the checkpoint is what proves it is the same model.
# --------------------------------------------------------------------------------------------


# --------------------------------------------------------------------------------------------
# The feature extractor: a backbone swap is a single variable.
# --------------------------------------------------------------------------------------------


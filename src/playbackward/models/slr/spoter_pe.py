# SPOTER with a position the encoder can see. Not vendored: a variant of spoter.py beside it.
#
# `SPOTER_paper.pos` is one learned vector, [1, 1, D], added to every frame alike, so the encoder
# receives no frame order and the model is permutation-invariant (the blind-by-construction control of
# the paper). SPOTER+PE replaces that vector with SignERT's sinusoidal table, [1, T, D], and changes
# nothing else: same encoder, decoder, class query and classifier. It exists to show that the one
# missing ingredient of the control is position, and that with it the same host reads order.

from playbackward.models.slr.signert import PositionalEncoding
from playbackward.models.slr.spoter import SPOTER_paper


class SPOTER_pe(SPOTER_paper):
    """SPOTER_paper whose encoder input is `PositionalEncoding(x)` instead of `pos + x`."""

    def __init__(self, *args, dropout=0.3, **kw):
        super().__init__(*args, dropout=dropout, **kw)
        del self.pos                                  # the frame-agnostic vector is the thing removed
        self.positional_encoder = PositionalEncoding(self.hidden_dim, dropout=dropout)

    def forward(self, x, padding_mask=None, return_tokens=False):
        batch_size = x.size(0)
        class_query = self.class_query.expand(batch_size, -1, -1)
        h = self.transformer(src=self.positional_encoder(x), tgt=class_query,
                             memory_key_padding_mask=padding_mask, src_key_padding_mask=padding_mask)
        res = self.linear_class(h).squeeze(1)
        return (res, h) if return_tokens else res

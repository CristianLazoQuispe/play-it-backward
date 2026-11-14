# SignERT with the position code removed: the order-blind control for SignERT (cf. SLR_2024's
# signert_noimport_nopos, which also drops the importance gate; here only the position goes).
#
# The sinusoidal encoder did three things: scale by sqrt(d), add the position table, dropout. This
# keeps the scale and the dropout and drops the table, so the only difference from `signert.SignERT`
# is that no frame knows where it sits. With no position the encoder is permutation-equivariant, the
# importance gate pools over the valid frames, and the CLS readout is permutation-invariant:
# f(x) == f(R(x)) == f(S(x)), which tests/test_encoders.py asserts.

import math

from playbackward.models.slr.signert import SignERT


class SignERT_nopos(SignERT):
    def apply_positional_encoding(self, x):
        enc = self.positional_encoder
        return enc.dropout(x * math.sqrt(enc.d_model))

# Ported from SLR_2024/Gloss/SignLanguageRecognition @ b626bf3, Src/signert/models/signert_rpe.py
# (`--model_name signert_rpe4` in their load_model.py).
#
# SignERT with its sinusoidal encoding replaced by a learned relative table: query i adds the mean
# of rel_emb[j - i] over the keys j. Everything else is `signert.SignERT` as this repo runs it (the
# valid-frame importance pool, `return_tokens`), so the two hosts differ in the position code only.
#
# ONE behavioural change from upstream: upstream averages over the PADDED length T, so a clip's
# logits depended on the longest clip in its batch -- the defect
# `tests/test_encoders.py::test_a_clip_is_scored_the_same_whatever_it_is_padded_to` exists for. Here
# the mean runs over each clip's valid frames. The upstream `x * sqrt(d)` scale is absent upstream
# too and stays absent.

import torch
import torch.nn as nn

from playbackward.models.slr.signert import SignERT


class RelativePositionalEncoding(nn.Module):
    def __init__(self, max_len, d_model):
        super().__init__()
        self.rel_emb = nn.Parameter(torch.randn(2 * max_len - 1, d_model))

    def forward(self, qlen, klen):
        # Relative positions (j - i)
        range_q = torch.arange(qlen, device=self.rel_emb.device)
        range_k = torch.arange(klen, device=self.rel_emb.device)
        rel_pos = range_k[None, :] - range_q[:, None]  # [qlen, klen]
        rel_pos += self.rel_emb.size(0) // 2  # shift to non-negative indices
        return self.rel_emb[rel_pos]  # [qlen, klen, d_model]


class SignERT_rpe(SignERT):
    def __init__(self, num_classes, hidden_dim=108, num_heads=9, num_layers=6,
                 dim_feedforward=64, dropout=0.3, norm_first=True, batch_first=True):
        super().__init__(num_classes, hidden_dim, num_heads, num_layers, dim_feedforward, dropout,
                         norm_first, batch_first)
        del self.positional_encoder
        self.rpe = RelativePositionalEncoding(max_len=300, d_model=hidden_dim)

    def apply_positional_encoding(self, x, padding_mask=None):
        B, T, D = x.shape
        rel_bias = self.rpe(T, T)  # [T(query i), T(key j), D]
        if padding_mask is None:
            keep = torch.ones(B, T, dtype=x.dtype, device=x.device)
        else:
            keep = (~padding_mask).to(x.dtype)
        # Mean over the clip's own keys: [B, T, D].
        pos_bias = torch.einsum("bj,ijd->bid", keep, rel_bias) / keep.sum(1).clamp(min=1)[:, None, None]
        return x + pos_bias

    def forward(self, x, padding_mask=None, return_tokens=False):
        batch_size, seq_len, feat_dim = x.size()

        x = self.dropout_p(x)
        x = self.apply_importance_mask(x, padding_mask)
        x = self.apply_positional_encoding(x, padding_mask)

        cls_tokens = self.cls_token.expand(batch_size, 1, feat_dim)
        x = torch.cat([cls_tokens, x], dim=1)

        if padding_mask is not None:
            cls_padding = torch.zeros((batch_size, 1), dtype=torch.bool, device=x.device)
            padding_mask = torch.cat([cls_padding, padding_mask], dim=1)

        x = self.encoder(x, src_key_padding_mask=padding_mask)
        logits = self.linear_class(x[:, 0, :])
        return (logits, x) if return_tokens else logits

# A recurrent pose host, written here (no upstream): a 2-layer bidirectional GRU over the per-frame
# vectors, packed so the padding never enters the recurrence, mean-pooled over the valid frames, and
# a linear classifier. Order enters through the recurrence itself, with no position code at all,
# which is what makes it a third kind of host beside the attention encoders and the GCNs.
# Hidden size per direction is half the input width, so the pooled feature is FEAT_DIM wide.

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BiGRU(nn.Module):
    def __init__(self, num_classes, input_dim=192, hidden_dim=96, num_layers=2, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=num_layers, batch_first=True,
                          bidirectional=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.linear_class = nn.Linear(2 * hidden_dim, num_classes)

    def forward(self, x, padding_mask=None, return_feat=False):
        """`x` [N, T, D], `padding_mask` [N, T] True on padded frames. `return_feat=True` also returns
        the pooled feature the classifier reads, [N, 2 * hidden_dim]."""
        n, t, _ = x.shape
        if padding_mask is None:
            lengths = torch.full((n,), t, dtype=torch.long)
        else:
            lengths = (~padding_mask).sum(1).clamp(min=1).cpu()
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=t)  # zeros past each length
        feat = out.sum(1) / lengths.to(out.device, out.dtype)[:, None]
        logits = self.linear_class(self.dropout(feat))
        return (logits, feat) if return_feat else logits

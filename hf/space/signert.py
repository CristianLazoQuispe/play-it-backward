"""SignERT ("PocketSign" in the paper): the pose transformer the demo runs.

Minimal copy of `src/playbackward/models/slr/signert.py` (itself vendored from the authors' earlier
SignLanguageRecognition code), inference path only. Parameter names and arithmetic are unchanged, so
the paper's checkpoints load with `load_state_dict(strict=True)`.
"""

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 2000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.d_model = d_model
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))
        self.scale = math.sqrt(self.d_model)

    def forward(self, x):
        return self.dropout(x * self.scale + self.pe[:, : x.size(1)])


class SignERT(nn.Module):
    def __init__(self, num_classes, hidden_dim=108, num_heads=9, num_layers=6,
                 dim_feedforward=64, dropout=0.3, norm_first=True, batch_first=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.positional_encoder = PositionalEncoding(hidden_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads,
                                       dim_feedforward=dim_feedforward, dropout=dropout,
                                       activation="gelu", norm_first=norm_first,
                                       batch_first=batch_first),
            num_layers=num_layers)
        self.importance_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid())
        self.linear_class = nn.Linear(hidden_dim, num_classes)
        self.dropout_p = nn.Dropout(0.1)

    def apply_importance_mask(self, x, padding_mask=None):
        if padding_mask is None:
            pooled = x.mean(dim=1, keepdim=True)
        else:
            keep = (~padding_mask).unsqueeze(-1).to(x.dtype)
            pooled = (x * keep).sum(dim=1, keepdim=True) / keep.sum(dim=1, keepdim=True).clamp(min=1)
        return x * self.importance_predictor(pooled)

    def forward(self, x, padding_mask=None):
        batch_size, _, feat_dim = x.size()
        x = self.dropout_p(x)
        x = self.apply_importance_mask(x, padding_mask)
        x = self.positional_encoder(x)
        x = torch.cat([self.cls_token.expand(batch_size, 1, feat_dim), x], dim=1)
        if padding_mask is not None:
            cls_padding = torch.zeros((batch_size, 1), dtype=torch.bool, device=x.device)
            padding_mask = torch.cat([cls_padding, padding_mask], dim=1)
        x = self.encoder(x, src_key_padding_mask=padding_mask)
        return self.linear_class(x[:, 0, :])


def build_pocketsign(num_classes: int = 2731) -> SignERT:
    """The exact configuration of `inference/playbackward_inference.py::load_model`."""
    return SignERT(num_classes=num_classes, hidden_dim=192, num_heads=64, num_layers=6,
                   dim_feedforward=1024, dropout=0.3, norm_first=True, batch_first=True)

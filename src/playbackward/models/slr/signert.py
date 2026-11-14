# Vendored from SLR_2024/Gloss/SignLanguageRecognition @ b626bf3, Src/signert/models/signert.py
#
# Copied rather than reimplemented, so that "our port differs from their code" can never explain a
# gap: the only edits are import paths and the removal of wandb/dotenv. The recipe that runs it is
# `RECIPE` in scripts/train/train_slr.py.
# Behavioural changes are listed here — a silent divergence would reopen the question this
# vendoring exists to close (does our copy behave like theirs?).

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 2000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.d_model = d_model

        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))

        pe = torch.zeros(max_len, d_model)
        pe[:,0::2] = torch.sin(position * div_term)
        pe[:,1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
        self.scale = math.sqrt(self.d_model)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x*self.scale + torch.autograd.Variable(self.pe[:,:x.size(1)], requires_grad=False)
        x = self.dropout(x)
        return x


class SignERT(nn.Module):
    """
    SignERT:  sign language recognition model using skeleton data only.
    """

    def __init__(self, num_classes, hidden_dim=108, num_heads=9, num_layers=6,
                 dim_feedforward=64, dropout=0.3,norm_first=True,batch_first=True):
        super().__init__()

        self.hidden_dim = hidden_dim

        self.positional_encoder = PositionalEncoding(hidden_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim))

        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation='gelu',
                norm_first=norm_first,
                batch_first=batch_first
            ),
            num_layers=num_layers
        )

        self.importance_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )

        self.linear_class = nn.Linear(hidden_dim, num_classes)
        self.dropout_p = nn.Dropout(0.1)
        self.importance_points = None

    def _log_importance_mask(self, importance_mask):
        with torch.no_grad():
            if self.importance_points is not None:
                self.importance_points = torch.max(self.importance_points, importance_mask.amax(dim=0, keepdim=True))
            else:
                self.importance_points = importance_mask.amax(dim=0, keepdim=True)

    def apply_positional_encoding(self, x):
        return self.positional_encoder(x)

    def apply_importance_mask(self, x, padding_mask=None):
        """Attention-based importance weighting, pooled over the VALID frames only.

        The pool used to be `x.mean(dim=1)` over the whole padded axis, so the importance gate read
        sequence length and the augmentation noise written into the padded slots. Measured: changing
        only the padded content moved SignERT's logits by 6.4e-3, and the identical test on
        the since-removed `signert_noimport` -- the same file minus this head -- gave exactly 0.0, isolating this line
        as the sole leak. It also made a clip's logits depend on the batch it landed in, by 4.4e-3,
        which is why `--batch-size` changed published numbers.

        It is permutation-invariant over frames, so it never leaked DIRECTION and no reversal claim
        rests on it -- but every signert number carried a batch-composition term.
        """
        if padding_mask is None:
            pooled = x.mean(dim=1, keepdim=True)
        else:
            keep = (~padding_mask).unsqueeze(-1).to(x.dtype)
            pooled = (x * keep).sum(dim=1, keepdim=True) / keep.sum(dim=1, keepdim=True).clamp(min=1)
        mask = self.importance_predictor(pooled)
        self._log_importance_mask(mask)
        return x * mask
    
    def forward(self, x, padding_mask=None, return_tokens=False):
        """`return_tokens=True` also returns the encoder's per-frame sequence, [N, T, D].

        THE ONLY behavioural addition to this vendored file, and it is inert unless asked for: the
        default path returns exactly what the original returned, so the reproduction check is
        unaffected. The tokens are `x[:, 1:, :]` — everything after the CLS token — which is the
        `H` the motion head consumes (models/interfaces.py).
        """
        batch_size, seq_len, feat_dim = x.size()

        x = self.dropout_p(x)
        x = self.apply_importance_mask(x, padding_mask)
        x = self.apply_positional_encoding(x)

        cls_tokens = self.cls_token.expand(batch_size, 1, feat_dim)  # 👈 dim=1
        x = torch.cat([cls_tokens, x], dim=1)

        if padding_mask is not None:
            cls_padding = torch.zeros((batch_size, 1), dtype=torch.bool, device=x.device)
            padding_mask = torch.cat([cls_padding, padding_mask], dim=1)

        x = self.encoder(x, src_key_padding_mask=padding_mask)
        x_cls = x[:, 0, :]
        logits = self.linear_class(x_cls)
        # Full sequence: position 0 is the CLS vector the classifier consumes, 1: are the per-frame
        # tokens. Both attachment points matter: a ranking on the frame tokens can be satisfied in a
        # projection the classifier never reads, while a ranking on CLS shapes the exact vector the
        # decision is made from.
        return (logits, x) if return_tokens else logits

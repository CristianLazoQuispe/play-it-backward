"""The ranking term (L_rank) in torch. Its job is to reproduce `losses/ranking.py` exactly."""

from __future__ import annotations

EPS = 1e-12


def _f32(*tensors):
    """Upcast to at least float32 for the reduction. `-> tuple` (or the tensor, if one is given)."""
    import torch

    out = tuple(t.float() if t.dtype in (torch.float16, torch.bfloat16) else t for t in tensors)
    return out[0] if len(out) == 1 else out


def ranking_term(s_pos, s_neg, gamma: float, tau: float):
    """Ranking loss over a batch. Both inputs are `[N]` tensors; returns a scalar."""
    import torch.nn.functional as F

    if tau <= 0:
        raise ValueError(f"tau must be > 0; got {tau}")
    if s_pos.dim() != 1 or s_neg.dim() != 1 or s_pos.shape != s_neg.shape:
        raise ValueError(f"expected two matching [N] tensors; got {tuple(s_pos.shape)} and "
                         f"{tuple(s_neg.shape)}")
    s_pos, s_neg = _f32(s_pos, s_neg)
    per_sample = F.softplus((s_neg - s_pos + gamma) / tau)
    # `sum / clamp(N)` rather than `mean()`: an empty batch returns 0.0 attached to the graph, as
    # the numpy oracle does, instead of NaN.
    return per_sample.sum() / max(per_sample.numel(), 1)


def cosine_similarity(a, b):
    """Row-wise cosine between two `[N, D]` batches -> `[N]`."""
    import torch.nn.functional as F
    a, b = _f32(a, b)
    return F.cosine_similarity(a, b, dim=1, eps=EPS)


def odd_budget_floor(q, q_rev, kappa: float):
    """Marginal floor on the batch's odd energy fraction. Twin of `playbackward.odd_budget_floor`."""
    import torch

    if not 0.0 <= kappa <= 1.0:
        raise ValueError(f"kappa is an energy FRACTION and must lie in [0, 1]; got {kappa}")
    q, q_rev = _f32(q, q_rev)
    e, o = (q + q_rev) / 2.0, (q - q_rev) / 2.0
    en_e = (e ** 2).sum(dim=1)
    en_o = (o ** 2).sum(dim=1)
    # Branched, not clamped -- see the numpy twin. A clamp binds once the SQUARES fall below EPS.
    total = en_o + en_e
    safe = torch.where(total > 0, total, torch.ones_like(total))
    mean_f = torch.where(total > 0, en_o / safe, torch.zeros_like(total)).mean()
    return {"mean_f": mean_f, "total": (kappa - mean_f).clamp(min=0.0) ** 2}


def view_commitment(q, q_other):
    """Commitment on a second view, in torch. Twin of `playbackward.view_commitment`."""
    c = cosine_similarity(q, q_other)
    return {"mean_cos": c.mean(), "mean_abs_cos": c.abs().mean(),
            "total": ((1.0 - c ** 2) ** 2).mean()}

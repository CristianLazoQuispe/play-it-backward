"""The matched family's two training helpers, shared by `scripts/train/train_slr.py` and
`scripts/train/train_video.py`: the auxiliary weights of an arm, and the BatchNorm guard the three
unlabelled forwards run under. Torch is imported inside the guard, so `import playbackward` stays numpy-only.
"""

from __future__ import annotations


def auxiliary_weights(spec: dict, lambda_aux: float, kappa: float) -> dict:
    """The two weights the auxiliary carries. `-> {"reverse", "budget"}`."""
    if kappa <= 0:
        raise ValueError(f"kappa must be > 0 to scale the budget weight; got {kappa}")
    return {"reverse": lambda_aux, "budget": lambda_aux / kappa ** 2}


class batchnorm_eval:
    """BatchNorm layers in eval mode for the forwards inside the block; everything else untouched."""

    def __init__(self, model):
        import torch
        kinds = (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)
        self.layers = [m for m in model.modules() if isinstance(m, kinds) and m.training]

    def __enter__(self):
        for m in self.layers:
            m.eval()
        return self

    def __exit__(self, *exc):
        for m in self.layers:
            m.train()
        return False

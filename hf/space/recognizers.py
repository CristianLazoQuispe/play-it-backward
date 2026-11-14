"""The paper's three pose recognizers on ASL-Citizen (2,731 glosses), seed 379, two arms each.

Each host reads the same 96-point clip (`pose96.preprocess`, `[T, 192]`) the way its evaluation
loader did in the paper:

- PocketSign reads the whole clip (at most 300 frames); the reversed clip is the clip played backward.
- TGCN and GCN-BERT read a fixed 50-frame window: the CENTRED window of a longer clip, or the clip
  followed by zero padding. The reversed clip reverses time inside that window's valid frames
  (`reverse_padded_batch` in the repository), so both directions see the same 50 frames.

Arms: CE (reference) = `M0`, + reverse negative = `M4s`. TGCN and GCN-BERT use the runs trained with
the BatchNorm fix (`_bnfix`) for the auxiliary arm, as in the paper.
"""

from __future__ import annotations

import os
from functools import cache
from pathlib import Path

import numpy as np
import torch

WINDOW = 50
SEED = 379

HOSTS = {
    "pocketsign": {"label": "PocketSign", "dir": "pocketsign", "file": "signert", "window": None},
    "tgcn": {"label": "TGCN", "dir": "tgcn", "file": "pose_tgcn_v2", "window": WINDOW},
    "gcn_bert": {"label": "GCN-BERT", "dir": "gcn_bert", "file": "gcn_bert", "window": WINDOW},
}
ARMS = {
    "ce": {"short": "CE (reference)", "arm": "M0"},
    "revneg": {"short": "+ reverse negative", "arm": "M4s"},
}
# model key -> (host, arm)
MODEL_KEYS = [f"{h}/{a}" for h in HOSTS for a in ARMS]


def label(key: str) -> str:
    h, a = key.split("/")
    return f"{HOSTS[h]['label']}, {ARMS[a]['short']}"


def checkpoint_path_in_repo(key: str) -> str:
    h, a = key.split("/")
    host, arm = HOSTS[h], ARMS[a]["arm"]
    tag = "_rerun_bnfix" if (host["window"] and arm != "M0") else "_rerun"
    return f"pose_aslcitizen2731/{host['dir']}/{arm}_{host['file']}_ASLCitizen2731_seed{SEED}{tag}_best.pth"


def _build(host: str, num_classes: int):
    if host == "pocketsign":
        from signert import build_pocketsign

        return build_pocketsign(num_classes)
    if host == "tgcn":
        from pose_tgcn import GCN_muti_att

        return GCN_muti_att(num_class=num_classes, input_feature=2 * WINDOW, hidden_feature=200,
                            num_stage=20, p_dropout=0.3)
    if host == "gcn_bert":
        from gcn_bert import GCN_BERT

        return GCN_BERT(num_classes=num_classes, hidden_features=2, seq_len=WINDOW, num_joints=96)
    raise KeyError(host)


def resolve(key: str, models_repo: str, local_dir: str | None = None) -> str:
    """Local path of a checkpoint: `local_dir/<repo path>` when given, else downloaded from the Hub."""
    rel = checkpoint_path_in_repo(key)
    if local_dir:
        return str(Path(local_dir) / rel)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(models_repo, filename=rel, token=os.environ.get("HF_TOKEN"))


@cache
def get_model(key: str, models_repo: str, local_dir: str | None, num_classes: int):
    host = key.split("/")[0]
    ckpt = torch.load(resolve(key, models_repo, local_dir), map_location="cpu", weights_only=True)
    net = _build(host, num_classes)
    net.load_state_dict(ckpt["model"])
    return net.eval()


def _window(x: np.ndarray) -> tuple[np.ndarray, int]:
    """`[T, 192]` -> (`[50, 192]`, number of valid frames). Centred crop, or zero padding at the end."""
    t = len(x)
    out = np.zeros((WINDOW, x.shape[1]), dtype=np.float32)
    if t >= WINDOW:
        s = (t - WINDOW) // 2
        out[:] = x[s:s + WINDOW]
        return out, WINDOW
    out[:t] = x
    return out, t


def inputs(host: str, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(forward input, reversed input) for `host`, both `[T', 192]`."""
    if HOSTS[host]["window"] is None:
        return x, np.ascontiguousarray(x[::-1])
    w, n = _window(x)
    r = w.copy()
    r[:n] = w[:n][::-1]
    return w, r


@torch.no_grad()
def classify(net, x: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(0)
    mask = (t == 0).all(dim=2)  # padding frames are all-zero (a real frame is centred at -0.5)
    return torch.softmax(net(t, mask), dim=1)[0].numpy()


def run_all(x: np.ndarray, keys, models_repo: str, local_dir: str | None, num_classes: int) -> dict:
    """`{key: {"forward": probs, "reversed": probs}}` for each model key."""
    out = {}
    for key in keys:
        host = key.split("/")[0]
        net = get_model(key, models_repo, local_dir, num_classes)
        f, r = inputs(host, x)
        out[key] = {"forward": classify(net, f), "reversed": classify(net, r)}
    return out

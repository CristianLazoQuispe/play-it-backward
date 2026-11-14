"""The ASL-Citizen ST-GCN (Yan et al., AAAI 2018, as trained by Desai et al., NeurIPS 2023 D&B) on
the pose contract: `forward(x [N, T, 192], padding_mask [N, T] bool) -> logits`, or `(logits, pooled
[N, 256])` with `return_feat=True`. Trained from scratch here; the released weights are read only by
`scripts/eval/eval_external_checkpoint.py`.

Nothing of the model is copied. `STGCN` and `FC` are imported from the asset `asl_citizen_code`
(configs/assets.yaml, MIT), and the 27-node graph is `eval_external_checkpoint.STGCN_GRAPH`, the one
copy of the authors' edge list in this tree.

Input. The authors feed 27 MediaPipe Holistic joints; `NODES` names the points96 row that IS each of
them (same anatomical landmark, COCO-WholeBody and MediaPipe share the 21-point hand), so no joint is
approximated. Coordinates are the dataloader's (`KeypointNormalizer`, the unit box every pose host
reads), not their per-clip shoulder normalisation; the model's own `data_bn` sees them first.

Length. The model pools over time, so its logits depend on how far a clip is padded; the adapter
owns a fixed window of 128 frames (theirs) built from each clip's valid frames:
- shorter clips are zero-padded at the END, as the authors do. `reverse_padded_batch` reverses the
  valid frames and keeps the padding where it is, so a view and its reverse are padded on the same
  frames and the adapter commutes with it exactly;
- longer clips are subsampled with `playbackward.preprocessing.reversal_torch.symmetric_indices`
  instead of the authors' accumulator (`eval_external_checkpoint.stgcn_selection`), which is not its
  own mirror: from 300 frames it keeps 0, 2, 4, 7, 9 ... 288, 290, 292, 295, 297, so a clip and its
  reverse would not hold the same frames (the border cue, docs/paper/protocol.md).

BatchNorm. `data_bn` plus two `BatchNorm2d` per block: the loop runs the three unlabelled views
under `batchnorm_eval`; nothing to do here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from playbackward.preprocessing.reversal_torch import symmetric_indices

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts" / "eval") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "eval"))
from eval_external_checkpoint import HOSTS, STGCN_GRAPH  # noqa: E402

CODE = HOSTS["stgcn_asl_citizen"]["code"]           # <asset asl_citizen_code>/ST-GCN
if not (CODE / "architecture" / "st_gcn.py").is_file():
    raise FileNotFoundError(f"asset asl_citizen_code is not at {CODE} (configs/assets.yaml)")
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
from architecture.fc import FC  # noqa: E402
from architecture.st_gcn import STGCN  # noqa: E402

NUM_FRAMES = 128
FEAT_DIM = 256                                       # STGCN's n_out_features

# ST-GCN node (the authors' `keypoints` over [body 0-32, left hand 33-53, right hand 54-74]) ->
# points96 row, 0-based in data/layouts/points_96.csv. Node 7 and node 17 are the HAND model's wrist
# (Holistic hand point 0), hence `*_hand_root`, not the body's `*_wrist`.
NODES = [
    0,    # node 0:  body 0   nose                 -> nose
    1,    # node 1:  body 2   left eye             -> left_eye
    2,    # node 2:  body 5   right eye            -> right_eye
    5,    # node 3:  body 11  left shoulder        -> left_shoulder
    6,    # node 4:  body 12  right shoulder       -> right_shoulder
    7,    # node 5:  body 13  left elbow           -> left_elbow
    8,    # node 6:  body 14  right elbow          -> right_elbow
    11,   # node 7:  left hand 0   wrist           -> left_hand_root
    15,   # node 8:  left hand 4   thumb tip       -> left_thumb4
    16,   # node 9:  left hand 5   index MCP       -> left_forefinger1
    19,   # node 10: left hand 8   index tip       -> left_forefinger4
    20,   # node 11: left hand 9   middle MCP      -> left_middle_finger1
    23,   # node 12: left hand 12  middle tip      -> left_middle_finger4
    24,   # node 13: left hand 13  ring MCP        -> left_ring_finger1
    27,   # node 14: left hand 16  ring tip        -> left_ring_finger4
    28,   # node 15: left hand 17  pinky MCP       -> left_pinky_finger1
    31,   # node 16: left hand 20  pinky tip       -> left_pinky_finger4
    32,   # node 17: right hand 0  wrist           -> right_hand_root
    36,   # node 18: right hand 4  thumb tip       -> right_thumb4
    37,   # node 19: right hand 5  index MCP       -> right_forefinger1
    40,   # node 20: right hand 8  index tip       -> right_forefinger4
    41,   # node 21: right hand 9  middle MCP      -> right_middle_finger1
    44,   # node 22: right hand 12 middle tip      -> right_middle_finger4
    45,   # node 23: right hand 13 ring MCP        -> right_ring_finger1
    48,   # node 24: right hand 16 ring tip        -> right_ring_finger4
    49,   # node 25: right hand 17 pinky MCP       -> right_pinky_finger1
    52,   # node 26: right hand 20 pinky tip       -> right_pinky_finger4
]
assert len(NODES) == len(set(NODES)) == STGCN_GRAPH["num_nodes"]


def window(clip: torch.Tensor, length: int, num: int = NUM_FRAMES) -> torch.Tensor:
    """`[T, ...]` with `length` valid frames first -> `[num, ...]`: the valid frames, subsampled with
    the mirror-symmetric rule when there are more than `num`, zero-padded at the end otherwise."""
    if length > num:
        return clip[symmetric_indices(length, num).to(clip.device)]
    valid = clip[:length]
    return F.pad(valid, (0,) * (2 * (clip.dim() - 1)) + (0, num - length))


class STGCNHost(nn.Module):
    def __init__(self, num_classes: int, dropout: float):
        super().__init__()
        # `dropout` (the shared recipe's 0.3) is not used: the authors' rates are kept, 0 inside the
        # blocks and 0.05 before the classifier (stgcn_training.py).
        self.encoder = STGCN(in_channels=2, graph_args=STGCN_GRAPH, edge_importance_weighting=True)
        self.decoder = FC(n_features=FEAT_DIM, num_class=num_classes, dropout_ratio=0.05)

    def forward(self, x, padding_mask, return_feat: bool = False):
        n, t, d = x.shape
        lengths = (~padding_mask).sum(dim=1).clamp(min=1)
        joints = x.reshape(n, t, d // 2, 2)[:, :, NODES, :]                    # [N, T, 27, 2]
        clips = torch.stack([window(clip, int(length))
                             for clip, length in zip(joints, lengths, strict=True)])
        feat = self.encoder(clips.permute(0, 3, 1, 2).contiguous())           # [N, 2, 128, 27] -> [N, 256]
        logits = self.decoder(feat)
        return (logits, feat) if return_feat else logits


def build(num_classes: int, dropout: float) -> nn.Module:
    return STGCNHost(num_classes, dropout)

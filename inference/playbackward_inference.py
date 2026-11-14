"""Load a trained PocketSign model (CE or + reverse negative), feed it a clip and the SAME clip played
backwards, read both answers."""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from playbackward.config import asl_citizen  # noqa: E402

log = logging.getLogger("playbackward_inference")

RUNS = asl_citizen().outputs_dir / "runs_slr"
SPLIT_DIR = asl_citizen().pose96_split_dir

# ---------------------------------------------------------------------------------------------
# The trained models.
#
# Two arms, three seeds each, all trained on the FULL ASL-Citizen vocabulary (2,731 glosses) for
# 200 epochs with identical data, identical schedule and identical hyperparameters -- the `_rerun`
# runs, trained with border-safe preprocessing and augmentation (docs/paper/protocol.md, the border
# check). The ONLY difference between the arms is the loss:
#
#   M0   cross-entropy alone (four views, lambda = 0).         <- CE (reference)
#   M4s  the same, plus the reverse negative.                  <- + reverse negative
#
# A seed is a different random initialisation of the same recipe. The paper reports seed 379; seeds
# 500 and 42 are extra runs, not reported in the paper (`supplementary/` on Hugging Face). The
# numbers of each run are in its record, `{stem}.json` beside the checkpoint (`best.top1`,
# `best.same_top1_rate`, ...); the test split was read once on them.
# ---------------------------------------------------------------------------------------------
MODELS = {
    "baseline-379": {"arm": "M0", "seed": 379},
    "baseline-500": {"arm": "M0", "seed": 500},
    "baseline-42": {"arm": "M0", "seed": 42},
    "revneg-379": {"arm": "M4s", "seed": 379},
    "revneg-500": {"arm": "M4s", "seed": 500},
    "revneg-42": {"arm": "M4s", "seed": 42},
}
DATASET = "ASLCitizen2731"
TAG = "_rerun"
NUM_CLASSES = 2731


def checkpoint_path(name: str) -> Path:
    """Where `name`'s weights live. Raises with the available names rather than a bare KeyError."""
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}. Available: {', '.join(sorted(MODELS))}")
    spec = MODELS[name]
    return RUNS / f"{spec['arm']}_signert_{DATASET}_seed{spec['seed']}{TAG}_best.pth"


def load_model(name: str, device: str = "cuda:0"):
    """`-> (net, vocabulary)`. The net is in eval mode; the vocabulary is a list of 2,731 glosses."""
    import torch

    from playbackward.models.slr.signert import SignERT

    path = checkpoint_path(name)
    if not path.exists():
        raise FileNotFoundError(f"no checkpoint for {name!r} at {path}")
    if not path.with_name(path.name.replace("_best.pth", ".json")).exists():
        log.warning("%s has no run record: it has NOT finished training and its weights are the "
                    "best epoch so far, not the selected model", name)

    device_t = torch.device(device if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(path, map_location=device_t, weights_only=True)
    net = SignERT(num_classes=NUM_CLASSES, hidden_dim=192, num_heads=64, num_layers=6,
                  dim_feedforward=1024, dropout=0.3, norm_first=True, batch_first=True)
    net.load_state_dict(ckpt["model"])
    net = net.to(device_t).eval()
    log.info("%s (%s seed %d) -- epoch %d, best val top-1 %.4f",
             name, MODELS[name]["arm"], MODELS[name]["seed"], ckpt["epoch"], ckpt["best"]["top1"])
    return net, _vocabulary()


@dataclass
class Clips:
    """A batch of clips and everything needed to interpret it."""

    keypoints: object
    mask: object
    labels: object
    names: list[str]

    def __len__(self) -> int:
        return len(self.names)


_LOADER_CACHE: dict[str, object] = {}


def _vocabulary() -> list[str]:
    """The gloss list in the model's column order, rebuilt from the training split."""
    import h5py

    if "vocab" not in _LOADER_CACHE:
        with h5py.File(SPLIT_DIR / f"{DATASET}_96-Train.hdf5", "r") as fh:
            _LOADER_CACHE["vocab"] = sorted({fh[k]["label"][()].decode() for k in fh})
    return _LOADER_CACHE["vocab"]


def _build_loader(split: str, device):
    """The evaluation pipeline training used -- the same filters, augmentation off, shuffle off."""
    import torch

    from playbackward.slr import dataloader as slr_loader

    if split in _LOADER_CACHE:
        return _LOADER_CACHE[split]
    ns = SimpleNamespace(
        model_name="signert", num_classes=NUM_CLASSES, epochs=1, batch_size=32, num_workers=4,
        training_set_path=str(SPLIT_DIR / f"{DATASET}_96-Train.hdf5"),
        validation_set_path=str(SPLIT_DIR / f"{DATASET}_96-Val.hdf5"),
        testing_set_path=str(SPLIT_DIR / f"{DATASET}_96-Test.hdf5"),
        lr=1e-3, weight_decay=1e-3, optimizer="adamw", scheduler="cosine",
        label_smoothing=0.2, loss_weighted_factor=0, clip_grad_max_norm=0.5, dropout=0.3,
        train_augmentation=0, val_augmentation=0, test_augmentation=0,
        n_spatial_aug=0, n_temporal_aug=0, allow_flip=0, drophand_first=0,
        gaussian_mean=0.0, gaussian_std=0.0, use_mixup=0, use_normalization=0, use_clamp=0,
        use_filter_hands=1, hand_threshold=0.25, use_filter_zeros=1, zero_threshold=0.75,
        use_filter_mov=1, mov_threshold=0.0005,
        train_balance=0, train_factor_balance=1, val_balance=0, val_factor_balance=1,
        test_balance=0, test_factor_balance=1, use_curriculum=0, curriculum_inv=0,
    )
    g = torch.Generator().manual_seed(379)
    _, _, _, val_loader, _, eval_loader, _ = slr_loader.prepare_datasets(ns, g=g, device=device)
    _LOADER_CACHE[split] = val_loader if split == "val" else eval_loader
    return _LOADER_CACHE[split]


def load_clips(split: str = "val", glosses: list[str] | None = None, device: str = "cuda:0"):
    """Every clip of `glosses` in `split`. `glosses=None` loads the whole split."""
    import torch

    vocab = _vocabulary()
    if glosses is not None:
        wanted = [g.strip().upper() for g in glosses]
        missing = sorted(set(wanted) - set(vocab))
        if missing:
            raise KeyError(f"not glosses of {DATASET}: {', '.join(missing)}")
        keep = {vocab.index(g) for g in wanted}
    else:
        keep = None

    device_t = torch.device(device if torch.cuda.is_available() else "cpu")
    loader = _build_loader(split, device_t)
    chunks: list[tuple] = []
    width = 0
    for inputs, masks, labels, names, _ in loader:
        sel = torch.ones(len(labels), dtype=torch.bool) if keep is None \
            else torch.tensor([int(y) in keep for y in labels])
        if not bool(sel.any()):
            continue
        chunks.append((inputs[sel], masks[sel], labels[sel],
                       [n for n, s in zip(names, sel.tolist(), strict=True) if s]))
        width = max(width, inputs.shape[1])
    if not chunks:
        raise ValueError(f"no clips of {glosses} in the {split} split")

    # Batches are padded to their own longest clip, so they have to be re-padded to a common width
    # before they can be concatenated. Padding is appended, never prepended -- see `reverse`.
    def pad(x, mask):
        if x.shape[1] == width:
            return x, mask
        extra = width - x.shape[1]
        x = torch.nn.functional.pad(x, (0, 0, 0, extra))
        mask = torch.nn.functional.pad(mask, (0, extra), value=True)
        return x, mask

    padded = [pad(x, m) + (y, n) for x, m, y, n in chunks]
    return Clips(keypoints=torch.cat([p[0] for p in padded]),
                 mask=torch.cat([p[1] for p in padded]),
                 labels=torch.cat([p[2] for p in padded]),
                 names=[n for p in padded for n in p[3]])


def reverse(clips: Clips) -> Clips:
    """The same clips with time running backwards. Labels and names are unchanged."""
    from playbackward.preprocessing.reversal_torch import reverse_padded_batch

    return Clips(keypoints=reverse_padded_batch(clips.keypoints, clips.mask),
                 mask=clips.mask, labels=clips.labels, names=clips.names)


def predict(net, clips: Clips, batch_size: int = 64):
    """Probabilities over the 2,731 glosses, one row per clip. `-> torch [n, 2731]` on the CPU."""
    import torch

    device = next(net.parameters()).device
    out = []
    with torch.no_grad():
        for i in range(0, len(clips), batch_size):
            x = clips.keypoints[i:i + batch_size].to(device)
            m = clips.mask[i:i + batch_size].to(device)
            out.append(torch.softmax(net(x, m), dim=1).cpu())
    return torch.cat(out)


def top_k(probs, vocabulary: list[str], k: int = 5) -> list[list[tuple[str, float]]]:
    """`[[(gloss, probability), ...k], ...one list per clip]`, highest first."""
    values, indices = probs.topk(k, dim=1)
    return [[(vocabulary[int(j)], float(v)) for j, v in zip(row_i, row_v, strict=True)]
            for row_i, row_v in zip(indices, values, strict=True)]


def rank_of(probs, vocabulary: list[str], gloss: str):
    """Position of `gloss` in each clip's ranking, 1 = the model's first answer. `-> torch [n]`."""
    column = vocabulary.index(gloss.strip().upper())
    return 1 + (probs > probs[:, column].unsqueeze(1)).sum(dim=1)


# ---------------------------------------------------------------------------------------------
# The original videos.
#
# The models never see pixels -- they see 96 keypoints per frame, extracted offline. The videos are
# here for FIGURES: to show a reader what the sign looks like next to what the model answered.
# ---------------------------------------------------------------------------------------------
VIDEO_DIR = asl_citizen().video_dir
METADATA = asl_citizen().metadata_csv
LAYOUT_DIR = REPO_ROOT / "data" / "layouts"


def video_path(clip_name: str) -> Path:
    """The .mp4 a clip came from. `clip_name` is an entry of `Clips.names`."""
    text = str(clip_name)
    cut = text.lower().rfind(".mp4")
    if cut == -1:
        raise ValueError(f"no .mp4 in clip name {clip_name!r}")
    path = VIDEO_DIR / Path(text[: cut + 4]).name
    if not path.exists():
        raise FileNotFoundError(f"video not found: {path}")
    return path


def skeleton_layout():
    """`(connections, colors)` for drawing the 96 keypoints. Indices are 0-based into V."""
    import csv as _csv

    connections, colors = [], []
    with (LAYOUT_DIR / "connections_96.csv").open(newline="") as fh:
        for row in _csv.DictReader(fh):
            connections.append((int(row["origin"]) - 1, int(row["target"]) - 1))
            colors.append(tuple(int(v) / 255 for v in row["color"].strip("()").split(",")))
    return connections, colors


def as_joints(keypoints):
    """`[T, 192] -> [T, 96, 2]`, the (x, y) the model reads."""
    return keypoints.reshape(keypoints.shape[0], 96, 2)


# The sentinel an undetected keypoint carries in the tensors the model reads.
#
# The extractor writes an undetected point as (0, 0) in raw image space. This pipeline centres the
# coordinates into [-0.5, 0.5], which MOVES the sentinel to the corner: (-0.5, -0.5). Measured over
# 74 clips of six glosses, 21,423 points sit at exactly (-0.5, -0.5) and NOT ONE point has only one
# of its coordinates there, which is what makes the pair unambiguous rather than a coincidence.
#
# This is the same fix as `valid_keypoint_mask` in the pose-estimation utilities the extractor
# comes from, whose docstring warns about exactly this: the near-origin heuristic
# `(x + y) / 2 < thr` "breaks once the sentinels have been moved by centering/augmentation".
# Reimplemented in three lines rather than vendoring the library, which would pull cv2 into a
# module that otherwise needs none.
SENTINEL = -0.5


def valid_keypoint_mask(joints, sentinel: float = SENTINEL):
    """Boolean mask of DETECTED keypoints. `[..., K, 2] -> [..., K]`."""
    import numpy as np

    x, y = np.asarray(joints)[..., 0], np.asarray(joints)[..., 1]
    return ~(np.isclose(x, sentinel) & np.isclose(y, sentinel))


def frame_count(path: Path) -> int:
    """How many frames the video actually has, so a figure can say `20 of 85` and not `20 of 20`."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    return total


def _hand_indices():
    """(left, right) keypoint indices as `slr/dataset.py` builds them: a hand block plus its wrist."""
    import csv as _csv

    rows = list(_csv.DictReader((LAYOUT_DIR / "points_96.csv").open()))
    left = [i for i, r in enumerate(rows)
            if r["Section"] == "leftHand" or (r["Section"] == "pose" and r["Key"] == "left_wrist")]
    right = [i for i, r in enumerate(rows)
             if r["Section"] == "rightHand" or (r["Section"] == "pose" and r["Key"] == "right_wrist")]
    return left, right


def source_frame_indices(clip_name: str, split: str = "test"):
    """Which VIDEO frame each row of the model's input came from. `-> np.ndarray [T_model]`.

    `split` is the split the clip belongs to (`"train"`, `"val"` or `"test"`): its raw pose is read from
    `{DATASET}_96-{Split}.hdf5`."""
    import h5py
    import numpy as np

    from playbackward.slr.filtering import FilteringPose

    text = str(clip_name)
    with h5py.File(SPLIT_DIR / f"{DATASET}_96-{split.capitalize()}.hdf5", "r") as fh:
        raw = None
        for key in fh:
            entry = fh[key]
            stored = entry["video_name"][()].decode() + "-" + entry["label"][()].decode()
            if stored == text:
                raw = np.array(entry["data"]).transpose(0, 2, 1)
                break
    if raw is None:
        raise KeyError(f"no raw clip for {clip_name!r} in the {split} split")

    left, right = _hand_indices()
    filters = FilteringPose(left_hand_idxs=left, right_hand_idxs=right)
    keep = np.arange(raw.shape[0])
    raw, mask = filters.filter_frames_with_visible_hands(raw, 0.25)
    keep = keep[mask]
    raw, mask = filters.filter_invalid_frames(raw, threshold=0.75)
    keep = keep[mask]
    raw, mask = filters.filter_frames_by_motion(raw, motion_threshold=0.0005)
    return keep[mask]


def read_frames_at(path: Path, indices):
    """The video's frames at exactly `indices`. `-> list[np.ndarray [H, W, 3]]` RGB."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    frames = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if ok:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    if not frames:
        raise ValueError(f"no frames decoded from {path}")
    return frames

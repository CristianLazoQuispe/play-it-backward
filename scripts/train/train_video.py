#!/usr/bin/env python3
"""The same experiment on RGB video instead of pose, on the same clips.

    python scripts/train/train_video.py --model videomae_base --arm M0 --dry-run
    python scripts/train/train_video.py --model videomae_base --arm M4s --seed 379 --device cuda:2
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "train"))

from playbackward.config import asl_citizen  # noqa: E402
from playbackward.datasets.video import ClipSource  # noqa: E402
from playbackward.losses.matched import auxiliary_weights, batchnorm_eval  # noqa: E402

log = logging.getLogger("train_video")

SPLIT_DIR = asl_citizen().pose96_split_dir
OUT = asl_citizen().outputs_dir / "runs_video"

# The transformers-backed host. `docs/paper/protocol.md` names VideoMAE as the untested cell in as many
# words -- "the paper's own Tab. 5 uses VideoJEPA and VideoMAE at ViT-S/B/L/H ... and that row was
# never run here". It carries the geometry it was pretrained at: VideoMAE's tubelet is 2 frames, so
# 16 is not a tunable, and the checkpoint runs at 16, 32 or 64 (verified) because its position
# embeddings are sinusoidal.
HF_MODELS = {
    "videomae_base":  dict(repo="MCG-NJU/videomae-base-finetuned-kinetics",  frames=16, size=224,
                           batch=8, layout="btchw", key="pixel_values"),
}
ALL_MODELS = tuple(HF_MODELS)
# ImageNet statistics: the host was pretrained under them. Getting this wrong is a silent few points.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# An earlier recipe used lr 1e-4 on every parameter, weight_decay 1e-4, no gradient clipping and
# early stopping at patience 15. It overfitted by epoch 10 (train loss 0.03), stopped the four arms
# at epochs 9, 44, 18 and 15 -- so they were never comparable -- and the reverse-negative arm
# diverged outright at epoch 20, from top-1 0.610 to 0.029. None of that is a result about a loss;
# it is a transfer-learning recipe that does not hold a Kinetics-400 initialisation still. These are
# the corrected defaults.
# The FROZEN video recipe, field for field. It used to hold
# frames=16, lr=3e-5 and head_lr_mult=10 -- three fields that contradicted the frozen recipe, so
# every real run carried explicit overrides and any launch that forgot one silently trained a
# different model. That is not hypothetical: an early set of runs omitted --lr and --head-lr-mult,
# ran at 3e-5 with a 10x head, and came back 10 points under its own reference on every cell; those
# runs were discarded.
#
# `batch` is 8 here and the decision-log entry says 6; the seven reference runs recorded 8 in their
# report.json, so 8 is what reproduces them. The discrepancy is recorded, not silently resolved.
RECIPE = dict(frames=32, size=224, batch=8, lr=3e-4, head_lr_mult=1.0, weight_decay=0.01,
              epochs=40, warmup=3, grad_clip=1.0, workers=6, label_smoothing=0.1, freeze="none")
# Two DIFFERENT constants. They were the same number here while `train_slr.py:295` kept them apart,
# so at epoch 0 step 0 the training negative was drawn on exactly the permutation the evaluation
# uses -- and the two `same_top1_rate_shuffled` columns compared across modalities in the decision
# log were two different instruments under one name. The eval seed matches the pose trainer's.
SHUFFLE_EVAL_SEED = 20260801
SHUFFLE_TRAIN_SEED = 90210000

# The frozen recipe's ViT branch. 3e-4 was carried from a sweep run only on 3D CNNs to a ViT host
# and collapsed videomae_base to a constant prediction.
VIT_LR = 1e-4
VIT_HOSTS = frozenset(HF_MODELS)


def _head_commit() -> str:
    """`git rev-parse HEAD` plus a dirty marker, or "unknown". Read at LAUNCH."""
    import subprocess
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                           check=True, cwd=REPO_ROOT).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                               check=True, cwd=REPO_ROOT).stdout.strip()
        # A run from a dirty tree records a commit that is a lie unless it says so.
        return f"{h}-dirty" if dirty else h
    except Exception:
        return "unknown"


def clip_list(dataset: str, split: str,
              split_dir: Path = SPLIT_DIR) -> tuple[list[str], np.ndarray, list[str]]:
    """(video paths, labels, class names) from the SAME hdf5 the pose runs read."""
    import h5py

    with h5py.File(split_dir / f"{dataset}_96-Train.hdf5", "r") as f:
        classes = sorted({f[k]["label"][()].decode() for k in f})
    idx = {g: i for i, g in enumerate(classes)}
    paths, labels = [], []
    with h5py.File(split_dir / f"{dataset}_96-{split}.hdf5", "r") as f:
        for k in f:
            paths.append(f[k]["video_name"][()].decode())
            labels.append(idx[f[k]["label"][()].decode()])
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} mp4 files absent, first: {missing[0]}")
    return paths, np.asarray(labels), classes


def as_sources(paths: list[str]) -> list[ClipSource]:
    """Whole video files as `ClipSource`s -- the ASL-Citizen clip list in the form `VideoClips` reads, the
    same form the CiA reader hands over with a span."""
    return [ClipSource(Path(p).stem, Path(p), "video", None, None, "", "", 0) for p in paths]


# The trainer's split names against the authors' -- CiA publishes train and validation only.
CIA_SPLIT = {"Train": "train", "Val": "validation"}
MANIFESTS = ("ssv2", "charades", "epic")


def clips_for(a, split: str) -> tuple[list[ClipSource], np.ndarray, list[str], list[ClipSource]]:
    """`(sources, labels, classes, dropped)` of `Train` or `Val`: the ASL-Citizen hdf5 route, or the CiA
    CSVs named by `--manifest`. ASL-Citizen never drops (its list raises on a missing file), so its
    `dropped` is empty; the CiA list drops rows whose video the mirror lacks and returns them so the record
    can carry the count."""
    if a.manifest:
        from playbackward.config import VideoDataConfig, load_config
        from playbackward.datasets.cia import clip_list as cia_clip_list

        cfg = load_config(REPO_ROOT / "configs" / "cia" / f"{a.manifest}.yaml", VideoDataConfig)
        return cia_clip_list(cfg, CIA_SPLIT[split])
    paths, labels, classes = clip_list(a.dataset, split, split_dir=a.split_dir)
    return as_sources(paths), labels, classes, []


def split_checksums(manifest: str) -> dict[str, str]:
    """sha256 of the two CiA CSVs a run read -- the registry's `split_checksum` field."""
    import hashlib

    from playbackward.config import VideoDataConfig, load_config

    cfg = load_config(REPO_ROOT / "configs" / "cia" / f"{manifest}.yaml", VideoDataConfig)
    return {split: hashlib.sha256(cfg.split_path(split).read_bytes()).hexdigest()
            for split in ("train", "validation")}


class VideoClips:
    """Decode `frames` evenly spaced RGB frames per clip, letterboxed to `size` x `size`."""

    # What the run record reads, so `report.json`'s `letterbox` field cannot disagree with the code.
    LETTERBOX = True

    def __init__(self, sources: list[ClipSource], labels, frames, size, pad_value=None):
        self.sources, self.labels, self.frames, self.size = sources, labels, frames, size
        # Padding in uint8 that lands near 0 after collate's (x/255 - mean)/std -- measured 0.00638,
        # constant across time and batch, not the exact 0 this line used to claim.
        self.pad_value = (0, 0, 0) if pad_value is None else tuple(
            int(round(float(c) * 255.0)) for c in pad_value)

    def __len__(self):
        return len(self.sources)

    def __getitem__(self, i):
        import cv2

        from playbackward.datasets.video import read_clip
        # Decode at NATIVE resolution, then resize once. Letting decord resize first would throw
        # away pixels. Measured on ASL-Citizen: min 24 / median 76 / max 641 frames over the 1556
        # train clips of a 100-gloss subset, so a 32-frame sample repeats frames on none of them
        # and a 64-frame one would on a third; the mirror sampler repeats first and last once each.
        frames = read_clip(self.sources[i], self.frames)
        h, w = frames.shape[1:3]
        scale = self.size / max(h, w)
        nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
        top, left = (self.size - nh) // 2, (self.size - nw) // 2
        out = np.empty((len(frames), self.size, self.size, 3), dtype=np.uint8)
        out[:] = np.asarray(self.pad_value, dtype=np.uint8)
        for t, fr in enumerate(frames):
            out[t, top:top + nh, left:left + nw] = cv2.resize(
                fr, (nw, nh), interpolation=cv2.INTER_AREA)
        return out, int(self.labels[i])


def collate(batch):
    """Stack, normalise with the ImageNet statistics, lay out as [B, T, C, H, W]."""
    import torch
    x = np.stack([b[0] for b in batch]).astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    t = torch.from_numpy(x).permute(0, 1, 4, 2, 3)              # [B, T, H, W, C] -> [B, T, C, H, W]
    return t.contiguous(), torch.tensor([b[1] for b in batch], dtype=torch.long)


ARMS = {
    # The MATCHED family, and only it. Every arm runs the SAME four views through the encoder --
    # anchor, augmented positive, the reverse of the positive, and its block shuffle -- whether its
    # loss uses them or not, and carries the SAME labelled cross-entropy on the positive. The only
    # thing that differs between them is `aux`, so M0 is the lambda = 0 point of every other arm
    # and one control serves all three. On a BatchNorm host this also holds the normalisation
    # statistics fixed across arms.
    #
    # The uniform shuffle is deliberately NOT one of the four: `evaluate` calls the block column the
    # honest denominator because a uniform shuffle "can be rejected from one frame pair and flatters
    # any arm that learned that instead of order".
    "M0":  {"views": 4, "matched": True, "negative": "reverse", "objective": None,
            "what": "the matched CONTROL: four passes, one augmented positive, one labelled forward "
                    "view, and zero auxiliary gradient. The ranking is still COMPUTED and logged at "
                    "weight zero, so its curve is the free baseline every other matched arm's rank "
                    "column is read against"},
    "M4s": {"views": 4, "matched": True, "negative": "reverse", "objective": "ranking",
            "what": "the ranking against the REVERSE. The reverse is the only negative here that "
                    "is not a corruption -- it is a smooth, natural clip with no local artefact to "
                    "detect -- so it is the only one that cannot be separated without representing "
                    "direction"},
    "M25": {"views": 4, "matched": True, "negative": "block_shuffle", "objective": "ranking",
            "what": "the same ranking against the BLOCK SHUFFLE. Isolates whether the term needs "
                    "direction or only disorder, at identical compute"},
    "M26": {"views": 4, "matched": True, "negative": "reverse", "objective": "commitment",
            "what": "the commitment objective on the reverse plus the odd budget floor: (1 - cos^2)^2 "
                    "is zero at cos = +1 (the cyclic sign, whose reverse is itself) and at cos = -1 "
                    "(the directional sign, whose reverse is another entry), so unlike the ranking "
                    "it does not charge its maximum where the reverse is a valid rendering"},
}


def augment(x, axis: int = 2):
    """A2 for video: a mild spatial jitter. Applied BEFORE reversal, as the pose pipeline does."""
    import torch
    # Work in [B, C, T, H, W] whatever came in, then put it back. The crop is spatial, so it must
    # not touch whichever axis is time -- and time sits in a different place in the two layouts.
    swapped = axis == 1
    if swapped:
        x = x.permute(0, 2, 1, 3, 4)
    b, c, t, h, w = x.shape
    # PER SAMPLE, not per batch. Drawing one crop and one gain for the whole batch made every
    # positive in a step the same transform of its anchor, which at batch 6 cuts A2's diversity
    # sixfold and leaves anchor and positive nearly identical: measured `s_pos` about 0.98 at
    # initialisation, against the ~0.6 a converged run should show. The reversal ranking is then
    # trivially satisfiable and the term is solved before the classifier works. The pose reference
    # has always drawn per sample -- `torch.rand(n, 1, 1, 1)` in preprocessing/augment.py.
    out = torch.empty_like(x)
    scales = 0.85 + 0.15 * torch.rand(b, device=x.device)
    for i in range(b):
        nh, nw = int(h * scales[i].item()), int(w * scales[i].item())
        top = int(torch.randint(0, h - nh + 1, (1,)).item())
        left = int(torch.randint(0, w - nw + 1, (1,)).item())
        crop = x[i : i + 1, :, :, top:top + nh, left:left + nw]
        # [C, 1, T, nH, nW] so trilinear sees exactly three spatial dims and the channel axis
        # rides along as the batch. Time is resized to itself, which is the identity.
        out[i] = torch.nn.functional.interpolate(
            crop.reshape(c, 1, t, nh, nw), size=(t, h, w),
            mode="trilinear", align_corners=False).reshape(c, t, h, w)
    # A gain on an ALREADY NORMALISED tensor is a contrast change about the dataset mean, not a
    # brightness shift. Named for what it is rather than what it was called.
    out = out * (0.9 + 0.2 * torch.rand(b, 1, 1, 1, 1, device=x.device))
    return out.permute(0, 2, 1, 3, 4).contiguous() if swapped else out


def repair_videomae_biases(model, repo: str) -> int:
    """Copy VideoMAE's `q_bias` / `v_bias` back into `query.bias` / `value.bias`. `-> n repaired`."""
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    ckpt = load_file(hf_hub_download(repo, "model.safetensors"))
    live = dict(model.named_parameters())
    n = 0
    with torch.no_grad():
        for key, tensor in ckpt.items():
            for src, dst in (("q_bias", "query.bias"), ("v_bias", "value.bias")):
                if key.endswith(src):
                    target = live.get(key[: -len(src)] + dst)
                    if target is None or target.shape != tensor.shape:
                        raise SystemExit(f"cannot repair {key}: no matching {dst} of that shape")
                    target.copy_(tensor)
                    n += 1
    if n == 0:
        raise SystemExit(f"{repo}: expected q_bias/v_bias in the checkpoint and found none -- the "
                         "loader may have changed again; check before trusting the run")
    return n


class HFVideoArm:
    """VideoMAE with its Kinetics head replaced. `-> (logits, pooled feature)`."""

    def __new__(cls, name: str, num_classes: int, frames: int | None = None):
        import torch.nn as nn
        from transformers import AutoConfig, AutoModelForVideoClassification

        spec = HF_MODELS[name]
        # VideoMAE's position embeddings are sinusoidal and recomputed from `num_frames`, so the
        # checkpoint runs at 16, 32 or 64 -- verified. Clips run to a median of 76 frames, so 16
        # keeps a fifth of the motion a sign is made of.
        resized = frames is not None and frames != spec["frames"]
        kw = {}
        if resized:
            cfg = AutoConfig.from_pretrained(spec["repo"])
            cfg.num_frames = frames
            kw = {"config": cfg, "ignore_mismatched_sizes": True}
        base = AutoModelForVideoClassification.from_pretrained(spec["repo"], **kw)
        n = repair_videomae_biases(base, spec["repo"])
        log.info("  repaired %d VideoMAE attention biases the loader dropped", n)
        dim = base.classifier.in_features
        base.classifier = nn.Identity()
        key = spec["key"]

        class _Wrapped(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone, self.head = base, nn.Linear(dim, num_classes)

            def features(self, x):
                return self.backbone(**{key: x}).logits          # classifier is Identity

            def forward(self, x, return_feat: bool = False):
                z = self.features(x)
                z = z.flatten(1) if z.dim() > 2 else z
                out = self.head(z)
                return (out, z) if return_feat else out

        return _Wrapped()


def build_model(name: str, num_classes: int, frames: int | None = None):
    if name not in HF_MODELS:
        raise SystemExit(f"unknown model {name!r}; expected one of {ALL_MODELS}")
    return HFVideoArm(name, num_classes, frames)


def param_groups(model, lr: float, head_mult: float, weight_decay: float):
    """Backbone at `lr`, the new head at `lr * head_mult`, and no decay on norms or biases."""
    groups, seen = [], set()
    for tag, is_head, mult in (("backbone", False, 1.0), ("head", True, head_mult)):
        for decay in (True, False):
            sel = [p_ for n_, p_ in model.named_parameters()
                   if p_.requires_grad and n_.startswith("head") == is_head
                   and (p_.ndim > 1) == decay and id(p_) not in seen]
            for p_ in sel:
                seen.add(id(p_))
            if sel:
                groups.append({"params": sel, "lr": lr * mult,
                               "weight_decay": weight_decay if decay else 0.0,
                               "name": f"{tag}_{'decay' if decay else 'nodecay'}"})
    return groups


def lr_at(epoch: int, total: int, warmup: int) -> float:
    """Linear warmup then cosine to zero, as a multiplier on each group's base lr."""
    import math
    if warmup > 0 and epoch <= warmup:
        return epoch / (warmup + 1)
    # `total - warmup + 1`, not `total - warmup`. With the smaller denominator the LAST epoch of the
    # window lands on prog = 1.0 and the multiplier is exactly 0: at --epochs 40 --warmup 3, epoch 40
    # was a full forward-and-backward pass in which no parameter moved (AdamW's decoupled weight
    # decay is scaled by lr too) while BatchNorm statistics kept updating and `evaluate` still ran --
    # so "best epoch 40" was selectable on a BN fluctuation with zero learning behind it, and one
    # epoch of every declared budget was spent on nothing. Now the last epoch still learns, and the
    # multiplier reaches zero one step past the window, where nothing runs.
    prog = (epoch - warmup) / max(1, total - warmup + 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def block_shuffle(x, seed: int, axis: int, block: int):
    """Permute contiguous blocks of `block` frames along `axis`. Same shape in, same shape out."""
    import torch

    from playbackward.preprocessing.shuffle import block_shuffle_permutation
    # PER CLIP, like `block_shuffle_padded_batch` on the pose side. One permutation for the whole
    # batch meant the shuffle arm trained against B distinct negatives per epoch rather than B*steps, and the
    # eval column rested on one draw per batch.
    t, n = x.shape[axis], x.shape[0]
    perms = torch.stack([
        torch.as_tensor(block_shuffle_permutation(t, block, (seed * 1_000_003 + i) % (2 ** 31)))
        for i in range(n)]).to(x.device)
    idx = perms.view(n, *([1] * (axis - 1)), t, *([1] * (x.dim() - axis - 1)))
    return torch.gather(x, axis, idx.expand_as(x))


def should_step(micro_step: int, n_micro: int, accum: int) -> bool:
    """Whether the optimiser steps after micro-batch `micro_step` (0-based) of `n_micro`."""
    return (micro_step + 1) % accum == 0 or micro_step + 1 == n_micro


def views(x, seed: int, axis: int = 2):
    """(reversed, shuffled) of a batch, reversing along `axis`."""
    import torch
    rev = torch.flip(x, dims=[axis])
    # PER CLIP, not one permutation for the whole batch. `train_slr`'s `shuffle_padded_batch` has
    # always drawn per clip; this drew once and applied it to all B, so `same_top1_rate_shuffled`
    # over 374 val clips rested on 47 draws rather than 374, and the shuffle arms trained against eight times
    # fewer distinct negatives per step. The pose trainer logs the same column against the pose one
    # of the same name.
    g = torch.Generator(device="cpu").manual_seed(seed)
    t = x.shape[axis]
    perms = torch.stack([torch.randperm(t, generator=g) for _ in range(x.shape[0])]).to(x.device)
    idx = perms.view(x.shape[0], *([1] * (axis - 1)), t, *([1] * (x.dim() - axis - 1)))
    return rev, torch.gather(x, axis, idx.expand_as(x))


def evaluate(model, loader, device, epoch: int, axis: int = 2, block: int = 4):
    """Forward, reversed and shuffled on every clip -- the pose trainer's contract, verbatim."""
    import torch
    model.eval()
    fwd, rev_l, shuf_l, block_l, ys = [], [], [], [], []
    with torch.no_grad():
        for batch_i, (x, y) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            # The seed advances per batch, as `train_slr.py:350` does. One constant for every batch
            # gave every clip in the split the same permutation, so the shuffled control measured
            # one draw rather than a distribution.
            eval_seed = SHUFFLE_EVAL_SEED + batch_i
            r, s = views(x, eval_seed, axis)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                fwd.append(model(x).float().cpu().numpy())
                rev_l.append(model(r).float().cpu().numpy())
                shuf_l.append(model(s.to(device)).float().cpu().numpy())
                # `block`, not a hard-coded 4: a run launched --shuffle-block 8 used to
                # train against 8-frame blocks and be scored against 4-frame ones, so its headline
                # control described a negative it had never seen.
                # `block=0` disables the column: it is filled with nan rather than with the
                # forward clip, which is what a too-short host would otherwise report as a disorder
                # control. The precedence bug this replaced left the tensor on the GPU.
                if block:
                    block_l.append(
                        model(block_shuffle(x, eval_seed, axis, block)).float().cpu().numpy())
            ys.append(y.numpy())
    f, r, s, y = (np.concatenate(a) for a in (fwd, rev_l, shuf_l, ys))
    # None, not an array of nan. Filling with nan looked safe and was not: `np.argmax` of an
    # all-nan row returns 0, so `block_shuffled_top1` became the share of clips whose label is
    # class 0 and `direction_specificity_block` about minus `same_top1_rate` -- fabricated finite
    # numbers in the log, in W&B and in report.json, under a warning promising nan.
    bl = np.concatenate(block_l) if block_l else None
    top = f.argmax(1)
    order = np.argsort(-f, axis=1)[:, :5]
    return {
        "epoch": epoch,
        "top1": float((top == y).mean()),
        "top5": float((order == y[:, None]).any(1).mean()),
        "reversed_top1": float((r.argmax(1) == y).mean()),
        "same_top1_rate": float((r.argmax(1) == top).mean()),
        "same_top1_rate_shuffled": float((s.argmax(1) == top).mean()),
        "block_shuffled_top1": float((bl.argmax(1) == y).mean()) if bl is not None else None,
        "same_top1_rate_block_shuffled": (float((bl.argmax(1) == top).mean())
                                          if bl is not None else None),
        # Direction specificity against both disorder controls. The uniform one is kept unchanged so
        # every earlier video number stays comparable; the block one is the honest denominator,
        # because a uniform shuffle can be rejected from one frame pair and flatters any arm that
        # learned that instead of order.
        "direction_specificity": float((s.argmax(1) == top).mean() - (r.argmax(1) == top).mean()),
        "direction_specificity_block": (float((bl.argmax(1) == top).mean()
                                              - (r.argmax(1) == top).mean())
                                        if bl is not None else None),
    }, f, r, s, bl, y


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="videomae_base", choices=ALL_MODELS)
    p.add_argument("--arm", default="M0", choices=tuple(ARMS),
                   help="the matched family: M0 is the control, M4s/M25 the ranking against the "
                        "reverse / the block shuffle, M26 the commitment objective")
    p.add_argument("--gamma", type=float, default=0.2)
    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--lambda-aux", type=float, default=0.1)
    p.add_argument("--kappa", type=float, default=0.10,
                   help="M26: the marginal floor on the batch's odd energy fraction. 0.10 is "
                        "an order of magnitude above what a reversal-naive arm carries (measured "
                        "f about 0.01 on B0 and B2) and far below the 0.64 at which B4s drained "
                        "the content channel -- enough odd energy to represent order, not enough "
                        "to spend the classifier on it")
    p.add_argument("--shuffle-block", type=int, default=4,
                   help="block length for M25 and the block column. 4 and not 8: at T=32 a block "
                        "of 8 leaves four "
                        "blocks, so one draw in 24 is the identity and the negative would silently "
                        "be the positive on 4%% of steps.")
    p.add_argument("--dataset", default="ASLCitizen2731")
    p.add_argument("--split-dir", type=Path, default=SPLIT_DIR,
                   help="directory holding {dataset}_96-{Train,Val,Test}.hdf5, where train_slr.py "
                        "reads it")
    p.add_argument("--manifest", choices=MANIFESTS, default=None,
                   help="fine-tune on a Chirality-in-Action dataset from configs/cia/{name}.yaml: "
                        "the classes are chiral group x polarity, the eval split is the authors' "
                        "validation, and --dataset becomes cia_{name}. Cannot be combined with "
                        "--dataset or --split-dir, which are the ASL-Citizen hdf5 route")
    p.add_argument("--seed", type=int, default=379)
    p.add_argument("--epochs", type=int, default=RECIPE["epochs"])
    p.add_argument("--batch", type=int, default=RECIPE["batch"])
    p.add_argument("--accum-steps", type=int, default=1,
                   help="micro-batches per optimiser step; the effective batch is batch x accum. "
                        "videomae_base fits 8 per pass, so 8 x 2 reproduces the effective batch of 16.")
    p.add_argument("--frames", type=int, default=RECIPE["frames"],
                   help="ASL-Citizen clips run to a median of 76 frames; 16 keeps 20%% "
                        "of the motion")
    p.add_argument("--lr", type=float, default=RECIPE["lr"], help="BACKBONE learning rate")
    p.add_argument("--cosine-epochs", type=int, default=0,
                   help="length of the cosine window; 0 means --epochs. Set it when --epochs is a "
                        "ceiling rather than a plan: --epochs 1000 --cosine-epochs 150 anneals over "
                        "150 and lets early stopping decide the rest, where --epochs 1000 alone "
                        "would keep the rate near its peak for hundreds of epochs.")
    p.add_argument("--early-stopping", type=int, default=0,
                   help="0 = run every epoch. An earlier recipe stopped four arms at epochs 9, 44, 18 "
                        "and 15, which made them incomparable; comparability beats a few minutes.")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--workers", type=int, default=RECIPE["workers"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--tag", default="")
    p.add_argument("--dry-run", action="store_true", help="one train step and one eval, write nothing")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

    import torch
    from torch.utils.data import DataLoader

    from playbackward.losses.torch_ranking import cosine_similarity, odd_budget_floor, ranking_term
    from playbackward.losses.torch_ranking import view_commitment as commitment

    spec = ARMS[a.arm]
    w = auxiliary_weights(spec, a.lambda_aux, a.kappa)
    lam_rev, lam_bud = w["reverse"], w["budget"]
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device(a.device)

    # HEAD read HERE, not where the record is written. `git_commit` claims to identify the code that
    # ran, and read at the end of a multi-hour run it identifies whatever was committed by then.
    commit = _head_commit()
    # Read off `VideoClips`, not written as a literal. Both records carried `"letterbox": True`
    # hard-coded, which is the same shape as the `recipe` block that recorded `frames: 16` for runs
    # that used 32: a field that cannot disagree with the code cannot detect a change in it.
    letterbox = getattr(VideoClips, "LETTERBOX", True)
    # Which flags the caller actually passed, for the corpus check here and BOTH override paths
    # below. Built from the argv this function was given, never from the interpreter's, so a
    # programmatic call or a sweep driver is read the same way as a shell launch.
    given = set()
    for tok in (sys.argv[1:] if argv is None else argv):
        if isinstance(tok, str) and tok.startswith("--"):
            given.add(tok[2:].split("=", 1)[0].replace("-", "_"))
    if a.manifest:
        # Before any data or GPU is touched. The card's command carries no --dataset: the corpus is
        # the manifest, and the stem the board computes is `{arm}_{model}_cia_{name}_seed{seed}{tag}`.
        if "dataset" in given or "split_dir" in given:
            raise SystemExit(f"--manifest {a.manifest} names the corpus; --dataset and --split-dir "
                             f"are the ASL-Citizen hdf5 route and cannot be combined with it")
        a.dataset = f"cia_{a.manifest}"
    tr_s, tr_y, classes, tr_dropped = clips_for(a, "Train")
    va_s, va_y, _, va_dropped = clips_for(a, "Val")
    log.info("%s %s | %s | %d classes | %d train / %d val clips | seed %d | %s\n  arm: %s",
             a.arm, a.model, a.dataset, len(classes), len(tr_s), len(va_s), a.seed, a.device,
             spec["what"])
    dropped_videos = {}
    for name, dropped in (("train", tr_dropped), ("val", va_dropped)):
        dropped_videos[name] = sorted({d.path.name for d in dropped})
        if dropped:
            log.info("  dropped %d %s rows on %d absent videos: %s", len(dropped), name,
                     len(dropped_videos[name]), ", ".join(dropped_videos[name]))

    # Each host is used at the geometry it was pretrained at unless the flag was given explicitly.
    # VideoMAE's tubelet spans 2 frames, so 16 is a property of the checkpoint and not a knob.
    overridden: list[str] = []
    hf = HF_MODELS[a.model]
    axis = 1
    if hf:
        # Only override what the caller did NOT ask for. The test used to be
        # `f"--{flag}" not in sys.argv`, which misses `--frames=32` -- the equals form is a single
        # argv token -- and reads the interpreter's argv rather than the `argv` this function was
        # given, so a programmatic call or a sweep driver always had the override fire. Either way
        # the run silently answered a different question than the command asked, and the W&B record
        # agreed with the wrong intent.
        for flag in ("frames", "batch"):   # --size left the CLI on 2026-09-12; RECIPE["size"] is the geometry
            if flag not in given and getattr(a, flag) != hf[flag]:
                overridden.append(f"{flag}: {getattr(a, flag)} -> {hf[flag]}")
                setattr(a, flag, hf[flag])
    # The frozen recipe is host-CONDITIONAL on lr: "3e-4 with head multiplier 1 for 3D-CNN hosts and
    # 1e-4 for ViT hosts". RECIPE held a single scalar and the override touched only the geometry, so
    # `--model videomae_base` without an explicit --lr trained at exactly the value the same entry
    # records as collapsing it to top-1 0.0214, constant prediction, against 0.8529 at 1e-4.
    if a.model in VIT_HOSTS and "lr" not in given:
        log.info("  %s is a ViT host: lr %.0e -> %.0e, per the frozen recipe. Pass --lr to override.",
                 a.model, a.lr, VIT_LR)
        a.lr = VIT_LR
    # AFTER the override, because the override is what sets `frames` on the HF hosts and the guard
    # exists for them. It used to run before, reading the argparse default of 32, so it passed for
    # every host and never fired on the one case it was written for: a since-removed 64-frame host
    # sailed through and trained with `s_pos == s_neg` on half its steps.
    #
    # `block_shuffle_permutation` builds ceil(T/block) blocks and a uniform draw is the identity
    # with probability 1/n!. The `--shuffle-block` help text already rejects 1-in-24 (four blocks),
    # so five blocks -- 1 in 120 -- is the bar. Measured over the real seed sequences: T=8 block=4
    # gives 50.8% identity in training and 26 of 47 eval batches; T=16 gives 4.1%.
    #
    # It covers both places a block shuffle is drawn: the matched family's fourth view (M25's
    # negative), and `evaluate`, whose `direction_specificity_block` is corrupted for EVERY arm on a
    # short-frame host -- 55% of val clips would have `block_shuffled_top1 == top1` by construction,
    # pulling the metric toward reporting strong direction specificity for a model that has none.
    import math
    if a.shuffle_block < 2:
        raise SystemExit(
            f"--shuffle-block {a.shuffle_block} is not a block shuffle: at block 1 "
            f"`block_shuffle_permutation` is byte-identical to the uniform `shuffle_permutation`, "
            f"so M25 silently becomes a uniform-shuffle arm while the record still says M25. Use 2 or more.")
    n_blocks = -(-a.frames // a.shuffle_block)
    # Every matched arm BUILDS the block shuffle whether its loss reads it or not, so a host too
    # short for five blocks would feed some of them the forward clip as a negative view -- and, on a
    # BatchNorm host, normalise with it. The escape `--shuffle-block 1` would turn the block shuffle
    # into the uniform shuffle, so M25 would silently become a uniform-shuffle arm and the "block"
    # column a second copy of the uniform one.
    if n_blocks < 5:
        raise SystemExit(
            f"--frames {a.frames} with --shuffle-block {a.shuffle_block} leaves {n_blocks} blocks, "
            f"so 1 draw in {math.factorial(n_blocks)} is the identity and the block-shuffled "
            f"view IS the positive on that share of steps. Raise --frames or lower "
            f"--shuffle-block to at least five blocks -- but not to 1, which is the uniform shuffle "
            f"under another name.")
    coll = collate

    # A PRIVATE generator, not the global stream. Without it `RandomSampler` re-seeds itself from the
    # global CPU generator at every epoch -- the same generator `augment()` draws its crop offsets
    # from with `torch.randint`, so without it two arms whose loops draw a different number of random
    # numbers per step walk the data in different orders from epoch 2 on. Measured on earlier runs: two
    # arms at seed 379 shared epoch 1 and diverged on every epoch after. `train_slr.py` has had this
    # since it was written.
    gen = torch.Generator().manual_seed(a.seed)
    pad = IMAGENET_MEAN

    def loader(sources, ys, shuffle):
        return DataLoader(
            VideoClips(sources, ys, a.frames, RECIPE["size"], pad_value=pad), batch_size=a.batch,
            shuffle=shuffle, num_workers=a.workers, collate_fn=coll, pin_memory=True,
            drop_last=False, persistent_workers=a.workers > 0,
            generator=gen if shuffle else None)

    train_loader = loader(tr_s, tr_y, True)
    val_loader = loader(va_s, va_y, False)

    model = build_model(a.model, len(classes), a.frames).to(device)
    n_par = sum(q.numel() for q in model.parameters()) / 1e6
    log.info("%.1fM parameters, Kinetics-400 initialisation\n", n_par)
    groups = param_groups(model, a.lr, RECIPE["head_lr_mult"], RECIPE["weight_decay"])
    log.info("  optimiser: backbone lr %.1e, head lr %.1e, wd %.3g, clip %.2g, warmup %d",
             a.lr, a.lr * RECIPE["head_lr_mult"], RECIPE["weight_decay"], RECIPE["grad_clip"],
             RECIPE["warmup"])
    opt = torch.optim.AdamW(groups)
    base_lrs = [g["lr"] for g in opt.param_groups]
    crit = torch.nn.CrossEntropyLoss(label_smoothing=RECIPE["label_smoothing"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    log.info("  schedule: %d warmup epochs then cosine to zero over %d, ceiling %d, "
             "early stopping %s\n", RECIPE["warmup"], a.cosine_epochs or a.epochs, a.epochs,
             a.early_stopping or "off")

    stem = f"{a.arm}_{a.model}_{a.dataset}_seed{a.seed}{a.tag}"

    # A second launch under the same stem used to overwrite the checkpoint and the dumps as soon as
    # it beat its OWN running best, while `report.json` is written once at the end -- so the three
    # artifacts could end up describing different runs and nothing detected it. It happened:
    # one earlier run's report says epoch 30 / top-1 0.9278 while its
    # checkpoint and its dumps both say epoch 36 / 0.9251, and the registry published "epoch 30 |
    # 0.9251", a pairing present in neither. Audited across all 58 dumps: 57 agree with their own
    # report to 1e-9 and that one does not.
    #
    # Refusing is the fix, not a warning: the second launch's own numbers are fine, it is the mixture
    # that is unreadable. `--tag` distinguishes intentional re-runs; a replacement is a deliberate
    # move of the old files out of the way.
    existing = [f"{stem}_report.json", f"{stem}_best.pth", f"{stem}_val_logits.npy"]
    clash = [n for n in existing if (OUT / n).exists()]
    if clash and not a.dry_run:
        raise SystemExit(
            f"{stem} already has {len(clash)} artifact(s) under {OUT}, first {clash[0]}. A second "
            f"launch overwrites the checkpoint and the dumps as it improves and rewrites the report "
            f"only at the end, so the set would describe two different runs. Pass a different --tag, "
            f"or move the old files out first.")

    wb = None
    if a.wandb and not a.dry_run:
        import os

        from playbackward.config import load_env, output_root

        # Same .env and the same project as the pose runs, so a video row and a pose row of the
        # same arm land in one place.
        load_env()
        os.environ.setdefault("WANDB_DIR", str(output_root() / "wandb"))
        import wandb as wb_mod
        wb = wb_mod.init(project=os.getenv("PROJECT_WANDB", "play-it-backward"), entity=os.getenv("ENTITY"),
                         name=f"video_{stem}", tags=["PIB-video", a.arm, a.model],
                         config={"modality": "rgb", "arm": a.arm, "model": a.model,
                                 "dataset": a.dataset, "seed": a.seed, "params_M": n_par,
                                 "backbone_lr": a.lr, "head_lr": a.lr * RECIPE["head_lr_mult"],
                                 "weight_decay": RECIPE["weight_decay"], "warmup": RECIPE["warmup"],
                                 "grad_clip": RECIPE["grad_clip"],
                                 "label_smoothing": RECIPE["label_smoothing"],
                                 "early_stopping": a.early_stopping,
                                 "gamma": a.gamma, "tau": a.tau, "lambda_aux": a.lambda_aux,
                                 "kappa": a.kappa, "lambda_reverse": lam_rev,
                                 "lambda_budget": lam_bud,
                                 "negative": spec["negative"], "frames": a.frames,
                                 "size": RECIPE["size"], "letterbox": letterbox, "n_train": len(tr_s),
                                 "n_val": len(va_s), "n_classes": len(classes),
                                 "n_train_dropped": len(tr_dropped), "n_val_dropped": len(va_dropped),
                                 # `vars(a)` LAST, not `**RECIPE`. The spread used to end the dict,
                                 # so Python's later-wins rule restored the module defaults over
                                 # seven fields that had been set correctly a few lines above --
                                 # frames, size, batch, lr, weight_decay, warmup, grad_clip,
                                 # label_smoothing, freeze. A run launched `--freeze stem_layer1
                                 # --weight-decay 0.05` was recorded as `freeze=none, wd=0.01`, and
                                 # the one instrument that would have caught the stale-RECIPE launch
                                 # that voided eight runs was guaranteed to report the defaults.
                                 **{k: v for k, v in vars(a).items()
                                    if k not in ("dry_run", "wandb")}})
    best, best_m, since, t0 = -1.0, None, 0, time.time()
    window = a.cosine_epochs or a.epochs
    if window > a.epochs:
        # The other direction: `--epochs 40 --cosine-epochs 150` was accepted and stopped at 85% of
        # peak lr, so the tail that exists "so the run ends at a stable point" never happened, and
        # report.json recorded `cosine_epochs: 150` for a run that used 40 of it.
        raise SystemExit(
            f"--cosine-epochs {window} exceeds --epochs {a.epochs}: the run would stop at "
            f"{lr_at(a.epochs, window, RECIPE["warmup"]):.3f} of peak learning rate and the cosine tail "
            f"would never happen. Make the window no longer than the budget.")
    if a.epochs > window and not a.early_stopping:
        # Past the cosine window the multiplier is 0, so those epochs run a full forward and
        # backward in which nothing moves, keep updating BatchNorm statistics, and are still
        # selectable as `best`. `--epochs 1000 --cosine-epochs 150` -- the file's own advertised
        # example -- spends 850 of them that way. The ceiling is only meaningful with a stopping
        # rule to decide how much of it to use.
        raise SystemExit(
            f"--epochs {a.epochs} exceeds the {window}-epoch cosine window with early stopping off, "
            f"so {a.epochs - window} epochs would run at learning rate exactly 0. Either set "
            f"--early-stopping, or make --epochs equal the window.")
    for epoch in range(1, a.epochs + 1):
        mult = lr_at(epoch, window, RECIPE["warmup"])
        for g, base in zip(opt.param_groups, base_lrs, strict=True):
            g["lr"] = base * mult
        model.train()
        tot = rank_tot = seen = 0
        spos_tot = sneg_tot = fbar_tot = aux_tot = 0.0
        for step, (x, y) in enumerate(train_loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                aux = torch.zeros((), device=device)
                # FOUR passes over FOUR views, in every arm, whether its loss reads them or not.
                # That is the whole family: compute, augmentation, labelled supervision and -- on a
                # BatchNorm host -- the normalisation statistics are all held fixed, so a difference
                # between two of these arms is the auxiliary term and nothing else. M0 is exactly
                # the lambda = 0 point of every one of them, which is why one control serves all.
                #
                # ONE LABELLED VIEW, not two. `v` is the training clip and carries the label, the
                # way ordinary supervised video training does. `x` goes through the encoder
                # UNLABELLED, only to give the triplet its positive: without cos(h_v, h_x) there is
                # no s_pos and softplus((s_neg - s_pos + gamma)/tau) has nothing to rank.
                v = augment(x, axis)
                seed = SHUFFLE_TRAIN_SEED + epoch * 10_000 + step
                rev_v, _ = views(v, seed, axis)
                blk_v = block_shuffle(v, seed, axis, a.shuffle_block)
                logits_v, h_v = model(v, return_feat=True)
                # The three UNLABELLED views normalise with the stored statistics and never update
                # them: the running statistics only
                # ever see `v`. Every arm, M0 included, so the family stays an ablation. Runs before
                # this change carry `bn_unlabelled: "train"` in their report; these carry `"eval"`.
                with batchnorm_eval(model):
                    _, h_x = model(x, return_feat=True)
                    _, h_r = model(rev_v, return_feat=True)
                    _, h_b = model(blk_v, return_feat=True)
                # Both negatives are built from `v`, so each differs from it ONLY in frame order --
                # same crop, same gain, same noise. That is the property the whole method rests on
                # and it is why the negative is taken of the augmented view rather than of the raw
                # clip.
                s_pos = cosine_similarity(h_v, h_x)
                h_n = h_r if spec["negative"] == "reverse" else h_b
                s_neg = cosine_similarity(h_v, h_n)
                obj = spec.get("objective")
                if obj == "commitment":
                    rank = commitment(h_v, h_r)["total"]
                    floor = odd_budget_floor(h_v, h_r, a.kappa)
                    aux = lam_rev * rank + lam_bud * floor["total"]
                    fbar_tot += float(floor["mean_f"]) * len(y)
                else:
                    # M0 lands here too and computes the ranking it does NOT pay for. The features
                    # are already on hand so the measurement is free, and a control that reports the
                    # quantity its siblings optimise is worth more than one reporting a hard-coded
                    # zero: M0's `rank` is what the term does under no pressure, which is the
                    # baseline the others are read against. `aux` stays exactly zero, so no gradient
                    # from it reaches the encoder.
                    rank = ranking_term(s_pos, s_neg, a.gamma, a.tau)
                    if obj == "ranking":
                        aux = a.lambda_aux * rank
                spos_tot += float(s_pos.mean()) * len(y)
                sneg_tot += float(s_neg.mean()) * len(y)
                # ONE labelled term. The negatives never carry a label, and neither does `x`.
                loss = crit(logits_v, y) + aux
            # Gradients accumulate over `a.accum_steps` micro-batches (1 = every batch) and the
            # loss is scaled by the count so the step equals one batch of accum x batch clips.
            scaler.scale(loss / a.accum_steps).backward()
            if should_step(step, len(train_loader), a.accum_steps):
                if RECIPE["grad_clip"] > 0:
                    # Unscale first or the clip threshold is applied to scaled gradients and means
                    # nothing. Without this an earlier run diverged from top-1 0.610 to 0.029.
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(
                        [q for g in opt.param_groups for q in g["params"]], RECIPE["grad_clip"])
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            tot += float(loss) * len(y)
            rank_tot += float(rank) * len(y)
            # The WEIGHTED auxiliary, so its share of the loss can be read from the report instead
            # of recomputed from lambda and the rank column. The first commitment arm at lambda 0.1
            # spent 1.5% of its loss on the auxiliary and moved top-1 by nothing -- a term that small
            # was never a test of the hypothesis, and the sweep's stopping rule is written against
            # this number.
            aux_tot += float(aux) * len(y)
            seen += len(y)
            if a.dry_run and step >= 1:
                break
        m, f, r, s, bl, yy = evaluate(model, val_loader, device, epoch, axis,
                                  block=a.shuffle_block)
        sp, sn = spos_tot / max(seen, 1), sneg_tot / max(seen, 1)
        aux_share = aux_tot / max(tot, 1e-12)
        # `f` only for the commitment arm: `fbar_tot` is written nowhere else, and a row reading
        # "odd fraction 0.000, measured" where nothing was measured is a false claim.
        aux_cols = (f"  rank {rank_tot / max(seen, 1):.4f}  aux {100 * aux_share:.2f}%"
                    + (f"  f {fbar_tot / max(seen, 1):.4f}"
                       if spec.get("objective") == "commitment" else "")
                    + f"  s_pos {sp:+.3f}  s_neg {sn:+.3f}")
        log.info("  epoch %4d  loss %.4f%s  top1 %.4f  rev-top1 %.4f  same-top1 %.4f  "
                 "shuf-same %.4f  best %.4f",
                 epoch, tot / max(seen, 1), aux_cols, m["top1"], m["reversed_top1"],
                 m["same_top1_rate"], m["same_top1_rate_shuffled"], max(best, m["top1"]))
        if wb is not None:
            wb.log({"epoch": epoch, "train/loss": tot / max(seen, 1),
                    "train/lr_mult": mult,
                    # `odd_fraction` only for the commitment arm, as the console line does: a panel
                    # showing it flat at 0.0000 for the ranking arms would be a measured-looking
                    # claim about a quantity that was never computed.
                    **({"train/odd_fraction": fbar_tot / max(seen, 1)}
                       if spec.get("objective") == "commitment" else {}),
                    "train/rank": rank_tot / max(seen, 1), "train/aux_share": aux_share,
                    "train/s_pos": sp, "train/s_neg": sn,
                    **{f"val/{k}": v for k, v in m.items() if k != "epoch"}}, step=epoch)
        if a.dry_run:
            log.info("\n(dry run -- nothing written)")
            return 0
        if m["top1"] > best:
            best, best_m, since = m["top1"], m, 0
            OUT.mkdir(parents=True, exist_ok=True)
            # `blockshuf_logits` too. `train_slr.py` has always written it; the video trainer
            # computed the block column every epoch and dumped only the uniform one, so the "honest
            # denominator" for direction specificity could never be recomputed offline from a video
            # run while it is routine from a pose run.
            dumps = [("val_logits", f), ("rev_logits", r), ("shuf_logits", s),
                     ("val_labels", yy)]
            if bl is not None:
                dumps.append(("blockshuf_logits", bl))
            for nm, arr in dumps:
                np.save(OUT / f"{stem}_{nm}.npy", arr)
            # The class list the label indices point into, in the trainer's order. Without it a
            # CiA dump cannot be read back to (group, polarity) -- the ASL readers rebuild the gloss
            # list from the hdf5, which CiA does not have.
            (OUT / f"{stem}_classes.json").write_text(json.dumps(classes))
            # The pose trainer saves one and this did not, so no trained video model could be
            # re-probed: no drift-from-initialisation, no f_cls, no transfer, no re-running a
            # diagnostic that did not exist when the run happened.
            torch.save({"model": model.state_dict(), "epoch": epoch, "metrics": m,
                        "arm": a.arm, "model_name": a.model, "seed": a.seed},
                       OUT / f"{stem}_best.pth")
        else:
            since += 1
            if a.early_stopping and since >= a.early_stopping:
                log.info("  early stop: %d epochs without improvement", since)
                break

    mins = (time.time() - t0) / 60
    log.info("\n%s %s best val top1 %.4f  top5 %.4f  (epoch %d)  %.1f min",
             a.arm, a.model, best_m["top1"], best_m["top5"], best_m["epoch"], mins)
    if wb is not None:
        wb.summary.update({f"best/{k}": v for k, v in best_m.items()})
        wb.finish()
    (OUT / f"{stem}_report.json").write_text(json.dumps(
        {"arm": a.arm, "model": a.model, "dataset": a.dataset, "seed": a.seed,
         "git_commit": commit, "tag": a.tag,
         # The corpus as read: the hdf5 directory on the ASL-Citizen route, the CiA manifest and
         # the sha256 of its two CSVs otherwise, and the rows the mirror could not supply, so a
         # denominator that departs from the authors' split is visible in the run's own record.
         "manifest": a.manifest, "split_dir": None if a.manifest else str(a.split_dir),
         "split_sha256": split_checksums(a.manifest) if a.manifest else None,
         "n_train_dropped": len(tr_dropped), "train_dropped_videos": dropped_videos["train"],
         "n_val_dropped": len(va_dropped), "val_dropped_videos": dropped_videos["val"],
         # How the unlabelled views met BatchNorm. Wave 5 and everything before it ran them in
         # train mode; the report of a run says which so the two are never averaged.
         "bn_unlabelled": "eval",
         "accum_steps": a.accum_steps, "effective_batch": a.batch * a.accum_steps,
         # What the HOST forced, so a row that departs from the frozen 32 frames says so in its own
         # record instead of only in the geometry table. The frozen recipe makes only `lr`
         # host-conditional; the geometry override is a second, undeclared conditional.
         "host_geometry_override": sorted(overridden) or None,
         # `device` IS the string that was passed, and on its own it does not identify the GPU:
         # a sweep that set CUDA_VISIBLE_DEVICES and passed `--device cuda:0`
         # to every run,
         # so all six recorded cuda:0. The two fields beside it are what make the physical device
         # recoverable -- the model name, and the mapping that was in force. (This comment said "the
         # PHYSICAL device, not the string that was passed", which is not what the line does.)
         "device": a.device,
         "gpu": (torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"),
         "cuda_visible_devices": __import__("os").environ.get("CUDA_VISIBLE_DEVICES"),
         "shuffle_block": a.shuffle_block,
         "torch": __import__("torch").__version__,
         "shuffle_eval_seed": SHUFFLE_EVAL_SEED, "shuffle_train_seed": SHUFFLE_TRAIN_SEED,
         "params_M": n_par,
         # The recipe AS RUN, not the module constant. This used to be `{**RECIPE, ...}` with only
         # epochs/batch/lr patched in, so all 58 archived reports say `recipe.frames: 16` beside a
         # top-level `frames: 32` -- one file, two answers, and the `recipe` block is the field a
         # reader would trust to reproduce the run.
         "recipe": {**RECIPE, **{k: v for k, v in vars(a).items() if k in RECIPE}},
         "frames": a.frames, "size": RECIPE["size"], "letterbox": letterbox,
         "n_train": len(tr_s), "n_val": len(va_s), "n_classes": len(classes),
         "arm_spec": spec, "gamma": a.gamma, "tau": a.tau, "lambda_aux": a.lambda_aux,
         "kappa": a.kappa, "lambda_reverse": lam_rev, "lambda_budget": lam_bud,
         "backbone_lr": a.lr, "head_lr_mult": RECIPE["head_lr_mult"], "weight_decay": RECIPE["weight_decay"],
         "warmup": RECIPE["warmup"], "cosine_epochs": a.cosine_epochs or a.epochs,
         "grad_clip": RECIPE["grad_clip"], "label_smoothing": RECIPE["label_smoothing"],
         "early_stopping": a.early_stopping,
         "aux_share_last": aux_share,
         "odd_fraction_last": (fbar_tot / max(seen, 1)
                               if spec.get("objective") == "commitment" else None),
         "best": best_m,
         # The LAST epoch as well as the best one, because on a long schedule they are different
         # runs. The archived 150-epoch table reports B13 peaking at 0.8422 and ending at 0.3850 and
         # block 4 peaking at 0.7353 and ending at 0.1979 -- every arm carrying a repulsion term
         # peaks early and decays, while B0 and B2 converge and stay. That column had to be read out
         # of wandb because it was in no record, which is the same provenance defect this file
         # already carries a banner for: a row that names one checkpoint and reports two epochs.
         # `m` is the final epoch's evaluation; on `--dry-run` the function returns before here.
         "final": m, "training_minutes": mins}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

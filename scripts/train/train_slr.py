#!/usr/bin/env python3
"""Train a pose host (PocketSign = `signert`, TGCN = `pose_tgcn_v2`, GCN-BERT, SPOTER, ...) on one
arm of the matched family (M0 CE, M4s + reverse negative, M25 + shuffle negative, M26 + reversal
invariance), with the shared recipe. Reads the 96-point HDF5s under PIB_DATA_ROOT/pose96 and writes
`{arm}_{model}_{dataset}_seed{seed}{tag}{_best.pth,.json}` under PIB_OUTPUT_ROOT/runs_slr.

    python scripts/train/train_slr.py --model signert --arm M0 --dry-run
    python scripts/train/train_slr.py --model signert --arm M4s --seed 379 --dataset ASLCitizen2731 \
        --num-classes 2731 --epochs 200 --batch-size 64 --tag _rerun --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))     # `hosts/`, the pose hosts that live in their own folder

from playbackward.config import asl_citizen  # noqa: E402

log = logging.getLogger("train_slr")
SPLIT_DIR = asl_citizen().pose96_split_dir
LAYOUT = REPO_ROOT / "data" / "layouts" / "points_96.csv"
CONNECTIONS = REPO_ROOT / "data" / "layouts" / "connections_96.csv"
RUNS = asl_citizen().outputs_dir / "runs_slr"

# Their defaults, verbatim from Src/signert/training/utils/parameters.py, plus the ablation5
# overrides that produced the published numbers. Kept as one dict so a divergence is visible as a
# diff rather than scattered through the file.
RECIPE = dict(
    # optimisation
    lr=1e-3, weight_decay=1e-3, optimizer="adamw", scheduler="cosine",
    label_smoothing=0.2, loss_weighted_factor=2, clip_grad_max_norm=0.5,
    batch_size=64, dropout=0.3, num_workers=4,
    # augmentation
    train_augmentation=1, n_spatial_aug=3, n_temporal_aug=3, allow_flip=1,
    # 0 drops `_repeat_first_frame` / `_repeat_last_frame`, which pad a constant run onto ONE
    # border and hand the reversal negative a first/last-frame shortcut -- the border cue arriving
    # through augmentation. 1 restores the vendored set for the reproduction check. See
    # src/playbackward/slr/augmentations/dispatcher.py (docs/paper/protocol.md).
    border_augs=0,
    drophand_first=0, use_mixup=0, gaussian_mean=0.0, gaussian_std=0.001,
    # preprocessing — note use_normalization=0: raw [0,1] coordinates, centred by subtracting 0.5
    use_normalization=0, use_clamp=0,
    use_filter_hands=1, hand_threshold=0.25,
    use_filter_zeros=1, zero_threshold=0.75,
    use_filter_mov=1, mov_threshold=0.0005,
    # sampling
    train_balance=0, train_factor_balance=1, val_balance=0, val_factor_balance=1,
    test_balance=0, test_factor_balance=1, val_augmentation=0, test_augmentation=0,
    use_curriculum=0, curriculum_inv=0,
)

# The optimisation of the SPOTER paper (Bohacek & Hruz, WACVW 2022, section 5.1): SGD at 1e-3 with
# no momentum, no weight decay and no scheduler, plain cross-entropy (no smoothing, no class
# weights), no clipping stated. Everything else -- data, augmentation, geometry -- stays the shared
# recipe. A val-only probe of whether CE-only SPOTER leaves chance at 2,731 glosses under its own
# optimiser; not a matrix cell.
RECIPES = {
    "shared": {},
    "spoter_paper": dict(optimizer="sgd", lr=1e-3, weight_decay=0.0, scheduler="none",
                         label_smoothing=0.0, loss_weighted_factor=0, clip_grad_max_norm=None),
}

# The dataset augmentation, SLR_2024's own naming (Notebooks/AblationStudy.ipynb). RECIPE is TSx3 with
# flip: p=0.5 three of 7 spatial functions (flip among them), independent p=0.5 three of the
# border-safe temporal functions. allow_flip=0 drops flip from the spatial set (6 left), as SLR_2024's
# dispatcher does; n_temporal_aug=0 is S-only. Flip mirrors each frame and swaps left and right, so it
# commutes with reversal: dropping it is about handedness, not the border cue. tsx3_flip_border puts the three
# frame-repeating temporal functions back (10 in the set, as vendored); they write a constant run onto
# one border, the border cue for an order-aware host, harmless only for a permutation-invariant one (SPOTER).
AUGS = {
    "tsx3_flip": {},
    "tsx3_flip_border": dict(border_augs=1),
    "tsx3_noflip": dict(allow_flip=0),
    "sx3_noflip": dict(allow_flip=0, n_temporal_aug=0),
}


# The arms, declared rather than branched.
#
#   views    forward passes that carry a label
#   negative what the ranking term contrasts the positive against; None = no ranking term
#   embed    where the ranking term reads from: the CLS the classifier consumes
#
# B0-B13 is the legacy family of configs/matrix.yaml: DONE at three seeds on ASLCitizen2731
# and kept as a compute control (not reported in the paper). M0-M26 is the matched family train_video.py runs,
# ported here. Earlier candidate arms are not part of this release.
ARMS = {
    "B0":  {"views": 1, "negative": None, "embed": None,
            "what": "plain cross-entropy"},
    "B2":  {"views": 3, "negative": None, "embed": None,
            "what": "three forward views, the compute control"},
    "B4s": {"views": 2, "negative": "reverse", "embed": "cls",
            "what": "the reversal ranking directly on the CLS vector the classifier consumes"},
    "B13": {"views": 2, "negative": "shuffle", "embed": "cls",
            "what": "B4s with a SHUFFLED negative: the control that separates order from direction"},
    # The MATCHED family, ported from train_video.py. Every arm runs
    # the SAME four views -- the anchor x, its augmented positive v, R(v) and block_shuffle(v) --
    # whether its loss uses them or not, and carries ONE labelled cross-entropy on v. The only
    # thing that differs between them is `aux`, so M0 is the lambda = 0 point of every other arm.
    # The negatives read the POOLED feature the classifier consumes (`features`): the CLS on
    # SignERT and SPOTER, the joint mean on TGCN, the two summed head inputs on GCN-BERT -- so the
    # family runs on every host, CLS or not. The three unlabelled views run under `batchnorm_eval`.
    "M0":  {"views": 4, "matched": True, "negative": "reverse", "objective": None, "embed": "feat",
            "what": "the matched CONTROL: four passes, one labelled view, zero auxiliary gradient; "
                    "the ranking is computed and logged at weight zero"},
    "M4s": {"views": 4, "matched": True, "negative": "reverse", "objective": "ranking", "embed": "feat",
            "what": "the ranking against the REVERSE on the pooled feature"},
    "M25": {"views": 4, "matched": True, "negative": "block_shuffle", "objective": "ranking",
            "embed": "feat",
            "what": "the same ranking against the BLOCK SHUFFLE: direction or only disorder, at "
                    "identical compute"},
    "M26": {"views": 4, "matched": True, "negative": "reverse", "objective": "commitment",
            "embed": "feat",
            "what": "the commitment objective on the reverse plus the odd budget floor"},
}

# What each backbone can host, declared rather than asserted by name. This started life as
# `if args_cli.model != "signert"`, which was true when there were two models and became a lie the
# moment there were nine. Two sets and not one, because the distinction is real:
#
#   CLS          the model returns a decision vector at h[:, 0, :] — the exact vector the classifier
#                reads. Arms with embed = cls attach here. SPOTER qualifies:
#                its decoder emits one class-query token, which IS that vector.
#   FRAME_TOKENS the model ALSO returns per-frame tokens at h[:, 1:, :], which a loss on the
#                token sequence needs. SPOTER does NOT qualify —
#                its decoder emits exactly one token, so h[:, 1:, :] is empty and the motion head
#                would convolve over a zero-length axis.
#
# Membership is gated by `return_tokens`, which is a deliberate one-line addition to a vendored file
# and exists only where an experiment has actually needed it: signert (the published arms) and
# spoter (the negative control that proves a permutation-invariant encoder cannot host the
# ranking term).
#
# spoter stays out of MODELS_WITH_FRAME_TOKENS: its decoder emits ONE token, so there is no
# h[:, 1:, :] for a motion head to convolve over.
MODELS_WITH_CLS = frozenset({"signert", "signert_rpe", "signert_nopos", "spoter", "spoter_pe"})
MODELS_WITH_FRAME_TOKENS = frozenset({"signert"})
# Pose hosts in their own folder, `hosts/<name>/adapter.py` (hosts/README.md): the adapter owns
# the model and its input mapping; the loop, the losses, the reversal and the dumps stay these.
FOLDER_HOSTS = tuple(sorted(p.parent.name for p in (REPO_ROOT / "hosts").glob("*/adapter.py")))
# Every name --model accepts: the four pose hosts of configs/matrix.yaml, then the exploratory hosts
# that are not matrix cells (WLASL100 / ASLCitizen100): SignERT with a relative position table, SignERT
# with no position at all (its order-blind control), a recurrent BiGRU, SPOTER with a sinusoidal
# position the encoder sees (SPOTER+PE, the control with its one missing ingredient), and the folder hosts.
MODELS = ("spoter", "signert", "pose_tgcn_v2", "gcn_bert", "signert_rpe", "signert_nopos",
          "bigru", "spoter_pe") + FOLDER_HOSTS


def build_args(model: str, dataset: str, num_classes: int, epochs: int,
               split_dir: Path = SPLIT_DIR) -> SimpleNamespace:
    """The namespace the vendored dataset and dataloader expect."""
    args = SimpleNamespace(**RECIPE)
    args.model_name = model
    args.num_classes = num_classes
    args.epochs = epochs
    args.training_set_path = str(split_dir / f"{dataset}_96-Train.hdf5")
    args.validation_set_path = str(split_dir / f"{dataset}_96-Val.hdf5")
    args.testing_set_path = str(split_dir / f"{dataset}_96-Test.hdf5")
    return args


# 96 joints x 2 coords. NOT a free hyperparameter: none of these architectures has an input
# projection — SignERT does `cls_token.expand(batch_size, 1, feat_dim)` and SPOTER does `self.pos + x`
# — so d_model is pinned to the width the dataloader hands over.
FEAT_DIM = 192
# The transformer geometry every model in the comparison shares. Not a guess and not matched by us:
# it is the geometry SLR_2024 itself ran on this same points96 data, recorded in the launch command
# at the foot of Src/signert/loaders/load_model.py
#
#   --num_heads=64 --num_layers_1=6 --num_layers_2=6
#   --dim_feedforward_encoder=1024 --dim_feedforward_decoder=1024
#
# with `load_model.py` forcing norm_first=True for spoter, overriding the norm_first=False
# in their own class signatures. Taking their numbers rather than ours removes "our config differs
# from theirs" as an explanation for any row in the table — the same reason the files are vendored
# rather than reimplemented. It also happens to matter a great deal: at the class defaults
# (dim_feedforward_encoder=64, post-norm, 12 layers at d_model=192) SPOTER does not train at all,
# sitting at chance with the loss pinned at log(num_classes).
#
# The published SPOTER default of num_heads=9 was chosen for their hidden_dim=108 and does not
# divide 192 anyway (192 = 2^6 * 3), so it could not have been used unchanged.
NUM_HEADS = 64
NUM_LAYERS = 6
DIM_FEEDFORWARD = 1024


def build_model(model: str, num_classes: int, dropout: float):
    from playbackward.models.slr.bigru import BiGRU
    from playbackward.models.slr.gcn_bert import GCN_BERT
    from playbackward.models.slr.pose_tgcn import GCN_muti_att
    from playbackward.models.slr.signert import SignERT
    from playbackward.models.slr.signert_nopos import SignERT_nopos
    from playbackward.models.slr.signert_rpe import SignERT_rpe
    from playbackward.models.slr.spoter import SPOTER_paper
    from playbackward.models.slr.spoter_pe import SPOTER_pe

    signert_kw = dict(num_classes=num_classes, hidden_dim=FEAT_DIM, num_heads=NUM_HEADS,
                      num_layers=NUM_LAYERS, dim_feedforward=DIM_FEEDFORWARD, dropout=dropout,
                      norm_first=True, batch_first=True)
    # Same geometry, encoder-decoder shape. norm_first=True overrides the class default, following
    # load_model.py rather than the signature.
    spoter_kw = dict(num_classes=num_classes, hidden_dim=FEAT_DIM, num_heads=NUM_HEADS,
                     num_layers_1=NUM_LAYERS, num_layers_2=NUM_LAYERS,
                     dim_feedforward_encoder=DIM_FEEDFORWARD,
                     dim_feedforward_decoder=DIM_FEEDFORWARD, dropout=dropout,
                     norm_first=True, batch_first=True)

    if model == "pose_tgcn_v2":
        # input_feature = 50 frames x 2 coords: this architecture folds time into the feature
        # dimension, which is why it cannot host the motion head.
        return GCN_muti_att(num_class=num_classes, input_feature=100, hidden_feature=200,
                            num_stage=20, p_dropout=dropout)
    if model == "signert":
        return SignERT(**signert_kw)
    if model == "spoter":
        return SPOTER_paper(**spoter_kw)
    if model == "spoter_pe":
        return SPOTER_pe(**spoter_kw)
    if model == "signert_rpe":
        return SignERT_rpe(**signert_kw)
    if model == "signert_nopos":
        return SignERT_nopos(**signert_kw)
    if model == "bigru":
        return BiGRU(num_classes=num_classes, input_dim=FEAT_DIM, hidden_dim=FEAT_DIM // 2,
                     num_layers=2, dropout=dropout)
    if model == "gcn_bert":
        # seq_len=50 must match the fixed crop `slr/dataloader.py` gives this model BY NAME; the two
        # numbers are one fact written twice, and a mismatch is a silent shape error.
        return GCN_BERT(num_classes=num_classes, hidden_features=2, seq_len=50, num_joints=96)
    if model in FOLDER_HOSTS:
        import importlib

        return importlib.import_module(f"hosts.{model}.adapter").build(num_classes, dropout)
    raise ValueError(f"unknown model {model!r}; choose one of {', '.join(MODELS)}")


def features(model, name: str, x, masks):
    """`(logits, feature)`: the vector the classifier decides from, per host."""
    if name in MODELS_WITH_CLS:
        logits, h = model(x, masks, return_tokens=True)
        return logits, h[:, 0, :]
    return model(x, masks, return_feat=True)


def unlabelled(model, name: str, x, masks):
    """The pooled feature of an unlabelled view, with activation checkpointing (see the loop).

    The forward is recomputed during backward, after the loop's `batchnorm_eval` block has exited,
    so the block is entered again inside the checkpointed function: the recompute meets BatchNorm in
    eval mode like the forward did. Without it the recompute normalised with batch statistics and
    moved the running ones (TGCN, GCN-BERT) or stopped with a CheckpointError."""
    from torch.utils.checkpoint import checkpoint

    from playbackward.losses.matched import batchnorm_eval

    def feature(t):
        with batchnorm_eval(model):
            return features(model, name, t, masks)[1]

    return checkpoint(feature, x, use_reentrant=False)


SHUFFLE_EVAL_SEED = 20260801
# Training draws a DIFFERENT permutation every epoch and every step, so B13's negative is the whole
# family of orderings rather than one fixed scramble the encoder could memorise. Evaluation does the
# opposite and holds its permutation fixed — there the draw is a measurement, not an augmentation.
SHUFFLE_TRAIN_SEED = 90210000


def evaluate(model, loader, criterion, device, block: int = 4):
    """-> (metrics dict, forward logits, reversed logits, shuffled logits, labels)."""
    import torch

    from playbackward.preprocessing.reversal_torch import reverse_padded_batch
    from playbackward.preprocessing.shuffle import normalized_kendall_tau_to_identity
    from playbackward.preprocessing.shuffle_torch import (
        block_shuffle_padded_batch,
        shuffle_padded_batch,
        shuffle_source_indices,
    )

    model.eval()
    correct = top5 = seen = 0
    loss_sum = 0.0
    logits_all, rev_all, shuf_all, block_all, labels_all = [], [], [], [], []
    same_top1 = rev_correct = 0
    same_top1_shuf = shuf_correct = 0
    same_top1_block = block_correct = 0
    taus = []
    with torch.no_grad():
        for batch_i, (inputs, masks, labels, _, _) in enumerate(loader):
            inputs, masks, labels = inputs.to(device), masks.to(device), labels.to(device)
            with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
                outputs = model(inputs, masks)
                loss_sum += float(criterion(outputs, labels)) * len(labels)
                reversed_out = model(reverse_padded_batch(inputs, masks), masks)
                # Seeded by position in the loader, not by a global draw: the private CPU generator
                # inside shuffle_padded_batch leaves the device RNG stream untouched, which is what
                # keeps the published B4s run reproducible bit for bit at the same seed.
                seed = SHUFFLE_EVAL_SEED + batch_i
                shuffled = shuffle_padded_batch(inputs, masks, seed=seed)
                shuffled_out = model(shuffled, masks)
                # The fourth view: order destroyed nearly as completely as the
                # uniform shuffle (Kendall 0.467 against 0.502 at T=50, where 0.5 is
                # the maximum) with adjacent-frame discontinuity at 1.9x the forward
                # clip instead of 4.3x. A model that separates THIS one cannot have done it from a
                # single frame pair, so it is the disorder control with the local
                # shortcut removed -- and the honest denominator for direction
                # specificity, which the uniform shuffle has been flattering.
                block_out = model(
                    # `block`, not a hard-coded 4. A run launched --shuffle-block 8 trained
                    # against 8-frame blocks and was scored against 4-frame ones, so its
                    # `block_shuffled_top1` and `direction_specificity_block` described a
                    # negative the arm had never seen, and a block sweep read as flat.
                    block_shuffle_padded_batch(inputs, masks, block=block, seed=seed),
                    masks)
            # "We shuffled it" is not a measurement. A uniform draw sits near 0.5 and a reversal at
            # 1.0, so this is also the standing reminder that reversal is the MORE disordered of the
            # two perturbations, not the milder one.
            source = shuffle_source_indices(masks, *masks.shape, seed=seed)
            lengths = (~masks).sum(1).cpu().numpy()
            taus.extend(normalized_kendall_tau_to_identity(source[i, :lengths[i]].numpy())
                        for i in range(len(lengths)))
            logits_all.append(outputs.float().cpu().numpy())
            rev_all.append(reversed_out.float().cpu().numpy())
            shuf_all.append(shuffled_out.float().cpu().numpy())
            block_all.append(block_out.float().cpu().numpy())
            labels_all.append(labels.cpu().numpy())
            pred, rev_pred = outputs.argmax(1), reversed_out.argmax(1)
            shuf_pred = shuffled_out.argmax(1)
            block_pred = block_out.argmax(1)
            correct += int((pred == labels).sum())
            rev_correct += int((rev_pred == labels).sum())
            shuf_correct += int((shuf_pred == labels).sum())
            same_top1 += int((pred == rev_pred).sum())
            same_top1_shuf += int((pred == shuf_pred).sum())
            block_correct += int((block_pred == labels).sum())
            same_top1_block += int((pred == block_pred).sum())
            top5 += int((outputs.topk(min(5, outputs.shape[1]), dim=1).indices
                         == labels[:, None]).any(1).sum())
            seen += len(labels)
    metrics = {"top1": correct / seen, "top5": top5 / seen, "loss": loss_sum / seen,
               "reversed_top1": rev_correct / seen, "same_top1_rate": same_top1 / seen,
               "shuffled_top1": shuf_correct / seen,
               "same_top1_rate_shuffled": same_top1_shuf / seen,
               "block_shuffled_top1": block_correct / seen,
               "same_top1_rate_block_shuffled": same_top1_block / seen,
               # Direction specificity twice, against both disorder controls. The uniform version is
               # kept unchanged so every earlier number stays comparable; the block version is the
               # honest one, because the uniform shuffle can be rejected from a single frame pair
               # and therefore flatters any arm that learned that shortcut instead of order.
               "direction_specificity": (same_top1_shuf - same_top1) / seen,
               "direction_specificity_block": (same_top1_block - same_top1) / seen,
               "shuffle_kendall_tau": float(np.mean(taus))}
    return (metrics, np.concatenate(logits_all), np.concatenate(rev_all),
            np.concatenate(shuf_all), np.concatenate(labels_all), np.concatenate(block_all))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="signert", choices=MODELS,
                        help="backbone. Grouped by what it does about temporal position; see "
                             "src/playbackward/models/slr/__init__.py for the grouping and why it is the "
                             "axis the comparison is organised on")
    parser.add_argument("--arm", default="B0", choices=sorted(ARMS),
                        help="; ".join(f"{k} = {v['what']}" for k, v in sorted(ARMS.items())))
    parser.add_argument("--lambda-aux", type=float, default=0.1, help="weight of the auxiliary term")
    parser.add_argument("--gamma", type=float, default=0.2, help="margin between positive and reverse")
    parser.add_argument("--tau", type=float, default=0.1, help="ranking softness")
    parser.add_argument("--shuffle-block", type=int, default=4,
                        help="block length of the block-shuffle EVALUATION column and of M25's "
                             "negative. 4 keeps Kendall distance at 0.45-0.47 "
                             "(0.5 is the maximum) while cutting adjacent-frame discontinuity from "
                             "3.6-4.3x the forward clip to 1.6-1.9x. NOT 8: at T=32 that leaves "
                             "four blocks, so one draw in 24 is the identity.")
    parser.add_argument("--kappa", type=float, default=0.1,
                        help="the matched family's odd budget floor (M26); no effect on the B arms")
    parser.add_argument("--dataset", default="ASLCitizen2731")
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR,
                        help="where the {dataset}_96-*.hdf5 files live")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="override the recipe's 64 — needed when 3-pass arms share a GPU. Must "
                             "be identical across arms being compared.")
    parser.add_argument("--num-workers", type=int, default=None,
                        help="override the recipe's 4 dataloader workers. It DOES change the run: "
                             "the vendored dataset draws every augmentation from `random` and "
                             "`np.random`, which torch reseeds per worker, so the worker count "
                             "selects a different augmentation stream. Measured on "
                             "B4s/signert/ASLCitizen100 seed 379, two epochs, everything else "
                             "identical: top-1 0.1501 at 0 workers against 0.1221 at 4, with each "
                             "setting bit-identical across two launches -- 2.8 points, and not "
                             "noise. This help used to say 'it changes no batch, no loss and no "
                             "schedule'. Keep it identical across arms being compared; it is "
                             "recorded in "
                             "the run record.")
    parser.add_argument("--wandb", action="store_true",
                        help="log to Weights & Biases (WANDB_* / PROJECT_WANDB / ENTITY from .env)")
    parser.add_argument("--num-classes", type=int, default=2731)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--early-stopping", type=int, default=800,
                        help="patience, in epochs; 0 = off")
    parser.add_argument("--seed", type=int, default=379)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--aug", default="tsx3_flip", choices=sorted(AUGS),
                        help="dataset augmentation: tsx3_flip = the recipe every run so far used; "
                             "tsx3_noflip drops flip; sx3_noflip drops flip and the temporal set")
    parser.add_argument("--recipe", default="shared", choices=sorted(RECIPES),
                        help="shared = the SLR_2024 recipe every host runs; spoter_paper = the "
                             "SPOTER paper's optimiser (SGD 1e-3, no momentum/decay/scheduler, "
                             "plain CE, no clipping), recorded in the run record")
    parser.add_argument("--tag", default="", help="suffix for the run record")
    parser.add_argument("--dry-run", action="store_true",
                        help="build everything, run two epochs, write nothing")
    args_cli = parser.parse_args(argv)
    if args_cli.epochs < 1:
        parser.error(
            f"--epochs {args_cli.epochs} is not a run. It would build everything and write a record "
            f"with best.top1 0.0 that downstream scripts read as a finished run. Use --dry-run to "
            f"train two epochs and write nothing.")
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    import torch
    import torch.nn as nn

    from playbackward.evaluation.blindness import routing_report
    from playbackward.losses.matched import auxiliary_weights, batchnorm_eval
    from playbackward.losses.torch_ranking import cosine_similarity, odd_budget_floor, ranking_term
    from playbackward.losses.torch_ranking import view_commitment as commitment
    from playbackward.preprocessing.augment import augment_pose
    from playbackward.preprocessing.reversal_torch import reverse_padded_batch
    from playbackward.preprocessing.shuffle_torch import block_shuffle_padded_batch, shuffle_padded_batch
    from playbackward.slr import dataloader as slr_loader

    def augment_flat(x):
        """A second spatial view of a flattened [N, T, 96*2] batch, on the GPU."""
        n, t, d = x.shape
        return augment_pose(x.view(n, t, d // 2, 2), scale=0.05, rotation=0.05,
                            translation=0.02, noise=0.005).view(n, t, d)

    torch.manual_seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    # Python's `random` too, and it is not decoration: the vendored dataset gates EVERY spatial and
    # temporal augmentation on `random.random()` / `random.sample`, and `AugmentationSpatial` draws
    # its angles and ratios with `random.uniform`. With workers, PyTorch's `_worker_loop` seeds this
    # module per worker from the loader generator; with `--num-workers 0` nothing did. Measured: two
    # identical launches at seed 379 gave 108 of 108 batches DIFFERENT at `--num-workers 0` and 0 of
    # 108 different at 4 -- so the one setting the flag's help calls "the only way to get fully
    # deterministic loading for a reproduction check" was the only non-reproducible one. No published
    # run is affected: all 83 records carry num_workers 4 or 16, never 0.
    random.seed(args_cli.seed)
    device = torch.device(args_cli.device if torch.cuda.is_available() else "cpu")

    args = build_args(args_cli.model, args_cli.dataset, args_cli.num_classes,
                      args_cli.epochs if not args_cli.dry_run else 2, args_cli.split_dir)
    for k, v in RECIPES[args_cli.recipe].items():
        setattr(args, k, v)
    if args_cli.recipe != "shared" and not args_cli.tag:
        parser.error(f"--recipe {args_cli.recipe} needs a --tag: its record must not take the stem "
                     f"of a shared-recipe run")
    for k, v in AUGS[args_cli.aug].items():
        setattr(args, k, v)
    if args_cli.aug != "tsx3_flip" and not args_cli.tag:
        parser.error(f"--aug {args_cli.aug} needs a --tag: its record must not take the stem of a "
                     f"tsx3_flip run")
    if args_cli.batch_size is not None:
        args.batch_size = args_cli.batch_size
    if args_cli.num_workers is not None:
        # `is not None`, not truthiness: `--num-workers 0` is the only way to get single-process,
        # fully deterministic loading for a reproduction check, and it was silently ignored while
        # the run record still said 4.
        args.num_workers = args_cli.num_workers
    if args_cli.shuffle_block < 2:
        parser.error(f"--shuffle-block {args_cli.shuffle_block} is not a block shuffle: at block 1 "
                     f"the permutation is the uniform one, so the block column silently duplicates "
                     f"the uniform one.")
    generator = torch.Generator().manual_seed(args_cli.seed)
    train_set, train_loader, val_set, val_loader, _, eval_loader, weights = \
        slr_loader.prepare_datasets(args, g=generator, device=device)
    model = build_model(args_cli.model, args_cli.num_classes, RECIPE["dropout"]).to(device)
    spec = ARMS[args_cli.arm]
    matched = bool(spec.get("matched"))
    use_rank = spec["negative"] is not None and not matched
    w = auxiliary_weights(spec, args_cli.lambda_aux, args_cli.kappa)
    lam_rev, lam_bud = w["reverse"], w["budget"]
    # Gated on `embed`, not on `views`: B2 is `views: 3, embed: None`, three forward views summed
    # into the cross-entropy, and reads no embedding at all, so it runs on every host. The matched
    # family reads the pooled feature (`features`) and runs on every host too.
    if spec["embed"] == "cls" and args_cli.model not in MODELS_WITH_CLS:
        parser.error(
            f"{args_cli.arm} reads a CLS vector at h[:, 0, :], and {args_cli.model} does not expose "
            f"one. Models that do: {', '.join(sorted(MODELS_WITH_CLS))}.")
    n_params = sum(p.numel() for p in model.parameters())
    criterion = nn.CrossEntropyLoss(
        label_smoothing=args.label_smoothing,
        weight=torch.tensor(weights, dtype=torch.float32, device=device) if weights else None)
    params = list(model.parameters())
    if args.optimizer == "sgd":
        opt = torch.optim.SGD(params, lr=args.lr, momentum=0.0, weight_decay=args.weight_decay)
    else:
        opt = torch.optim.AdamW(params, lr=args.lr,
                                weight_decay=args.weight_decay, betas=(0.9, 0.999))
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
             if args.scheduler == "cosine" else None)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    wb = None
    if args_cli.wandb and not args_cli.dry_run:
        from playbackward.config import load_env

        load_env()          # the repo's .env: WANDB_API_KEY, PROJECT_WANDB, ENTITY, WANDB_DIR
        import wandb as wb_mod
        # Clean project, named after the method. Same entity as the SLR repo, so the same people
        # can open it with the permissions they already have.
        # The tag travels into the run name, not just the file stem. Without it a re-run of a
        # published arm — to add metrics that did not exist when it was first trained — appears in
        # wandb under the identical name as the original and the two cannot be told apart.
        wb = wb_mod.init(project=os.getenv("PROJECT_WANDB", "play-it-backward"), entity=os.getenv("ENTITY"),
                         name=f"{args_cli.arm}_{args_cli.model}_{args_cli.dataset}"
                              f"_seed{args_cli.seed}{args_cli.tag}",
                         tags=["PIB-arms", args_cli.arm],
                         config={"arm": args_cli.arm, "model": args_cli.model,
                                 "dataset": args_cli.dataset, "seed": args_cli.seed,
                                 "lambda_aux": args_cli.lambda_aux, "gamma": args_cli.gamma,
                                 "tau": args_cli.tau,
                                 "negative": spec["negative"], "embed": spec["embed"],
                                 "global_batch": args.batch_size,
                                 # `vars(args)` LAST, not `**RECIPE`: `--batch-size` and
                                 # `--num-workers` mutate `args` and never reached `RECIPE`, so a run
                                 # launched at batch 32 was recorded as batch 64. Batch decides
                                 # whether two arms are comparable at all, because the shuffle draw
                                 # depends on batch shape.
                                 **vars(args)})

    log.info("%s %s | %s | %d classes | %.2fM params | %d train / %d val | seed %d | %s",
             args_cli.arm, args_cli.model, args_cli.dataset, args_cli.num_classes, n_params / 1e6,
             len(train_set), len(val_set), args_cli.seed, device)

    # Read HEAD HERE, not where the record is written. `git_commit` claims to identify the code that
    # ran, and read at the end of a six-hour run it identifies whatever a concurrent commit had
    # added by then instead. That is how an earlier set of runs came to carry five different
    # commits for eight runs launched from one tree, and the earlier ones name commits that do not
    # contain the backbone files the run executed. Reading it at
    # startup costs one subprocess and makes the field mean what it says.
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True, cwd=REPO_ROOT).stdout.strip()

    stem = f"{args_cli.arm}_{args_cli.model}_{args_cli.dataset}_seed{args_cli.seed}{args_cli.tag}"

    # The same guard `train_video.py` grew, for the same reason and a smaller blast radius. Here the
    # dumps and the record are both written at the END from arrays held in memory, so those two
    # always agree -- but the CHECKPOINT is written during training, so a second launch under one
    # stem can leave run A's checkpoint beside run B's dumps and record with nothing detecting it.
    # In the video trainer that mixture actually happened: one run's report says epoch 30 / 0.9278
    # while its checkpoint and dumps say epoch 36 / 0.9251.
    existing = [f"{stem}.json", f"{stem}_best.pth", f"{stem}_val_logits.npy"]
    clash = [n for n in existing if (RUNS / n).exists()]
    # `not dry_run`: a dry run returns before every write, so a guard that fires on it fires on
    # input that cannot clobber anything.
    if clash and not args_cli.dry_run:
        raise SystemExit(
            f"{stem} already has {len(clash)} artifact(s) under {RUNS}, first {clash[0]}. The "
            f"checkpoint is written during training and the dumps at the end, so a second launch "
            f"would leave a set describing two runs. Pass a different --tag, or move the old files "
            f"out first.")

    best = {"top1": 0.0, "top5": 0.0, "epoch": 0}
    best_logits = best_labels = best_rev_logits = best_shuf_logits = None
    best_block_logits = None
    since_improved = 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = rank_total = seen = 0
        for step, (inputs, masks, labels, _, _) in enumerate(train_loader):
            inputs, masks, labels = inputs.to(device), masks.to(device), labels.to(device)
            with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
                if matched:
                    # The matched family, `train_video.py` verbatim on pose. ONE labelled view: the
                    # augmented positive `v`. The anchor `x`, R(v) and block_shuffle(v) go through
                    # the encoder unlabelled, under `batchnorm_eval`, so the running statistics only
                    # ever see `v` on the hosts that have BatchNorm (TGCN, GCN-BERT). Both negatives
                    # are built from `v`, so each differs from it only in frame order.
                    v = augment_flat(inputs)
                    seed = SHUFFLE_TRAIN_SEED + epoch * 10_000 + step
                    rev_v = reverse_padded_batch(v, masks)
                    blk_v = block_shuffle_padded_batch(v, masks, block=args_cli.shuffle_block,
                                                       seed=seed)
                    logits_v, h_v = features(model, args_cli.model, v, masks)
                    # The three unlabelled forwards are CHECKPOINTED: only their inputs are kept
                    # and each is recomputed during backward, one at a time. Numerically identical
                    # (the RNG state is restored for dropout), it is what lets the four-pass family
                    # run at the B family's batch of 64 on the transformer hosts: at T = 300 one
                    # SignERT forward holds ~24 GB of attention activations, so three retained
                    # passes beside the labelled one overflowed the 80 GB card.
                    with batchnorm_eval(model):
                        h_x = unlabelled(model, args_cli.model, inputs, masks)
                        h_r = unlabelled(model, args_cli.model, rev_v, masks)
                        h_b = unlabelled(model, args_cli.model, blk_v, masks)
                    h_v, h_x, h_r, h_b = (torch.nn.functional.normalize(h, dim=1)
                                          for h in (h_v, h_x, h_r, h_b))
                    s_pos = cosine_similarity(h_v, h_x)
                    h_n = h_r if spec["negative"] == "reverse" else h_b
                    s_neg = cosine_similarity(h_v, h_n)
                    aux = torch.zeros((), device=device)
                    if spec["objective"] == "commitment":
                        rank = commitment(h_v, h_r)["total"]
                        floor = odd_budget_floor(h_v, h_r, args_cli.kappa)
                        aux = lam_rev * rank + lam_bud * floor["total"]
                    else:
                        # M0 lands here too and computes the ranking it does NOT pay for.
                        rank = ranking_term(s_pos, s_neg, args_cli.gamma, args_cli.tau)
                        if spec["objective"] == "ranking":
                            aux = args_cli.lambda_aux * rank
                    ce = criterion(logits_v, labels)
                    loss = ce + aux
                elif not use_rank and args_cli.arm != "B2":
                    loss = criterion(model(inputs, masks), labels)
                    rank = torch.zeros((), device=device)
                elif args_cli.arm == "B2":
                    # The compute control: three FORWARD views, so B2 and B4s make the same number
                    # of encoder passes and any difference between them is the loss, not the budget.
                    views = [inputs, augment_flat(inputs), augment_flat(inputs)]
                    loss = sum(criterion(model(v, masks), labels) for v in views) / 3.0
                    rank = torch.zeros((), device=device)
                else:
                    logits, h_anchor = model(inputs, masks, return_tokens=True)
                    # The three views of the B family (`playbackward.preprocessing`). The anchor is the batch
                    # as the dataset
                    # augmented it; the positive is a second, lighter spatial augmentation on top;
                    # the negative is that positive with its frame order destroyed — REVERSED, which
                    # removes direction, or SHUFFLED, which removes order outright. Same frames,
                    # same augmentation, same padding mask either way.
                    positive = augment_flat(inputs)
                    logits_p, h_pos = model(positive, masks, return_tokens=True)
                    if spec["negative"] == "shuffle":
                        negative = shuffle_padded_batch(
                            positive, masks, seed=SHUFFLE_TRAIN_SEED + epoch * 10_000 + step)
                    else:
                        negative = reverse_padded_batch(positive, masks)
                    _, h_neg = model(negative, masks, return_tokens=True)
                    # The ranking reads the CLS vector the classifier consumes -- `embed = cls`,
                    # B4s verbatim.
                    q_a, q_p, q_n = (torch.nn.functional.normalize(h[:, 0, :], dim=1)
                                     for h in (h_anchor, h_pos, h_neg))
                    s_pos = cosine_similarity(q_a, q_p)
                    s_neg = cosine_similarity(q_a, q_n)
                    rank = ranking_term(s_pos, s_neg, args_cli.gamma, args_cli.tau)
                    # Both FORWARD views carry the label; the reverse carries none (9.3).
                    loss = 0.5 * (criterion(logits, labels) + criterion(logits_p, labels)) \
                        + args_cli.lambda_aux * rank
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            if args.clip_grad_max_norm is not None:
                nn.utils.clip_grad_norm_(params, args.clip_grad_max_norm)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            total += float(loss.detach()) * len(labels)
            rank_total += float(rank.detach()) * len(labels)
            seen += len(labels)
        if sched is not None:
            sched.step()

        m, logits, rev_logits, shuf_logits, labels_np, block_logits = evaluate(
            model, val_loader, criterion, device, block=args_cli.shuffle_block)
        # The decomposition, every epoch, on arrays already in memory: no forward pass, no GPU. It
        # answers the question the raw rate cannot — whether the classifier is failing to SEE order
        # or failing to USE what it sees. See playbackward.evaluation.blindness.
        routing = routing_report(logits, rev_logits)
        if wb:
            # Metric names written for a reader, not a programmer: the group prefix declares the
            # expected direction (wandb turns each prefix into its own panel section), and the name
            # states the event being counted. The blindness rate is reported INVERTED — prediction
            # CHANGES when the video is reversed — so that, like everything else under UP_, higher
            # is better and nobody has to remember which way a metric should move.
            # Split prefixes follow the field convention (Keras val_loss, Lightning train/val):
            # the split is a PREFIX inside the metric name, because the first path segment is the
            # direction group and wandb only sections panels by that first level.
            payload = {
                "epoch": epoch,
                "UP_accuracy/val_top1_normal_video": m["top1"],
                "UP_accuracy/val_top5_normal_video": m["top5"],
                "UP_temporal_awareness/val_prediction_changes_when_video_reversed":
                    1.0 - m["same_top1_rate"],
                "UP_temporal_awareness/val_accuracy_gap_normal_minus_reversed":
                    m["top1"] - m["reversed_top1"],
                # Kept pointing at reversed_top1, which is what it has always been: accuracy of the
                # reversed clip against the TRUE label. Renaming would break every earlier run, so
                # the honest fix is the alias below plus a corrected row in docs/paper/protocol.md § Metrics.
                "DOWN_blindness/val_reversed_video_still_classified_as_original":
                    m["reversed_top1"],
                "DOWN_blindness/val_reversed_video_still_correct": m["reversed_top1"],
                # The curve the metric's NAME promises, and the one that behaves the way a blindness
                # measure should: an untrained model answers nearly the same thing for everything, so
                # this starts near 1 and falls as the model learns to read order. reversed_top1
                # cannot do that — it starts at chance and must first RISE while the model learns to
                # classify at all, which is why the two need separate names.
                "DOWN_blindness/val_reversed_video_keeps_the_forward_answer": m["same_top1_rate"],
                # The shuffle control. Order destroyed instead of direction reversed.
                "DOWN_blindness/val_random_shuffle_video_still_classified_as_original":
                    m["shuffled_top1"],
                "DOWN_blindness/val_random_shuffle_video_keeps_the_forward_answer":
                    m["same_top1_rate_shuffled"],
                # MIS-GROUPED, and kept only so the six arms already in flight when this was
                # discovered stay comparable. It is not a metric that should rise: see CTRL_shuffle
                # below. New analysis reads the CTRL_ name.
                "UP_temporal_awareness/val_prediction_changes_when_video_random_shuffled":
                    1.0 - m["same_top1_rate_shuffled"],
                # A shuffled clip is still made of the sign's own frames, so a lexical classifier
                # naming it correctly is the bag-of-frames doing its job, not a failure. Measured:
                # shuffling PROJECTS the logits onto their R-even part (cos 0.968 to e against 0.952
                # to the original logits in B4s) rather than pushing them at a rival — it destroys
                # direction while leaving identity. Reversal instead FLIPS the odd part, a coherent
                # displacement of 2|o| toward rivals, roughly three times larger.
                #
                # So a high value here is the signature of a SCRAMBLE DETECTOR, not of a temporal
                # model: an arm trained on shuffled negatives (B13) reaches 0.68 while its reversal
                # sensitivity stays at 0.15, because scrambled frames carry impossible jumps and
                # spotting those is out-of-distribution detection. Reversal has no such shortcut —
                # a reversed clip is locally as smooth as the original.
                "CTRL_shuffle/val_prediction_changes_when_video_random_shuffled":
                    1.0 - m["same_top1_rate_shuffled"],
                "CTRL_shuffle/val_mean_normalized_kendall_tau_to_identity":
                    m["shuffle_kendall_tau"],
                # The number that earns the word "directional". Reversal must move the answer MORE
                # than a shuffle does; if the two match, the model only noticed incoherent input.
                "UP_temporal_awareness/val_direction_specificity_shuffled_minus_reversed":
                    m["same_top1_rate_shuffled"] - m["same_top1_rate"],
                # Where the order lives and whether it reaches the decision (see the module).
                "DOWN_representation/val_logit_time_odd_energy_fraction":
                    routing["logit_odd_energy_fraction"],
                "DOWN_blindness/val_odd_displacement_deficit_ratio_median":
                    routing["median_margin_deficit_ratio"],
                # `total` is the objective that was optimised, CE + lambda * rank, not CE
                # alone; on B0/B2 the two coincide because rank is identically zero.
                "DOWN_loss/train_total_loss": total / seen,
                "DOWN_loss/train_reversal_ranking_loss": rank_total / seen,
                "DOWN_loss/val_crossentropy_loss": m["loss"],
            }
            wb.log(payload)
        if m["top1"] > best["top1"]:
            best = {"top1": m["top1"], "top5": m["top5"], "epoch": epoch,
                    "reversed_top1": m["reversed_top1"], "same_top1_rate": m["same_top1_rate"],
                    "shuffled_top1": m["shuffled_top1"],
                    "same_top1_rate_shuffled": m["same_top1_rate_shuffled"],
                    "logit_odd_energy_fraction": routing["logit_odd_energy_fraction"]}
            best_logits, best_labels, best_rev_logits = logits, labels_np, rev_logits
            best_shuf_logits = shuf_logits
            best_block_logits = block_logits
            since_improved = 0
            if not args_cli.dry_run:
                # The reversal diagnostic needs the WEIGHTS, not just the logits — losing a 19-hour
                # run to that omission once was enough.
                RUNS.mkdir(parents=True, exist_ok=True)
                torch.save({"model": model.state_dict(), "epoch": epoch, "best": best,
                            "arm": args_cli.arm}, RUNS / f"{stem}_best.pth")
        else:
            since_improved += 1
        if epoch % 10 == 0 or epoch <= 3:
            log.info("  epoch %4d  loss %.4f  rank %.4f  top1 %.4f  rev-top1 %.4f  same-top1 %.4f"
                     "  shuf-same %.4f  f_logit %.4f  best %.4f", epoch, total / seen,
                     rank_total / seen, m["top1"], m["reversed_top1"], m["same_top1_rate"],
                     m["same_top1_rate_shuffled"], routing["logit_odd_energy_fraction"],
                     best["top1"])
        # `and args_cli.early_stopping`, so 0 means OFF as it does in train_video.py.
        # Without it `--early-stopping 0` stopped after the first evaluated epoch and
        # still wrote a complete-looking record -- the opposite of what the same flag
        # does on the other trainer, which a shared sweep driver would hit.
        stop = bool(args_cli.early_stopping) and since_improved >= args_cli.early_stopping
        if stop:
            log.info("early stopping: no improvement for %d evaluated epochs",
                     args_cli.early_stopping)
            break

    minutes = (time.time() - t0) / 60
    log.info("")
    log.info("%s %s best val top1 %.4f  top5 %.4f  (epoch %d)  %.1f min",
             args_cli.arm, args_cli.model, best["top1"], best["top5"], best["epoch"], minutes)

    if args_cli.dry_run:
        log.info("(dry run — nothing written)")
        return 0

    RUNS.mkdir(parents=True, exist_ok=True)
    if best_logits is not None:
        np.save(RUNS / f"{stem}_val_logits.npy", best_logits.astype(np.float32))
        np.save(RUNS / f"{stem}_rev_logits.npy", best_rev_logits.astype(np.float32))
        np.save(RUNS / f"{stem}_shuf_logits.npy", best_shuf_logits.astype(np.float32))
        # The block-shuffled view is written under its own name rather than replacing
        # the uniform one: every published number reads _shuf_logits and must keep
        # reading exactly what it read before.
        np.save(RUNS / f"{stem}_blockshuf_logits.npy",
                best_block_logits.astype(np.float32))
        np.save(RUNS / f"{stem}_val_labels.npy", best_labels)
    (RUNS / f"{stem}.json").write_text(json.dumps({
        "arm": args_cli.arm, "model": args_cli.model, "dataset": args_cli.dataset,
        "seed": args_cli.seed, "lambda_aux": args_cli.lambda_aux,
        "gamma": args_cli.gamma, "tau": args_cli.tau,
        # `kappa` has no effect on the B arms; it is recorded so the matched-family port reads the
        # same record shape. Every knob that defines the loss a row ran belongs in its record.
        "kappa": args_cli.kappa, "shuffle_block": args_cli.shuffle_block,
        "negative": spec["negative"], "embed": spec["embed"],
        "matched": matched, "objective": spec.get("objective"),
        "lambda_reverse": lam_rev if matched else None,
        "lambda_budget": lam_bud if matched and spec.get("objective") == "commitment" else None,
        # How the three unlabelled views met BatchNorm on the hosts that have it (TGCN, GCN-BERT):
        # under `batchnorm_eval`, the running statistics only ever see `v`.
        "bn_unlabelled": "eval" if matched else None,
        "git_commit": commit, "epochs": args.epochs,
        # The recipe AS RUN. `RECIPE` verbatim ignored every override applied to `args`.
        "recipe": {k: getattr(args, k, v) for k, v in RECIPE.items()},
        "recipe_name": args_cli.recipe,
        "aug_name": args_cli.aug,
        "global_batch": args.batch_size, "num_workers": args.num_workers,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "best": best, "minutes": minutes, "device": str(device), "params": n_params,
    }, indent=2))
    log.info("run record -> %s", RUNS / f"{stem}.json")
    if wb:
        wb.summary.update(best)
        wb.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())

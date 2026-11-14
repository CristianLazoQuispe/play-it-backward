#!/usr/bin/env python3
"""The reversal test on a PUBLISHED recogniser, with the host's own preprocessing and no training.

    python scripts/eval/eval_external_checkpoint.py --host i3d_asl_citizen --split Val --dry-run
    python scripts/eval/eval_external_checkpoint.py --host stgcn_asl_citizen --split Test --allow-test
"""

from __future__ import annotations

import argparse
import hashlib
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
from playbackward.preprocessing.shuffle import block_shuffle_permutation, shuffle_permutation  # noqa: E402

log = logging.getLogger("eval_external_checkpoint")

SPLIT_DIR = asl_citizen().pose96_split_dir
OUT = asl_citizen().outputs_dir / "runs_external"
DATASET = "ASLCitizen2731"
WORKERS = 8
CACHE = asl_citizen().cache_dir
MEDIAPIPE = CACHE / "pose" / "mediapipe_holistic"

# One entry per published host. `published_top1` is the number the port must reproduce on the
# split it was published on; the dumps are named `{arm}_{model}_{dataset}_seed0{tag}` so the
# readers resolve them like any run.
HOSTS = {
    "i3d_asl_citizen": {
        "kind": "rgb_i3d",
        "what": "I3D fine-tuned on ASL Citizen by its authors (RGB, 2,731 glosses)",
        "code": CACHE / "sota" / "asl_citizen_code" / "I3D",
        "checkpoint": CACHE / "checkpoints" / "asl_citizen" / "ASL_citizen_I3D_weights.pt",
        "published_top1": 0.6310, "published_split": "Test",
        "frames": 64, "size": 224, "batch": 8, "block": 4,
        "arm": "I3D", "model": "official",
    },
    "stgcn_asl_citizen": {
        "kind": "pose_stgcn",
        "what": "ST-GCN on MediaPipe Holistic pose, ASL Citizen, by its authors (2,731 glosses)",
        "code": CACHE / "sota" / "asl_citizen_code" / "ST-GCN",
        "checkpoint": CACHE / "checkpoints" / "asl_citizen_stgcn" / "ASL_citizen_stgcn_weights.pt",
        "published_top1": 0.5952, "published_split": "Test",
        "frames": 128, "size": 27, "batch": 32, "block": 4,
        "arm": "STGCN", "model": "official",
    },
}
SHUFFLE_EVAL_SEED = 2_024_09_11
PER_CLIP_STRIDE = 7_919

# The authors' 27-node graph over [body 0-32, LEFT hand 33-53, RIGHT hand 54-74] after they
# re-order the three parts as (pose, left, right); verbatim from `asl_citizen_dataset_pose.py`.
STGCN_KEYPOINTS = [0, 2, 5, 11, 12, 13, 14, 33, 37, 38, 41, 42, 45, 46, 49, 50, 53, 54,
                   58, 59, 62, 63, 66, 67, 70, 71, 74]
STGCN_GRAPH = {"num_nodes": 27, "center": 0,
               "inward_edges": [[2, 0], [1, 0], [0, 3], [0, 4], [3, 5], [4, 6], [5, 7], [6, 17],
                                [7, 8], [7, 9], [9, 10], [7, 11], [11, 12], [7, 13], [13, 14],
                                [7, 15], [15, 16], [17, 18], [17, 19], [19, 20], [17, 21],
                                [21, 22], [17, 23], [23, 24], [17, 25], [25, 26]]}


# ---- the authors' frame selection, as pure functions so they can be tested --------------------

def i3d_selection(total_frames: int, max_frames: int = 64) -> tuple[list[int], int]:
    """(indices of the frames the official I3D loader reads, frameskip), from the clip length."""
    frameskip = 1
    if total_frames >= 96:
        frameskip = 2
    if total_frames >= 160:
        frameskip = 3
    # The upper clip of the start is the authors' literal per skip (64 / 96 / 160), not 64*skip.
    start = int(np.clip((total_frames - max_frames * frameskip) // 2, 0,
                        {1: 64, 2: 96, 3: 160}[frameskip]))
    span = min(max_frames * frameskip, total_frames - start)
    idx = [start + o for o in range(span) if o % frameskip == 0]
    return idx[:max_frames], frameskip


def stgcn_selection(total_frames: int, max_frames: int = 128) -> list[int]:
    """Indices the official ST-GCN loader keeps: its `downsample` when the clip is longer than `max_frames`,
    every frame otherwise. Verbatim accumulator rule."""
    if total_frames <= max_frames:
        return list(range(total_frames))
    increment = max_frames / total_frames
    curr_increment, curr_frame, keep = 0.0, 0, []
    for f in range(total_frames):
        curr_increment += increment
        if curr_increment > curr_frame:
            curr_frame += 1
            keep.append(f)
    return keep[:max_frames]


def i3d_resize(img: np.ndarray) -> np.ndarray:
    """The official loader's resize, including its naming of the first axis as `w`."""
    import cv2

    w, h = img.shape[0], img.shape[1]
    if w < 226 or h < 226:
        d = 226.0 - min(w, h)
        sc = 1 + d / min(w, h)
        img = cv2.resize(img, dsize=(0, 0), fx=sc, fy=sc)
    if w > 256 or h > 256:
        img = cv2.resize(img, (int(np.ceil(w * (256 / w))), int(np.ceil(h * (256 / h)))))
    return img


def center_crop(frames: np.ndarray, size: int) -> np.ndarray:
    t, h, w, c = frames.shape
    i = int(np.round((h - size) / 2.0))
    j = int(np.round((w - size) / 2.0))
    return frames[:, i:i + size, j:j + size, :]


def orders(t: int, seed: int, block: int) -> dict[str, np.ndarray]:
    """The four frame orders of the test over `t` selected frames: same frames, different order."""
    return {"forward": np.arange(t),
            "reversed": np.arange(t)[::-1].copy(),
            "shuffled": shuffle_permutation(t, seed),
            "block": block_shuffle_permutation(t, block, seed)}


def pad_order(order: np.ndarray, total: int, pad_with_first: bool) -> np.ndarray:
    """The official I3D padding, applied to an ORDER: repeat the first or the last frame of the reordered
    sequence until `total`. Under reversal "first" is the forward clip's last frame, which is exactly the
    host's behaviour on a backwards clip."""
    if len(order) >= total:
        return order[:total]
    fill = order[0] if pad_with_first else order[-1]
    return np.concatenate([order, np.full(total - len(order), fill, dtype=order.dtype)])


def stgcn_input(selected: np.ndarray, order: np.ndarray, total: int) -> np.ndarray:
    """`[2, total, 27]` float64 for the official ST-GCN from `[t, 543, 2]` selected pose frames in `order`:
    zero padding at the END of the reordered sequence, shoulder normalisation computed over the padded array
    (the authors' loop includes the zero frames in the centre and the scale), the (pose, left, right)
    re-ordering and the 27-node subset. Verbatim in effect."""
    data = selected[order]
    if data.shape[0] < total:
        data = np.pad(data, ((0, total - data.shape[0]), (0, 0), (0, 0)))
    shoulder_l, shoulder_r = data[:, 11, :], data[:, 12, :]
    center = ((shoulder_r + shoulder_l) / 2).mean(axis=0)
    mean_dist = float(np.mean(np.sqrt(((shoulder_l - shoulder_r) ** 2).sum(-1))))
    if mean_dist != 0:
        data = (data - center) * (1.0 / mean_dist)
    data = data[:, 0:75, :]
    pose, rh, lh = data[:, 0:33, :], data[:, 33:54, :], data[:, 54:, :]
    data = np.concatenate([pose, lh, rh], axis=1)[:, STGCN_KEYPOINTS, :]
    return np.transpose(data, (2, 0, 1)).astype(np.float64)


def clip_seed(index: int) -> int:
    return SHUFFLE_EVAL_SEED + PER_CLIP_STRIDE * index


# ---- per-clip loading ---------------------------------------------------------------------------

def decode_selected(path: str, size: int, max_frames: int) -> tuple[np.ndarray, int]:
    """uint8 `[t, size, size, 3]` in the I3D's BGR order, t <= max_frames, plus the frameskip."""
    import cv2

    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        frames.append(img)
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames decoded from {path}")
    idx, frameskip = i3d_selection(len(frames), max_frames)
    sel = np.stack([i3d_resize(frames[i]) for i in idx])
    return center_crop(sel, size), frameskip


def pose_file(video_path: str, split: str) -> Path:
    return MEDIAPIPE / split.lower() / (Path(video_path).stem + ".npy")


class SelectedFrames:
    """torch Dataset: one clip -> (selected frames, label, index, frameskip). For the RGB host the frames
    are uint8 `[t, H, W, 3]`; for the pose host `[t, 543, 2]` float from the MediaPipe cache. Built lazily
    so that importing this module needs neither torch nor cv2."""

    def __init__(self, paths, labels, spec, split):
        self.paths, self.labels, self.spec, self.split = paths, labels, spec, split

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import torch

        if self.spec["kind"] == "rgb_i3d":
            frames, frameskip = decode_selected(self.paths[i], self.spec["size"], self.spec["frames"])
            return torch.from_numpy(frames), int(self.labels[i]), i, frameskip
        pose = np.load(pose_file(self.paths[i], self.split))
        keep = stgcn_selection(pose.shape[0], self.spec["frames"])
        return torch.from_numpy(pose[keep]), int(self.labels[i]), i, 1


def collate_keep(batch):
    return batch


# ---- the hosts ----------------------------------------------------------------------------------

def load_host(spec: dict, num_classes: int, device):
    import torch

    sys.path.insert(0, str(spec["code"]))
    if spec["kind"] == "rgb_i3d":
        from pytorch_i3d import InceptionI3d  # noqa: PLC0415  (the authors' module)

        model = InceptionI3d(400, in_channels=3)
        model.replace_logits(num_classes)
        model.load_state_dict(torch.load(spec["checkpoint"], map_location="cpu"))
        return model.to(device).eval()
    from architecture.fc import FC  # noqa: PLC0415
    from architecture.network import Network  # noqa: PLC0415
    from architecture.st_gcn import STGCN  # noqa: PLC0415

    # The authors evaluate under `torch.set_default_dtype(torch.float64)` with `.double()` inputs;
    # the modules are built in float64 here for the same reason, without touching the global.
    encoder = STGCN(in_channels=2, graph_args=STGCN_GRAPH, edge_importance_weighting=True)
    decoder = FC(n_features=256, num_class=num_classes, dropout_ratio=0.05)
    model = Network(encoder=encoder, decoder=decoder).double()
    model.load_state_dict(torch.load(spec["checkpoint"], map_location="cpu"))
    return model.to(device).eval()


def host_logits(spec: dict, model, x):
    """`[B, C]` clip logits the way the authors score. I3D: per-frame logits upsampled to the input length,
    max over time (softmax is monotone, so the argsort is theirs exactly). ST-GCN: the head's output."""
    import torch
    import torch.nn.functional as F

    if spec["kind"] == "rgb_i3d":
        per_frame = model(x, pretrained=False)                                   # [B, C, T']
        per_frame = F.interpolate(per_frame, x.shape[2], mode="linear", align_corners=False)
        return torch.max(per_frame, dim=2)[0]
    return model(x)


def batch_tensor(spec: dict, frames_list, orders_list, device):
    """Selected frames with their orders -> the host's batch tensor, padding applied here on the reordered
    sequence: I3D `[B, 3, 64, H, W]` float in (x/255)*2-1; ST-GCN `[B, 2, 128, 27]`."""
    import torch

    out = []
    for frames, order in zip(frames_list, orders_list, strict=True):
        if spec["kind"] == "rgb_i3d":
            x = frames[torch.as_tensor(order, dtype=torch.long)]           # [total, H, W, 3] uint8
            x = x.to(device, non_blocking=True).float().div_(255.0).mul_(2.0).sub_(1.0)
            out.append(x.permute(3, 0, 1, 2))                                # [3, total, H, W]
        else:
            out.append(torch.from_numpy(stgcn_input(frames.numpy(), order, spec["frames"])).to(device))
    return torch.stack(out)


def forward_metrics(logits: np.ndarray, y: np.ndarray) -> dict[str, float]:
    order = np.argsort(-logits, axis=1, kind="stable")
    rank = np.argmax(order == y[:, None], axis=1)                        # 0-based
    return {"top1": float((rank < 1).mean()), "top5": float((rank < 5).mean()),
            "top10": float((rank < 10).mean()), "top20": float((rank < 20).mean()),
            "mrr": float((1.0 / (rank + 1)).mean())}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_head(path: Path) -> str:
    import subprocess

    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True, cwd=path).stdout.strip()
    except Exception:
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", required=True, choices=sorted(HOSTS))
    p.add_argument("--split", default="Val", choices=["Val", "Test"])
    p.add_argument("--allow-test", action="store_true",
                   help="Test is the split read once; refuse it unless the read is declared")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--tag", default="_ext")
    p.add_argument("--dry-run", action="store_true", help="two batches, nothing written")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

    if a.split == "Test" and not a.allow_test and not a.dry_run:
        raise SystemExit("Test is read once, by declaration. Pass "
                         "--allow-test with the entry written, or use --split Val.")
    spec = HOSTS[a.host]
    for f in (spec["code"], spec["checkpoint"]):
        if not f.exists():
            raise SystemExit(f"{f} is absent: fetch the asset first (its source is in configs/assets.yaml)")

    import torch
    from torch.utils.data import DataLoader
    from train_video import clip_list  # noqa: PLC0415

    paths, y, classes = clip_list(DATASET, a.split, split_dir=SPLIT_DIR)
    if spec["kind"] == "pose_stgcn":
        have = np.array([pose_file(pth, a.split).exists() for pth in paths])
        if a.dry_run:
            paths, y = [pth for pth, ok in zip(paths, have, strict=True) if ok], y[have]
            log.info("dry run on the %d clips whose MediaPipe pose exists", len(y))
        elif not have.all():
            missing = [pth for pth, ok in zip(paths, have, strict=True) if not ok]
            raise SystemExit(f"{len(missing)} of {len(paths)} clips have no MediaPipe pose under "
                             f"{MEDIAPIPE / a.split.lower()}, first {Path(missing[0]).name}: run "
                             f"scripts/data/extract_mediapipe_holistic.py --split {a.split} first")
    if len(y) == 0:
        raise SystemExit("no clips to evaluate")
    device = torch.device(a.device)
    model = load_host(spec, len(classes), device)
    n_par = sum(x.numel() for x in model.parameters())
    stem = f"{spec['arm']}_{spec['model']}_{DATASET}_seed0{a.tag}"
    prefix = a.split.lower()
    outs = {"forward": OUT / f"{stem}_{prefix}_logits.npy",
            "reversed": OUT / f"{stem}_{prefix}_rev_logits.npy",
            "shuffled": OUT / f"{stem}_{prefix}_shuf_logits.npy",
            "block": OUT / f"{stem}_{prefix}_blockshuf_logits.npy",
            "labels": OUT / f"{stem}_{prefix}_labels.npy",
            "record": OUT / f"{stem}_{prefix}_record.json"}
    if outs["forward"].exists() and not a.dry_run:
        raise SystemExit(f"{outs['forward']} exists. A declared dump is not silently redone; "
                         f"move it out of the way first.")
    log.info("%s | %s | %s %s | %d classes | %d clips | %.1fM params | %s\n  checkpoint %s",
             a.host, spec["what"], DATASET, a.split, len(classes), len(y), n_par / 1e6,
             a.device, spec["checkpoint"].name)

    ds = SelectedFrames(paths, y, spec, a.split)
    loader = DataLoader(ds, batch_size=spec["batch"], shuffle=False, num_workers=WORKERS,
                        collate_fn=collate_keep, pin_memory=False)
    keys = ("forward", "reversed", "shuffled", "block")
    logits = {k: np.zeros((len(y), len(classes)), dtype=np.float32) for k in keys}
    lengths = np.zeros(len(y), dtype=np.int64)
    skips = np.zeros(len(y), dtype=np.int64)
    coin = np.random.default_rng(SHUFFLE_EVAL_SEED).random(len(y)) > 0.5    # I3D: pad with first?
    t0 = time.time()
    with torch.no_grad():
        for b, batch in enumerate(loader):
            frames = [item[0] for item in batch]
            idx = [item[2] for item in batch]
            for item in batch:
                lengths[item[2]], skips[item[2]] = item[0].shape[0], item[3]
            per_key = {k: [] for k in keys}
            for frame_tensor, i in zip(frames, idx, strict=True):
                o = orders(frame_tensor.shape[0], clip_seed(i), spec["block"])
                for k in keys:
                    if spec["kind"] == "rgb_i3d":
                        per_key[k].append(pad_order(o[k], spec["frames"], bool(coin[i])))
                    else:
                        per_key[k].append(o[k])                 # the ST-GCN pads zeros, in stgcn_input
            for k in keys:
                x = batch_tensor(spec, frames, per_key[k], device)
                logits[k][idx] = host_logits(spec, model, x).float().cpu().numpy()
            if b % 50 == 0:
                done = min((b + 1) * spec["batch"], len(y))
                log.info("  %d / %d clips  %.1f min", done, len(y), (time.time() - t0) / 60)
            if a.dry_run and b >= 1:
                break
    minutes = (time.time() - t0) / 60
    n_done = min(len(y), 2 * spec["batch"]) if a.dry_run else len(y)
    got = forward_metrics(logits["forward"][:n_done], y[:n_done])
    gate = (a.split == spec["published_split"] and not a.dry_run)
    verdict = ""
    if gate:
        ok = abs(got["top1"] - spec["published_top1"]) <= 0.01
        verdict = "  GATE " + ("PASSED" if ok else "FAILED: the port is wrong, read nothing temporal")
    log.info("forward on %s (%d clips, %.1f min): top-1 %.4f  top-5 %.4f  top-10 %.4f  top-20 %.4f  "
             "MRR %.4f  | published %s top-1 %.4f%s", a.split, n_done, minutes, got["top1"],
             got["top5"], got["top10"], got["top20"], got["mrr"], spec["published_split"],
             spec["published_top1"], verdict)
    if a.dry_run:
        log.info("(dry run -- nothing written)")
        return 0

    OUT.mkdir(parents=True, exist_ok=True)
    for k in keys:
        tmp = outs[k].with_suffix(".tmp.npy")
        np.save(tmp, logits[k])
        tmp.replace(outs[k])
    np.save(outs["labels"], y.astype(np.int64))
    record = {
        "stem": stem, "host": a.host, "what": spec["what"], "split": a.split, "dataset": DATASET,
        "n_clips": int(len(y)), "n_classes": len(classes),
        "checkpoint": str(spec["checkpoint"]), "checkpoint_sha256": sha256_of(spec["checkpoint"]),
        "host_code": str(spec["code"]), "host_code_commit": git_head(spec["code"].parent),
        "code_commit": git_head(REPO_ROOT), "device": a.device, "minutes": minutes,
        "geometry": {"frames": spec["frames"], "size": spec["size"], "block": spec["block"],
                     "batch": spec["batch"], "model": spec["model"]},
        "test_rule": ("reversal, uniform shuffle and block shuffle act on the ordered list of frames "
                      "the host selected, before the host's padding (I3D: first/last frame, one coin "
                      "per clip shared by the four passes; ST-GCN: zeros at the end), crop and "
                      "normalisation; selection fixed so the passes share frames"),
        "pose_source": (str(MEDIAPIPE / a.split.lower()) if spec["kind"] == "pose_stgcn" else None),
        "per_clip_seed": {"base": SHUFFLE_EVAL_SEED, "stride": PER_CLIP_STRIDE},
        "selected_frames": {"min": int(lengths.min()), "median": float(np.median(lengths)),
                            "max": int(lengths.max()),
                            "padded_fraction": float((lengths < spec["frames"]).mean())},
        "frameskip_counts": {int(s): int((skips == s).sum()) for s in np.unique(skips)},
        "forward": got, "published_top1": spec["published_top1"],
        "published_split": spec["published_split"],
        "gate": (None if not gate else abs(got["top1"] - spec["published_top1"]) <= 0.01),
        "temporal_columns_read": False,
    }
    outs["record"].write_text(json.dumps(record, indent=1))
    log.info("wrote %s and the four logit arrays under %s", outs["record"].name, OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

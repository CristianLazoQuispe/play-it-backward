#!/usr/bin/env python3
"""SignCLIP, the authors' ASL-Citizen fine-tune, as an external host: the five arrays and the record.

The answer of a clip is the gloss whose text prompt ``<en> <ase> GLOSS`` has the largest dot product
with the clip embedding (SignCLIP has no classification head; the paper's table names this kind of
row). Prompt, similarity and the 256-frame rule were chosen on Val; nothing is chosen on Test.

    python scripts/eval/dump_signclip.py --split val --limit 500 --runs-dir R --mmpt-dir M \\
        --checkpoint C --poses-dir P --tag _chk
    python scripts/eval/dump_signclip.py --split test --dry-run ...
    python scripts/eval/dump_signclip.py --split test --allow-test --declaration "<commit or PR>" ...

Test is a protocol event (docs/paper/protocol.md, The test read): it needs --allow-test and a
--declaration, and it refuses to overwrite a set of dumps that exists. The rows follow
data/splits/asl_citizen_test.csv, not the official test.csv (only 2 of 32,941 positions agree).
The model's own code lives in SignCLIP's examples/MMPT (--mmpt-dir); its configs use relative paths,
so the script changes the working directory to it before loading anything.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from playbackward.config import asl_citizen  # noqa: E402
from playbackward.evaluation.dumps import dump_paths  # noqa: E402
from playbackward.preprocessing.shuffle import block_shuffle_permutation, shuffle_permutation  # noqa: E402

STEM = "SignCLIP_official_ASLCitizen2731_seed0_ext"
MODEL = "asl_citizen"
MAX_FRAMES = 256
BLOCK = 4
SEED_BASE, SEED_STRIDE = 20240911, 7919
PUBLISHED_TOP1 = 0.46
VIEWS = ("fwd", "rev", "shuf", "block")
N_TEST, N_CLASSES, DIM = 32941, 2731, 768


def reorder(pose, order):
    """The same pose with its frames (and their confidences) in `order`."""
    out = copy.deepcopy(pose)
    out.body.data = out.body.data[order]
    out.body.confidence = out.body.confidence[order]
    return out


def make_views(pose, index: int):
    """The four passes of one clip. Frames are cut to MAX_FRAMES BEFORE reordering so the four
    views share frames and differ only in order; the seed is per clip and shared by both shuffles."""
    t = pose.body.data.shape[0]
    if t > MAX_FRAMES:
        pose = reorder(pose, np.arange(MAX_FRAMES))
        t = MAX_FRAMES
    seed = SEED_BASE + SEED_STRIDE * index
    idx = np.arange(t)
    views = {
        "fwd": pose,
        "rev": reorder(pose, idx[::-1].copy()),
        "shuf": reorder(pose, idx[shuffle_permutation(t, seed)]),
        "block": reorder(pose, idx[block_shuffle_permutation(t, BLOCK, seed)]),
    }
    return views, t


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_head(path: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def vocabulary(splits_dir: Path) -> list[str]:
    """The 2,731 glosses of Train, sorted: the order of every logit column."""
    with open(splits_dir / "train.csv", newline="") as fh:
        return sorted({row["Gloss"] for row in csv.DictReader(fh)})


def read_rows(split: str, splits_dir: Path) -> list[dict[str, str]]:
    """`video`, `gloss` per row, in the order the dumps must follow."""
    if split == "test":
        path = REPO_ROOT / "data" / "splits" / "asl_citizen_test.csv"
        with open(path, newline="") as fh:
            lines = [ln for ln in fh if not ln.startswith("#")]
        return [{"video": r["video_name"], "gloss": r["gloss"], "label": r["label"]}
                for r in csv.DictReader(lines)]
    with open(splits_dir / f"{split}.csv", newline="") as fh:
        return [{"video": r["Video file"], "gloss": r["Gloss"]} for r in csv.DictReader(fh)]


def pose_path(poses_dir: Path, video: str) -> Path:
    return poses_dir / (video[:-4] + ".pose")


def check_inputs(args, rows, vocab, splits_dir: Path) -> list[str]:
    """Every problem with the inputs, found without opening a pose or loading the model."""
    problems = []
    g2i = {g: i for i, g in enumerate(vocab)}
    if len(vocab) != N_CLASSES:
        problems.append(f"vocabulary: {len(vocab)} glosses, expected {N_CLASSES}")
    if args.split == "test":
        if len(rows) != N_TEST:
            problems.append(f"test csv: {len(rows)} rows, expected {N_TEST}")
        bad = [i for i, r in enumerate(rows) if g2i.get(r["gloss"]) != int(r["label"])]
        if bad:
            problems.append(f"{len(bad)} rows whose label is not their gloss's index (first: row {bad[0]})")
        with open(splits_dir / "test.csv", newline="") as fh:
            official = {r["Video file"] for r in csv.DictReader(fh)}
        if {r["video"] for r in rows} != official:
            problems.append("the clips of the repo csv differ from the official test.csv")
    unknown = sorted({r["gloss"] for r in rows if r["gloss"] not in g2i})
    if unknown:
        problems.append(f"glosses outside the Train vocabulary: {unknown[:3]}")
    missing = [r["video"] for r in rows
               if not pose_path(args.poses_dir, r["video"]).exists()
               or pose_path(args.poses_dir, r["video"]).stat().st_size == 0]
    if missing:
        problems.append(f"{len(missing)} clips without a pose in {args.poses_dir} (first: {missing[0]})")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--runs-dir", type=Path, required=True,
                        help="where the five arrays and the record go")
    parser.add_argument("--mmpt-dir", type=Path, required=True, help="SignCLIP's examples/MMPT")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="asl_citizen_finetune_checkpoint_best.pt")
    parser.add_argument("--poses-dir", type=Path, required=True, help="one MediaPipe .pose (with z) per clip")
    parser.add_argument("--aux-dir", type=Path, help="where the embeddings and the failures list go")
    parser.add_argument("--tag", default="", help="appended to the stem (use it for partial runs)")
    parser.add_argument("--limit", type=int, default=0, help="first N rows; Val only")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate the inputs; no model, no pose opened")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--declaration", help="the commit or PR that declares the Test read")
    args = parser.parse_args(argv)

    splits_dir = Path(asl_citizen().splits_dir)
    vocab = vocabulary(splits_dir)
    rows = read_rows(args.split, splits_dir)
    if args.limit:
        if args.split == "test":
            parser.error("--limit is for Val: a partial Test read is still a Test read")
        rows = rows[: args.limit]
    stem = STEM + args.tag
    paths = dump_paths(stem, args.split, args.runs_dir)
    record_path = args.runs_dir / f"{stem}_{args.split}_record.json"

    problems = check_inputs(args, rows, vocab, splits_dir)
    existing = [p.name for p in [*paths.values(), record_path] if p.exists()]
    if existing:
        problems.append(f"dumps exist and are not overwritten: {existing}")
    print(f"split={args.split} clips={len(rows)} classes={len(vocab)} stem={stem}", flush=True)
    for problem in problems:
        print(f"PROBLEM: {problem}")
    if problems:
        return 1
    if args.dry_run:
        print("dry run ok: no pose opened, no model loaded, no Test read")
        return 0
    if args.split == "test" and not (args.allow_test and args.declaration):
        print("Test is a protocol event: it needs --allow-test and --declaration '<commit or PR>'")
        return 2
    return run(args, rows, vocab, stem, paths, record_path)


def run(args, rows, vocab, stem: str, paths: dict[str, Path], record_path: Path) -> int:
    os.chdir(args.mmpt_dir)
    sys.path.insert(0, str(args.mmpt_dir))
    import demo_sign
    import torch
    from pose_format import Pose

    n = len(rows)
    g2i = {g: i for i, g in enumerate(vocab)}
    labels = np.array([g2i[r["gloss"]] for r in rows], dtype=np.int64)
    started = time.time()
    prompts = [f"<en> <ase> {g}" for g in vocab]
    text = np.concatenate(
        [demo_sign.embed_text(prompts[k:k + 256], MODEL) for k in range(0, len(prompts), 256)])
    print(f"[{time.strftime('%H:%M:%S')}] text {text.shape}", flush=True)

    emb = {v: np.zeros((n, DIM), dtype=np.float32) for v in VIEWS}
    ok = np.zeros(n, dtype=bool)
    failures: list[tuple[str, str]] = []
    truncated, frames = 0, []
    t_clips = time.time()
    for i, row in enumerate(rows):
        try:
            with open(pose_path(args.poses_dir, row["video"]), "rb") as fh:
                pose = Pose.read(fh.read())
            views, t = make_views(pose, i)
            for v in VIEWS:
                emb[v][i] = demo_sign.embed_pose(views[v], MODEL)[0]
            ok[i] = True
            truncated += int(pose.body.data.shape[0] > MAX_FRAMES)
            frames.append(t)
        except Exception as err:  # noqa: BLE001 - a clip without a usable pose is a wrong answer, listed
            failures.append((row["video"], f"{type(err).__name__}: {str(err)[:120]}"))
        if (i + 1) % 1000 == 0 or i + 1 == n:
            rate = (i + 1) / (time.time() - t_clips)
            print(f"[{time.strftime('%H:%M:%S')}] {i + 1}/{n} ok={int(ok.sum())} failed={len(failures)} "
                  f"| {rate:.1f} clips/s | ~{(n - i - 1) / rate / 60:.1f} min left", flush=True)

    logits = {v: (emb[v] @ text.T).astype(np.float32) for v in VIEWS}
    for i in np.flatnonzero(~ok):  # no pose: counted as wrong, never as a hit on the mate
        for v in VIEWS:
            logits[v][i, :] = 0.0
            logits[v][i, labels[i]] = -1e4

    arrays = {"forward": logits["fwd"], "reversed": logits["rev"], "shuffled": logits["shuf"],
              "block": logits["block"], "labels": labels}
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    for key, arr in arrays.items():
        tmp = paths[key].with_name(paths[key].name + ".tmp.npy")
        np.save(tmp, arr)
        os.replace(tmp, paths[key])
    if args.aux_dir:
        args.aux_dir.mkdir(parents=True, exist_ok=True)
        np.savez(args.aux_dir / f"{stem}_{args.split}_embeddings.npz", text=text, labels=labels, ok=ok,
                 **{f"clip_{v}": emb[v] for v in VIEWS})
        with open(args.aux_dir / f"{stem}_{args.split}_failures.txt", "w") as fh:
            fh.writelines(f"{video}\t{msg}\n" for video, msg in failures)

    top1 = float((logits["fwd"].argmax(1) == labels).mean())
    top5 = float((np.argsort(-logits["fwd"], axis=1)[:, :5] == labels[:, None]).any(axis=1).mean())
    forward_answer = logits["fwd"].argmax(1)
    same = {v: float((logits[v].argmax(1) == forward_answer).mean()) for v in ("rev", "shuf", "block")}
    record = {
        "stem": stem, "host": "signclip_asl_citizen_finetune",
        "what": "SignCLIP fine-tuned on ASL Citizen by its authors (J22Melody/fairseq, examples/MMPT); pose "
                "input MediaPipe Holistic x,y,z (203 keypoints, 609 features per frame); the answer of a "
                "clip is the gloss whose text '<en> <ase> GLOSS' has the largest dot product with it",
        "split": args.split.capitalize(), "dataset": "ASLCitizen2731", "n_clips": n, "n_classes": N_CLASSES,
        "head": "text-prompt dot product", "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_of(args.checkpoint),
        "fairseq_commit": git_head(args.mmpt_dir.parents[1]), "code_commit": git_head(REPO_ROOT),
        "script_sha256": sha256_of(Path(__file__).resolve()), "declaration": args.declaration,
        "geometry": {"frames": MAX_FRAMES, "size": 609, "block": BLOCK, "batch": 1},
        "views": {"order": "forward, reversed, uniform shuffle, block shuffle (block=4)",
                  "per_clip_seed": {"base": SEED_BASE, "stride": SEED_STRIDE, "index": "row of the dump csv"},
                  "rule": "first 256 frames kept BEFORE reordering; the views act on the pose sequence "
                          "before SignCLIP's own preprocessing"},
        "pose_source": "MediaPipe Holistic via pose-format video_to_pose, with z",
        "prompt": "<en> <ase> {gloss} (uppercase, variant digit kept); similarity: dot product; "
                  "both chosen on Val",
        "n_pose_ok": int(ok.sum()), "n_pose_failed": len(failures), "n_truncated_to_256": truncated,
        "failed_clip_rule": "all-zero logits except -1e4 on the label column (counted as wrong)",
        "forward": {"top1": top1, "top5": top5}, "same_answer": same,
        "published_top1": PUBLISHED_TOP1, "published_split": "Test (SignCLIP paper, Table 5, fine-tuned)",
        "torch": torch.__version__, "numpy": np.__version__, "minutes": (time.time() - started) / 60,
    }
    tmp = record_path.with_name(record_path.name + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(record, fh, indent=1)
    os.replace(tmp, record_path)

    gap = abs(top1 - PUBLISHED_TOP1)
    print("=" * 72)
    print(f"{stem} | {args.split} | {n} clips | pose ok {int(ok.sum())} | failed {len(failures)}")
    print(f"top-1 {top1:.4f} (published {PUBLISHED_TOP1}, gap {gap:.4f}) | top-5 {top5:.4f} | "
          f"same answer rev/shuf/block {same['rev']:.3f}/{same['shuf']:.3f}/{same['block']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

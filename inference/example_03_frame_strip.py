#!/usr/bin/env python3
"""Figure: a sign as a strip of frames, forward on one row and reversed on the other.

    python inference/example_03_frame_strip.py --gloss LEND --expect BORROW
    python inference/example_03_frame_strip.py --gloss PROMOTE --expect DEMOTE --n-frames 12
    python inference/example_03_frame_strip.py --gloss LEND --clip 2 --skeleton --out fig/lend.png
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import playbackward_inference as M  # noqa: E402


def draw_skeleton(axis, joints, valid, connections, colors):
    """One frame of the pose the model reads. `joints` is [96, 2], `valid` is [96] bool."""
    for (origin, target), color in zip(connections, colors, strict=True):
        if not (valid[origin] and valid[target]):
            continue
        axis.plot([joints[origin, 0], joints[target, 0]],
                  [joints[origin, 1], joints[target, 1]], color=color, linewidth=1.0)
    axis.scatter(joints[valid, 0], joints[valid, 1], s=1.0, color="0.25", zorder=3)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gloss", required=True)
    parser.add_argument("--expect", help="the gloss the reverse is expected to resemble")
    parser.add_argument("--clip", type=int, default=0, help="which clip of that gloss, 0-based")
    parser.add_argument("--model", default="revneg-379",
                        help=f"one of: {', '.join(sorted(M.MODELS))}")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--n-frames", type=int, default=20)
    parser.add_argument("--skeleton", action="store_true",
                        help="draw the 96 keypoints the model actually reads, not the video frames")
    parser.add_argument("--out", type=Path, default=Path("inference/figures/strip.png"))
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--device", default="cuda:0", help="cuda:N or cpu")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    net, vocab = M.load_model(args.model, device=args.device)
    glosses = [args.gloss] if not args.expect else [args.gloss, args.expect]
    clips = M.load_clips(split=args.split, glosses=glosses, device=args.device)
    target = args.gloss.strip().upper()
    keep = [i for i in range(len(clips)) if vocab[int(clips.labels[i])] == target]
    if not keep:
        parser.error(f"no {target} clips in the {args.split} split")
    if not 0 <= args.clip < len(keep):
        parser.error(f"--clip must be 0..{len(keep) - 1}; that gloss has {len(keep)} clips here")
    index = keep[args.clip]

    forward = M.top_k(M.predict(net, clips), vocab, 1)[index][0]
    backward = M.top_k(M.predict(net, M.reverse(clips)), vocab, 1)[index][0]

    length = int((~clips.mask[index]).sum())
    limits = None
    # Sample over the MODEL's frames, always. The video and the skeleton then show the same moments:
    # the pipeline drops frames, so 20 of 46 video frames and 20 of 25 pose frames are two different
    # sets of moments and the two figures would not correspond.
    picked = np.linspace(0, length - 1, num=min(args.n_frames, length)).round().astype(int)
    if args.skeleton:
        joints = M.as_joints(clips.keypoints[index].numpy())[:length]
        valid = M.valid_keypoint_mask(joints)
        rows = [(joints[picked], valid[picked]),
                (joints[picked][::-1], valid[picked][::-1])]
        connections, colors = M.skeleton_layout()
        total, unit = length, "pose frames the model reads"
        # ONE set of axis limits for every panel, from the detected points of the whole clip. Letting
        # each panel autoscale would rescale the signer frame by frame and normalise away the very
        # movement the strip exists to show.
        shown = joints[valid]
        pad = 0.06 * max(np.ptp(shown[:, 0]), np.ptp(shown[:, 1]))
        limits = ((shown[:, 0].min() - pad, shown[:, 0].max() + pad),
                  (shown[:, 1].min() - pad, shown[:, 1].max() + pad))
    else:
        video = M.video_path(clips.names[index])
        source = M.source_frame_indices(clips.names[index], split=args.split)
        frames = M.read_frames_at(video, source[picked])
        rows = [(frames, None), (frames[::-1], None)]
        connections = colors = None
        total, unit = length, f"frames the model reads (of {M.frame_count(video)} in the video)"

    n = len(rows[0][0])
    # One cell is 0.95in wide; its height follows the content aspect so the panels fill the
    # figure and `bbox_inches="tight"` has nothing left to trim.
    aspect = 1.15 if args.skeleton else rows[0][0][0].shape[0] / rows[0][0][0].shape[1]
    figure, axes = plt.subplots(2, n, figsize=(n * 0.95, 2 * 0.95 * aspect + 0.30),
                                dpi=args.dpi)
    axes = np.atleast_2d(axes)
    labels = [f"forward\nmodel says\n{forward[0]} ({forward[1]:.2f})",
              f"reversed\nmodel says\n{backward[0]} ({backward[1]:.2f})"]
    for r, ((row, row_valid), caption) in enumerate(zip(rows, labels, strict=True)):
        for c in range(n):
            axis = axes[r, c]
            if args.skeleton:
                draw_skeleton(axis, row[c], row_valid[c], connections, colors)
                axis.set_xlim(*limits[0])
                axis.set_ylim(limits[1][1], limits[1][0])   # image convention: y grows downward
                axis.set_aspect("equal")
            else:
                axis.imshow(row[c])
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
        axes[r, 0].set_ylabel(caption, fontsize=6.5, rotation=0, ha="right", va="center", labelpad=4)

    figure.suptitle(
        f"{target} -- {Path(str(clips.names[index])).name.split('.mp4')[0]}.mp4 -- "
        f"{n} of {total} {unit}, sampled evenly", fontsize=8, y=0.99)
    figure.subplots_adjust(wspace=0.02, hspace=0.02, left=0.10, right=0.995, top=0.88,
                           bottom=0.005)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, bbox_inches="tight", facecolor="white")
    print(f"\nwrote {args.out}")
    print(f"  forward  top-1: {forward[0]} ({forward[1]:.3f})")
    print(f"  reversed top-1: {backward[0]} ({backward[1]:.3f})")
    if args.expect:
        rank = int(M.rank_of(M.predict(net, M.reverse(clips)), vocab, args.expect)[index])
        print(f"  {args.expect.upper()} is rank {rank} of {len(vocab)} when reversed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

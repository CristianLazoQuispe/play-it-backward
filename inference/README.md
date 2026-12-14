# inference/ — a model, a clip, and its reverse

Ask a trained pose model what it thinks a sign is, and what it thinks the **same clip played
backward** is.

```bash
pip install -e ".[data,inference,hf]"
python scripts/download_checkpoints.py --host pocketsign --arm M0 M4s --dataset ASLCitizen2731   # the PocketSign checkpoints
python inference/example_01_one_gloss.py --gloss LEND --expect BORROW            # top-5 forward and reversed, per clip
python inference/example_02_pair_table.py --pairs configs/asl/pairs_certified.csv # pair-restricted accuracy + shuffle control
python inference/example_03_frame_strip.py --gloss LEND --expect BORROW --clip 2  # the figure: 20 frames, forward and reversed
```

Run from the repository root. The examples read the 96-point HDF5 splits under
`$PIB_DATA_ROOT/pose96/` (the pose released with WholeBodyPose, or `scripts/data/extract_pose96.py`;
the first call takes ~40 s) and the
checkpoints under `$PIB_OUTPUT_ROOT/runs_slr/`; `example_03` also reads the original video from
`$PIB_DATA_ROOT/ASL_Citizen/videos/`. `--device cpu` works.

## The models

Six PocketSign checkpoints (repository name `signert`; 3.86M parameters, 2,731 glosses, 200 epochs,
identical recipe); the only difference between the two arms is the auxiliary term. The paper reports
seed 379; seeds 500 and 42 are extra runs, not reported in the paper (`supplementary/` on Hugging Face).

| `--model` | arm | seed | val top-1 |
|---|---|---|---|
| `baseline-379` / `-500` / `-42` | M0, CE (reference) | 379 / 500 / 42 | 0.799 / 0.802 / 0.801 |
| `revneg-379` / `-500` / `-42` | M4s, + reverse negative | 379 / 500 / 42 | 0.811 / 0.810 / 0.807 |

Equal accuracy is the expected result: what the term changes is whether the answer moves when the
clip runs backward (`docs/paper/protocol.md`). The test split was read once on these checkpoints for the
paper; the examples default to `--split val`.

## What the model reads

96 pose keypoints per frame (12 body, 21 + 21 hands, 42 face; `data/layouts/points_96.csv`), two
coordinates each, interleaved `[x0, y0, x1, y1, ...]`; `as_joints` gives `[T, 96, 2]`. An undetected
hand is written as a sentinel at `(-0.5, -0.5)` after centring (about 14 % of right-hand points):
draw with `valid_keypoint_mask`, never measure with it. `reverse()` reverses each clip inside its own
valid region and leaves the padding in place, so forward and reversed views hold the same frames in
the same positions and differ only in order; `torch.flip` would move the padding to the front.

## Measuring

The mate's rank averaged over clips sits near chance (1,000 of 2,731) for every model; "mate in the
top-5" has a base rate of 0.2 %. What works is **pair-restricted accuracy**: restrict the decision to
the two glosses of a verified pair and read the reversed clip (chance 0.50; below 0.50 = the model
answers the other member). `example_02` computes it with the **shuffled control** beside it: a fall
under reversal that does not happen under the shuffle is about direction, not disorder. The paper's
headline statistics (top-1 mate accuracy over the 2,731 glosses and the binary pair choice, pooled over
the 442 clips of the 19 Exact pairs scored under the symmetric-gloss rule A) are computed by
`scripts/eval/eval_visual_pairs.py` from the test dumps.

## The API

```python
import sys; sys.path.insert(0, "inference")
import playbackward_inference as M
net, vocab = M.load_model("revneg-379")
clips = M.load_clips(split="val", glosses=["LEND"])     # .keypoints .mask .labels .names
p_fwd, p_rev = M.predict(net, clips), M.predict(net, M.reverse(clips))
M.top_k(p_rev, vocab, 5); M.rank_of(p_rev, vocab, "BORROW")
path = M.video_path(clips.names[0])
frames = M.read_frames_at(path, M.source_frame_indices(clips.names[0], split="val")[:20])
M.as_joints(clips.keypoints[0])
```

## Rules

Forward/reverse behaviour is a diagnostic, never a headline accuracy. Never report only the best seed.
Decide on val, report on test, once. The pair list in force is `configs/asl/pairs_certified.csv`
(38 pairs); a new pair goes in a new declared list before it is scored. A reversed clip is a synthetic
control, never a rendering of the opposite sign: every claim is about what the *model* answers.

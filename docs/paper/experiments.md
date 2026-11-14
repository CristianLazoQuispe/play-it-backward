# Experiments

What was trained and read for the paper, with the settings, the run names under which the
checkpoints and readouts are published, and the headline results. The rules are in
[protocol.md](protocol.md); the cells of the main matrix are [`configs/matrix.yaml`](../../configs/matrix.yaml)
(`python scripts/experiment_board.py --summary` prints their commands and status).

## Shared settings

| setting | value |
|---|---|
| pose input | `points96`: 96 whole-body keypoints x 2 coordinates per frame, the 2D pose released with WholeBodyPose (RTMPose/RTMW through rtmlib, `mode='performance'`, `kpt_thr` 2.5; `scripts/data/extract_pose96.py` reproduces it), HDF5 per split (`$PIB_DATA_ROOT/pose96/{dataset}_96-{Train,Val,Test}.hdf5`) |
| pose trainer | `scripts/train/train_slr.py`, batch 64, 200 epochs |
| shared pose recipe (`--recipe shared`) | AdamW 1e-3, weight decay 1e-3, cosine schedule, label smoothing 0.2, class weights (factor 2), gradient clipping 0.5, dropout 0.3 |
| pose augmentation (`--aug tsx3_flip`) | with p = 0.5 three of 7 spatial functions (flip among them), independently with p = 0.5 three of 7 border-safe temporal functions, Gaussian noise std 0.001; no mixup |
| video trainer | `scripts/train/train_video.py`, VideoMAE-B (`MCG-NJU/videomae-base-finetuned-kinetics`), 32 frames (`RECIPE` in `train_video.py`; the `_full16` run tag is historical), up to 500 epochs with early stopping (patience 20), cosine schedule |
| arms | M0 = CE; M4s = + reverse negative; M25 = + block-shuffle negative; M26 = + reversal invariance |
| hyperparameters | `gamma = 0.2`, `tau = 0.1`, `lambda = 0.1`, fixed before any result (`configs/asl/method.yaml`) |
| selection | best epoch on forward validation top-1; the test split read once per checkpoint |
| seeds | 379 (every 2,731-gloss number of the paper); 379, 500 and 42 for the 100-gloss vocabularies (appendix); 500 and 42 at 2,731 glosses are extra runs, not reported in the paper |

Repository names vs. paper names: `signert` = PocketSign, `pose_tgcn_v2` = TGCN, `gcn_bert` =
GCN-BERT, `spoter` = SPOTER, `spoter_pe` = SPOTER+PE, `bigru` = BiGRU, `videomae_base` = VideoMAE-B.
The arm codes are historical: `M0` = CE, `M4s` = + reverse negative, `M25` = + shuffle negative,
`M26` = + reversal invariance.

## Runs

A run is named `{arm}_{host}_{dataset}_seed{seed}{tag}`; its checkpoint is `{stem}_best.pth` and its
record `{stem}.json` (pose) or `{stem}_report.json` (video), under `$PIB_OUTPUT_ROOT/runs_slr/` or
`runs_video/`. `scripts/download_checkpoints.py` fetches them with these names.

| family | dataset | hosts x arms | seeds | tag | paper |
|---|---|---|---|---|---|
| pose, 2,731 glosses | `ASLCitizen2731` | PocketSign, TGCN, GCN-BERT x M0 M4s M25 M26 | 379 | `_rerun` (TGCN and GCN-BERT auxiliary arms: `_rerun_bnfix`) | Table 3 |
| pose, 2,731 glosses | `ASLCitizen2731` | PocketSign, TGCN, GCN-BERT x M0 M4s M25 M26 | 500, 42 | as above | not reported in the paper (`supplementary/` on Hugging Face) |
| video, 2,731 glosses | `ASLCitizen2731` | VideoMAE-B x M0 M4s M25 M26 | 379 | `_full16` | Table 3 |
| video, 2,731 glosses | `ASLCitizen2731` | VideoMAE-B x M0 M4s M25 M26 | 500, 42 | `_full16` | not reported in the paper (`supplementary/` on Hugging Face) |
| video, Chirality in Action | `cia_ssv2`, `cia_charades`, `cia_epic` | VideoMAE-B x M0 M4s M25 M26 | 379 | `_cia` | Table 5 (appendix) |
| pose, 100 glosses | `WLASL100`, `ASLCitizen100` | PocketSign, SPOTER, SPOTER+PE, TGCN, GCN-BERT, BiGRU x arms | 379, 500, 42 | `_wlasl100`, `_aslc100` | Tables 6 and 7 (appendix) |
| published checkpoints | `ASLCitizen2731` | I3D, ST-GCN (`eval_external_checkpoint.py`), SignCLIP (`dump_signclip.py`) | -- | `_ext` | Table 3 |

**The BatchNorm correction.** TGCN and GCN-BERT contain BatchNorm. The matched family runs the three
unlabelled views with BatchNorm in eval mode; an early version recomputed those views under
activation checkpointing in train mode, which moved the running statistics. The auxiliary arms of
TGCN and GCN-BERT were retrained after the fix (tag suffix `_bnfix`); their CE reference (M0) is
unaffected. `tests/test_arms.py` pins the behaviour. Only the readouts after the fix are released.

SPOTER was also trained at 2,731 glosses (`configs/matrix.yaml` keeps its cells); its CE reference did
not train to a usable accuracy, so it is not in the paper and its checkpoints are not released.
`configs/matrix.yaml` lists every cell trained, including the extra seeds.

## Headline results (ASL-Citizen, 2,731 glosses, test split, seed 379)

From the readouts behind Table 3 of the paper. `all` = all 32,941 test clips, `Rev` = the 467 clips
of the 19 Exact pairs of ASL-Citizen-Rev38; `mate` = reversed (or shuffled) clip answered as the
other member of its pair.

| model | forward all | forward Rev | reversed all | reversed Rev | **reversed mate** | shuffled mate |
|---|---|---|---|---|---|---|
| PocketSign, CE | 0.719 | 0.790 | 0.502 | 0.201 | 0.426 | 0.171 |
| PocketSign, + reverse negative | **0.730** | **0.794** | **0.342** | **0.060** | **0.505** | 0.182 |
| PocketSign, + shuffle negative | 0.722 | 0.779 | 0.427 | 0.090 | 0.488 | 0.064 |
| PocketSign, + reversal invariance | 0.711 | 0.756 | 0.588 | 0.328 | 0.334 | 0.146 |
| TGCN, CE | 0.643 | 0.702 | 0.283 | 0.047 | 0.379 | 0.122 |
| TGCN, + reverse negative | 0.640 | 0.698 | 0.222 | 0.019 | 0.390 | 0.094 |
| GCN-BERT, CE | 0.496 | 0.475 | 0.496 | 0.475 | 0.088 | 0.088 |
| VideoMAE-B, CE | 0.669 | 0.698 | 0.384 | 0.152 | 0.231 | 0.071 |
| VideoMAE-B, + reverse negative | 0.673 | 0.752 | 0.026 | 0.015 | 0.045 | 0.047 |
| I3D (published) | 0.631 | 0.670 | 0.286 | 0.094 | 0.257 | 0.011 |
| ST-GCN (published) | 0.594 | 0.595 | 0.169 | 0.021 | 0.304 | 0.026 |
| SignCLIP (published) | 0.456 | 0.390 | 0.456 | 0.390 | 0.113 | 0.116 |

What it shows:

- **Using order is not reading direction.** The cross-entropy recognizers that use frame order
  (PocketSign, TGCN, VideoMAE-B, I3D, ST-GCN) name the mate on 23-43% of the reversed pair clips: far above chance (0.04%), below half. GCN-BERT does not use frame
  order at all at 2,731 glosses (every view gives the same answer), and the test reports exactly that.
- **Training against the clip's own reverse changes the answer on PocketSign**: mate accuracy rises
  from 43% to 51% while top-1 moves from 0.719 to 0.730, and the shuffle mate barely moves (0.171 to
  0.182), so the change is about direction, not disorder. The reverse negative is above the reference
  on 15 of the 19 Exact pairs. On TGCN the same term leaves the mate rate where it was (38% to 39%).
- **Detecting reversal is not reading it.** VideoMAE-B trained against its reverse keeps its forward
  answer on only 3% of reversed clips (47% for its reference), yet names the mate on 4% of them,
  against 23%.
- **Global top-1 cannot register it.** The 467 scored clips are 1.4% of the split and the reference
  already answers 369 of them correctly forward; reading direction could fix at most 98 of 32,941
  clips, i.e. raise top-1 by at most **0.3 points**.

The appendix tables (the 100-gloss vocabularies at three seeds, Chirality in Action) are regenerated
from the published readouts the same way; so are the extra seeds under `supplementary/`.

## Reproducing a number

```bash
# readouts only (no GPU, no data): download the JSONs behind the tables
python scripts/download_checkpoints.py --kind readout record vocab
# or re-read a checkpoint on the test split (needs the 96-point HDF5 of the test split)
python scripts/download_checkpoints.py --host pocketsign --arm M0 M4s --seed 379 --dataset ASLCitizen2731
python scripts/eval/probe_blindness.py --split test --dump-logits --model signert \
    --arms M0,M4s --tag _rerun --seeds 379 --batch-size 32 --device cuda:0 \
    --out $PIB_OUTPUT_ROOT/probe/blindness_2731_test_signert_s379.json
python scripts/eval/eval_visual_pairs.py --split test --model signert --control M0 --treatment M4s \
    --seeds 379 --tag _rerun --stratum exact --json $PIB_OUTPUT_ROOT/probe/pairs_signert_s379.json
```

Forward and reversed numbers reproduce exactly from a given checkpoint; shuffled numbers depend on
the batch size of the read (`docs/paper/protocol.md`, The test read).

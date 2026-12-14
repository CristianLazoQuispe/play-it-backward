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
| seeds | 379 for the main reversal table; 379, 500 and 42 for PocketSign and VideoMAE-B in the seed table and for the 100-gloss vocabularies; TGCN and GCN-BERT also have a CE run at seed 500 |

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
| pose, 2,731 glosses | `ASLCitizen2731` | PocketSign, TGCN, GCN-BERT x M0 M4s M25 M26 | 379 | `_rerun` (TGCN and GCN-BERT auxiliary arms: `_rerun_bnfix`) | the main reversal table |
| pose, 2,731 glosses | `ASLCitizen2731` | PocketSign x M0 M4s M25 M26 | 500, 42 | `_rerun` | the seed table (`supplementary/` on Hugging Face) |
| pose, 2,731 glosses | `ASLCitizen2731` | TGCN, GCN-BERT x M0 M4s M25 M26 | 500, 42 | as above | only the CE run at seed 500 is quoted in the paper; the rest are extra runs (`supplementary/` on Hugging Face) |
| video, 2,731 glosses | `ASLCitizen2731` | VideoMAE-B x M0 M4s M25 M26 | 379 | `_full16` | the main reversal table |
| video, 2,731 glosses | `ASLCitizen2731` | VideoMAE-B x M0 M4s M25 M26 | 500, 42 | `_full16` | the seed table (`supplementary/` on Hugging Face) |
| video, Chirality in Action | `cia_ssv2`, `cia_charades`, `cia_epic` | VideoMAE-B x M0 M4s M25 M26 | 379 | `_cia` | Chirality in Action results |
| pose, 100 glosses | `WLASL100`, `ASLCitizen100` | PocketSign, SPOTER, SPOTER+PE, TGCN, GCN-BERT, BiGRU x arms | 379, 500, 42 | `_wlasl100`, `_aslc100` | 100-gloss results |
| published checkpoints | `ASLCitizen2731` | I3D, ST-GCN (`eval_external_checkpoint.py`), SignCLIP (`dump_signclip.py`) | -- | `_ext` | the main reversal table |

The VideoMAE-B runs read **32 frames** per clip (`RECIPE` in `scripts/train/train_video.py`), as the
paper states; the `_full16` suffix is only the historical run tag kept in the file names.

**The BatchNorm correction.** TGCN and GCN-BERT contain BatchNorm. The matched family runs the three
unlabelled views with BatchNorm in eval mode; an early version recomputed those views under
activation checkpointing in train mode, which moved the running statistics. The auxiliary arms of
TGCN and GCN-BERT were retrained after the fix (tag suffix `_bnfix`); their CE reference (M0) is
unaffected. `tests/test_arms.py` pins the behaviour. Only the readouts after the fix are released.

SPOTER was also trained at 2,731 glosses (`configs/matrix.yaml` keeps its cells); its CE reference did
not train to a usable accuracy, so it is not in the paper and its checkpoints are not released.
`configs/matrix.yaml` lists every cell trained, including the extra seeds.

## Headline results (ASL-Citizen, 2,731 glosses, test split, seed 379)

From the main reversal table of the paper ([results.md](results.md) has every column, the seed table,
Chirality in Action and the 100-gloss results). `all` = all 32,941 test clips; `Rev38` = the N' = 442
clips of the 19 Exact pairs scored under the symmetric-gloss rule A; `mate` = reversed (or shuffled)
clip answered as the other member of its pair over the 2,731 glosses; `bin` = the binary choice between
the two glosses of the pair (chance 0.5); `agree` = share of all test clips whose reversed answer equals
the forward one.

| model | forward all | forward Rev38 | reversed agree | reversed Rev38 | **reversed mate** | reversed bin | shuffled mate |
|---|---|---|---|---|---|---|---|
| PocketSign, CE | 0.719 | 0.796 | 0.621 | 0.188 | 0.432 | 0.600 | 0.172 |
| PocketSign, + reverse negative | **0.730** | **0.799** | 0.406 | 0.054 | **0.520** | **0.762** | 0.183 |
| PocketSign, + shuffle negative | 0.722 | 0.783 | 0.515 | 0.079 | 0.502 | 0.710 | 0.034 |
| PocketSign, + reversal invariance | 0.711 | 0.758 | 0.750 | 0.317 | 0.344 | 0.475 | 0.156 |
| TGCN, CE | 0.643 | 0.708 | 0.363 | 0.045 | 0.389 | 0.762 | 0.104 |
| TGCN, + reverse negative | 0.640 | 0.699 | 0.262 | 0.014 | 0.398 | 0.824 | 0.079 |
| GCN-BERT, CE | 0.496 | 0.464 | 1.000 | 0.464 | 0.084 | 0.192 | 0.084 |
| VideoMAE-B, CE | 0.669 | 0.697 | 0.472 | 0.152 | 0.233 | 0.557 | 0.061 |
| VideoMAE-B, + reverse negative | 0.673 | 0.749 | 0.032 | 0.014 | 0.041 | 0.586 | 0.036 |
| I3D (published) † | 0.631 | 0.670 | 0.347 | 0.094 | 0.257 | — | 0.011 |
| ST-GCN (published) † | 0.594 | 0.595 | 0.211 | 0.021 | 0.304 | — | 0.026 |
| SignCLIP (published) | 0.456 | 0.382 | 0.975 | 0.382 | 0.113 | 0.235 | 0.115 |

† All 467 clips (both sides of every pair); no per-clip outputs were retained, so no binary column.

What it shows:

- **Using order is not reading direction.** The recognizers whose answers change with frame order name
  the mate on 23% to 43% of the reversed pair clips, well above their rate on block-shuffled clips (1%
  to 17%) but below half. GCN-BERT and SignCLIP name the mate about as often reversed as shuffled. GCN-BERT
  has a trainable per-frame positional scalar, so its invariance at 2,731 glosses is learned, not built in.
- **Training against the clip's own reverse changes the answer on PocketSign** (a positive control):
  mate 43.2% → 52.0% at seed 379 and 44.3 ± 1.6% → 51.4 ± 0.6% over seeds 379, 500 and 42 (McNemar
  p < 10⁻⁵, p = 0.003, p < 10⁻³), while the shuffle mate barely moves (0.172 to 0.183). It is above CE
  on 16 of the 19 scored pairs (sign test p = 0.004). This contrast is in-sample: the candidate pairs
  were mined from this objective. Rule B (17 pairs, 419 clips): 45.1% → 53.9%. On TGCN the same term
  leaves the full-vocabulary mate rate where it was (38.9% to 39.8%, p = 0.72), though its binary rate
  rises (76.2% to 82.4%).
- **Detecting reversal is not reading it.** VideoMAE-B trained against its reverse keeps its forward
  answer on only 3% of reversed clips (47% for its reference), yet names the mate on 4.1% of them,
  against 23.3% (4.5% against 25.9% over three seeds).
- **Global top-1 cannot register it.** The PocketSign reference misclassifies E' = 90 of the 442 scored
  clips forward; correcting all of them would raise top-1 by at most 90 / 32,941 ≈ **0.27 points**
  (0.29 ± 0.02 over seeds).

The Chirality in Action and 100-gloss tables are regenerated from the published readouts the same way.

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
    --seeds 379 --tag _rerun --stratum exact --symmetric one-sided \
    --json $PIB_OUTPUT_ROOT/probe/pairs_signert_s379.json
```

Forward and reversed numbers reproduce exactly from a given checkpoint; shuffled numbers depend on
the batch size of the read (`docs/paper/protocol.md`, The test read). The paper's `Rev38`, `bin` and
`mate` columns come from re-reading the released checkpoints on the 927 Rev38 clips (pose hosts on
re-extracted RTMW pose), which agrees with a read of the full-split dumps within 0.8 points forward and
reversed and 1.9 points on the shuffled mate rate; on those re-reads `eval_visual_pairs.py` reproduces
the paper exactly (PocketSign seed 379: N' = 442, mate 0.432 → 0.520, bin 0.600 → 0.762, E' = 90).
For a dump that covers only the Rev38 clips pass `--n-split 32941` so the top-1 bound is over the split.

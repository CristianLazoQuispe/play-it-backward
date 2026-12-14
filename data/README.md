# data/

What is tracked here is small and contains no ASL-Citizen content (no video, pose or frame): file
names, glosses, label indices, signer ids and the pair annotation layer. Everything large lives under
`PIB_DATA_ROOT` (see `.env.example`); the paths the code reads are written once, in
`configs/asl/asl_citizen.yaml` and `configs/cia/*.yaml`.

| path | what |
|---|---|
| `splits/asl_citizen_test.csv` | the official ASL-Citizen test split in the row order of every logit dump: `row, video_name, gloss, label, signer, pair_id, mate_gloss, stratum, scored`. Written by `scripts/data/export_test_split.py`; an external model's dumps are checked against it (`docs/guide/evaluating_a_model.md`) |
| `layouts/points_96.csv`, `layouts/connections_96.csv` | the 96-point pose layout (row order, symmetric index for flips, skeleton edges) |
| `pairs/` | the source sheets of ASL-Citizen-Rev38 (CC BY 4.0, see `pairs/README.md`) |
| `external/` | default `PIB_DATA_ROOT` when the variable is unset (gitignored) |

## Expected layout of `PIB_DATA_ROOT`

```
$PIB_DATA_ROOT/
  ASL_Citizen/                       the official release from Microsoft Research (unzipped)
    splits/{train,val,test}.csv
    videos/*.mp4                     83,399 clips
    ASL_Citizen_metadata.csv
  pose96/                            the WholeBodyPose pose, or scripts/data/extract_pose96.py
    ASLCitizen2731_96-{Train,Val,Test}.hdf5
    WLASL100_96-*.hdf5, ASLCitizen100_96-*.hdf5      (100-gloss vocabularies)
  cache/                             third-party code, published checkpoints, CiA corpora (configs/assets.yaml)
    sota/asl_citizen_code/           git clone of microsoft/ASL-citizen-code @ 17f0148
    checkpoints/asl_citizen/         ASL_citizen_I3D_weights.pt
    checkpoints/asl_citizen_stgcn/   ASL_citizen_stgcn_weights.pt
    pose/mediapipe_holistic/test/    scripts/data/extract_mediapipe_holistic.py (ST-GCN input)
    raw/cia_splits/                  bpiyush/chirality-in-action CSVs
    clips/{ssv2,charades,epic}/      the CiA corpora
```

ASL-Citizen must be obtained from <https://www.microsoft.com/en-us/research/project/asl-citizen/>
under its own terms. It is never redistributed by this repository or by the Hugging Face
repositories that accompany it.

## The pose data

Every pose host trained here reads the 96-point 2D whole-body pose (layout **points96**) released
with the authors' WholeBodyPose framework (Lazo Quispe et al., *WholeBodyPose: a unified end-to-end
framework for sign language recognition and pose-based training data*, ICMV 2025; BibTeX in the root
README). Its estimator is RTMPose/RTMW whole-body run through rtmlib (`Wholebody(mode='performance')`,
`kpt_thr` 2.5); the paper's methodology section names a different estimator, an error to be
corrected in the camera-ready. The one exception is not ours: the published ASL-Citizen ST-GCN was trained by its authors on MediaPipe
Holistic, so to *read* it the test clips are passed through MediaPipe with
`scripts/data/extract_mediapipe_holistic.py`.

**Reproducing it** (`scripts/data/extract_pose96.py`, `playbackward.pose96`): rtmlib `Wholebody` (COCO-WholeBody,
133 keypoints) with `mode='performance'` on onnxruntime, score threshold `kpt_thr=2.5` with noise
filtering, then the 133 → 96 selection: 11 upper-body points, 2 x 21 hand points, a synthetic
`chest_middle_up` (mean of the shoulders), and 42 face points (20 lip, 12 eye, 10 eyebrow), divided
by the frame width/height. The rtmlib release and ONNX files of the original extraction were not
recorded; a re-extraction of a test clip agreed with the released HDF5 on 99.93% of the detected points
(mean absolute difference 5e-4), close to but not byte-identical with the pose the checkpoints were
trained on.

**HDF5 schema.** No root attributes; one group per clip, keyed `'0'`, `'1'`, ...:

| key | type | content |
|---|---|---|
| `data` | float64 `[T, 2, 96]` | x row then y row, in frame units (≈ [0, 1]); an undetected joint is `0.0`, no confidence stored |
| `label` | bytes | the gloss |
| `video_name` | bytes | the source video |

Readers transpose to `[T, 96, 2]`; the integer label is assigned by the reader, from the sorted Train
glosses. At load time the trainers drop frames without a visible hand, frames with ≥ 75 % missing
points and frames without motion, and centre the coordinates by −0.5 (a missing point becomes
(−0.5, −0.5)).

| dataset | file stem | clips Train / Val / Test | used in |
|---|---|---|---|
| ASL-Citizen, 2,731 glosses | `ASLCitizen2731` | 40,154 / 10,304 / 32,941 | main tables |
| ASL-Citizen-100 | `ASLCitizen100` | 1,707 / 393 / 1,444 | 100-gloss results |
| WLASL100 | `WLASL100` | 1,442 / 338 / 258 | 100-gloss results |

`scripts/data/export_splits.py` writes the clip ids, glosses and label indices of these splits as
CSV (the files published with the dataset on Hugging Face).

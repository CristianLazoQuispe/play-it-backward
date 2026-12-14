# Third-party code and models

This repository is MIT-licensed (`LICENSE`), except for the code listed below, which keeps its
original licence and copyright. Pinned versions of every external asset (code, checkpoints and
datasets) are also recorded in [`configs/assets.yaml`](configs/assets.yaml).

## Vendored into this repository

The pose backbones and the pose data pipeline were copied, with minimal edits (import paths; removal
of logging/credential code; the inert `return_tokens` / `return_feat` additions documented in each
file header), from the authors' own sign-language-recognition codebase at commit `b626bf3`
(`Src/signert/models/`, `Src/datasets/`). That codebase is by the same authors and is released here
under the MIT licence. Several of its models are re-implementations of published architectures,
credited below.

| Code in this repo | Paper name | Original work | Upstream | Licence |
|---|---|---|---|---|
| `src/playbackward/models/slr/signert.py`, `signert_rpe.py`, `signert_nopos.py` | PocketSign | the authors' pose transformer (PocketSign) | authors' codebase @ `b626bf3` | MIT (this repo) |
| `src/playbackward/models/slr/pose_tgcn.py` | TGCN | Pose-TGCN of Li et al., *Word-level Deep Sign Language Recognition from Video*, WACV 2020 | [dxli94/WLASL](https://github.com/dxli94/WLASL) (`code/TGCN`), via the authors' codebase @ `b626bf3` | see the WLASL repository; modifications MIT |
| `src/playbackward/models/slr/gcn_bert.py` | GCN-BERT | Tunga et al., *Pose-based Sign Language Recognition using GCN and BERT*, WACVW 2021 | re-implementation in the authors' codebase @ `b626bf3` | MIT (this repo) |
| `src/playbackward/models/slr/spoter.py` | SPOTER | Boháček & Hrúz, *Sign Pose-based Transformer for Word-level Sign Language Recognition*, WACVW 2022 | [matyasbohacek/spoter](https://github.com/matyasbohacek/spoter), via the authors' codebase @ `b626bf3` | Apache-2.0 |
| `src/playbackward/models/slr/spoter_pe.py` | SPOTER+PE | variant of SPOTER written here | -- | MIT (this repo); builds on SPOTER (Apache-2.0) |
| `src/playbackward/models/slr/bigru.py` | BiGRU | written here | -- | MIT (this repo) |
| `src/playbackward/slr/` (dataset, dataloader, filters, normalisation, augmentations) | -- | the authors' pose data pipeline | authors' codebase @ `b626bf3` | MIT (this repo) |
| `data/layouts/points_96.csv`, `connections_96.csv` | points96 | the 96-point subset of COCO-WholeBody used by the authors' pipeline | authors' codebase @ `b626bf3` | MIT (this repo) |

## Imported at run time (not copied)

| Used by | What | Upstream | Pinned version | Licence |
|---|---|---|---|---|
| `scripts/eval/eval_external_checkpoint.py`, `hosts/stgcn/` | I3D and ST-GCN baselines of ASL-Citizen (loaders, `architecture/st_gcn.py`, `architecture/fc.py`, `pose.py`) | [microsoft/ASL-citizen-code](https://github.com/microsoft/ASL-citizen-code) | `17f0148b00ef87a5957ec103da8d10bd8eb1fa23` | MIT |
| same | published I3D and ST-GCN checkpoints | [ASL-citizen-code release `checkpoints_v1`](https://github.com/microsoft/ASL-citizen-code/releases/tag/checkpoints_v1) | sha256 in `configs/assets.yaml` | MIT (per repository) |
| `scripts/eval/dump_signclip.py` | SignCLIP (Jiang et al., EMNLP 2024), MMPT code and the authors' ASL-Citizen fine-tune | [J22Melody/fairseq `examples/MMPT`](https://github.com/J22Melody/fairseq/tree/main/examples/MMPT) | `a819944093876443119f294a2c50c663cecd65b0`; checkpoint sha256 `250ad5ad...` | code MIT; weights: no licence stated by the authors |
| `scripts/train/train_video.py`, `scripts/eval/dump_video_split.py` | VideoMAE-B (Tong et al., NeurIPS 2022) via Hugging Face `transformers` | [MCG-NJU/videomae-base-finetuned-kinetics](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics) | latest at training time | CC BY-NC 4.0 (model card) |
| `scripts/data/extract_pose96.py`, `src/playbackward/pose96.py` | RTMPose/RTMW whole-body (`Wholebody(mode='performance')`, `kpt_thr` 2.5), the estimator of the pose released with WholeBodyPose (below) | [Tau-J/rtmlib](https://github.com/Tau-J/rtmlib), models from [open-mmlab/mmpose](https://github.com/open-mmlab/mmpose) | `rtmlib>=0.0.13` | Apache-2.0 |
| `scripts/data/extract_mediapipe_holistic.py` | MediaPipe Holistic (input of the published ST-GCN) | [google-ai-edge/mediapipe](https://github.com/google-ai-edge/mediapipe) | pip `mediapipe` | Apache-2.0 |
| `src/playbackward/datasets/cia.py` | Chirality in Action chiral groups and splits | [bpiyush/chirality-in-action](https://huggingface.co/datasets/bpiyush/chirality-in-action) | `56257897b465b7bd31913ccfcac7c23589ada9f7` | MIT |

## Pose data

The 96-point ASL-Citizen pose every pose host reads is the pose released with the authors'
WholeBodyPose framework: Lazo Quispe, Castro-Cruz, Bejarano and Salazar-Espinosa, *WholeBodyPose: a
unified end-to-end framework for sign language recognition and pose-based training data*, ICMV 2025
(SPIE vol. 14114, 2026). It runs RTMPose/RTMW whole-body through rtmlib;
`scripts/data/extract_pose96.py` reproduces it from the videos. Like the videos, it is a derivative of
ASL-Citizen and is not redistributed here.

## Datasets (never redistributed)

ASL-Citizen (Microsoft Research terms), Something-Something v2 (Qualcomm research licence),
Charades (non-commercial research licence) and EPIC-KITCHENS-100 (CC BY-NC 4.0) are read from your
own copy under `PIB_DATA_ROOT`; see `configs/assets.yaml` and `data/README.md`. No video, pose,
frame or feature derived from them is part of this repository or of the released checkpoints'
repository.

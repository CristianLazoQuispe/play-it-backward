---
title: Play It Backward
emoji: ⏪
colorFrom: gray
colorTo: green
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Do sign language recognizers read the direction of time?
models:
  - CristianLazoQuispe/play-it-backward-models
datasets:
  - CristianLazoQuispe/ASL-Citizen-Rev38
---

# Play It Backward: the reversal test, live

Demo for *Play It Backward: Do Sign Language Recognizers Read the Direction of Time?* (VISAPP 2027, accepted).

Cristian Lazo Quispe (Universidad Nacional de Ingeniería, Peru), Marieth Franciss Perez Zevallos
(Universidad Nacional del Centro del Perú, Peru), Alytza Thalía Cano Rodríguez (Universidad Nacional
de Ingeniería, Peru), Larry Umberger (Baylor University, USA), Gissella Bejarano (Marist University, USA).
Contact: clazoq@uni.pe

| Resource | Link |
| --- | --- |
| Paper | VISAPP 2027 (PDF coming soon) |
| Code | https://github.com/CristianLazoQuispe/play-it-backward |
| Project page | https://cristianlazoquispe.github.io/play-it-backward/ |
| Dataset | https://huggingface.co/datasets/CristianLazoQuispe/ASL-Citizen-Rev38 |
| Models | https://huggingface.co/CristianLazoQuispe/play-it-backward-models |

## What it does

1. A video (one of six WLASL examples, an upload or the webcam) goes through whole-body pose
   estimation with [rtmlib](https://github.com/Tau-J/rtmlib) on CPU. The examples skip this step:
   their keypoints were extracted beforehand with the paper's extractor (`performance` mode), so
   they answer at once.
2. The 133 COCO-WholeBody keypoints are cut to the paper's 96 keypoints (body, hands, chest, lips,
   eyes, eyebrows) and normalized by frame size. The training loader's frame filters are applied
   (hands 0.25, missing points 0.75, motion 0.0005), giving an input of shape `[T, 192]`.
3. The paper's three pose recognizers trained on ASL-Citizen (2,731 glosses), seed 379, read the
   input: **PocketSign**, **TGCN** and **GCN-BERT**, each as **CE (reference)** and **+ reverse
   negative** (trained against each clip's own reversed copy). *Compare all three* runs the six
   models on the same clip. As in the paper's evaluation, PocketSign reads the whole clip, while TGCN
   and GCN-BERT read its centred 50-frame window and reverse time inside that window. GCN-BERT's
   trained answers do not change with frame order (it has a trainable per-frame positional scalar, so
   this invariance is learned), so its forward and reversed answers coincide: it shows what a model
   that reads no direction looks like.
4. The demo shows the top-5 for the clip and for the same clip played backward. If the predicted
   sign is one side of an ASL-Citizen-Rev38 pair (for example PROMOTE ↔ DEMOTE), the mate is the
   expected answer for the reversed clip.
5. An animated skeleton shows exactly what the models read, forward and reversed.

ASL-Citizen-Rev38 has 38 reversal pairs (19 Exact, 19 Almost Exact) on the official ASL-Citizen test
split. The pairs were graded by two annotators and verified pair by pair by a Deaf native ASL
signer, one of the authors (L.U.), who took no part in developing the models. Two glosses, KICK1 and
ERUPT1, are temporally symmetric: played backward they read as themselves, so their pairs are scored
one way only (CANNOT→KICK1, MISSING→ERUPT1; the paper's rule A).

## Pose, and how the demo differs from the paper

- The paper's models read the 96-point pose of ASL-Citizen released with the authors' WholeBodyPose
  framework (Lazo Quispe et al., ICMV 2025). That pose is RTMPose / RTMW whole-body from rtmlib
  `Wholebody(mode='performance')`, keypoint threshold 2.5, and `pose96.py` reproduces it.
- On the free CPU this demo defaults to `mode='lightweight'`; it also offers `balanced` and
  `performance`. The lighter modes emit scores on a different scale, so their thresholds were
  recalibrated (lightweight 0.4, balanced 0.5) to best match the detected-point mask of
  performance@2.5 (about 94% agreement on 6 ASL-Citizen test clips). Predictions can therefore differ
  from the paper's.
- Clips are capped at the first 240 frames (`MAX_VIDEO_FRAMES`). `performance` mode can take minutes
  on this CPU, so it is capped at 120 frames.

## Files

- `app.py`: the Gradio app.
- `pose96.py`: a copy of `src/playbackward/pose96.py` from the code repository.
- `recognizers.py`: builds the six models and feeds each one the input its evaluation loader used.
- `signert.py`, `pose_tgcn.py`, `gcn_bert.py`: inference copies of PocketSign (code name `signert`),
  TGCN (`pose_tgcn_v2`) and GCN-BERT from the code repository.
- `examples/`: six WLASL clips with their precomputed keypoints (`.npz`), `examples.csv` (sources and
  sha1) and the WLASL licence, see `examples/README.md`.
- `vocab_aslcitizen2731.json`: the 2,731 glosses in model column order (sorted Train glosses).
- `pairs.csv`: the 38 verified reversal pairs of ASL-Citizen-Rev38 (CC BY 4.0). It keeps the
  columns `pair_id, gloss_a, gloss_b, stratum, scored, symmetric_side`.
- `connections_96.csv`: the skeleton edges used for drawing.

The six checkpoints are downloaded at startup from the models repo, under
`pose_aslcitizen2731/{pocketsign,tgcn,gcn_bert}/` (`M0` = CE (reference), `M4s` = + reverse negative;
the TGCN and GCN-BERT `M4s` runs are the `_bnfix` ones, as in the paper). On 1,500 ASL-Citizen test
clips the demo's preprocessing gives the paper's top-1 for all six. For local runs, set
`PIB_CKPT_DIR` to a local copy of the models repo.

No ASL-Citizen video, frame or pose is distributed with this Space. The example clips are WLASL
videos (Li et al., WACV 2020) redistributed under WLASL's Computational Use of Data Agreement, for
academic, non-commercial use; they remain the property of the ASL dictionaries they come from.
Uploaded videos are processed in memory and not stored.

## Disclaimer

This is a research demo, not an interpreter. Expect errors outside ASL-Citizen-like recordings, which
show one signer on webcam framing with the upper body and both hands in view.

## Citation

```bibtex
% TODO(camera-ready): add pages and doi once SCITEPRESS assigns them.
@inproceedings{lazoquispe2027playitbackward,
  title     = {Play It Backward: Do Sign Language Recognizers Read the Direction of Time?},
  author    = {Lazo Quispe, Cristian and Perez Zevallos, Marieth Franciss and
               Cano Rodr{\'i}guez, Alytza Thal{\'i}a and Umberger, Larry and Bejarano, Gissella},
  booktitle = {Proceedings of the International Conference on Computer Vision Theory and
               Applications (VISAPP)},
  year      = {2027},
  publisher = {SCITEPRESS}
}

@inproceedings{desai2023aslcitizen,
  title     = {{ASL} Citizen: A Community-Sourced Dataset for Advancing Isolated Sign Language
               Recognition},
  author    = {Desai, Aashaka and Berger, Lauren and Minakov, Fyodor and Milano, Nessa and
               Singh, Chinmay and Pumphrey, Kriston and Ladner, Richard and Daum{\'e} III, Hal and
               Lu, Alex X. and Caselli, Naomi and Bragg, Danielle},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS), Datasets and
               Benchmarks Track},
  year      = {2023}
}

@inproceedings{lazo2026wholebodypose,
  title        = {WholeBodyPose: a unified end-to-end framework for sign language recognition and
                  pose-based training data},
  author       = {Lazo Quispe, Cristian and Castro-Cruz, Renato and Bejarano, Gissella and
                  Salazar-Espinosa, Mauricio},
  booktitle    = {Eighteenth International Conference on Machine Vision (ICMV 2025)},
  volume       = {14114},
  pages        = {69--79},
  year         = {2026},
  organization = {SPIE}
}
```

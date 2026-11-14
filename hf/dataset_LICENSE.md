# Licence of the ASL-Citizen-Rev38 dataset repository

This repository mixes content under two sets of terms. Neither part contains any video, pose, frame
or other media of ASL-Citizen or WLASL.

## 1. ASL-Citizen-Rev38 annotation layer: CC BY 4.0

Copyright (c) 2026 Cristian Lazo Quispe, Marieth Franciss Perez Zevallos, Alytza Thalía Cano
Rodríguez, Larry Umberger and Gissella Bejarano.

The following content is licensed under the Creative Commons Attribution 4.0 International licence
(CC BY 4.0), https://creativecommons.org/licenses/by/4.0/ :

- `pairs/pairs_certified.csv`: the 38 certified reversal pairs (19 Exact, 19 Almost Exact) and
  their annotations.
- `pairs/pairs_dropped.csv`: the 12 graded candidate pairs not confirmed at certification, with
  the reasons.
- In `rev38/rev38_test_clips.csv`, the pair columns `mate_gloss`, `mate_label_idx`, `pair_id`,
  `stratum` and `symmetric_gloss`.
- `layouts/points_96.csv` and `layouts/connections_96.csv`: the 96-keypoint skeleton layout.
- The dataset card (`README.md`) and this file.

You may share and adapt this content for any purpose, provided you give appropriate credit by
citing the paper *Play It Backward: Do Sign Language Recognizers Read the Direction of Time?* (see
the citation in `README.md`).

## 2. ASL-Citizen and WLASL metadata: the terms of those datasets

The following content restates metadata of third-party datasets. It is provided only so that
results can be computed on a fixed, documented clip order:

- `splits/asl_citizen_2731/`, `splits/aslcitizen100/`, `label_maps/asl_citizen_2731.json`,
  `label_maps/aslcitizen100.json`, and the clip columns of `rev38/rev38_test_clips.csv` (`row`,
  `video_name`, `gloss`, `label_idx`, `participant_id`). These hold ASL-Citizen clip file names,
  glosses, label indices, signer ids and split membership. They remain under the ASL-Citizen terms
  of use (Microsoft Research, https://www.microsoft.com/en-us/research/project/asl-citizen/).
- `splits/wlasl100/` and `label_maps/wlasl100.json`. These hold WLASL video ids, glosses, label
  indices and split membership. They remain under the WLASL terms
  (https://dxli94.github.io/WLASL/).

The videos themselves must be obtained from their official sources under their own terms.

No rights are granted here to ASL-Citizen or WLASL content beyond what their own licences allow.

---
license: other
license_name: mixed
license_link: LICENSE
pretty_name: "ASL-Citizen-Rev38: reversal pairs for testing whether sign recognizers read the direction of time"
language:
- en
task_categories:
- video-classification
tags:
- sign-language
- asl
- temporal-reasoning
- arrow-of-time
- evaluation
- isolated-sign-language-recognition
size_categories:
- 10K<n<100K
configs:
- config_name: pairs
  default: true
  data_files:
  - split: certified
    path: pairs/pairs_certified.csv
- config_name: pairs_dropped
  data_files:
  - split: dropped
    path: pairs/pairs_dropped.csv
- config_name: rev38_test_clips
  data_files:
  - split: test
    path: rev38/rev38_test_clips.csv
- config_name: asl_citizen_2731
  data_files:
  - split: train
    path: splits/asl_citizen_2731/train.csv
  - split: validation
    path: splits/asl_citizen_2731/val.csv
  - split: test
    path: splits/asl_citizen_2731/test.csv
- config_name: aslcitizen100
  data_files:
  - split: train
    path: splits/aslcitizen100/train.csv
  - split: validation
    path: splits/aslcitizen100/val.csv
  - split: test
    path: splits/aslcitizen100/test.csv
- config_name: wlasl100
  data_files:
  - split: train
    path: splits/wlasl100/train.csv
  - split: validation
    path: splits/wlasl100/val.csv
  - split: test
    path: splits/wlasl100/test.csv
---

# ASL-Citizen-Rev38

**ASL-Citizen-Rev38** is an annotation layer of **38 reversal pairs**, verified by a Deaf native ASL
signer, on the official
[ASL-Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) test split. In a
reversal pair, one sign played backward looks like the other sign: PROMOTE played backward reads as
DEMOTE, SUNRISE as SUNSET, BORROW as LEND. The layer gives a reversed clip an expected answer, so a
recognizer can be tested on whether it reads the direction of a movement and not only whether it is
sensitive to frame order.

It accompanies the paper *Play It Backward: Do Sign Language Recognizers Read the Direction of
Time?* (VISAPP 2027, accepted).

**No video, pose or frame of ASL-Citizen is in this repository.** It holds clip ids, glosses, label
indices, split membership, the pair annotations and the 96-keypoint skeleton layout. To run the test
you need the ASL-Citizen videos from Microsoft Research (see [Getting the videos](#getting-the-videos)).

| Resource | Link |
|---|---|
| Paper | *Play It Backward: Do Sign Language Recognizers Read the Direction of Time?*, VISAPP 2027 (PDF coming soon) |
| Code | https://github.com/CristianLazoQuispe/play-it-backward |
| Project page | https://cristianlazoquispe.github.io/play-it-backward/ |
| Models | https://huggingface.co/CristianLazoQuispe/play-it-backward-models |
| Demo | https://huggingface.co/spaces/CristianLazoQuispe/play-it-backward |
| Contact | Cristian Lazo Quispe, clazoq@uni.pe |

## Motivation: play the clip backward

Top-1 accuracy over a closed vocabulary cannot tell whether a recognizer reads the direction of a
movement, the one feature that separates PROMOTE from DEMOTE. The reversal test plays every test clip
backward and scores the answer against the sign the clip has *become*; it is a diagnostic, not a
benchmark to optimise. A model that reads direction
should answer DEMOTE for a reversed PROMOTE clip. A model that only uses frame order may change its
answer under reversal without naming the mate sign. To separate reading direction from general
sensitivity to disorder, the same frames are also shuffled in blocks as a control. A block-shuffled
clip has no expected mate.

## How the pairs were made

1. **Proposal.** A pose recognizer (PocketSign trained with the reverse negative, arm `M4s`, three
   seeds) reversed every test clip of every gloss. Gloss pairs where each sign, reversed, was
   predicted as the other in reciprocal consensus gave **73 candidates**.
2. **Grading.** The candidates were graded by two annotators, who watched each one forward and
   reversed, side by side. They discarded 23 and graded the other **50** in consensus as *exact* or
   *almost exact*.
3. **Verification.** All 50 pairs were verified pair by pair by a Deaf native ASL signer and sign
   language recognition researcher, one of the authors (L.U.), who took no part in developing the
   models. He did not confirm **12** as pairs (their reasons are in `pairs/pairs_dropped.csv`) and
   changed the grade of **8**; the final list and grades are his. His comments are kept verbatim in
   `reviewer_comment`.

Because a model proposed the candidates, the list is a **lower bound** on the reversal pairs of the
vocabulary, not a census. It is an evaluation instrument and was never used as a training signal: the
reversed clip gets no label, and neither does the mate.

## Statistics

| Stratum | Pairs | Glosses | ASL-Citizen test clips | Scored |
|---|---:|---:|---:|---|
| Exact (reversed trajectory matches the mate) | 19 | 38 | 467 | yes |
| Almost exact (handshape or movement detail differs) | 19 | 38 | 460 | no, described only |
| **Total verified** | **38** | **76** | **927** | |
| Candidates not confirmed at verification | 12 | 24 | | |

The scored stratum is the 19 exact pairs: 38 glosses and 467 clips, which is 1.4% of the 32,941 test
clips. The 467 clips come from 11 test signers.

**Symmetric glosses.** Two glosses are strictly symmetric in time (`a_reversal_symmetric` /
`b_reversal_symmetric` = `yes`): KICK1 and ERUPT1, both in exact pairs (CANNOT/KICK1, ERUPT1/MISSING;
`symmetric_gloss = 1`). Played backward, a symmetric gloss reads as itself, although its partner can
reverse into it: CANNOT played backward reads as KICK1, but KICK1 played backward still reads as KICK1.
The paper's primary scoring rule (A) is therefore one-sided on these two pairs: it scores
CANNOT→KICK1 and MISSING→ERUPT1 and skips the reversed clips of KICK1 and ERUPT1, which leaves
**N' = 442 scored clips**. As a sensitivity check (rule B), both pairs are dropped: 17 pairs, 419 clips.

Split tables included (ids and labels only):

| Subset | Classes | Train | Val | Test | Signer ids |
|---|---:|---:|---:|---:|---|
| `asl_citizen_2731` (official ASL-Citizen split) | 2,731 | 40,154 | 10,304 | 32,941 | yes |
| `aslcitizen100` (ASL-Citizen-100: the 100 most frequent glosses, ranked as in WLASL; official split restricted to them) | 100 | 1,707 | 393 | 1,444 | yes |
| `wlasl100` (WLASL100, official split) | 100 | 1,442 | 338 | 258 | no |

Neither 100-gloss vocabulary contains both signs of any exact pair. On them, the paper measures only
sensitivity to order.

## Scoring rule

For each of the N' = 442 scored clips (rule A), a model over the 2,731 glosses is read three times:

| Input | Label the test expects | Metric |
|---|---|---|
| forward clip | the recorded gloss (`gloss`) | top-1 accuracy |
| reversed clip (frames in reverse order) | the verified mate (`mate_gloss`) | **mate accuracy** (top-1 over 2,731 glosses, chance 1/2,731) and **binary** accuracy (the decision restricted to the two glosses of the pair, chance 0.5, ties count one half) |
| block-shuffled clip (control) | the mate again | mate accuracy under shuffle, which should stay low |

Separately, **agreement** is the share of clips whose top-1 answer is the same forward and reversed (or
forward and shuffled); it says how much an input changes the answer, not whether the answer is right.
A model reads direction when its mate accuracy on reversed clips is high and its mate accuracy on
block-shuffled clips stays low. Mate accuracy is pooled over the scored clips, not averaged over pairs.
For example, in the paper (seed 379, rule A), PocketSign trained with cross-entropy names the mate on
43.2% of the reversed clips (60.0% in the binary choice). Adding the reverse negative raises this to
52.0% (76.2%; 44.3% to 51.4% over three seeds), while mate accuracy on shuffled clips stays near 17 to
18% and global top-1 goes from 0.719 to 0.730. This contrast is in-sample, since the candidate pairs
were mined from that model. Because direction is contrastive on so few clips, correcting every forward
error on the 442 scored clips (90 for the reference) could raise global top-1 by at most 0.27 points.
The code repository implements the rule as `scripts/eval/eval_visual_pairs.py --symmetric one-sided`
(rule B: `drop`).

## Files

| Path | Rows | Content |
|---|---:|---|
| `pairs/pairs_certified.csv` | 38 | The verified pairs (columns below) |
| `pairs/pairs_dropped.csv` | 12 | Graded candidates not confirmed at verification, with the reason |
| `rev38/rev38_test_clips.csv` | 467 | Every test clip of the 19 exact pairs (rule A skips the 25 clips of KICK1 and ERUPT1 as reversed sources) |
| `splits/asl_citizen_2731/{train,val,test}.csv` | 40,154<br>10,304<br>32,941 | `row`, `video_name`, `gloss`, `label_idx`, `participant_id` |
| `splits/aslcitizen100/{train,val,test}.csv` | 1,707<br>393<br>1,444 | same columns |
| `splits/wlasl100/{train,val,test}.csv` | 1,442<br>338<br>258 | `row`, `video_name` (WLASL video id + `.mp4`), `gloss`, `label_idx` |
| `label_maps/{asl_citizen_2731,aslcitizen100,wlasl100}.json` | 2,731<br>100<br>100 | `idx_to_gloss` and `gloss_to_idx` |
| `layouts/points_96.csv`, `layouts/connections_96.csv` | 96<br>103 | The 96-keypoint 2D skeleton the pose models read, with left/right symmetry indices and drawing edges |

Columns of `pairs/pairs_certified.csv`:

- `pair_id`, `gloss_a`, `gloss_b`; `stratum` (`exact` / `almost_exact`); `scored` (1 for the 19
  exact pairs); `symmetric_gloss` (1 if one gloss is temporally symmetric).
- `grade_annotators`, `grade_final`, `grade_changed_by_reviewer`: the annotators' grade, the
  final grade, and whether verification changed it.
- `a_reversal_symmetric`, `b_reversal_symmetric`: the annotators' judgement of whether the gloss,
  reversed, is still itself (`no` / `almost` / `yes`).
- `seed_agreement_ab`, `seed_agreement_ba`: agreement among the three proposing seeds, **not**
  annotator agreement.
- `reviewer_comment` (verbatim); `reviewer_dialect_note` (1 if the reviewer noted a regional or
  dialect variant).
- `n_test_clips_a`, `n_test_clips_b`, `candidate_origin`, `expected_behaviour`.

Columns of `rev38/rev38_test_clips.csv`: `row` (position in the test split and logit order),
`video_name` (ASL-Citizen file name), `gloss`, `label_idx`, `mate_gloss`, `mate_label_idx`,
`pair_id`, `stratum`, `symmetric_gloss`, `participant_id`.

The skeleton has 12 upper-body joints, 21 points per hand and 42 facial landmarks.

**Label index rule.** `label_idx` is the position of the gloss in the alphabetically sorted list of
the **train** glosses of that vocabulary, the encoding every released checkpoint uses. `row` is the
order of the clips in the test pose files and in every logit dump of the code repository. Glosses are
written without spaces (`GROWUP`), as in the official split CSVs; ASL-Citizen file names keep their
original spelling (`...-GROW UP.mp4`).

## Getting the videos

ASL-Citizen (Desai et al., NeurIPS 2023 Datasets and Benchmarks) is distributed by Microsoft Research
at https://www.microsoft.com/en-us/research/project/asl-citizen/ under its own licence and terms of
use. Download it from there and accept those terms. The `video_name` column matches the `Video file`
column of the official `splits/{train,val,test}.csv`.

The pose models of the paper read the 96-point 2D pose of these clips released with the
WholeBodyPose framework (Lazo Quispe et al., ICMV 2025): RTMPose / RTMW whole-body keypoints
(rtmlib `Wholebody`, `mode='performance'`, keypoint threshold 2.5) reduced to the 96 points of
`layouts/points_96.csv`. `scripts/data/extract_pose96.py` in the code repository reproduces this
extraction. This repository does not redistribute pose.

## Loading

```python
from datasets import load_dataset

pairs = load_dataset("CristianLazoQuispe/ASL-Citizen-Rev38", "pairs", split="certified")
clips = load_dataset("CristianLazoQuispe/ASL-Citizen-Rev38", "rev38_test_clips", split="test")
test = load_dataset("CristianLazoQuispe/ASL-Citizen-Rev38", "asl_citizen_2731", split="test")
```

```python
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

repo = "CristianLazoQuispe/ASL-Citizen-Rev38"
clips = pd.read_csv(hf_hub_download(repo, "rev38/rev38_test_clips.csv", repo_type="dataset"))

# logits_rev: (32941, 2731) scores of your model on the REVERSED test clips, in `row` order
def mate_accuracy(logits_rev: np.ndarray) -> float:
    pred = logits_rev[clips["row"].to_numpy()].argmax(1)
    return float((pred == clips["mate_label_idx"].to_numpy()).mean())
```

## Licence

This repository mixes two kinds of content. The full terms are in [LICENSE](LICENSE).

- **CC BY 4.0**: the ASL-Citizen-Rev38 annotation layer, which is `pairs/`, the pair columns of
  `rev38/` (`mate_gloss`, `mate_label_idx`, `pair_id`, `stratum`, `symmetric_gloss`), and this
  dataset card.
- **ASL-Citizen and WLASL terms**: the clip ids, glosses, signer ids and split membership in
  `splits/`, `label_maps/` and the clip columns of `rev38/` restate the metadata of ASL-Citizen
  (Microsoft Research) and WLASL. They stay under those datasets' terms.

The 96-keypoint layout in `layouts/` is released under CC BY 4.0. This repository does not
redistribute any video, pose or frame.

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
```

Please also cite ASL-Citizen, and WLASL if you use the `wlasl100` split:

```bibtex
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

@inproceedings{li2020wlasl,
  title     = {Word-level Deep Sign Language Recognition from Video: A New Large-scale Dataset and
               Methods Comparison},
  author    = {Li, Dongxu and Rodriguez Opazo, Cristian and Yu, Xin and Li, Hongdong},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision
               (WACV)},
  year      = {2020}
}
```

If you use the 96-point pose, cite WholeBodyPose:

```bibtex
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

## Authors

Cristian Lazo Quispe (Universidad Nacional de Ingeniería, Peru; corresponding), Marieth Franciss Perez
Zevallos (Universidad Nacional del Centro del Perú, Peru), Alytza Thalía Cano Rodríguez (Universidad
Nacional de Ingeniería, Peru), Larry Umberger (Baylor University, USA), Gissella Bejarano (Marist
University, USA).

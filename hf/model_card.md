---
license: mit
library_name: pytorch
tags:
- sign-language
- asl
- temporal-reasoning
- isolated-sign-language-recognition
datasets:
- CristianLazoQuispe/ASL-Citizen-Rev38
---

# Play It Backward: checkpoints and readouts

Checkpoints and metric readouts for **"Play It Backward: Do Sign Language Recognizers Read the
Direction of Time?"** (under review).

| Resource | Link |
| --- | --- |
| Paper | coming soon |
| Code | https://github.com/CristianLazoQuispe/play-it-backward |
| Project page | https://cristianlazoquispe.github.io/play-it-backward/ |
| Dataset | https://huggingface.co/datasets/CristianLazoQuispe/ASL-Citizen-Rev38 |
| Demo | https://huggingface.co/spaces/CristianLazoQuispe/play-it-backward |

Top-1 accuracy cannot tell whether a sign recognizer reads the direction of a movement, which is
what separates PROMOTE from DEMOTE. The paper adds a test for it. Every test clip is played backward
and the answer is scored against the sign the clip turns into. As a control for disorder, the same
frames are also shuffled in blocks. The expected answers come from
[ASL-Citizen-Rev38](https://huggingface.co/datasets/CristianLazoQuispe/ASL-Citizen-Rev38). It
contains 38 human-certified reversal pairs (19 Exact, 19 Almost Exact) on the official ASL-Citizen
test split. The 19 Exact pairs, which cover 467 test clips, are scored.

The top level of this repository holds every checkpoint behind a number the paper prints, together
with the readout JSONs those tables are generated from. Runs that were trained with the same
recipes but are not reported in the paper are under [`supplementary/`](supplementary/README.md).

**Training objective (Eq. 1 of the paper).** All four models of a host are trained with
cross-entropy on the forward clip. The two ranking arms add a soft-margin term against a negative
built from the clip itself:

$$
\mathcal{L} = \mathcal{L}_{\text{CE}}(v) + \lambda\,\frac{1}{N}\sum_{i=1}^{N}\operatorname{softplus}\!\left(\frac{s^{-}_i - s^{+}_i + \gamma}{\tau}\right),
\qquad s^{+} = \cos\big(q(v), q(v^{+})\big),\quad s^{-} = \cos\big(q(v), q(\mathcal{N}(v))\big)
$$

Here $v$ is an augmented view of the clip and $v^{+}$ a second forward view of it. $\mathcal{N}(v)$
is the negative view built from $v$ itself: its reverse $R(v)$ for "+ reverse negative", its block
shuffle $S(v)$ for "+ shuffle negative". $q(\cdot)$ is the pooled embedding the classifier reads,
and $N$ is the batch size. The values are λ = 0.1 (fixed before seeing any result), γ = 0.2 and
τ = 0.1. The negative gets no label of its own.

## Arms

All four arms of a host share the encoder, data, augmentation and schedule. They differ only in the
auxiliary term. The file prefixes `M0`, `M4s`, `M25` and `M26` are historical arm codes, kept so
that the evaluation scripts find the files.

| Arm (file prefix) | Paper name | Auxiliary term |
| --- | --- | --- |
| `M0` | CE (reference) | none (λ = 0) |
| `M4s` | + reverse negative | ranking against the reversed clip $R(v)$ |
| `M25` | + shuffle negative | ranking against the block-shuffled clip $S(v)$ |
| `M26` | + reversal invariance | pulls the reversed clip toward the forward one |

## Hosts

| Paper name | Code name (`host_repo`) | Input | Params |
| --- | --- | --- | --- |
| PocketSign | `signert` | pose, 96 kp | 3.9M |
| TGCN | `pose_tgcn_v2` | pose, 96 kp | 4.1M |
| GCN-BERT | `gcn_bert` | pose, 96 kp | 2.9M |
| SPOTER | `spoter` | pose, 96 kp | 7.4M |
| SPOTER+PE | `spoter_pe` | pose, 96 kp | 7.4M |
| BiGRU | `bigru` | pose, 96 kp | 0.35M |
| VideoMAE-B | `videomae_base` | RGB, 32 frames | 88.3M |

Parameter counts are at 2,731 glosses. SPOTER, SPOTER+PE and BiGRU are counted at 100 glosses.

The pose models read the 96-point 2D pose of ASL-Citizen released with the WholeBodyPose framework
(Lazo-Quispe et al., ICMV 2025): RTMPose / RTMW whole-body keypoints (rtmlib `Wholebody`,
`mode='performance'`, keypoint threshold 2.5) reduced to 96 points. `scripts/data/extract_pose96.py`
in the code repository reproduces this extraction.

## Key results (Table 3 of the paper, ASL-Citizen test, seed 379)

The reversal test on PocketSign. "mate" is the share of reversed clips of the 19 Exact pairs for
which the model names the certified mate gloss. It is pooled over the 467 clips, not averaged over
pairs.

| PocketSign | top-1 (all) | reversed top-1 (all, lower is better) | mate (higher is better) |
| --- | --- | --- | --- |
| CE (reference), `M0` | 0.719 | 0.502 | 0.426 |
| + reverse negative, `M4s` | **0.730** | **0.342** | **0.505** |
| + shuffle negative, `M25` | 0.722 | 0.427 | 0.488 |
| + reversal invariance, `M26` | 0.711 | 0.588 | 0.334 |

The reverse negative raises the mate rate from 43% to 51%, and top-1 goes from 0.719 to 0.730.
Reading direction decides so few clips that it could raise global top-1 by at most 0.3 points. The
other tables are in the paper: Table 3 also covers TGCN, GCN-BERT and VideoMAE-B, Table 5 covers
Chirality in Action, and Tables 6 and 7 cover the 100-gloss vocabularies. `MANIFEST.csv` records the
paper table each file backs.

## Layout

```
pose_aslcitizen2731/{pocketsign,tgcn,gcn_bert}/   ASL-Citizen, 2,731 glosses, seed 379 (Table 3)
video_aslcitizen2731/videomae_base/               VideoMAE-B, ASL-Citizen, seed 379 (Table 3)
video_cia/{ssv2,charades,epic}/                   VideoMAE-B on Chirality in Action, seed 379
                                                  (Table 5)
pose_wlasl100/<host>/                             WLASL100, 3 seeds (Table 6)
pose_aslcitizen100/<host>/                        ASL-Citizen-100, 3 seeds (Table 7)
results/runs_slr/  results/runs_video/            per-run records (best val epoch, config, params)
results/probe/                                    the topk_* readouts Tables 3, 6 and 7 are
                                                  generated from
vocab/                                            gloss lists in each model's output-column order
supplementary/                                    runs and readouts not reported in the paper
MANIFEST.csv                                      path, table, host, arm, seed, size, sha256,
                                                  val/test top-1
```

Each file keeps its original training name, `{arm}_{host}_{dataset}_seed{seed}{tag}_best.pth`. The
evaluation scripts look for exactly these names. Notes on the names:

- On TGCN and GCN-BERT, the auxiliary arms come from the BatchNorm-fixed re-run (`_bnfix`).
- The VideoMAE-B tag `_full16` is historical: these runs read 32 frames.
- `_best.pth` is the epoch with the best validation top-1. The test split was never used for
  selection.

The top-1 columns of Tables 3, 6 and 7 can be rebuilt from `results/probe/topk_*.json` without a
GPU. The reversed-clip mate rates of Table 3 and the binary metrics of Table 5 need per-clip
predictions. Recompute them with the code repository (`scripts/eval/`) from the checkpoints.

## Usage

Use the code in the [GitHub repository](https://github.com/CristianLazoQuispe/play-it-backward):

```bash
pip install -e '.[inference]'
export PIB_OUTPUT_ROOT=$PWD/outputs
# PocketSign CE and + reverse negative at seed 379, with their run records (sha256-verified):
python scripts/download_checkpoints.py --host pocketsign --arm M0 M4s --seed 379 \
    --dataset ASLCitizen2731
# Every checkpoint of one table, or the readouts only:
python scripts/download_checkpoints.py --table "Table 3"
python scripts/download_checkpoints.py --kind readout record vocab
```

```python
from inference.playbackward_inference import load_model
net, vocabulary = load_model("revneg-379", device="cpu")    # + reverse negative (M4s)
net0, _ = load_model("baseline-379", device="cpu")          # CE (reference) (M0)
```

To load a file directly:

```python
import torch
from huggingface_hub import hf_hub_download
p = hf_hub_download("CristianLazoQuispe/play-it-backward-models",
                    "pose_aslcitizen2731/pocketsign/M4s_signert_ASLCitizen2731_seed379_rerun_best.pth")
ckpt = torch.load(p, map_location="cpu", weights_only=True)
# ckpt: {"model": state_dict, "epoch", "best", "arm"}
```

The pose models expect the 96-keypoint layout and the loader filters from the repository. VideoMAE-B
expects 32 letterboxed frames at 224 px.

## Intended use and limitations

- These checkpoints are for research only. They are recognizers of isolated ASL signs over a closed
  vocabulary, trained on ASL-Citizen. They are not a translation system and must not be used to make
  decisions about people.
- A reversed clip is a synthetic control, not natural signing. A higher mate rate shows that the
  model reads the direction of the movement on the certified pairs. It does not show better
  recognition of real signing.
- The results come from one recipe per host. The paper's body uses seed 379, and the 100-gloss
  tables of the appendix use three seeds (379, 42, 500). The 2,731-gloss runs at seeds 500 and 42
  are under `supplementary/` and are not reported in the paper.
- Chirality in Action publishes no test split. The paper reads the authors' validation split, and
  the CiA checkpoints (best epoch, early stopping) were selected on that same split, so Table 5 has
  no held-out test.
- TGCN + shuffle negative at 2,731 glosses: the loss became NaN from epoch 60 under fp16. The
  released checkpoint is its best validation epoch, epoch 50.
- The ASL-Citizen signers are not representative of all ASL users. Accuracy differs across signers
  and across signs.

## Licence and data terms

The checkpoints, readouts and model card are released under the MIT licence. The ASL-Citizen-Rev38
annotation layer is CC BY 4.0. **This repository contains no ASL-Citizen video, pose or frame.** The
models were trained on [ASL-Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/),
and their use is subject to the ASL-Citizen terms of use. Obtain the dataset from its official
source.

The published checkpoints compared in the paper are not redistributed here. Get them from their
authors: I3D and ST-GCN from the
[microsoft/ASL-citizen-code `checkpoints_v1` release](https://github.com/microsoft/ASL-citizen-code/releases/tag/checkpoints_v1)
(MIT), and SignCLIP, the ASL-Citizen fine-tune `asl_citizen_finetune_checkpoint_best.pt`, from the
authors' [SignCLIP / MMPT code](https://github.com/J22Melody/fairseq/tree/main/examples/MMPT)
(arXiv 2407.01264).

## Citation

```bibtex
% TODO(camera-ready): the paper is under review; update booktitle, pages and DOI after the decision.
@inproceedings{lazoquispe2027playitbackward,
  title     = {Play It Backward: Do Sign Language Recognizers Read the Direction of Time?},
  author    = {Lazo Quispe, Cristian and Perez Zevallos, Marieth Franciss and
               Cano Rodr{\'i}guez, Alytza Thal{\'i}a and Umberger, Larry and Bejarano, Gissella},
  booktitle = {Proceedings of the International Conference on Computer Vision Theory and
               Applications (VISAPP 2027)},
  year      = {2027}
}
```

Please also cite the dataset the models were trained on and the pose framework they read:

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

@inproceedings{lazo2026wholebodypose,
  title        = {WholeBodyPose: a unified end-to-end framework for sign language recognition and
                  pose-based training data},
  author       = {Lazo-Quispe, Cristian and Castro-Cruz, Renato and Bejarano, Gissella and
                  Salazar-Espinosa, Mauricio},
  booktitle    = {Eighteenth International Conference on Machine Vision (ICMV 2025)},
  volume       = {14114},
  pages        = {69--79},
  year         = {2026},
  organization = {SPIE}
}
```

## Contact

Cristian Lazo Quispe (clazoq@uni.pe)

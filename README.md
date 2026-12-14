<div align="center">

# Play It Backward: Do Sign Language Recognizers Read the Direction of Time?

**Cristian Lazo Quispe**<sup>1</sup> · **Marieth Franciss Perez Zevallos**<sup>2</sup> · **Alytza Thalía Cano Rodríguez**<sup>1</sup> · **Larry Umberger**<sup>3</sup> · **Gissella&nbsp;Bejarano**<sup>4</sup>

<sup>1</sup>Universidad Nacional de Ingeniería, Peru · <sup>2</sup>Universidad Nacional del Centro del Perú, Peru · <sup>3</sup>Baylor University, USA · <sup>4</sup>Marist University, USA

*VISAPP 2027 (accepted)*

[![Paper](https://img.shields.io/badge/Paper-VISAPP%202027-2a78d6.svg)](https://cristianlazoquispe.github.io/play-it-backward/)
[![Project page](https://img.shields.io/badge/Project-page-2a78d6.svg)](https://cristianlazoquispe.github.io/play-it-backward/)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-play--it--backward--models-ffcc4d.svg)](https://huggingface.co/CristianLazoQuispe/play-it-backward-models)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-ASL--Citizen--Rev38-ffcc4d.svg)](https://huggingface.co/datasets/CristianLazoQuispe/ASL-Citizen-Rev38)
[![Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Demo-Space-ffcc4d.svg)](https://huggingface.co/spaces/CristianLazoQuispe/play-it-backward)
[![License: MIT](https://img.shields.io/badge/Code-MIT-green.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/Rev38-CC%20BY%204.0-lightgrey.svg)](data/LICENSE)

<img src="website/static/teaser.gif" alt="A sign clip played forward and backward: the recognizer's answer should turn into the sign the reversed clip has become (PROMOTE to DEMOTE)." width="760">

</div>

## TL;DR

Some signs are other signs played backward: PROMOTE reversed looks like DEMOTE, LEND like BORROW.
Top-1 accuracy never asks a recognizer about that. A high top-1 is like a perfect score on an exam
that never asks the question. The **reversal test** is a diagnostic that asks it: play each test clip
backward and score the answer against the sign the clip has become (its *mate*), with the same frames
block-shuffled as a control for disorder.

- Standard recognizers **use frame order, yet name the mate on fewer than half** of the reversed pair
  clips.
- As a positive control, training PocketSign against each clip's own reversed copy (**+ reverse
  negative**) raises the mate rate from **43.2% to 52.0%** (seed 379; **44.3% to 51.4%** over three
  seeds), while top-1 barely moves (0.719 → 0.730). This contrast is in-sample: this model proposed
  the candidate pairs.
- Top-1 could register **at most 0.27 points** of reading direction on these pairs: the test, not the
  metric, has to ask.

## Key results

ASL-Citizen, 2,731 glosses, official test split, seed 379. *Forward top-1*: all 32,941 test clips.
*Reversed mate*: the reversed clips of the 19 Exact pairs of ASL-Citizen-Rev38 answered as the other
sign of the pair, over the 2,731 glosses; *binary*: the same as a choice between the two glosses of the
pair (chance 0.5). Both on the N' = 442 clips scored under the symmetric-gloss rule A
([docs/paper/protocol.md](docs/paper/protocol.md)).

| Model | Forward top-1 ↑ | Reversed mate ↑ | Reversed binary ↑ |
|---|---|---|---|
| PocketSign, CE (reference) | 0.719 | 0.432 | 0.600 |
| PocketSign, **+ reverse negative** | **0.730** | **0.520** | **0.762** |
| TGCN, CE → + reverse negative | 0.643 → 0.640 | 0.389 → 0.398 | 0.762 → 0.824 |
| GCN-BERT (its answer does not change with frame order) | 0.496 | 0.084 | 0.192 |
| VideoMAE-B, CE → + reverse negative | 0.669 → 0.673 | 0.233 → 0.041 | 0.557 → 0.586 |

VideoMAE-B trained against its reverse changes its answer on almost every reversed clip yet names the
mate on 4.1% of them: **detecting reversal is not reading it**. The four training objectives are
positive controls for the test, not methods. All of them, the shuffle control, the seeds and the
published checkpoints (I3D, ST-GCN, SignCLIP) are in [docs/paper/results.md](docs/paper/results.md).

## Quick start

**No install:** open the [demo](https://huggingface.co/spaces/CristianLazoQuispe/play-it-backward),
click an example, and compare what PocketSign, TGCN and GCN-BERT answer forward and backward.

**From the repository** (Python ≥ 3.12):

```bash
git clone https://github.com/CristianLazoQuispe/play-it-backward.git && cd play-it-backward
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e '.[data,train,dev,inference,hf]'
cp .env.example .env                                   # set PIB_DATA_ROOT and PIB_OUTPUT_ROOT
pytest -q -m 'not assets'                              # no GPU, no network
python scripts/download_checkpoints.py --kind readout record vocab   # every number of the tables
```

## Documentation

```text
docs/
├── guide/   installation · reproduce the paper · evaluate your own model
├── paper/   protocol · full results · every run
└── repo/    repository layout and names
```

Start at [docs/README.md](docs/README.md). To reproduce the paper end to end (ASL-Citizen → pose →
checkpoints → tables → retraining): [docs/guide/reproduce.md](docs/guide/reproduce.md). To score your
own recognizer: [docs/guide/evaluating_a_model.md](docs/guide/evaluating_a_model.md).

## ASL-Citizen-Rev38

38 reversal pairs on the official ASL-Citizen test split (19 Exact, 19 Almost Exact), graded by two
annotators and verified pair by pair by a Deaf native ASL signer, one of the authors (L.U.), who took
no part in developing the models. The 19 Exact pairs (467 test clips) are scored; two of them contain
a temporally symmetric gloss (KICK1, ERUPT1) and are scored one-sided, which leaves 442 scored clips. Gloss names only, **CC BY 4.0**:
[`configs/asl/pairs_certified.csv`](configs/asl/pairs_certified.csv), [`data/pairs/`](data/pairs/README.md)
and [Hugging Face](https://huggingface.co/datasets/CristianLazoQuispe/ASL-Citizen-Rev38). A reversed
clip is a synthetic control, never a rendering of the other sign: every claim is about what a *model*
answers.

## Citation

<!-- TODO(camera-ready): add pages and DOI once SCITEPRESS assigns them. -->

```bibtex
@inproceedings{lazoquispe2027playitbackward,
  title     = {Play It Backward: Do Sign Language Recognizers Read the Direction of Time?},
  author    = {Lazo Quispe, Cristian and Perez Zevallos, Marieth Franciss and Cano Rodr{\'i}guez, Alytza Thal{\'i}a and Umberger, Larry and Bejarano, Gissella},
  booktitle = {Proceedings of the International Conference on Computer Vision Theory and Applications (VISAPP)},
  year      = {2027},
  publisher = {SCITEPRESS}
}
```

<details>
<summary>The pose comes from WholeBodyPose and the clips from ASL-Citizen; please also cite them.</summary>

```bibtex
@inproceedings{lazo2026wholebodypose,
  title        = {WholeBodyPose: a unified end-to-end framework for sign language recognition and pose-based training data},
  author       = {Lazo Quispe, Cristian and Castro-Cruz, Renato and Bejarano, Gissella and Salazar-Espinosa, Mauricio},
  booktitle    = {Eighteenth International Conference on Machine Vision (ICMV 2025)},
  volume       = {14114},
  pages        = {69--79},
  year         = {2026},
  organization = {SPIE}
}

@inproceedings{Desai23,
  author    = {Aashaka Desai and Lauren Berger and Fyodor Minakov and Nessa Milano and Chinmay Singh and Kriston Pumphrey and Richard Ladner and Hal Daum{\'e} III and Alex X. Lu and Naomi Caselli and Danielle Bragg},
  title     = {ASL Citizen: A Community-Sourced Dataset for Advancing Isolated Sign Language Recognition},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track},
  year      = {2023}
}
```

</details>

## Acknowledgements

We thank the creators of ASL-Citizen (Desai et al., NeurIPS 2023 Datasets and Benchmarks) for the
dataset and the published I3D and ST-GCN baselines, the authors of SignCLIP, SPOTER, TGCN/WLASL,
GCN-BERT, VideoMAE, RTMPose/rtmlib and Chirality in Action for releasing their code and models, and
the Deaf community members whose signing makes this research possible. Third-party code and its
licences are listed in [`THIRD_PARTY.md`](THIRD_PARTY.md).

## License

Code: [MIT](LICENSE). ASL-Citizen-Rev38 annotation layer: [CC BY 4.0](data/LICENSE). ASL-Citizen,
the CiA corpora and the published checkpoints keep their own terms
([`configs/assets.yaml`](configs/assets.yaml)) and are not redistributed. Contact: Cristian Lazo
Quispe (clazoq@uni.pe).

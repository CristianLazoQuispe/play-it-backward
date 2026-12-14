# Evaluating your own model under the reversal test

How a recognizer that was not trained here (a published checkpoint, a model you trained on
ASL-Citizen) becomes a row of the paper's main reversal table. The contract is **five arrays and one JSON**; the
repository's checker and readers do the rest. The rules are in [protocol.md](../paper/protocol.md).

## Setup

```bash
git clone https://github.com/CristianLazoQuispe/play-it-backward.git && cd play-it-backward
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e ".[data,dev]"          # the checker and the readers need numpy, pyyaml and h5py only
cp .env.example .env                  # set PIB_DATA_ROOT and PIB_OUTPUT_ROOT
pytest -q tests/test_test_split_and_dumps.py
R=$PIB_OUTPUT_ROOT/runs_external    # or any directory you can write; every command takes --runs-dir
```

Your model brings its own stack (torch, etc.).

## What is measured

Every clip of the official ASL-Citizen **test** split (32,941 clips, 2,731 glosses) is scored four
times: forward, **reversed**, **uniformly shuffled**, and **block-shuffled** (blocks of 4 frames
permuted). The readers compute:

- forward top-1 / top-5;
- the reversed and shuffled top-1 against the true label, and the **same-answer rate** under each
  view; direction specificity = same-answer under block shuffle − same-answer under reversal;
- on **ASL-Citizen-Rev38** (`configs/asl/pairs_certified.csv`; the 19 Exact pairs, read with
  `--stratum exact`; N' = 442 scored clips under the default symmetric-gloss rule A, see
  [protocol.md](../paper/protocol.md)): the per-clip accuracy of the *reversed* clip with the
  **mate** as the label over the whole vocabulary (LEND played backward should be answered BORROW),
  the **binary** choice between the two glosses of the pair (chance 0.5), and **agreement** (same
  answer forward and reversed), beside the same statistics under the block shuffle.

The reverse never gets a label, and nothing is trained or tuned on the test split.

## The data you need

| what | where |
|---|---|
| the test split **in the row order every dump must follow** | `data/splits/asl_citizen_test.csv` (in git): `row, video_name, gloss, label, signer, pair_id, mate_gloss, stratum, scored` |
| the official split CSVs | `$PIB_DATA_ROOT/ASL_Citizen/splits/{train,val,test}.csv` (`Participant ID, Video file, Gloss, ASL-LEX Code`) |
| the videos | `$PIB_DATA_ROOT/ASL_Citizen/videos/<video_name>` |
| 96-point whole-body pose, one HDF5 per split (what the pose hosts read): the pose released with WholeBodyPose (RTMPose/RTMW) | `$PIB_DATA_ROOT/pose96/ASLCitizen2731_96-{Train,Val,Test}.hdf5`; `scripts/data/extract_pose96.py` reproduces it from the videos (schema in `data/README.md`) |
| MediaPipe Holistic pose of the test clips (input of the published ST-GCN only) | `scripts/data/extract_mediapipe_holistic.py --split Test` writes `$PIB_DATA_ROOT/cache/pose/mediapipe_holistic/test/<video stem>.npy`, `[T, 543, 2]` |
| published checkpoints and their code | `$PIB_DATA_ROOT/cache/{checkpoints,sota}/` (`configs/assets.yaml`) |

ASL-Citizen is obtained from Microsoft Research
(<https://www.microsoft.com/en-us/research/project/asl-citizen/>) and is never redistributed here.

`label` is the index into the 2,731 glosses sorted alphabetically (the Train vocabulary); row `i` of
the CSV is row `i` of every array you write. Use the CSV order, not the HDF5 key order, and never
reorder.

## The four views

Apply them to **the frames your model itself selects**, before its padding, crop and normalisation,
so the four passes share frames and differ only in order (`scripts/eval/eval_external_checkpoint.py`
is the reference implementation, with the I3D and ST-GCN loaders):

```python
from playbackward.preprocessing.shuffle import block_shuffle_permutation, shuffle_permutation
idx = ...                                  # the frame indices your loader picked for clip i, in order
seed = 20240911 + 7919 * i                 # one seed per clip, shared by the two shuffles
forward   = idx
reversed_ = idx[::-1]
shuffled  = idx[shuffle_permutation(len(idx), seed)]
block     = idx[block_shuffle_permutation(len(idx), 4, seed)]
```

If the model pads to a fixed length, pad each view the same way after reordering. A text-to-video
model with no 2,731-way head needs logits anyway: similarity scores against the 2,731 gloss prompts
(as `scripts/eval/dump_signclip.py` does for SignCLIP), or a linear probe trained on Train and
selected on Val. Say which in the record.

## What to write

One **stem** per model: `{Host}_official_ASLCitizen2731_seed0_ext` (`Host` without underscores, e.g.
`SignCLIP`; `probe` instead of `official` for a linear probe). Under `$R`:

| file | shape / content |
|---|---|
| `{stem}_test_logits.npy` | `[32941, 2731]` float32, forward |
| `{stem}_test_rev_logits.npy` | same, reversed |
| `{stem}_test_shuf_logits.npy` | same, uniform shuffle |
| `{stem}_test_blockshuf_logits.npy` | same, block shuffle |
| `{stem}_test_labels.npy` | `[32941]` int64, equal to the CSV's `label` column |
| `{stem}_test_record.json` | at least `stem, host, what, split: "Test", n_clips, n_classes, checkpoint, checkpoint_sha256, geometry {frames, size, block, batch}, forward {top1, top5}, published_top1, published_split` |

Logits, not probabilities (the readers take argmax and softmax themselves). Write to a temporary name
and rename, so a half-written array is never mistaken for a dump.

**Read the test split once per model.** Debug on Val (`ASLCitizen2731_96-Val.hdf5`, `val.csv`) until
the port is right. A model that lands more than one point from its published forward top-1 has a
port problem, and nothing temporal should be read from it until the port is fixed.

## Validate, then read

```bash
python scripts/eval/check_host_dumps.py --stem MyModel_official_ASLCitizen2731_seed0_ext --runs-dir $R
python scripts/eval/eval_topk.py --runs-dir $R --model official \
    --control MyModel --treatment MyModel --seeds 0 --tag _ext --split test \
    --json $R/topk_external_mymodel_test.json
python scripts/eval/eval_visual_pairs.py --runs-dir $R --model official \
    --control MyModel --treatment MyModel --seeds 0 --tag _ext --split test --stratum exact \
    --json $R/pairs_external_mymodel_test_exact_all.json
python scripts/eval/eval_visual_pairs.py --runs-dir $R --model official \
    --control MyModel --treatment MyModel --seeds 0 --tag _ext --split test --stratum almost \
    --json $R/pairs_external_mymodel_test_almost.json
```

The checker refuses a wrong row count, labels out of the CSV's order, a view identical to the forward
pass, or a record that names another stem; the readers refuse an incomplete set of five files. The
readers compare a `--control` and a `--treatment`; pass your own stem as both, as above. Every column
of the main reversal table is computed per model, so nothing else has to be on disk.

`tests/test_test_split_and_dumps.py` exercises the checker on synthetic dumps: a valid set passes,
while a short set, labels out of order, a reversed view equal to the forward one and a record naming
another stem are each refused.

## Reporting

Report, for your model: forward top-1 (against its published value), and from the two JSONs the
`Rev38` / `all` columns under each view, agreement, and the **mate** and **binary** rates on the
N' = 442 reversed clips of ASL-Citizen-Rev38 scored under rule A (the `pooled` block of the pairs
JSON), with the block-shuffle mate beside them; state the rule (`--symmetric`) you used. Compare with
the main reversal table of the paper ([results.md](../paper/results.md)).

## Not allowed

Reading the test split twice for the same checkpoint; choosing anything (epoch, prompt, probe) on
test; a `reversed` class or any label for the reverse; calling the mate "the correct answer" or the
instrument a benchmark; reporting the best of several seeds alone.

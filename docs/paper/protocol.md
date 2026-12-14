# Protocol

The rules every number of *Play It Backward: Do Sign Language Recognizers Read the Direction of
Time?* was produced under. How a model that was not trained here is evaluated under the same rules
is spelled out in [evaluating_a_model.md](../guide/evaluating_a_model.md); the runs and their results are
summarised in [experiments.md](experiments.md).

## The question

Isolated sign language recognizers are evaluated by top-1 accuracy over a closed vocabulary. Top-1
cannot tell whether a model reads the **direction** of a movement, the feature that separates
PROMOTE from DEMOTE, LEND from BORROW. The reversal test is a diagnostic that asks it directly: play
each test clip backward and score the answer against the sign the clip has become, with the same
frames shuffled in blocks as a control for disorder.

## The instrument: ASL-Citizen-Rev38

`configs/asl/pairs_certified.csv`: 38 verified reversal pairs (76 glosses, 927 clips) on the official
ASL-Citizen test split, 19 **Exact** and 19 **Almost Exact**. A pair (A, B) is Exact when the reversed
trajectory of A matches B; Almost Exact when a handshape or movement detail differs. A trained model
(PocketSign + reverse negative, seeds 379, 500 and 42) proposed 73 reciprocal candidates by reversing
every test clip of every gloss (a lower bound, not a census of the lexicon); two annotators watched each
candidate forward and reversed side by side, discarded 23 and graded the remaining 50 in consensus; a
Deaf native ASL signer and sign language recognition researcher, one of the authors (L.U.), who took no
part in developing the models, verified all 50, did not confirm 12 as pairs and changed the grade of 8.
The final list and grades are his (`configs/asl/pairs_dropped.csv` holds the 12 with his reasons).
`scripts/data/build_pairs_final.py` rebuilds both files from the source sheets in `data/pairs/`.

**What is scored.** The **19 Exact pairs** (38 glosses, 467 test clips). The Almost Exact stratum is
described, not scored. Readers pool over the clips with `eval_visual_pairs.py --stratum exact`.

**Symmetric glosses.** The annotators also marked whether each gloss, played backward, looks like
itself (`sym_a` / `sym_b` in the CSV). Only two glosses are strictly symmetric (`Simetrico`), KICK1 and
ERUPT1, and both sit in Exact pairs (CANNOT/KICK1, ERUPT1/MISSING; `symmetric_side = 1`). Played
backward, a symmetric gloss reads as itself, although its partner can reverse into it: CANNOT played
backward reads as KICK1, but KICK1 played backward still reads as KICK1. These pairs are exact in one
direction only. Seven more glosses are near-symmetric (`Casi`): NOTATHING in an Exact pair (scored both
ways like any Exact pair), five in Almost Exact pairs and one in a discarded candidate.

| rule | `--symmetric` | what it scores | pairs | scored clips |
|---|---|---|---|---|
| **A** (primary) | `one-sided` (default) | CANNOT→KICK1 and MISSING→ERUPT1; the reversed clips of KICK1 and ERUPT1 are skipped | 19 | **N' = 442** |
| B (sensitivity) | `drop` | the two pairs are dropped | 17 | 419 |
| as submitted | `both` | every clip of both glosses is a source | 19 | 467 |

The rule is implemented by `playbackward.evaluation.pairs.scored_directions`, which reads the symmetric
glosses from the pair file (`playbackward.evaluation.dumps.read_symmetric`).

The pairs are never a training signal: no model is trained or tuned on them, and neither the reverse
nor a mate ever receives a label.

## The four views

Every test clip is scored four times, on the frames the model itself selects, before its own padding,
crop and normalisation, so the four passes share their frames and differ only in order:

| view | what it is | role |
|---|---|---|
| forward | the clip | ordinary accuracy |
| reversed `R(x)` | the same frames in reverse order | the test |
| uniform shuffle | a seeded permutation of the frames | context |
| block shuffle | blocks of 4 frames permuted (local continuity kept, order destroyed) | the control |

Reversal destroys **direction** while keeping the frames on a smooth path; shuffling destroys
**order** outright. A model whose answer moves under reversal and not under the shuffle is reading
direction, not reacting to disorder.

Preprocessing must commute with reversal, `F(R(P)) == R(F(P))` (`tests/test_commutation.py`): a
padded clip is reversed inside its valid region (`reverse_padded_batch`), and frame selection uses a
mirror-symmetric rule, so no first/last-frame artefact can separate a clip from its reverse (the
"border cue"; see the border check below).

## The statistics

Per model, on the official ASL-Citizen test split (32,941 clips, 2,731 glosses, 11 signers):

- **Forward top-1**, on all clips (`all`) and on the N' = 442 scored clips of ASL-Citizen-Rev38
  (`Rev38`).
- **Reversed and shuffled top-1 against the true label** (`all`, `Rev38`).
- **Mate accuracy** (`mate`): on the reversed scored clips, the fraction whose top-1 over the 2,731
  glosses is the other member of the pair (LEND backward answered BORROW; chance 1/2,731). The same
  statistic under the block shuffle is printed beside it as the control. This is the number the
  paper's claims rest on. Pooled over clips, not averaged over pairs.
- **Binary pair choice** (`bin`): the decision restricted to the two glosses of the pair, as in
  Chirality in Action (chance 0.5, an exact logit tie counts one half); forward against the clip's own
  gloss, reversed and shuffled against the mate.
- **Agreement** (`agree`): the share of clips whose top-1 answer is the same forward and reversed (or
  forward and shuffled). It says how much an input changes the answer, not whether the answer is right;
  the paper reports it over all test clips.

`eval_visual_pairs.py` prints the pooled block per run (N', forward top-1 and binary, reversed top-1,
mate and binary, agreement, shuffled mate, E' and the top-1 bound) and the mean ± s.d. over seeds.

Seeds: the main reversal table is seed 379. PocketSign and VideoMAE-B were trained at seeds 379, 500 and
42 and the seed table reports mean ± s.d. over the three; TGCN and GCN-BERT have seed 379 plus one
further CE run at seed 500. The 100-gloss vocabularies report seeds 379, 500 and 42. A released cell
comes with every seed it was trained at, never only the best one. Per seed, the paper compares CE with
the reverse negative by an exact McNemar test on reversed → mate (`mcnemar_exact`), and pair by pair by
a two-sided sign test over seed-mean rates; the code also provides a paired bootstrap over pairs
(`playbackward.evaluation.pairs.paired_bootstrap`).

**Why global top-1 cannot see it.** The scored pair clips are N' = 442 of the N = 32,941 test clips,
and the PocketSign reference misclassifies E' = 90 of them forward. An oracle that corrected every one
could raise global top-1 by at most 100 · 90 / 32,941 ≈ 0.27 points (0.29 ± 0.02 over the three seeds).
This bounds what reading direction on these pairs can add to top-1, not what an auxiliary loss can
change elsewhere.

## The arms

Every trained host is trained four times, with the same data, augmentation, recipe and seed,
differing in the auxiliary term only (`tests/test_arms.py` fails if a second variable appears):

| arm | objective | role |
|---|---|---|
| M0 | cross-entropy | reference |
| M4s | + reverse negative: `L_rank` pushes the clip away from its own reverse | positive control: direction trained in |
| M25 | + block-shuffle negative: the same ranking against the block shuffle | control: disorder, not direction |
| M26 | + reversal invariance: pulls the clip towards its reverse (commitment + odd-energy floor) | positive control: direction trained out |

Each arm makes the same four encoder passes over the same four views (anchor, labelled positive,
reverse, block shuffle); only the labelled positive enters the cross-entropy, and the three
unlabelled views run with BatchNorm in eval mode, so the running statistics see the same data in
every arm.

```
window   = sample_window(P)        one window; the same frame indices feed every view
anchor   = A1(window)
positive = A2(window)
negative = R(positive)             reversal LAST, applied to the positive's output

s+ = cos(q_a, q_+)                 s- = cos(q_a, q_-)
L_rank  = mean_i softplus((s-_i - s+_i + gamma) / tau)
L_total = CE(y_hat_+, y) + lambda * L_aux        the reverse gets no label
```

In code, `positive` is the paper's `v` (the labelled view) and `anchor` its second forward view `v+`.

Hyperparameters (`configs/asl/method.yaml`, `configs/cia/method.yaml`): `gamma = 0.2`, `tau = 0.1`,
`lambda = 0.1`, fixed before any result was seen (as the paper states) and not tuned; the RGB arms
use the same values.

## Checks

Before any temporal number is read:

| check | passes if |
|---|---|
| **Reproduction** | a host lands within about one point of its published metric. The published hosts: I3D 0.6308 vs 63.10, ST-GCN 0.5943 vs 59.52 |
| **Negative validity** | a signer-disjoint forward-vs-reverse probe separates a clip from its own reverse on this dataset |

A result of the reverse negative would not be taken as reading direction if:

1. it appeared only on forward/reverse discrimination and not on the reversal pairs;
2. compute explained it (M4s not beating M0 when every arm makes the same encoder passes);
3. the clip borders explained it. This is the **border check**: if the first and last frames of a
   clip differ (the signer at rest before and after the sign), a model can tell a clip from its
   reverse by looking at the borders alone, without reading the movement. The commutation contract
   above prevents such artefacts, and `scripts/eval/probe_occlusion.py` measures the effect on inner
   windows that leave the borders out;
4. standard accuracy fell by more than one point (the paper's criterion for the objective failing).

## Model selection

Checkpoints are selected by **forward validation top-1**, never by a temporal metric: it is the
criterion the field uses, and selecting on the diagnostic would contaminate it.

## The test read

The official split of each corpus is the evaluation: ASL-Citizen's signer-disjoint test split; the
Chirality-in-Action (CiA) validation split per dataset. A checkpoint's test split is read **once**,
from cached logits, after the read is declared (model, checkpoint, the four views). The dumpers
refuse to overwrite a set of test dumps that exists, and the published-checkpoint readers
(`eval_external_checkpoint.py`, `dump_signclip.py`, `probe_occlusion.py`) refuse the test split
without `--allow-test`.

1. **Dump** the five arrays named by `playbackward.evaluation.dumps.dump_paths` (forward, reversed, uniform
   shuffle, block shuffle logits, labels), in the row order of `data/splits/asl_citizen_test.csv`:
   `probe_blindness.py --split test --dump-logits` (pose), `dump_video_split.py --split Test`
   (video), `eval_external_checkpoint.py --split Test --allow-test` (published checkpoints).
2. **Read** them: `eval_topk.py` (top-k, same-answer rates, direction specificity) and
   `eval_visual_pairs.py --stratum exact` (the mate statistic on ASL-Citizen-Rev38, block
   shuffle beside it), each with `--json`.

**The shuffled views are a draw.** Reversal is deterministic; the shuffles are seeded. In
`probe_blindness.py` the block shuffle of clip `i` in batch `b` is seeded `(11 + b) * 1_000_003 + i`,
so the same checkpoint read with another `--batch-size` (default 32) draws other permutations. Forward
and reversed numbers reproduce exactly; shuffled numbers move by up to about three points on the pair
clips. Pass `--batch-size` explicitly. The paper's pose numbers were read at the default 32.

## Assumptions deliberately not made

- that every sign has a semantic reverse, or that a synthetic reverse is a valid execution of the
  opposite sign: a reversed clip is a synthetic control, and every claim is about what a *model*
  answers;
- that reversing time changes the magnitude of velocity;
- that high forward/reverse accuracy demonstrates temporal understanding;
- that ASL-Citizen citation clips are directional at the pose level: clips run rest → sign → rest,
  many signs repeat a movement, and part of the lexicon is cyclic (its reverse is a valid rendering
  of the same sign; ASL-Citizen-Rev38 contains two such glosses, scored one-sided by rule A). Keeping
  the forward answer on such a gloss is correct.

**Not claimed:** a new benchmark; speed understanding; an accuracy gain. The reversal test is a
diagnostic; the four training objectives are positive controls used to show what the test can
register, not proposed methods.

## Training metrics (Weights & Biases)

With `--wandb`, the trainers log under three prefixes that declare the expected direction:
`UP_*` should rise if a model reads direction (forward accuracy; `prediction_changes_when_video_reversed`;
`direction_specificity_shuffled_minus_reversed`), `DOWN_*` should fall (reversed clip still correct;
reversed clip keeps the forward answer; losses), and `CTRL_*` must not move (the shuffle's own
sensitivity and its Kendall tau to the identity, ~0.5 for a uniform permutation against 1.0 for a
reversal). A high shuffle sensitivity is the signature of a scramble detector, not of a temporal
model: the + shuffle arm learns to spot impossible frame-to-frame jumps.

## Notation

| symbol | meaning | in code |
|---|---|---|
| `P` | pose sequence `[T, V, C]` | `playbackward.preprocessing` |
| `T` | frames per clip: up to 300 for PocketSign, 50 for TGCN and GCN-BERT, 32 for VideoMAE-B (the `_full16` run tag is historical) | `src/playbackward/slr/dataloader.py`, `RECIPE` in `train_video.py` |
| `V` | joints (96, `data/layouts/points_96.csv`) | |
| `R(.)` | temporal reversal | `preprocessing.reversal.reverse_time`, `reversal_torch.reverse_padded_batch` |
| `S(.)` | temporal shuffle (uniform, or by blocks) — the control | `preprocessing.shuffle` |
| `e`, `o` | R-even and R-odd parts of a pair of views, `e = (a + a_R)/2`, `o = (a - a_R)/2` | `evaluation.blindness.even_odd` |
| `f` | odd-energy fraction `‖o‖² / (‖o‖² + ‖e‖²)` | `evaluation.blindness.odd_energy_fraction` |
| `q` | l2-normalised pooled feature the auxiliary term reads | `losses.torch_ranking` |
| `gamma`, `tau`, `lambda` | ranking margin, softness, auxiliary weight | `MethodConfig` |
| `kappa` | M26's odd-energy floor | `--kappa` |

## External assets

`configs/assets.yaml` registers every external dataset, code base and checkpoint with its source,
licence, pinned version and checksum, and where the code expects it under `PIB_DATA_ROOT`. Nothing
is redistributed. Forms and licence agreements (ASL-Citizen, Something-Something v2) are accepted by a
person at the official source; nothing here automates around them.

# Results

Every table of the paper, by content; how the numbers were produced is in [protocol.md](protocol.md),
and how to regenerate them in [reproduce.md](../guide/reproduce.md).

## The main reversal table

ASL-Citizen, 2,731 glosses, official test split, seed 379.

- `all`: top-1 against the clip's own label on the 32,941 test clips.
- `Rev38`: the same on the N' = 442 clips of ASL-Citizen-Rev38 scored under the symmetric-gloss rule A
  (the 19 Exact pairs; the reversed clips of the symmetric glosses KICK1 and ERUPT1 are skipped, see
  [protocol.md](protocol.md)).
- `mate`: top-1 over the 2,731 glosses with the verified mate as label (chance 1/2,731).
- `bin`: binary choice between the two glosses of the pair (chance 0.5, ties count one half); forward
  against the clip's own gloss, reversed against the mate.
- `agree`: share of all test clips whose top-1 answer equals the forward answer. Agreement says how much
  an input changes the answer, not whether the answer is right.

↑ marks columns with a preferred direction (bold: best per model). Elsewhere a low value can mean
reading direction or answering at random. The shuffle is the block shuffle (blocks of 4 frames).

| Model | Fwd all ↑ | Fwd Rev38 ↑ | Fwd bin ↑ | Rev all | Rev agree | Rev Rev38 | **Rev mate ↑** | Rev bin ↑ | Shuf all | Shuf agree | Shuf mate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **PocketSign** (pose, transformer, trained here) | | | | | | | | | | | |
| CE (reference) | 0.719 | 0.796 | 0.980 | 0.502 | 0.621 | 0.188 | 0.432 | 0.600 | 0.649 | 0.819 | 0.172 |
| + reverse negative | **0.730** | **0.799** | **0.982** | 0.342 | 0.406 | 0.054 | **0.520** | **0.762** | 0.587 | 0.709 | 0.183 |
| + shuffle negative | 0.722 | 0.783 | 0.966 | 0.427 | 0.515 | 0.079 | 0.502 | 0.710 | 0.148 | 0.179 | 0.034 |
| + reversal invariance | 0.711 | 0.758 | 0.971 | 0.588 | 0.750 | 0.317 | 0.344 | 0.475 | 0.663 | 0.861 | 0.156 |
| **TGCN** (pose, graph, trained here) | | | | | | | | | | | |
| CE (reference) | **0.643** | **0.708** | **0.980** | 0.283 | 0.363 | 0.045 | 0.389 | 0.762 | 0.392 | 0.498 | 0.104 |
| + reverse negative | 0.640 | 0.699 | 0.968 | 0.222 | 0.262 | 0.014 | **0.398** | **0.824** | 0.327 | 0.394 | 0.079 |
| + shuffle negative | 0.560 | 0.568 | 0.959 | 0.207 | 0.282 | 0.016 | 0.290 | 0.787 | 0.179 | 0.257 | 0.038 |
| + reversal invariance | 0.642 | 0.665 | 0.955 | 0.342 | 0.449 | 0.079 | 0.373 | 0.686 | 0.426 | 0.547 | 0.113 |
| **GCN-BERT** (pose, graph, trained here) | | | | | | | | | | | |
| CE (reference) | 0.496 | 0.464 | 0.808 | 0.496 | 1.000 | 0.464 | 0.084 | 0.192 | 0.496 | 1.000 | 0.084 |
| + reverse negative | 0.494 | 0.468 | 0.812 | 0.494 | 1.000 | 0.468 | 0.077 | 0.188 | 0.494 | 1.000 | 0.077 |
| + shuffle negative | **0.501** | **0.498** | **0.817** | 0.501 | 1.000 | 0.498 | **0.088** | 0.183 | 0.501 | 1.000 | 0.088 |
| + reversal invariance | 0.494 | 0.482 | 0.801 | 0.494 | 1.000 | 0.482 | 0.086 | **0.199** | 0.494 | 1.000 | 0.086 |
| **VideoMAE-B** (RGB, trained here) | | | | | | | | | | | |
| CE (reference) | 0.669 | 0.697 | 0.973 | 0.384 | 0.472 | 0.152 | 0.233 | 0.557 | 0.392 | 0.484 | 0.061 |
| + reverse negative | **0.673** | **0.749** | **0.984** | 0.026 | 0.032 | 0.014 | 0.041 | **0.586** | 0.293 | 0.345 | 0.036 |
| + shuffle negative | 0.668 | 0.704 | 0.975 | 0.372 | 0.457 | 0.129 | **0.281** | 0.572 | 0.001 | 0.002 | 0.000 |
| + reversal invariance | 0.665 | 0.729 | 0.948 | 0.543 | 0.668 | 0.489 | 0.133 | 0.253 | 0.421 | 0.521 | 0.072 |
| **Published checkpoints** (no training here) | | | | | | | | | | | |
| I3D, RGB, as released † | 0.631 | 0.670 | — | 0.286 | 0.347 | 0.094 | 0.257 | — | 0.134 | 0.159 | 0.011 |
| ST-GCN, MediaPipe pose, as released † | 0.594 | 0.595 | — | 0.169 | 0.211 | 0.021 | 0.304 | — | 0.104 | 0.131 | 0.026 |
| SignCLIP, MediaPipe pose, as released | 0.456 | 0.382 | 0.765 | 0.456 | 0.975 | 0.382 | 0.113 | 0.235 | 0.455 | 0.978 | 0.115 |

Provenance. Models trained here: `all` and `agree` come from the original evaluation of the full test
split; `Rev38`, `bin` and `mate` from re-evaluating the released checkpoints on the 927 Rev38 clips
(pose hosts on re-extracted RTMW pose, VideoMAE-B on the same RGB frames), within 0.8 points of the
original evaluation forward and reversed and 1.9 points on the shuffled mate rate (other shuffle draws).
SignCLIP: its original per-clip outputs. † I3D and ST-GCN: all 467 clips (both sides of every pair);
their per-clip outputs were not retained, so there is no binary column.

## The seed table

PocketSign and VideoMAE-B over seeds 379, 500 and 42: mean ± s.d., rule A (N' = 442); columns as in the
main reversal table. McNemar: exact two-sided test of CE against the reverse negative on
reversed → mate, per seed. Clips share glosses and signers and are not independent, so the per-pair sign
test below is the conservative check. PocketSign + reverse negative is in-sample at all three seeds.

| Model | Fwd Rev38 ↑ | Rev mate ↑ | Rev bin ↑ | Shuf mate |
|---|---|---|---|---|
| **PocketSign** | | | | |
| CE (reference) | 0.784 ± 0.012 | 0.443 ± 0.016 | 0.612 ± 0.027 | 0.168 ± 0.003 |
| + reverse negative | 0.796 ± 0.003 | 0.514 ± 0.006 | 0.770 ± 0.008 | 0.184 ± 0.003 |
| + shuffle negative | 0.780 ± 0.014 | 0.485 ± 0.015 | 0.713 ± 0.010 | 0.037 ± 0.007 |
| + reversal invariance | 0.765 ± 0.007 | 0.346 ± 0.013 | 0.462 ± 0.014 | 0.150 ± 0.010 |
| McNemar p (CE vs reverse negative) | seed 379: p < 10⁻⁵; 500: p = 0.003; 42: p < 10⁻³ | | | |
| **VideoMAE-B** | | | | |
| CE (reference) | 0.691 ± 0.032 | 0.259 ± 0.029 | 0.570 ± 0.024 | 0.047 ± 0.012 |
| + reverse negative | 0.729 ± 0.042 | 0.045 ± 0.016 | 0.580 ± 0.010 | 0.032 ± 0.004 |
| + shuffle negative | 0.711 ± 0.007 | 0.290 ± 0.009 | 0.606 ± 0.034 | 0.000 ± 0.000 |
| + reversal invariance | 0.715 ± 0.013 | 0.129 ± 0.008 | 0.236 ± 0.017 | 0.063 ± 0.008 |
| McNemar p (CE vs reverse negative; the rate falls) | seed 379: p < 10⁻¹⁸; 500: p < 10⁻¹⁸; 42: p < 10⁻²⁷ | | | |

TGCN and GCN-BERT are reported at seed 379, with one further CE run at seed 500 each (mate rate 43.2%
for TGCN and 8.8% for GCN-BERT).

## Findings

- **Standard recognizers read direction only in part.** The PocketSign reference keeps its forward
  answer on 62% of reversed test clips and names the mate on 43.2% of the reversed pair clips. I3D and
  ST-GCN, released with ASL-Citizen and never trained against a reverse, name the mate on 25.7% and
  30.4% (both sides, all 467 clips) and on almost none of the shuffled ones (1.1% and 2.6%). In the
  binary choice, the CE references choose the mate on 60.0% (PocketSign), 76.2% (TGCN) and 55.7%
  (VideoMAE-B).
- **Using the frames does not require using their order.** SignCLIP keeps its answer on 97.5% of
  reversed clips and names the mate at the same rate reversed and shuffled. GCN-BERT keeps every answer
  under all four objectives (mate 7.7% to 8.8%, the same reversed and shuffled). Its encoder has a
  trainable positional bias, one scalar per frame, so order is not excluded by the architecture: the
  invariance is learned. An untrained GCN-BERT changes its logits under reversal (up to 7%); the four
  trained ones do not (< 3·10⁻⁷).
- **Training against the reverse changes the answer (positive control).** PocketSign + reverse negative
  names the mate on 52.0% against 43.2% (76.2% against 60.0% binary) and keeps its forward answer on 41%
  of reversed test clips against 62%. Over seeds: 51.4 ± 0.6% against 44.3 ± 1.6%. Pair by pair it is
  above CE on 16 of the 19 scored pairs (seed-mean rates, two-sided sign test, p = 0.004). This contrast
  is in-sample: the candidate pairs were mined from this objective, so seeds 500 and 42 are not an
  independent check. Its shuffled mate stays where CE had it (18.3% against 17.2%).
- **Rule B (sensitivity).** Dropping the two pairs with a symmetric gloss (17 pairs, 419 clips), the
  PocketSign mate rate moves from 45.1% to 53.9%.
- **The shuffle negative** also raises the mate rate under reversal, which was not predicted: 50.2% at
  seed 379 (McNemar p < 10⁻³ against CE), but p = 0.03 at seed 42 and p = 0.52 at seed 500; over seeds
  48.5 ± 1.5%, and the t interval of its gain over CE includes zero (−2.8 to +11.3 points; sign test
  p = 0.08). It loses the mate under the shuffle (3.4%) and keeps its forward answer on only 18% of
  shuffled clips.
- **The invariance objective moves the other way, as designed**: it keeps its forward answer on 75% of
  reversed clips and names the mate on 34.4%. It raises the mean forward-reversed cosine on the 927
  Rev38 clips from 0.79 to 0.93 (PocketSign), 0.50 to 0.76 (TGCN) and 0.56 to 0.77 (VideoMAE-B).
- **The effect does not carry over to every host.** On TGCN the reverse negative leaves the
  full-vocabulary mate rate where CE had it (38.9% to 39.8%, McNemar p = 0.72), although its binary rate
  rises from 76.2% to 82.4%. The shuffle negative failed on TGCN by the design's criterion (top-1 −8.3
  points), so its lower mate rate is not interpreted.
- **Detecting reversal is not reading it.** VideoMAE-B trained against its reverse keeps its forward
  answer on only 3% of reversed clips (47% for its reference), yet names the mate on 4.1% of them against
  23.3% (4.5% against 25.9% over three seeds), below its CE reference on all 19 pairs (p < 10⁻⁵).
- **Why global top-1 does not move.** The scored pair clips are N' = 442 of the 32,941 test clips, and
  the PocketSign reference misclassifies E' = 90 of them forward. An oracle that corrected every one
  could raise global top-1 by at most 100 · 90 / 32,941 ≈ 0.27 points (0.29 ± 0.02 over the three
  seeds). The 1.1-point difference between the PocketSign reference and its reverse negative is larger
  than the bound, so it does not come from reading direction on the pairs. No gain in top-1 is claimed.

## Chirality in Action results

CiA validation split (CiA publishes no test split; the same split selects the epoch), VideoMAE-B
fine-tuned on the chiral classes of each corpus, seed 379. Binary accuracy (%) of the forward clip
against its own class, of the reversed clip against its mate, and of the block-shuffled clip against its
own class (chance 50%). LiFT: the frozen time-aware representation of the CiA authors.

| | SSv2 Fwd | SSv2 Mate | SSv2 Shuf | Charades Fwd | Charades Mate | Charades Shuf | EPIC Fwd | EPIC Mate | EPIC Shuf |
|---|---|---|---|---|---|---|---|---|---|
| LiFT | 86.6 | — | — | 69.5 | — | — | 75.5 | — | — |
| CE | 88.7 | 83.7 | 83.0 | 68.0 | 58.1 | 56.7 | 79.6 | 61.3 | 68.4 |
| + reverse negative | 89.9 | 85.9 | 81.1 | 67.8 | 60.3 | 54.5 | 81.5 | 61.7 | 72.1 |
| + shuffle negative | 88.6 | 82.5 | 53.7 | 70.0 | 61.4 | 51.8 | 80.9 | 61.5 | 55.6 |
| + reversal invariance | 90.0 | 79.9 | 79.1 | 70.4 | 60.0 | 55.8 | 82.9 | 57.8 | 73.6 |

The reverse negative raises the binary mate rate a little on every corpus (by 2.2, 2.2 and 0.4 points),
the invariance term lowers it on SSv2 and EPIC-Kitchens, and no objective moves it by more than four
points. Only the shuffle negative takes the shuffle column close to chance (52% to 56%). The gains are at
one seed and untested.

## 100-gloss results

WLASL100 and ASL-Citizen-100, where no exact pair has both signs, so only sensitivity to order can be
measured: top-1 on the forward, reversed and block-shuffled clips, mean ± s.d. of seeds 379, 500 and 42.
Bold marks the best forward value per model. SPOTER cannot depend on order (permutation-invariant);
SPOTER+PE adds PocketSign's sinusoidal positions; BiGRU (two layers, 96 units per direction) receives
order only through its recurrence.

| Model | WLASL100 Fwd ↑ | WLASL100 Rev | WLASL100 Shuf | ASL-Citizen-100 Fwd ↑ | ASL-Citizen-100 Rev | ASL-Citizen-100 Shuf |
|---|---|---|---|---|---|---|
| | *test, 258 clips* | | | *test, 1,444 clips* | | |
| **PocketSign** | | | | | | |
| CE (reference) | 0.689 ± 0.012 | 0.659 ± 0.004 | 0.683 ± 0.016 | 0.822 ± 0.008 | 0.814 ± 0.009 | 0.817 ± 0.011 |
| + reverse negative | **0.726 ± 0.012** | 0.513 ± 0.011 | 0.643 ± 0.014 | **0.836 ± 0.005** | 0.677 ± 0.027 | 0.783 ± 0.008 |
| + shuffle negative | 0.705 ± 0.014 | 0.567 ± 0.008 | 0.558 ± 0.008 | **0.836 ± 0.003** | 0.754 ± 0.011 | 0.706 ± 0.009 |
| + reversal invariance | 0.691 ± 0.031 | 0.665 ± 0.019 | 0.689 ± 0.016 | 0.832 ± 0.003 | 0.823 ± 0.006 | 0.828 ± 0.009 |
| **SPOTER** (permutation-invariant) | | | | | | |
| CE (reference) | 0.345 ± 0.012 | 0.345 ± 0.012 | 0.345 ± 0.012 | 0.443 ± 0.035 | 0.443 ± 0.035 | 0.443 ± 0.035 |
| **SPOTER+PE** | | | | | | |
| CE (reference) | 0.593 ± 0.013 | 0.580 ± 0.009 | 0.592 ± 0.031 | **0.724 ± 0.002** | 0.718 ± 0.003 | 0.723 ± 0.002 |
| + reverse negative | 0.607 ± 0.014 | 0.598 ± 0.030 | 0.589 ± 0.022 | 0.713 ± 0.012 | 0.703 ± 0.017 | 0.708 ± 0.016 |
| + shuffle negative | 0.603 ± 0.004 | 0.581 ± 0.013 | 0.580 ± 0.016 | 0.716 ± 0.017 | 0.714 ± 0.006 | 0.717 ± 0.013 |
| + reversal invariance | **0.616 ± 0.031** | 0.611 ± 0.026 | 0.610 ± 0.026 | 0.715 ± 0.007 | 0.707 ± 0.005 | 0.713 ± 0.009 |
| **TGCN** | | | | | | |
| CE (reference) | 0.665 ± 0.016 | 0.492 ± 0.012 | 0.535 ± 0.014 | **0.710 ± 0.009** | 0.512 ± 0.002 | 0.546 ± 0.006 |
| + reverse negative | 0.665 ± 0.002 | 0.417 ± 0.009 | 0.472 ± 0.011 | 0.698 ± 0.006 | 0.422 ± 0.005 | 0.479 ± 0.002 |
| + shuffle negative | 0.656 ± 0.018 | 0.441 ± 0.008 | 0.474 ± 0.015 | 0.696 ± 0.018 | 0.427 ± 0.014 | 0.464 ± 0.016 |
| + reversal invariance | **0.671 ± 0.017** | 0.539 ± 0.014 | 0.575 ± 0.029 | 0.702 ± 0.019 | 0.547 ± 0.013 | 0.566 ± 0.019 |
| **GCN-BERT** | | | | | | |
| CE (reference) | **0.686 ± 0.025** | 0.687 ± 0.027 | 0.685 ± 0.021 | 0.761 ± 0.025 | 0.764 ± 0.027 | 0.763 ± 0.028 |
| + reverse negative | 0.673 ± 0.031 | 0.674 ± 0.036 | 0.669 ± 0.034 | **0.771 ± 0.027** | 0.771 ± 0.029 | 0.771 ± 0.027 |
| + shuffle negative | 0.682 ± 0.048 | 0.680 ± 0.050 | 0.680 ± 0.049 | 0.765 ± 0.022 | 0.765 ± 0.020 | 0.765 ± 0.021 |
| + reversal invariance | 0.677 ± 0.027 | 0.680 ± 0.033 | 0.677 ± 0.029 | 0.747 ± 0.054 | 0.748 ± 0.050 | 0.748 ± 0.054 |
| **BiGRU** | | | | | | |
| CE (reference) | 0.585 ± 0.018 | 0.366 ± 0.017 | 0.411 ± 0.004 | 0.680 ± 0.024 | 0.362 ± 0.008 | 0.403 ± 0.012 |
| + reverse negative | 0.575 ± 0.004 | 0.280 ± 0.012 | 0.355 ± 0.017 | 0.667 ± 0.005 | 0.275 ± 0.021 | 0.346 ± 0.012 |
| + shuffle negative | 0.596 ± 0.021 | 0.329 ± 0.027 | 0.273 ± 0.008 | 0.665 ± 0.005 | 0.320 ± 0.018 | 0.187 ± 0.016 |
| + reversal invariance | **0.609 ± 0.010** | 0.349 ± 0.004 | 0.390 ± 0.006 | **0.683 ± 0.010** | 0.366 ± 0.011 | 0.391 ± 0.009 |

Most of this top-1 needs no order: the order-insensitive GCN-BERT matches the PocketSign reference on
WLASL100 (0.686 against 0.689). Under CE, reversal costs PocketSign 3.0 points on WLASL100 and 0.8 on
ASL-Citizen-100, against 17 for TGCN and 22 for BiGRU on WLASL100. The reverse negative lowers
PocketSign's reversed top-1 while forward top-1 rises, and makes TGCN and BiGRU more sensitive to
reversal as well. Without pairs, these tables cannot say whether the new answer is right.

[`experiments.md`](experiments.md) lists every run, its seeds and where its checkpoint is published.

# Results

The full Table 3 of the paper; how it was produced is in [protocol.md](protocol.md), and how to
regenerate it in [reproduce.md](../guide/reproduce.md).

ASL-Citizen, 2,731 glosses, official test split, seed 379 (Table 3 of the paper). `all` = 32,941 test
clips; `Rev` = the 467 clips of the 19 Exact pairs; `mate` = clips answered as the other member of the
pair. ↑/↓: the direction a model that reads time should move.

| Model | Forward all ↑ | Forward Rev ↑ | Reversed all ↓ | Reversed Rev ↓ | **Reversed mate ↑** | Shuffled all ↓ | Shuffled Rev ↓ | Shuffled mate ↓ |
|---|---|---|---|---|---|---|---|---|
| **PocketSign** (pose, transformer) | | | | | | | | |
| CE (reference) | 0.719 | 0.790 | 0.502 | 0.201 | 0.426 | 0.649 | 0.544 | 0.171 |
| + reverse negative | **0.730** | **0.794** | **0.342** | **0.060** | **0.505** | 0.587 | 0.471 | 0.182 |
| + shuffle negative | 0.722 | 0.779 | 0.427 | 0.090 | 0.488 | **0.148** | **0.158** | **0.064** |
| + reversal invariance | 0.711 | 0.756 | 0.588 | 0.328 | 0.334 | 0.663 | 0.563 | 0.146 |
| **TGCN** (pose, graph) | | | | | | | | |
| CE (reference) | **0.643** | **0.702** | 0.283 | 0.047 | 0.379 | 0.392 | 0.276 | 0.122 |
| + reverse negative | 0.640 | 0.698 | 0.222 | 0.019 | **0.390** | 0.327 | 0.188 | 0.094 |
| + shuffle negative | 0.560 | 0.565 | **0.207** | **0.017** | 0.285 | **0.179** | **0.107** | **0.045** |
| + reversal invariance | 0.642 | 0.664 | 0.342 | 0.086 | 0.358 | 0.426 | 0.298 | 0.111 |
| **GCN-BERT** (pose, graph) | | | | | | | | |
| CE (reference) | 0.496 | 0.475 | 0.496 | 0.475 | 0.088 | 0.496 | 0.475 | 0.088 |
| + reverse negative | 0.494 | 0.465 | 0.494 | 0.465 | 0.086 | 0.494 | 0.465 | 0.086 |
| + shuffle negative | **0.501** | **0.497** | 0.501 | 0.497 | 0.088 | 0.501 | 0.497 | 0.088 |
| + reversal invariance | 0.494 | 0.473 | 0.494 | 0.473 | 0.088 | 0.494 | 0.473 | 0.088 |
| **VideoMAE-B** (RGB) | | | | | | | | |
| CE (reference) | 0.669 | 0.698 | 0.384 | 0.152 | 0.231 | 0.392 | 0.302 | 0.071 |
| + reverse negative | **0.673** | **0.752** | **0.026** | **0.015** | 0.045 | 0.293 | 0.285 | 0.047 |
| + shuffle negative | 0.668 | 0.704 | 0.372 | 0.131 | **0.272** | **0.001** | **0.002** | **0.000** |
| + reversal invariance | 0.665 | 0.722 | 0.543 | 0.482 | 0.139 | 0.421 | 0.422 | 0.060 |
| **Published checkpoints** (no training here) | | | | | | | | |
| I3D, RGB | 0.631 | 0.670 | 0.286 | 0.094 | 0.257 | 0.134 | 0.058 | 0.011 |
| ST-GCN, MediaPipe pose | 0.594 | 0.595 | 0.169 | 0.021 | 0.304 | 0.104 | 0.032 | 0.026 |
| SignCLIP, MediaPipe pose | 0.456 | 0.390 | 0.456 | 0.390 | 0.113 | 0.455 | 0.398 | 0.116 |

- **Using order is not reading direction**: the CE recognizers that use frame order (PocketSign, TGCN,
  VideoMAE-B, I3D, ST-GCN) name the mate on 23-43% of reversed pair clips; GCN-BERT does not use frame
  order at all, and the test shows exactly that.
- **The reverse negative changes what PocketSign answers** (mate 43% → 51%, above the reference on 15
  of the 19 pairs) while its shuffle mate barely moves: the change is about direction, not disorder.
- **Detecting reversal is not reading it**: VideoMAE-B trained against its reverse changes its answer
  on almost every reversed clip, yet names the mate on 4% of them.
- **Top-1 cannot see it**: the 467 clips are 1.4% of the test split and the reference already answers
  369 of them forward, so reading direction could raise global top-1 by at most 0.3 points.
  A high top-1 is like a perfect score on an exam that never asks the question: it can neither
  certify nor refute that a recognizer reads time. The reversal test asks the question directly.

The 100-gloss vocabularies (WLASL100 and ASL-Citizen-100, three seeds each) and Chirality in Action
are in the paper's appendix. Seeds 500 and 42 at 2,731 glosses are extra runs, not reported in the
paper, released under `supplementary/` in the models repository;
[`experiments.md`](experiments.md) lists every run.

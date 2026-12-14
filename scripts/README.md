# scripts/

One file per job, one folder per stage. Every script answers `--help`; anything that writes has a
dry run or refuses to overwrite. Data paths come from `configs/` (`playbackward.config.asl_citizen()`,
resolved under `PIB_DATA_ROOT`); outputs go under `PIB_OUTPUT_ROOT` (see `.env.example`).

| folder | script | what it does | what it writes |
|---|---|---|---|
| `.` | `download_checkpoints.py` | the paper's checkpoints, run records and readouts from Hugging Face, sha256-verified (`--list`, `--table`, `--host`, `--arm`, `--seed`, `--kind readout`) | `$PIB_OUTPUT_ROOT/{runs_slr,runs_video,probe,...}` |
| `.` | `experiment_board.py` | expands `configs/matrix.yaml` into cells, prints their commands and status (`--summary`) | -- |
| `data/` | `extract_pose96.py` | videos -> 96-point RTMPose/RTMW whole-body HDF5, reproducing the pose released with WholeBodyPose (`pose` extra) | `$PIB_DATA_ROOT/pose96/*_96-{Train,Val,Test}.hdf5` |
| `data/` | `export_splits.py` | clip ids, glosses and label indices of the pose splits, as CSV | split CSVs and label maps |
| `data/` | `export_test_split.py` | the test split in the row order of every dump, with label, signer and pair membership | `data/splits/asl_citizen_test.csv` |
| `data/` | `build_pairs_final.py` | ASL-Citizen-Rev38 from the source sheets in `data/pairs/`; its counts are a contract | `configs/asl/pairs_certified.csv`, `pairs_dropped.csv` |
| `data/` | `extract_mediapipe_holistic.py` | MediaPipe Holistic pose of the test split, needed only to read the published ST-GCN | `$PIB_DATA_ROOT/cache/pose/mediapipe_holistic/test/*.npy` |
| `train/` | `train_slr.py` | the pose trainer (PocketSign = `signert`, TGCN = `pose_tgcn_v2`, GCN-BERT, SPOTER, SPOTER+PE, BiGRU; arms M0 / M4s / M25 / M26) | `runs_slr/{stem}_best.pth`, `{stem}.json` |
| `train/` | `train_video.py` | the VideoMAE-B trainer, on ASL-Citizen or `--manifest {ssv2,charades,epic}` for Chirality in Action | `runs_video/{stem}_best.pth`, `{stem}_report.json` |
| `eval/` | `probe_blindness.py` | the pose test read: `--split test --dump-logits` writes the five arrays | `runs_slr/{stem}_test_*.npy`, `--out` JSON |
| `eval/` | `dump_video_split.py` | the video test read (`--split Test`); `--split Val --manifest X` for CiA | `runs_video/{stem}_test_*.npy` |
| `eval/` | `eval_external_checkpoint.py` | the published I3D and ST-GCN read with the four orders | `runs_external/{stem}_test_*` |
| `eval/` | `dump_signclip.py` | the published SignCLIP read with the four orders (similarity to the 2,731 gloss prompts) | `runs_external/{stem}_test_*` |
| `eval/` | `check_host_dumps.py` | validates a model's five dumps and record against `data/splits/asl_citizen_test.csv` | -- |
| `eval/` | `eval_topk.py` | top-k, same-answer rate per order, direction specificity, two arms on the same clips | `--json` (`probe/topk_*.json`) |
| `eval/` | `eval_visual_pairs.py` | the mate and binary statistics and agreement on ASL-Citizen-Rev38 (symmetric-gloss rule A by default, `--symmetric`), block shuffle beside them; `--outcomes` per clip | `--json` (`probe/pairs_*.json`) |
| `eval/` | `probe_occlusion.py` | the border check (`docs/paper/protocol.md` § Checks): inner windows vs. borders, validation only by default | `probe/*.json` |
| `eval/` | `dump_examples.py` | per-clip answers for the paper's example figure, from the cached test logits | `examples.json` |

The test read is `docs/paper/protocol.md` § The test read; an external model follows
`docs/guide/evaluating_a_model.md`. The scripts that publish to Hugging Face (checkpoints, dataset) live
in [`../hf/`](../hf), with the Space and the model and dataset cards.

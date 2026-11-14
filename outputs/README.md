# outputs/

The default `PIB_OUTPUT_ROOT` (set it in `.env` to put outputs elsewhere). Nothing here is tracked
except this file.

| path | written by | content |
|---|---|---|
| `runs_slr/` | `scripts/train/train_slr.py`, `scripts/eval/probe_blindness.py` | pose checkpoints `{stem}_best.pth`, run records `{stem}.json`, test dumps `{stem}_test_*.npy` |
| `runs_video/` | `scripts/train/train_video.py`, `scripts/eval/dump_video_split.py` | VideoMAE-B checkpoints, `{stem}_report.json`, dumps |
| `runs_external/` | `scripts/eval/eval_external_checkpoint.py`, `scripts/eval/dump_signclip.py` | published checkpoints' dumps and `{stem}_test_record.json` |
| `probe/` | `eval_topk.py`, `eval_visual_pairs.py`, `probe_blindness.py` (`--json` / `--out`) | the reader JSONs the paper's tables are built from |
| `logs/` | launch commands of `configs/matrix.yaml` | training logs |

`python scripts/download_checkpoints.py` places the published checkpoints and readouts here with the
same names, so the evaluation scripts find them without any flag.

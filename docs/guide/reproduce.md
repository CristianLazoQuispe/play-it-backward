# Reproduce the paper

Install first ([installation.md](installation.md)). Every number of the paper comes from the
readouts published on Hugging Face, and every readout can be recomputed from a checkpoint.

**1. Get ASL-Citizen.** Download the official release from
[Microsoft Research](https://www.microsoft.com/en-us/research/project/asl-citizen/) (accept its terms)
and unzip it as `$PIB_DATA_ROOT/ASL_Citizen/{splits,videos}/`. The videos and poses are never
redistributed by this project.

**2. Get the 96-point pose** (pose hosts only). Every pose model reads the 2D whole-body pose
released with the authors' WholeBodyPose framework (Lazo-Quispe et al., ICMV 2025): RTMPose/RTMW
whole-body keypoints (rtmlib `Wholebody(mode='performance')`, `kpt_thr` 2.5) cut to 96 points.
`scripts/data/extract_pose96.py` reproduces it from the videos (99.93% agreement on the detected points
of a test clip); it needs `pip install -e '.[pose]'`, and a GPU with `onnxruntime-gpu` is strongly
recommended:

```bash
for S in train:Train val:Val test:Test; do
  python scripts/data/extract_pose96.py --device cuda \
      --video-dir $PIB_DATA_ROOT/ASL_Citizen/videos \
      --split-csv $PIB_DATA_ROOT/ASL_Citizen/splits/${S%%:*}.csv \
      --out $PIB_DATA_ROOT/pose96/ASLCitizen2731_96-${S##*:}.hdf5
done
```

**3. Download the checkpoints and readouts** from
[Hugging Face](https://huggingface.co/CristianLazoQuispe/play-it-backward-models) (`pip install -e '.[hf]'`),
sha256-verified, under `$PIB_OUTPUT_ROOT` with the names the evaluation scripts expect:

```bash
python scripts/download_checkpoints.py --list --all                         # what is there
python scripts/download_checkpoints.py --kind readout record vocab          # the tables' JSONs, no GPU needed
python scripts/download_checkpoints.py --host pocketsign --arm M0 M4s --seed 379 --dataset ASLCitizen2731
```

**4. Regenerate the tables, or re-evaluate a checkpoint.** The readouts (`$PIB_OUTPUT_ROOT/probe/`)
hold every number of the tables. To recompute them from a checkpoint, dump the four views of the
test split once and read them:

```bash
python scripts/eval/probe_blindness.py --split test --dump-logits --model signert \
    --arms M0,M4s --tag _rerun --seeds 379 --batch-size 32 --device cuda:0 \
    --out $PIB_OUTPUT_ROOT/probe/blindness_2731_test_signert_s379.json
python scripts/eval/eval_topk.py --split test --model signert --control M0 --treatment M4s \
    --seeds 379 --tag _rerun --json $PIB_OUTPUT_ROOT/probe/topk_signert_s379.json
python scripts/eval/eval_visual_pairs.py --split test --model signert --control M0 --treatment M4s \
    --seeds 379 --tag _rerun --stratum exact --json $PIB_OUTPUT_ROOT/probe/pairs_signert_s379.json
```

Expected for PocketSign seed 379: forward top-1 0.719 (M0) / 0.730 (M4s), reversed mate 0.426 / 0.505
on the 467 clips. Forward and reversed numbers reproduce exactly; shuffled numbers depend on the
read's batch size ([protocol.md](../paper/protocol.md)). The published I3D and ST-GCN are read with
`scripts/eval/eval_external_checkpoint.py`, SignCLIP with `scripts/eval/dump_signclip.py` (sources in
[`configs/assets.yaml`](../../configs/assets.yaml)).

**5. Retrain any cell.** [`configs/matrix.yaml`](../../configs/matrix.yaml) lists every trained cell
(host × arm × seed); the board prints the exact command of each:

```bash
python scripts/experiment_board.py --summary
python scripts/train/train_slr.py --arm M4s --seed 379 --model signert --dataset ASLCitizen2731 \
    --num-classes 2731 --epochs 200 --batch-size 64 --num-workers 16 --tag _rerun --device cuda:0
```

Add `--wandb` to log to Weights & Biases (`WANDB_API_KEY`, `ENTITY` in `.env`).

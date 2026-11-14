#!/usr/bin/env bash
# Train stgcn with the shared loop (scripts/train/train_slr.py): the four arms, the reversal and the
# recipe are the ones every host uses. Usage: hosts/stgcn/train.sh ARM SEED CORPUS GPU
#   ARM    M0 (CE) | M4s (+reverse) | M25 (+shuffle) | M26 (+reversal invariance)
#   CORPUS wlasl100 (screening, val only) | asl2731 (the paper's cells)
set -euo pipefail
ARM=${1:?ARM} SEED=${2:?SEED} CORPUS=${3:?CORPUS} GPU=${4:?GPU}
cd "$(dirname "$0")/../.."
PY=${PY:?set PY to the Python of the training venv}
case $CORPUS in
  wlasl100) DS=WLASL100;       NC=100;  TAG=_wlasl100 ;;
  asl2731)  DS=ASLCitizen2731; NC=2731; TAG=_rerun ;;
  *) echo "unknown corpus $CORPUS" >&2; exit 2 ;;
esac
exec "$PY" scripts/train/train_slr.py --arm "$ARM" --model stgcn --seed "$SEED" --dataset "$DS" \
  --num-classes "$NC" --epochs 200 --batch-size 64 --num-workers 16 --wandb \
  --tag "$TAG" --device "cuda:$GPU"

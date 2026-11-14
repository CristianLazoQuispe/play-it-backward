#!/usr/bin/env bash
# The test read of stgcn (docs/paper/protocol.md, The test read): the five arrays of
# playbackward.evaluation.dumps.dump_paths for each arm. Read the test split once per checkpoint.
# Usage: hosts/stgcn/infer.sh SEED GPU
set -euo pipefail
SEED=${1:?SEED} GPU=${2:?GPU}
cd "$(dirname "$0")/../.."
OUT=${PIB_OUTPUT_ROOT:-outputs}
PY=${PY:?set PY to the Python of the training venv}
exec "$PY" scripts/eval/probe_blindness.py --split test --dump-logits --model stgcn \
  --arms M0,M4s,M25,M26 --tag _rerun --seeds "$SEED" --device "cuda:$GPU" --num-workers 8 \
  --out "$OUT"/probe/blindness_2731_test_stgcn_s${SEED}.json

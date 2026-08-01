#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.." || exit 1

mkdir -p logs
PYTHON_BIN="${PYTHON:-python3}"

PYTHONUNBUFFERED=1 \
MPLBACKEND=Agg \
MPLCONFIGDIR=/tmp/coi_mpl_cache \
OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 \
PYTHONPATH=src "$PYTHON_BIN" scripts/run_noisy_sigma_sweep_budget.py \
  --run-prefix noisy_bias_sigma_exante_support50_runs01 \
  --output-dir data/results \
  --resume \
  --solver-timeout-minutes 30 \
  --datasets credit_approval adult prosper bar_pass_prediction \
  --models linear_svm torch_mlp \
  --biases 0.005 0.02 0.05 0.10 \
  --bias-mode absolute \
  --sigmas 0.005 0.02 0.05 0.10 \
  --k-runs 2 \
  --empirical-prior-samples 100 \
  --compressed-support 50 \
  --solver-restarts 3 \
  --quadrature-points 11 \
  --chunk-by-run

#!/usr/bin/env bash
set -u

cd "$(dirname "$0")/.." || exit 1

OUT_ROOT="data/results/noise/training_noise_noisy_support50_restarts3_chunks"
LOG_DIR="${OUT_ROOT}/logs"
mkdir -p "$LOG_DIR"

models=(linear_svm torch_mlp)
datasets=(credit_approval adult prosper bar_pass_prediction)
repetitions=(0 1 2 3 4 5 6 7 8 9)

completed=0
failed=0

for model in "${models[@]}"; do
  for dataset in "${datasets[@]}"; do
    for rep in "${repetitions[@]}"; do
      chunk="${model}_${dataset}_rep${rep}"
      out_dir="${OUT_ROOT}/${chunk}"
      raw_file="${out_dir}/training_noise_noisy_raw.csv"
      log_file="${LOG_DIR}/${chunk}.log"

      if [[ -s "$raw_file" ]]; then
        echo "SKIP ${chunk}"
        completed=$((completed + 1))
        continue
      fi

      echo "RUN ${chunk}"
      OMP_NUM_THREADS=1 \
      OPENBLAS_NUM_THREADS=1 \
      MKL_NUM_THREADS=1 \
      VECLIB_MAXIMUM_THREADS=1 \
      NUMEXPR_NUM_THREADS=1 \
      PYTHONPATH=src python3 scripts/run_training_noise_noisy.py \
        --models "$model" \
        --datasets "$dataset" \
        --support-size 50 \
        --compressed-support 50 \
        --repetitions "$rep" \
        --solver-restarts 3 \
        --quadrature-points 11 \
        --solver-timeout-minutes 30 \
        --output-dir "$out_dir" \
        >"$log_file" 2>&1

      status=$?
      if [[ $status -eq 0 && -s "$raw_file" ]]; then
        echo "DONE ${chunk}"
        completed=$((completed + 1))
      else
        echo "FAILED ${chunk} status=${status} log=${log_file}"
        failed=$((failed + 1))
      fi
    done
  done
done

echo "COMPLETE chunks=${completed} failed=${failed}"
exit 0

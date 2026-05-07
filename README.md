# Learning-w-COI

Benchmark code for learning with conflicts of interest (COI). The experiments
study strategic learning between a learner and a user 

## Paper Setting

Each private dataset \(D\) induces a learner-optimal hypothesis
\(\mathbf w_\ell^*(D)\). A prior over datasets therefore induces a prior over
model parameters. This repository implements empirical versions of that prior
and evaluates equilibrium strategy algorithms for real-world datasets.


## Algorithms

The code supports two main empirical-prior algorithms.

- **Noiseless algorithm.** 
- **Noisy algorithm.** 

For the empirical prior, the code trains the realized model on the true training
split, then builds a bank of additional model parameters by retraining the same
learner on stratified bootstrap resamples of that training split. 

## Repository Layout

- `src/learning_w_coi/`: reusable package code for datasets, models, priors,
  solvers, and benchmarks.
- `scripts/run_benchmark.py`: noiseless benchmark runner.
- `scripts/run_noise_benchmark.py`: noisy benchmark runner.
- `scripts/run_noisy_sigma_sweep_budget.py`: wrapper for chunked noisy noise
  sweeps with per-solver time budgets.
- `scripts/analyze_noisy_sigma_sweep.py`: noisy sweep analysis and paper plots.
- `scripts/plot_bias_sweep_paper.py`: noiseless bias sweep paper plots.
- `scripts/check_finite_empirical_best_response.py`: full-vector
  \(\varepsilon_{\mathrm{IC}}\) verification for empirical finite priors.
- `notebooks/`: exploratory analysis notebooks.
- `data/prior_banks/`: cached empirical prior banks.
- `data/results/standard/`: noiseless benchmark outputs.
- `data/noise_results/noise/`: noisy benchmark outputs.

## Datasets and Models

The main experiments use four classification datasets:

- `credit_approval`: UCI credit approval, binary label.
- `adult`: UCI Adult/Census income, binary label.
- `bar_pass_prediction`: local school/bar admission dataset using `pass_bar`.
- `prosper`: local Prosper loan dataset using `ProsperScore`.

The local datasets are expected at:

- `data/raw/bar_pass_prediction.csv`
- `data/raw/prosperLoanData.csv`

The evaluated learner classes are:

- `linear_svm`: scikit-learn `LinearSVC`.
- `torch_mlp`: a small PyTorch MLP baseline.


## Setup

Install the package in editable mode:

```bash
python3 -m pip install -e .
```

For development and tests:

```bash
python3 -m pip install -e ".[dev]"
python3 -m pytest
```

## Quick Smoke Test

Run one small noiseless empirical-prior experiment:

```bash
python3 scripts/run_benchmark.py \
  --run-id smoke_noiseless \
  --datasets credit_approval \
  --models linear_svm \
  --priors real_world_prior \
  --no-pca \
  --k-runs 1 \
  --bias-mode absolute \
  --bias-scale 0.05 \
  --empirical-prior-samples 20 \
  --empirical-support-sizes 10 \
  --output-formats csv
```

Run one small noisy empirical-prior experiment:

```bash
python3 scripts/run_noise_benchmark.py \
  --run-id smoke_noisy \
  --datasets credit_approval \
  --model linear_svm \
  --k-runs 1 \
  --prior-types empirical \
  --bias-mode absolute \
  --bias-scale 0.05 \
  --empirical-prior-samples 20 \
  --compressed-supports 10 \
  --noise-sigmas 0.05 \
  --solver-restarts 1 \
  --quadrature-points 11 \
  --output-formats csv
```



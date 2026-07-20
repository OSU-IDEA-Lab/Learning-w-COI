# Learning-w-COI

Financial, social, and political factors often prevent the interests of the owners of
ML systems and services and their users from being perfectly aligned. ML systems
often produce biased information that can influence users to make decisions that
are not in their best interest. Current solution approaches require ML systems to
implement protocols to mitigate their biases. However, ML system owners usually
do not have any incentive to implement these protocols and often argue that it
limits their freedom of expression or business. We believe that a successful solution
to this problem must recognize the conflict of interest between the ML systems
and their users, and use this information to protect users against information
that adversely influences their decisions while allowing users to safely benefit
from these systems. To this end, we propose a game-theoretic framework that
models the interaction between ML systems and users with conflicts of interest.
We present scalable algorithms with theoretical guarantees that maximize the
amount of desired information and actions and minimize the amount of biased and
manipulative actions in interaction with ML systems.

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
- `scripts/run_training_randomness_noiseless.py`: robustness check that fixes
  the empirical prior and train/test split, then varies the learner seed.
- `scripts/run_inverse_forward_pipeline.py`: synthetic inverse-to-forward
  experiment for active conflict estimation on an affine-line prior.
- `scripts/run_empirical_inverse_forward_exact.py`: empirical inverse-to-forward
  benchmark using small bootstrap prior supports and exact finite-prior
  equilibrium search.
- `scripts/check_finite_empirical_best_response.py`: full-vector
  \(\varepsilon_{\mathrm{IC}}\) verification for empirical finite priors.
- `notebooks/`: exploratory analysis notebooks.
- `data/prior_banks/`: cached empirical prior banks.
- `data/results/noiseless/`: paper noiseless benchmark outputs.
- `data/results/noise/`: paper noisy benchmark outputs.
- `data/results/noiseless/training_randomness/`: paper robustness result for
  learner training randomness.
- `data/results/inverse_forward/affine_uniform/`: synthetic inverse-to-forward
  results and plot.
- `data/results/inverse_forward/empirical_exact/`: empirical exact
  inverse-to-forward pilot results and plots.
- `data/test-results/`: older exploratory and smoke-test outputs.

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
  --output-dir data/test-results \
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
  --output-dir data/test-results \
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

## Paper Robustness Check

The learner-training-randomness result in
`data/results/noiseless/training_randomness/` is generated by holding the
train/test split, bias vector, and empirical prior bank fixed, then retraining
the learner with 10 random seeds:

```bash
python3 scripts/run_training_randomness_noiseless.py \
  --model linear_svm \
  --datasets credit_approval adult prosper bar_pass_prediction \
  --repeats 10

python3 scripts/run_training_randomness_noiseless.py \
  --model torch_mlp \
  --datasets credit_approval adult prosper bar_pass_prediction \
  --repeats 10
```

The synthetic inverse-to-forward benchmark estimates the hidden scalar conflict
from active queries, constructs the forward strategy using the estimate, and
measures the resulting incentive-compatibility violation:

```bash
python3 scripts/run_inverse_forward_pipeline.py
```

The empirical exact inverse-to-forward pilot uses small supports from the
bootstrap prior banks, chooses bias magnitudes relative to the projected
interquantile spread, and uses exhaustive finite-support equilibrium search in
the forward/oracle steps:

```bash
python3 scripts/run_empirical_inverse_forward_exact.py
```

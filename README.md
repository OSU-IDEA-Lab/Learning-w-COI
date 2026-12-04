<img width="980" height="150" alt="image" src="https://github.com/user-attachments/assets/a1d86135-1837-4900-a2d7-e84782769693" />

# Learning with Conflicts of Interest

**Accepted at AAAI-27** · [arXiv](https://arxiv.org/abs/2605.15504) · [arXiv PDF](https://arxiv.org/pdf/2605.15504)

Nischal Aryal, Arash Termehchy, Ali Vakilian, and Marianne Winslett

Financial, social, and political factors often prevent the interests of the owners of ML systems and their users from
being perfectly aligned. These systems often produce biased
information that can influence users to make decisions that
are not in their best interest, and vice versa. Current solution approaches require ML systems to implement protocols
to mitigate their biases, or attempt to compel users to report
data honestly. However, system owners and users usually have
little incentive to implement these protocols. We believe that
a successful solution to this problem must recognize the conflict of interest between the systems and their users, and use
this information to protect both systems and users against information that adversely influences their decisions. Toward
this end, we propose a game-theoretic framework that models
the interaction between supervised learning systems and users
with conflicts of interest. We present scalable algorithms with
theoretical guarantees that maximize the amount of desired information and actions and minimize biased and manipulative
actions in interaction with supervised learning systems.

<p align="center">
  <img src="docs/assets/learning-with-conflicts-of-interest-overview.png" alt="Examples of conflicts of interest in personalized language models, recommendation systems, and risk prediction" width="100%">
</p>


## Repository contents

- `src/learning_w_coi/`: datasets, models, priors, optimization routines, and experiment infrastructure.
- `scripts/run_benchmark.py`: data-independent learning-error experiments.
- `scripts/run_noise_benchmark.py`: data-dependent learning-error experiments.
- `scripts/start_noisy_bias_sigma_exante_support50_runs01.sh`: data-dependent bias/noise sweep.
- `scripts/run_noisy_solver_restart_ablation.py`: numerical-solver restart ablation.
- `scripts/run_synthetic_noiseless_dp_scaling.py`: synthetic support-scaling experiment.
- `scripts/run_empirical_inverse_forward_exact.py`: exact inverse-conflict benchmark.
- `scripts/run_inverse_query_breakdown.py`: inverse query-budget analysis.
- `scripts/run_inverse_random_query_baseline.py`: randomized inverse baseline.
- `src/learning_w_coi/priors/ic_repair.py`: factorization-free Batch-Merging and Reassign-then-Merge algorithms.
- `scripts/run_ic_repair_conflict_sweep.py`: conflict-scaled IC-repair experiments.
- `scripts/run_support10_conflict_sweep.py`: support-10 comparison with the exhaustive user-optimal equilibrium.
- `scripts/run_support15_greedy_benchmark.py`: support-15 Reassign-then-Merge benchmark.
- `tests/`: unit and integration tests for the packaged code.

This is a code-only reproducibility release. Raw datasets, cached prior banks, and generated results are not committed. Experiment outputs are written under `data/results/`, `data/test-results/`, and `data/prior_banks/`, which are ignored by Git.

## Factorization-free IC repair

The `dev-non-factorized-algorithm` branch adds two algorithms for finite empirical priors that do not assume independence between the conflict projection and the remaining model components:

- **Batch-Merging IC Repair** begins with full revelation and repeatedly merges cells connected by profitable deviations.
- **Reassign-then-Merge** first applies best-response reassignments and uses batch merging as a fallback. The returned partition is explicitly checked for empirical incentive compatibility.

The support-10 experiments compare Reassign-then-Merge with exhaustive enumeration of all deterministic partitions. The support-15 benchmark reports the scalable algorithm separately because exhaustive enumeration is computationally prohibitive.

```bash
python3 scripts/run_ic_repair_conflict_sweep.py
python3 scripts/run_transferred_factorized_ic_repair.py
python3 scripts/run_support10_optimal_greedy.py
python3 scripts/run_support10_conflict_sweep.py
python3 scripts/run_support15_greedy_benchmark.py
```

## Installation

Python 3.11 or newer is required.

```bash
git clone https://github.com/OSU-IDEA-Lab/Learning-w-COI.git
cd Learning-w-COI
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e ".[dev]"
python3 -m pytest
```

## Data

The experiments use four classification datasets and two learner classes:

| Dataset key | Dataset | Access |
|---|---|---|
| `credit_approval` | UCI Credit Approval | Downloaded automatically |
| `adult` | UCI Adult/Census Income | Downloaded automatically |
| `bar_pass_prediction` | School/bar admission | Place `bar_pass_prediction.csv` in `data/raw/` |
| `prosper` | Prosper Loan | Place `prosperLoanData.csv` in `data/raw/` |

The learner keys are `linear_svm` for scikit-learn's linear SVM and `torch_mlp` for the PyTorch MLP.

## Quick verification

Run a small data-independent empirical-prior experiment:

```bash
python3 scripts/run_benchmark.py \
  --run-id smoke_data_independent \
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

Run a small data-dependent empirical-prior experiment:

```bash
python3 scripts/run_noise_benchmark.py \
  --run-id smoke_data_dependent \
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

## Reproducing the paper experiments

The main data-independent experiment is:

```bash
python3 scripts/run_benchmark.py \
  --run-id data_independent_support50 \
  --output-dir data/results \
  --datasets credit_approval adult bar_pass_prediction prosper \
  --models linear_svm torch_mlp \
  --priors real_world_prior \
  --no-pca \
  --k-runs 3 \
  --bias-mode absolute \
  --bias-scale 0.05 \
  --empirical-prior-samples 100 \
  --empirical-support-sizes 50 \
  --output-formats csv
```

Additional experiment entry points are:

```bash
bash scripts/start_noisy_bias_sigma_exante_support50_runs01.sh
python3 scripts/run_synthetic_noiseless_dp_scaling.py
python3 scripts/run_noisy_solver_restart_ablation.py
python3 scripts/run_empirical_inverse_forward_exact.py
python3 scripts/run_inverse_query_breakdown.py
python3 scripts/run_inverse_random_query_baseline.py
```

## Citation

If this work is useful in your research, please cite the arXiv version:

```bibtex
@article{aryal2026learning,
  title   = {Learning with Conflicts of Interest},
  author  = {Aryal, Nischal and Termehchy, Arash and Vakilian, Ali and Winslett, Marianne},
  journal = {arXiv preprint arXiv:2605.15504},
  year    = {2026},
  doi     = {10.48550/arXiv.2605.15504},
  url     = {https://arxiv.org/abs/2605.15504}
}
```

## Paper links

- [Accepted paper](https://research.engr.oregonstate.edu/idea/sites/research.engr.oregonstate.edu.idea/files/aaai27_coi_ml.pdf)
- [arXiv abstract](https://arxiv.org/abs/2605.15504)
- [arXiv PDF](https://arxiv.org/pdf/2605.15504)

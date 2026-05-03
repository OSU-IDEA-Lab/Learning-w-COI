# Learning-w-COI

Reusable benchmark framework for uniform, truncated-Gaussian, and empirical finite COI priors.

## What is here

- `src/learning_w_coi/` contains the reusable data loaders, priors, and benchmark code.
- `scripts/run_benchmark.py` runs the default dataset/model/prior benchmark suite.
- `src/*.ipynb` are lightweight demo notebooks that import the package code.

## Default benchmark

- Datasets: `credit_approval`, `adult`, `prosper`, `bar_pass_prediction`
- Models: `linear_svm`, `sklearn_mlp` (`torch_mlp` is also available as a custom PyTorch baseline)
- Priors: `uniform`, `truncated_gaussian`, `real_world_prior`

## Quick start

```bash
python3 scripts/run_benchmark.py --k-runs 1 --pca-dims 2 4
```

Results are written under `data/results/<dataset>/<model>/`, while downloaded UCI files are cached under `data/raw/`.
The Prosper built-in expects `data/raw/prosperLoanData.csv` and uses `ProsperScore` as the multiclass label.
The bar-pass built-in expects `data/raw/bar_pass_prediction.csv` and uses `pass_bar` as the binary label.
For example, one empirical finite-prior run can be launched with:

```bash
python3 scripts/run_benchmark.py --datasets prosper --models linear_svm --priors real_world_prior --pca-dims 2 --k-runs 1 --empirical-prior-samples 50 --output-formats csv
```

# Learning-w-COI

Reusable benchmark framework for uniform and truncated-Gaussian COI priors.

## What is here

- `src/learning_w_coi/` contains the reusable data loaders, priors, and benchmark code.
- `scripts/run_benchmark.py` runs the default dataset/model/prior benchmark suite.
- `src/*.ipynb` are lightweight demo notebooks that import the package code.

## Default benchmark

- Datasets: `credit_approval`, `adult`, `breast_cancer`, `wine`
- Models: `linear_svm`, `torch_mlp`
- Priors: `uniform`, `truncated_gaussian`

## Quick start

```bash
python3 scripts/run_benchmark.py --k-runs 1 --pca-dims 2 4
```

Results are written under `data/results/`, while downloaded UCI files are cached under `data/raw/`.

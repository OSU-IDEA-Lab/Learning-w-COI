#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from learning_w_coi.data import DatasetSpec
from learning_w_coi.experiments.benchmark import ExperimentConfig, run_benchmark, write_benchmark_outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Learning-w-COI benchmarks.")
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=["credit_approval", "adult", "breast_cancer", "wine"],
        help="Built-in dataset names to benchmark.",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=["linear_svm", "torch_mlp"],
        help="Model families to evaluate.",
    )
    parser.add_argument(
        "--priors",
        nargs="*",
        default=["uniform", "truncated_gaussian"],
        help="Prior families to evaluate.",
    )
    parser.add_argument("--pca-dims", nargs="*", type=int, default=None, help="Explicit PCA dims.")
    parser.add_argument("--k-runs", type=int, default=5, help="Number of random train/test splits.")
    parser.add_argument("--cache-dir", default="data/raw", help="Directory for cached datasets.")
    parser.add_argument("--output-dir", default="data/results", help="Directory for benchmark outputs.")
    parser.add_argument("--local-path", default=None, help="Optional local CSV/TSV/parquet dataset.")
    parser.add_argument("--local-name", default="local_dataset", help="Name for the local dataset.")
    parser.add_argument("--local-target", default=None, help="Target column for the local dataset.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_specs: list[str | DatasetSpec] = list(args.datasets)
    if args.local_path:
        dataset_specs.append(
            DatasetSpec(
                name=args.local_name,
                path=args.local_path,
                target=args.local_target,
                task="classification",
            )
        )

    config = ExperimentConfig(
        datasets=tuple(dataset_specs),
        models=tuple(args.models),
        priors=tuple(args.priors),
        pca_dims=tuple(args.pca_dims) if args.pca_dims else None,
        k_runs=args.k_runs,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
    )

    raw_results, summary_results = run_benchmark(config)
    written = write_benchmark_outputs(raw_results, summary_results, config=config)

    print("Raw results:", len(raw_results))
    print("Summary rows:", len(summary_results))
    for path in written["data_files"]:
        print(f"Wrote data file: {path}")
    for path in written["plot_files"]:
        print(f"Wrote plot: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

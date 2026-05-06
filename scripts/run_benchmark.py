#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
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
        default=["credit_approval", "adult", "prosper", "bar_pass_prediction"],
        help="Built-in dataset names to benchmark.",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=["linear_svm", "sklearn_mlp"],
        help="Model families to evaluate.",
    )
    parser.add_argument(
        "--priors",
        nargs="*",
        default=["uniform", "truncated_gaussian"],
        help="Prior families to evaluate.",
    )
    parser.add_argument("--pca-dims", nargs="*", type=int, default=None, help="Explicit PCA dims.")
    parser.add_argument("--no-pca", action="store_true", help="Use the full preprocessed feature representation.")
    parser.add_argument("--k-runs", type=int, default=5, help="Number of random train/test splits.")
    parser.add_argument("--seed", type=int, default=123, help="Base random seed for train/test splits and bootstrap banks.")
    parser.add_argument("--cache-dir", default="data/raw", help="Directory for cached datasets.")
    parser.add_argument("--output-dir", default="data/results", help="Directory for benchmark outputs.")
    parser.add_argument("--run-id", default=None, help="Optional run directory name under output-dir/standard/.")
    parser.add_argument("--prior-bank-dir", default="data/prior_banks", help="Directory for reusable empirical prior banks.")
    parser.add_argument("--no-reuse-prior-banks", action="store_true", help="Disable loading existing empirical prior banks.")
    parser.add_argument("--no-save-prior-banks", action="store_true", help="Disable saving empirical prior banks.")
    parser.add_argument("--output-formats", nargs="*", default=["csv", "parquet"], help="Data formats to write.")
    parser.add_argument("--plot-formats", nargs="*", default=["png"], help="Plot formats to write.")
    parser.add_argument("--bias-scale", type=float, default=0.05, help="Bias magnitude used by the sender utility.")
    parser.add_argument(
        "--bias-mode",
        choices=["relative_to_weight", "absolute"],
        default="relative_to_weight",
        help="Interpret bias-scale as relative to ||w|| or as an absolute norm.",
    )
    parser.add_argument("--empirical-prior-samples", type=int, default=25, help="Bootstrap weight-bank size for empirical finite priors.")
    parser.add_argument(
        "--empirical-support-sizes",
        nargs="*",
        type=int,
        default=None,
        help="Optional support-size sweep for empirical finite priors. Reuses one empirical prior bank.",
    )
    parser.add_argument("--quiet", action="store_true", help="Disable progress logging.")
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
        use_pca=not args.no_pca,
        k_runs=args.k_runs,
        seed=args.seed,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        run_id=args.run_id,
        prior_bank_dir=args.prior_bank_dir,
        reuse_prior_banks=not args.no_reuse_prior_banks,
        save_prior_banks=not args.no_save_prior_banks,
        bias_scale=args.bias_scale,
        bias_mode=args.bias_mode,
        output_formats=tuple(args.output_formats),
        plot_formats=tuple(args.plot_formats),
        empirical_prior_samples=args.empirical_prior_samples,
        empirical_support_sizes=tuple(args.empirical_support_sizes) if args.empirical_support_sizes else None,
        show_progress=not args.quiet,
    )

    if config.show_progress:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    raw_results, summary_results = run_benchmark(config)
    written = write_benchmark_outputs(raw_results, summary_results, config=config)

    print("Raw results:", len(raw_results))
    print("Summary rows:", len(summary_results))
    print(f"Run directory: {written['run_dir']}")
    print(f"Config file: {written['config_file']}")
    print(f"Manifest file: {written['manifest_file']}")
    for path in written["data_files"]:
        print(f"Wrote data file: {path}")
    for path in written["prior_bank_files"]:
        print(f"Prior bank: {path}")
    for path in written["plot_files"]:
        print(f"Wrote plot: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

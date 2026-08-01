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
from learning_w_coi.experiments.noise_benchmark import (
    NoiseBenchmarkConfig,
    run_noise_benchmark,
    write_noise_benchmark_outputs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run noisy COI benchmarks without PCA.")
    parser.add_argument("--datasets", nargs="*", default=["credit_approval", "adult", "prosper", "bar_pass_prediction"])
    parser.add_argument("--model", default="linear_svm", choices=["linear_svm", "sklearn_mlp", "torch_mlp"])
    parser.add_argument("--k-runs", type=int, default=3)
    parser.add_argument("--run-index-offset", type=int, default=0, help="Index offset for saved run labels and random seeds.")
    parser.add_argument("--seed", type=int, default=123, help="Base random seed for train/test splits and bootstrap banks.")
    parser.add_argument("--cache-dir", default="data/raw")
    parser.add_argument("--output-dir", default="data/noise_results")
    parser.add_argument("--run-id", default=None, help="Optional run directory name under output-dir/noise/.")
    parser.add_argument("--prior-bank-dir", default="data/prior_banks", help="Directory for reusable empirical prior banks.")
    parser.add_argument("--no-reuse-prior-banks", action="store_true", help="Disable loading existing empirical prior banks.")
    parser.add_argument("--no-save-prior-banks", action="store_true", help="Disable saving empirical prior banks.")
    parser.add_argument("--bias-scale", type=float, default=0.05, help="Bias magnitude used by the sender utility.")
    parser.add_argument(
        "--bias-mode",
        choices=["relative_to_weight", "absolute"],
        default="relative_to_weight",
        help="Interpret bias-scale as relative to ||w|| or as an absolute norm.",
    )
    parser.add_argument(
        "--prior-types",
        nargs="*",
        default=["empirical"],
        choices=["empirical", "finite_uniform", "finite_gaussian", "continuous_uniform", "continuous_gaussian"],
        help="Scalar priors for the noisy solver. Continuous priors are discretized to compressed support points.",
    )
    parser.add_argument("--empirical-prior-samples", type=int, default=25)
    parser.add_argument("--compressed-support", type=int, default=10)
    parser.add_argument(
        "--compressed-supports",
        nargs="*",
        type=int,
        default=None,
        help="Optional support-size sweep. Reuses each empirical prior bank across all listed sizes.",
    )
    parser.add_argument("--noise-sigmas", nargs="*", type=float, default=[0.02, 0.05, 0.1, 0.2])
    parser.add_argument("--solver-restarts", type=int, default=10)
    parser.add_argument(
        "--restart-until-timeout",
        action="store_true",
        help=(
            "After one deterministic pass over all endpoint patterns, keep running "
            "additional random restart passes until --solver-timeout-minutes is reached."
        ),
    )
    parser.add_argument("--solver-feasibility-tol", type=float, default=1e-4)
    parser.add_argument("--solver-timeout-minutes", type=float, default=None, help="Optional wall-clock cap for each noisy solver call.")
    parser.add_argument("--quadrature-points", type=int, default=41)
    parser.add_argument("--output-formats", nargs="*", default=["csv"])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--local-path", default=None)
    parser.add_argument("--local-name", default="local_dataset")
    parser.add_argument("--local-target", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    datasets: list[str | DatasetSpec] = list(args.datasets)
    if args.local_path:
        datasets.append(
            DatasetSpec(
                name=args.local_name,
                path=args.local_path,
                target=args.local_target,
                task="classification",
            )
        )

    config = NoiseBenchmarkConfig(
        datasets=tuple(datasets),
        model=args.model,
        k_runs=args.k_runs,
        run_index_offset=args.run_index_offset,
        seed=args.seed,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        run_id=args.run_id,
        prior_bank_dir=args.prior_bank_dir,
        reuse_prior_banks=not args.no_reuse_prior_banks,
        save_prior_banks=not args.no_save_prior_banks,
        bias_scale=args.bias_scale,
        bias_mode=args.bias_mode,
        noise_prior_types=tuple(args.prior_types),
        empirical_prior_samples=args.empirical_prior_samples,
        compressed_support=args.compressed_support,
        compressed_supports=tuple(args.compressed_supports) if args.compressed_supports else None,
        noise_sigmas=tuple(args.noise_sigmas),
        solver_restarts=args.solver_restarts,
        restart_until_timeout=bool(args.restart_until_timeout),
        solver_feasibility_tol=args.solver_feasibility_tol,
        solver_timeout_seconds=None if args.solver_timeout_minutes is None else 60.0 * args.solver_timeout_minutes,
        quadrature_points=args.quadrature_points,
        output_formats=tuple(args.output_formats),
        show_progress=not args.quiet,
    )
    if config.show_progress:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    raw, summary = run_noise_benchmark(config)
    written = write_noise_benchmark_outputs(raw, summary, config=config)
    print("Raw rows:", len(raw))
    print("Summary rows:", len(summary))
    print(f"Run directory: {written['run_dir']}")
    print(f"Config file: {written['config_file']}")
    print(f"Manifest file: {written['manifest_file']}")
    for path in written["data_files"]:
        print(f"Wrote data file: {path}")
    for path in written["plot_files"]:
        print(f"Wrote plot: {path}")
    for path in written["prior_bank_files"]:
        print(f"Prior bank: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from learning_w_coi.priors import factorized_finite_report  # noqa: E402
from learning_w_coi.priors.finite import (  # noqa: E402
    aggregate_support,
    empirical_s_prior_from_weight_bank,
    solve_finite_scalar_prior_dp,
)


DATASET_ORDER = ("credit_approval", "adult", "prosper", "bar_pass_prediction")
MODEL_ORDER = ("linear_svm", "torch_mlp")
BIAS_SCALES = (0.005, 0.02, 0.05, 0.10)
DATASET_LABELS = {
    "credit_approval": "Credit Approval",
    "adult": "Census",
    "bar_pass_prediction": "School Admission",
    "prosper": "Prosper Loan",
}
MODEL_LABELS = {"linear_svm": "Linear SVM", "torch_mlp": "MLP"}


def _sample_random_bias(rng: np.random.Generator, dim: int, bias_norm: float) -> np.ndarray:
    vector = rng.normal(size=dim)
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        vector[0] = 1.0
        norm = 1.0
    return bias_norm * vector / norm


def _load_bank_paths(main_raw_path: Path) -> dict[tuple[str, str, int], Path]:
    raw = pd.read_csv(main_raw_path)
    paths = raw[["dataset", "model", "run", "prior_bank_path"]].dropna().drop_duplicates()
    paths = paths[paths["prior_bank_path"].astype(str).str.len() > 0]
    return {
        (str(row.dataset), str(row.model), int(row.run)): Path(str(row.prior_bank_path))
        for row in paths.itertuples(index=False)
    }


def _time_call(fn, *, repeats: int) -> tuple[float, float, float]:
    values: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        values.append(time.perf_counter() - start)
    arr = np.asarray(values, dtype=float)
    return float(np.min(arr)), float(np.median(arr)), float(np.mean(arr))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Algorithm-only timing sweep for the noiseless finite-prior DP.")
    parser.add_argument(
        "--main-raw",
        default="data/results/noiseless/analysis_bias_sweep_abs_support50/bias_sweep_abs_support50_raw_combined.csv",
        help="Main support-50 raw CSV used to locate standard prior banks.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/results/noiseless/analysis_bias_sweep_abs_support50/dp_support_scaling",
        help="Directory for timing outputs.",
    )
    parser.add_argument("--supports", nargs="*", type=int, default=list(range(5, 101, 5)))
    parser.add_argument("--repeats", type=int, default=5, help="Repeated timings per configuration.")
    parser.add_argument("--plot", action="store_true", help="Write log-log scaling plots.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    bank_paths = _load_bank_paths(Path(args.main_raw))
    rows: list[dict[str, object]] = []

    for bias_scale in BIAS_SCALES:
        rng = np.random.default_rng(123)
        for dataset in DATASET_ORDER:
            for model in MODEL_ORDER:
                for run in range(3):
                    bank_path = bank_paths[(dataset, model, run)]
                    payload = np.load(bank_path, allow_pickle=False)
                    full_bank = np.asarray(payload["weights"], dtype=float)
                    metadata = json.loads(str(payload["metadata"])) if "metadata" in payload.files else {}
                    max_support = int(full_bank.shape[0])
                    b = _sample_random_bias(rng, full_bank.shape[1], bias_scale)
                    print(f"{dataset}/{model}/run={run}/b={bias_scale}", flush=True)

                    for support_size in args.supports:
                        if support_size > max_support:
                            continue
                        bank = full_bank[:support_size]
                        s_values_raw, probs_raw, _, beta = empirical_s_prior_from_weight_bank(bank, b)
                        s_values, probs = aggregate_support(s_values_raw, probs_raw, decimals=12)

                        dp_holder: dict[str, object] = {}

                        def run_dp() -> None:
                            dp_holder["partition"] = solve_finite_scalar_prior_dp(
                                s_values,
                                probs,
                                beta=beta,
                                tol=1e-10,
                                decimals=12,
                            )

                        def run_report() -> None:
                            dp_holder["report"] = factorized_finite_report(
                                bank[0],
                                b,
                                bank,
                                tol=1e-10,
                                decimals=12,
                            )

                        dp_min, dp_median, dp_mean = _time_call(run_dp, repeats=args.repeats)
                        report_min, report_median, report_mean = _time_call(run_report, repeats=args.repeats)
                        report = dp_holder.get("report")
                        rows.append(
                            {
                                "dataset": dataset,
                                "dataset_label": DATASET_LABELS[dataset],
                                "model": model,
                                "model_label": MODEL_LABELS[model],
                                "run": run,
                                "bias_scale": bias_scale,
                                "requested_support": int(support_size),
                                "finite_support": int(len(s_values)),
                                "param_dim": int(bank.shape[1]),
                                "n_intervals": int(getattr(report, "n_intervals", 0)),
                                "time_dp_min_s": dp_min,
                                "time_dp_median_s": dp_median,
                                "time_dp_mean_s": dp_mean,
                                "time_report_min_s": report_min,
                                "time_report_median_s": report_median,
                                "time_report_mean_s": report_mean,
                                "prior_bank_path": str(bank_path),
                            }
                        )

    raw = pd.DataFrame(rows)
    raw_path = output_dir / "dp_support_scaling_raw.csv"
    summary_path = output_dir / "dp_support_scaling_summary.csv"
    raw.to_csv(raw_path, index=False)

    summary = (
        raw.groupby(["requested_support"])
        .agg(
            trials=("time_dp_median_s", "count"),
            finite_support_mean=("finite_support", "mean"),
            intervals_mean=("n_intervals", "mean"),
            time_dp_median_mean_s=("time_dp_median_s", "mean"),
            time_dp_median_std_s=("time_dp_median_s", "std"),
            time_report_median_mean_s=("time_report_median_s", "mean"),
            time_report_median_std_s=("time_report_median_s", "std"),
        )
        .reset_index()
    )
    summary.to_csv(summary_path, index=False)

    model_dataset_summary = (
        raw.groupby(["model", "model_label", "dataset", "dataset_label", "requested_support"])
        .agg(
            trials=("time_dp_median_s", "count"),
            time_dp_median_mean_s=("time_dp_median_s", "mean"),
            time_report_median_mean_s=("time_report_median_s", "mean"),
        )
        .reset_index()
    )
    model_dataset_path = output_dir / "dp_support_scaling_by_dataset_model.csv"
    model_dataset_summary.to_csv(model_dataset_path, index=False)

    if args.plot:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        x = summary["requested_support"].to_numpy(dtype=float)
        y = summary["time_dp_median_mean_s"].to_numpy(dtype=float)
        ax.plot(x, y, marker="o", linewidth=2.2, label="Measured DP")
        ref = y[0] * (x / x[0]) ** 2
        ax.plot(x, ref, linestyle="--", linewidth=1.8, color="0.35", label=r"$O(n^2)$ reference")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Support Size", fontweight="bold")
        ax.set_ylabel("Algorithm Time (s)", fontweight="bold")
        ax.tick_params(axis="both", labelsize=10)
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_fontweight("bold")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(output_dir / "dp_support_scaling_loglog.pdf")
        fig.savefig(output_dir / "dp_support_scaling_loglog.png", dpi=300)
        plt.close(fig)

    print("\nSummary:")
    printable = summary.copy()
    for col in ["time_dp_median_mean_s", "time_dp_median_std_s", "time_report_median_mean_s"]:
        printable[col] = printable[col].map(lambda value: f"{value:.6f}")
    print(printable.to_string(index=False))
    print(f"\nWrote {raw_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {model_dataset_path}")
    if args.plot:
        print(f"Wrote {output_dir / 'dp_support_scaling_loglog.pdf'}")
        print(f"Wrote {output_dir / 'dp_support_scaling_loglog.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

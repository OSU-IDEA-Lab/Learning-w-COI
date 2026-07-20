#!/usr/bin/env python3
"""Synthetic inverse-to-forward experiment for the affine-line model.

The experiment measures how an active query budget for estimating the scalar
conflict parameter beta affects the incentive compatibility of a forward
strategy constructed from the estimate.

The prior-specific pieces are isolated behind LinePriorModel so that another
one-dimensional line prior can be added without rewriting the inverse routine or
the experiment loop.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Callable, Protocol

os.environ.setdefault("MPLCONFIGDIR", "/tmp/learning_w_coi_matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
PLOT_FLOOR = 1e-12
DEFAULT_TOL = 1e-10


@dataclass(frozen=True)
class Strategy:
    """A finite scalar equilibrium strategy on the affine line."""

    kind: str
    beta_used: float
    cutpoints: np.ndarray
    response_s: np.ndarray

    @property
    def n_cells(self) -> int:
        if self.kind == "full_revelation":
            return 0
        return int(len(self.response_s))


@dataclass(frozen=True)
class InverseResult:
    """Output of the active inverse procedure."""

    unidentified: bool
    beta_hat_raw: float
    beta_hat: float
    b_low: float
    b_high: float
    certificate_width: float
    parameter_error: float
    bracket_l: float
    bracket_u: float


class LinePriorModel(Protocol):
    """Prior-specific operations needed by the experiment."""

    mu: np.ndarray
    v: np.ndarray

    def report(self, s: float) -> np.ndarray:
        """Return the full-dimensional report point mu + s v."""

    def response_scalar(self, response: np.ndarray) -> float:
        """Project a full-dimensional learner response onto the line coordinate."""

    def observed_partition_sizes(self, beta: float) -> list[int]:
        """Return feasible influential observed equilibrium sizes."""

    def construct_equilibrium(self, beta: float, n_cells: int) -> Strategy:
        """Construct a finite equilibrium with n_cells cells."""

    def sender_optimal_strategy(self, beta_hat: float) -> Strategy:
        """Construct the sender-optimal forward strategy for beta_hat."""

    def n_star(self, beta: float) -> int:
        """Return the sender-optimal finite partition count for beta."""

    def oracle(
        self,
        strategy: Strategy,
        *,
        beta: float,
        b_perp: np.ndarray | None = None,
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Create a black-box response oracle from a hidden strategy and bias."""

    def ic_violation(self, strategy: Strategy, *, true_beta: float) -> float:
        """Compute the global IC violation of a strategy under true_beta."""


def _unit_vector(rng: np.random.Generator, dim: int) -> np.ndarray:
    vector = rng.normal(size=dim)
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        vector[0] = 1.0
        norm = 1.0
    return vector / norm


def _orthogonal_unit_vector(rng: np.random.Generator, v: np.ndarray) -> np.ndarray:
    vector = rng.normal(size=len(v))
    vector = vector - float(np.dot(vector, v)) * v
    norm = float(np.linalg.norm(vector))
    if norm <= DEFAULT_TOL:
        basis = np.zeros_like(v)
        basis[int(np.argmin(np.abs(v)))] = 1.0
        vector = basis - float(np.dot(basis, v)) * v
        norm = float(np.linalg.norm(vector))
    return vector / norm


def _responses_equal(left: np.ndarray, right: np.ndarray, *, tol: float = DEFAULT_TOL) -> bool:
    return bool(np.allclose(left, right, atol=tol, rtol=0.0))


@dataclass(frozen=True)
class UniformAffineLinePrior:
    """Uniform prior over w = mu + s v, s in [0, 1]."""

    mu: np.ndarray
    v: np.ndarray
    tol: float = DEFAULT_TOL

    def report(self, s: float) -> np.ndarray:
        return self.mu + float(s) * self.v

    def response_scalar(self, response: np.ndarray) -> float:
        return float(np.dot(self.v, np.asarray(response, dtype=float) - self.mu))

    def observed_partition_sizes(self, beta: float) -> list[int]:
        sizes: list[int] = []
        n_cells = 2
        while 2.0 * beta * n_cells * (n_cells - 1) < 1.0 - self.tol:
            sizes.append(n_cells)
            n_cells += 1
        return sizes

    def n_star(self, beta: float) -> int:
        if beta <= self.tol:
            raise ValueError("n_star is finite only for positive beta.")
        sizes = self.observed_partition_sizes(beta)
        return max(sizes) if sizes else 1

    def construct_equilibrium(self, beta: float, n_cells: int) -> Strategy:
        if n_cells < 1:
            raise ValueError("n_cells must be positive.")
        if n_cells == 1:
            return Strategy(
                kind="babbling",
                beta_used=float(beta),
                cutpoints=np.array([0.0, 1.0], dtype=float),
                response_s=np.array([0.5], dtype=float),
            )

        indices = np.arange(n_cells + 1, dtype=float)
        cutpoints = indices / n_cells - 2.0 * beta * indices * (n_cells - indices)
        cutpoints[0] = 0.0
        cutpoints[-1] = 1.0
        if np.any(np.diff(cutpoints) <= self.tol):
            raise ValueError(
                f"Non-increasing cutpoints for beta={beta:.6g}, n_cells={n_cells}."
            )
        response_s = 0.5 * (cutpoints[:-1] + cutpoints[1:])
        return Strategy(
            kind="finite",
            beta_used=float(beta),
            cutpoints=cutpoints.astype(float),
            response_s=response_s.astype(float),
        )

    def sender_optimal_strategy(self, beta_hat: float) -> Strategy:
        beta_hat = float(beta_hat)
        if beta_hat <= 1e-10:
            return Strategy(
                kind="full_revelation",
                beta_used=beta_hat,
                cutpoints=np.array([], dtype=float),
                response_s=np.array([], dtype=float),
            )
        if beta_hat >= 0.25:
            return self.construct_equilibrium(beta_hat, 1)
        return self.construct_equilibrium(beta_hat, self.n_star(beta_hat))

    def oracle(
        self,
        strategy: Strategy,
        *,
        beta: float,
        b_perp: np.ndarray | None = None,
    ) -> Callable[[np.ndarray], np.ndarray]:
        if strategy.kind == "full_revelation":
            raise ValueError("The observed oracle must use a finite observed equilibrium.")
        b_perp_array = np.zeros_like(self.v) if b_perp is None else np.asarray(b_perp, dtype=float)
        if abs(float(np.dot(b_perp_array, self.v))) > 1e-8:
            raise ValueError("b_perp must be orthogonal to v.")

        actions = np.vstack([self.report(s_value) for s_value in strategy.response_s])
        bias_vector = beta * self.v + b_perp_array

        def _oracle(report: np.ndarray) -> np.ndarray:
            target = np.asarray(report, dtype=float) + bias_vector
            losses = np.sum((actions - target[None, :]) ** 2, axis=1)
            return actions[int(np.argmin(losses))].copy()

        return _oracle

    def ic_violation(self, strategy: Strategy, *, true_beta: float) -> float:
        if strategy.kind == "babbling":
            return 0.0
        if strategy.kind == "full_revelation":
            return float(true_beta**2)

        response_s = np.asarray(strategy.response_s, dtype=float)
        cutpoints = np.asarray(strategy.cutpoints, dtype=float)
        max_gain = 0.0
        for cell_index in range(len(response_s)):
            endpoints = (cutpoints[cell_index], cutpoints[cell_index + 1])
            assigned = response_s[cell_index]
            for state in endpoints:
                target = state + true_beta
                assigned_loss = (assigned - target) ** 2
                alternative_losses = (response_s - target) ** 2
                gains = assigned_loss - alternative_losses
                max_gain = max(max_gain, float(np.max(gains)))
        return max(0.0, max_gain)


def make_uniform_affine_line_prior(dim: int, seed: int) -> UniformAffineLinePrior:
    rng = np.random.default_rng(seed)
    v = _unit_vector(rng, dim)
    mu = rng.normal(size=dim)
    return UniformAffineLinePrior(mu=mu, v=v)


def active_inverse(
    oracle: Callable[[np.ndarray], np.ndarray],
    prior: LinePriorModel,
    *,
    query_budget: int,
    true_beta: float | None = None,
    tol: float = DEFAULT_TOL,
) -> InverseResult:
    """Estimate beta from active queries to a black-box response oracle."""
    if query_budget < 2:
        raise ValueError("query_budget must be at least 2.")

    left = 0.0
    right = 1.0
    left_response = oracle(prior.report(left))
    right_response = oracle(prior.report(right))
    original_left_response = left_response.copy()

    if _responses_equal(left_response, right_response, tol=tol):
        return InverseResult(
            unidentified=True,
            beta_hat_raw=float("nan"),
            beta_hat=float("nan"),
            b_low=float("nan"),
            b_high=float("nan"),
            certificate_width=float("nan"),
            parameter_error=float("nan"),
            bracket_l=left,
            bracket_u=right,
        )

    for _ in range(query_budget - 2):
        midpoint = 0.5 * (left + right)
        midpoint_response = oracle(prior.report(midpoint))
        if _responses_equal(midpoint_response, original_left_response, tol=tol):
            left = midpoint
            left_response = midpoint_response
        else:
            right = midpoint
            right_response = midpoint_response

    response_left_scalar = prior.response_scalar(left_response)
    response_right_scalar = prior.response_scalar(right_response)
    center = 0.5 * (response_left_scalar + response_right_scalar)
    b_low = center - right
    b_high = center - left
    beta_hat_raw = center - 0.5 * (left + right)
    beta_hat = float(np.clip(beta_hat_raw, 0.0, 0.25))
    width = b_high - b_low

    if true_beta is not None:
        expected_width = 2.0 ** (-(query_budget - 2))
        if not (b_low - 10 * tol <= true_beta <= b_high + 10 * tol):
            raise AssertionError(
                f"beta={true_beta:.12g} not in certificate [{b_low:.12g}, {b_high:.12g}]"
            )
        if abs(width - expected_width) > 10 * tol:
            raise AssertionError(
                f"certificate width {width:.12g} does not match expected {expected_width:.12g}"
            )
        if abs(beta_hat_raw - true_beta) > 0.5 * width + 10 * tol:
            raise AssertionError(
                f"estimate error {abs(beta_hat_raw - true_beta):.12g} exceeds width/2."
            )

    return InverseResult(
        unidentified=False,
        beta_hat_raw=float(beta_hat_raw),
        beta_hat=beta_hat,
        b_low=float(b_low),
        b_high=float(b_high),
        certificate_width=float(width),
        parameter_error=float(abs(beta_hat_raw - true_beta)) if true_beta is not None else float("nan"),
        bracket_l=float(left),
        bracket_u=float(right),
    )


def run_sweep(
    prior: LinePriorModel,
    *,
    betas: np.ndarray,
    q_values: np.ndarray,
    b_perp: np.ndarray | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for beta in betas:
        n_true = prior.n_star(float(beta))
        for n_obs in prior.observed_partition_sizes(float(beta)):
            observed_strategy = prior.construct_equilibrium(float(beta), n_obs)
            oracle = prior.oracle(observed_strategy, beta=float(beta), b_perp=b_perp)
            for query_budget in q_values:
                inverse = active_inverse(
                    oracle,
                    prior,
                    query_budget=int(query_budget),
                    true_beta=float(beta),
                )
                if inverse.unidentified:
                    n_hat = 0
                    strategy_kind = "unidentified"
                    epsilon_ic = float("nan")
                    partition_count_match = False
                else:
                    forward_strategy = prior.sender_optimal_strategy(inverse.beta_hat)
                    n_hat = forward_strategy.n_cells
                    strategy_kind = forward_strategy.kind
                    epsilon_ic = prior.ic_violation(forward_strategy, true_beta=float(beta))
                    partition_count_match = bool(n_hat == n_true)

                rows.append(
                    {
                        "beta": float(beta),
                        "n_obs": int(n_obs),
                        "Q": int(query_budget),
                        "beta_hat_raw": inverse.beta_hat_raw,
                        "beta_hat": inverse.beta_hat,
                        "B_low": inverse.b_low,
                        "B_high": inverse.b_high,
                        "certificate_width": inverse.certificate_width,
                        "parameter_error": inverse.parameter_error,
                        "n_true_sender_optimal": int(n_true),
                        "n_hat": int(n_hat),
                        "strategy_kind": strategy_kind,
                        "partition_count_match": partition_count_match,
                        "epsilon_IC": epsilon_ic,
                        "unidentified": bool(inverse.unidentified),
                    }
                )
    return pd.DataFrame(rows)


def plot_results(raw: pd.DataFrame, output_path: Path) -> None:
    plot_frame = raw[~raw["unidentified"]].copy()
    if plot_frame.empty:
        raise ValueError("No identified rows to plot.")
    plot_frame["epsilon_plot"] = np.maximum(plot_frame["epsilon_IC"].astype(float), PLOT_FLOOR)
    matched = plot_frame[plot_frame["partition_count_match"]]
    mismatched = plot_frame[~plot_frame["partition_count_match"]]
    median_by_q = (
        plot_frame.groupby("Q", as_index=False)["epsilon_IC"]
        .median()
        .assign(epsilon_plot=lambda frame: np.maximum(frame["epsilon_IC"], PLOT_FLOOR))
    )
    q_values = np.array(sorted(plot_frame["Q"].unique()), dtype=int)
    bound = 2.0 ** (-q_values + 2)

    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 13,
            "axes.titlesize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
        }
    )
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    ax.scatter(
        matched["Q"],
        matched["epsilon_plot"],
        s=18,
        alpha=0.18,
        color="#1b7837",
        linewidths=0,
        label="Partition count matches",
    )
    ax.scatter(
        mismatched["Q"],
        mismatched["epsilon_plot"],
        s=24,
        alpha=0.42,
        color="#b2182b",
        marker="x",
        linewidths=0.7,
        label="Partition count differs",
    )
    ax.plot(
        median_by_q["Q"],
        median_by_q["epsilon_plot"],
        color="#084081",
        linewidth=2.2,
        marker="o",
        markersize=4,
        label="Median",
    )
    ax.plot(
        q_values,
        bound,
        color="#4d4d4d",
        linewidth=1.8,
        linestyle="--",
        label=r"$2^{-Q+2}$",
    )
    ax.set_yscale("log")
    ax.set_xlabel("Active Query Budget $Q$", fontweight="bold")
    ax.set_ylabel(r"IC Violation $\varepsilon_{\mathrm{IC}}$", fontweight="bold")
    ax.grid(True, which="both", linestyle=":", linewidth=0.7, alpha=0.6)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    if output_path.suffix.lower() != ".pdf":
        fig.savefig(output_path.with_suffix(".pdf"))
    plt.close(fig)


def run_sanity_checks(seed: int, tol: float = DEFAULT_TOL) -> dict[str, object]:
    rng = np.random.default_rng(seed + 1000)

    prior = make_uniform_affine_line_prior(dim=20, seed=seed)
    beta = 0.05
    strategy = prior.construct_equilibrium(beta, 3)
    reports = [prior.mu + rng.normal(size=20) for _ in range(30)]
    base_oracle = prior.oracle(strategy, beta=beta, b_perp=np.zeros(20))
    base_responses = [base_oracle(report) for report in reports]
    perp_direction = _orthogonal_unit_vector(rng, prior.v)
    orthogonal_mismatches: dict[str, int] = {}
    for norm in (0.0, 1.0, 10.0, 100.0):
        oracle = prior.oracle(strategy, beta=beta, b_perp=norm * perp_direction)
        mismatches = sum(
            not _responses_equal(oracle(report), base_response, tol=tol)
            for report, base_response in zip(reports, base_responses)
        )
        orthogonal_mismatches[str(norm)] = int(mismatches)
        if mismatches != 0:
            raise AssertionError(f"Orthogonal-bias invariance failed at norm {norm}.")

    reference_beta_hat: float | None = None
    ambient_errors: dict[str, float] = {}
    for dim in (2, 5, 10, 50):
        dim_prior = make_uniform_affine_line_prior(dim=dim, seed=seed + dim)
        dim_strategy = dim_prior.construct_equilibrium(beta, 3)
        dim_oracle = dim_prior.oracle(dim_strategy, beta=beta)
        result = active_inverse(dim_oracle, dim_prior, query_budget=12, true_beta=beta)
        if reference_beta_hat is None:
            reference_beta_hat = result.beta_hat_raw
        error = abs(result.beta_hat_raw - reference_beta_hat)
        ambient_errors[str(dim)] = float(error)
        if error > 1e-12:
            raise AssertionError(f"Ambient-dimension invariance failed at d={dim}.")

    uninformative_strategy = prior.construct_equilibrium(0.30, 1)
    uninformative_oracle = prior.oracle(uninformative_strategy, beta=0.30)
    uninformative = active_inverse(uninformative_oracle, prior, query_budget=8)
    if not uninformative.unidentified:
        raise AssertionError("Uninformative one-cell equilibrium was not marked unidentified.")

    return {
        "orthogonal_bias_mismatches": orthogonal_mismatches,
        "ambient_dimension_beta_hat_errors": ambient_errors,
        "uninformative_case_unidentified": bool(uninformative.unidentified),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dim", type=int, default=20)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--beta-min", type=float, default=0.005)
    parser.add_argument("--beta-max", type=float, default=0.245)
    parser.add_argument("--beta-count", type=int, default=50)
    parser.add_argument("--q-min", type=int, default=2)
    parser.add_argument("--q-max", type=int, default=25)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "results" / "inverse_forward" / "affine_uniform",
    )
    parser.add_argument("--skip-sanity", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.dim < 2:
        raise ValueError("--dim must be at least 2.")
    if args.q_min < 2 or args.q_max < args.q_min:
        raise ValueError("Require 2 <= --q-min <= --q-max.")
    if args.beta_count < 1:
        raise ValueError("--beta-count must be positive.")

    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir

    prior = make_uniform_affine_line_prior(dim=args.dim, seed=args.seed)
    betas = np.linspace(args.beta_min, args.beta_max, args.beta_count)
    q_values = np.arange(args.q_min, args.q_max + 1, dtype=int)

    output_dir.mkdir(parents=True, exist_ok=True)
    raw = run_sweep(prior, betas=betas, q_values=q_values)
    raw_path = output_dir / "inverse_forward_raw.csv"
    plot_path = output_dir / "inverse_forward_epsilon_ic.png"
    config_path = output_dir / "config.json"
    raw.to_csv(raw_path, index=False)
    plot_results(raw, plot_path)

    sanity = None if args.skip_sanity else run_sanity_checks(args.seed)
    config = {
        "prior": "uniform_affine_line",
        "dim": args.dim,
        "seed": args.seed,
        "beta_min": args.beta_min,
        "beta_max": args.beta_max,
        "beta_count": args.beta_count,
        "q_min": args.q_min,
        "q_max": args.q_max,
        "n_rows": int(len(raw)),
        "sanity_checks": sanity,
        "raw_csv": str(raw_path.relative_to(ROOT)),
        "figure": str(plot_path.relative_to(ROOT)),
    }
    with config_path.open("w") as handle:
        json.dump(config, handle, indent=2)

    median = raw.groupby("Q", as_index=False)["epsilon_IC"].median()
    print(f"Saved raw results to {raw_path.relative_to(ROOT)}")
    print(f"Saved figure to {plot_path.relative_to(ROOT)}")
    print(f"Saved config to {config_path.relative_to(ROOT)}")
    if sanity is not None:
        print("Sanity checks passed.")
    print()
    print("Median epsilon_IC by Q:")
    print(median.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Ablate noisy scalar solver restarts on small finite supports.

The goal is to choose a defensible fixed restart count for paper experiments.
For each synthetic finite prior, the script holds the problem fixed and varies
only the numerical solver seed and restart count.  By default, restarts are
nested: the run with R=50 contains the exact initialization sequence used by
R=1,2,5,..., so the saturation curve is not polluted by independent re-seeding.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from learning_w_coi.priors.noisy import solve_noisy_gaussian_scalar  # noqa: E402


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _make_prior(
    *,
    n_support: int,
    problem_seed: int,
    prior_kind: str,
    dirichlet_concentration: float,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(problem_seed))
    if prior_kind == "grid":
        support = np.linspace(0.0, 1.0, int(n_support), dtype=float)
        probs = np.full(int(n_support), 1.0 / int(n_support), dtype=float)
        return support, probs

    if prior_kind == "random":
        if n_support < 2:
            raise ValueError("n_support must be at least 2.")
        interior = rng.uniform(0.02, 0.98, size=max(0, int(n_support) - 2))
        support = np.sort(np.concatenate(([0.0, 1.0], interior))).astype(float)
        probs = rng.dirichlet(np.full(int(n_support), float(dirichlet_concentration)))
        return support, probs

    raise ValueError(f"Unsupported prior kind: {prior_kind}")


def _format_mean_std(mean: float, std: float, *, scale: float = 1.0, digits: int = 3) -> str:
    std_value = 0.0 if pd.isna(std) else float(std)
    return f"${scale * float(mean):.{digits}f} \\pm {scale * std_value:.{digits}f}$"


def _write_latex_table(summary: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\caption{Noisy solver restart saturation on synthetic finite priors. Objective gaps are relative to the best solution found at the largest restart count and scaled by \(10^3\).}",
        r"\label{tab:noisy-solver-restart-ablation}",
        r"\begin{tabular}{rrrrrr}",
        r"\hline",
        r"\(\boldsymbol{\beta}\) & \(\boldsymbol{\sigma}\) & \textbf{Restarts} & \textbf{Obj. Gap} & \textbf{Verified Cand.} & \textbf{Time (s)} \\",
        r"\hline",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"{float(row.beta):.3g} "
            f"& {float(row.sigma):.3g} "
            f"& {int(row.solver_restarts)} "
            f"& {_format_mean_std(row.objective_gap_mean, row.objective_gap_std, scale=1e3, digits=3)} "
            f"& {_format_mean_std(row.verified_candidates_mean, row.verified_candidates_std, digits=2)} "
            f"& {_format_mean_std(row.time_solver_mean, row.time_solver_std, digits=2)} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _summarize(raw: pd.DataFrame) -> pd.DataFrame:
    reference = (
        raw[raw["solver_restarts"].eq(raw["reference_restarts"])]
        .groupby(["problem_seed", "solver_seed", "beta", "sigma"], as_index=False)
        .agg(reference_objective=("objective", "max"))
    )
    raw_with_reference = raw.drop(columns=["reference_objective", "objective_gap", "objective_gap_abs"], errors="ignore")
    raw_with_reference = raw_with_reference.merge(
        reference,
        on=["problem_seed", "solver_seed", "beta", "sigma"],
        how="left",
    )
    raw_with_reference["objective_gap"] = raw_with_reference["reference_objective"] - raw_with_reference["objective"]
    raw_with_reference["objective_gap"] = raw_with_reference["objective_gap"].clip(lower=0.0)
    raw_with_reference["objective_gap_abs"] = raw_with_reference["objective_gap"].abs()
    return (
        raw_with_reference.groupby(["beta", "sigma", "solver_restarts"], as_index=False)
        .agg(
            trials=("objective", "count"),
            objective_mean=("objective", "mean"),
            objective_std=("objective", "std"),
            objective_gap_mean=("objective_gap", "mean"),
            objective_gap_std=("objective_gap", "std"),
            success_rate=("solver_success", "mean"),
            verified_candidates_mean=("verified_candidates", "mean"),
            verified_candidates_std=("verified_candidates", "std"),
            foc_residual_max_mean=("foc_residual_max", "mean"),
            foc_residual_max_std=("foc_residual_max", "std"),
            best_response_violation_mean=("best_response_violation", "mean"),
            best_response_violation_std=("best_response_violation", "std"),
            solver_attempts_mean=("solver_attempts", "mean"),
            solver_attempts_std=("solver_attempts", "std"),
            restart_passes_mean=("restart_passes", "mean"),
            solver_timed_out_rate=("solver_timed_out", "mean"),
            time_solver_mean=("time_solver", "mean"),
            time_solver_std=("time_solver", "std"),
        )
        .sort_values(["beta", "sigma", "solver_restarts"])
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-support", type=int, default=12)
    parser.add_argument("--prior-kind", choices=["random", "grid"], default="random")
    parser.add_argument("--problem-seeds", nargs="*", type=int, default=[123])
    parser.add_argument("--solver-seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--restarts", nargs="*", type=int, default=[1, 2, 5, 10, 20, 30, 50])
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--betas", nargs="*", type=float, default=None)
    parser.add_argument("--sigma", type=float, default=0.05)
    parser.add_argument("--sigmas", nargs="*", type=float, default=None)
    parser.add_argument("--quadrature-points", type=int, default=11)
    parser.add_argument("--feasibility-tol", type=float, default=1e-4)
    parser.add_argument("--dirichlet-concentration", type=float, default=2.0)
    parser.add_argument(
        "--nested-restarts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Make smaller R values use prefixes of the same restart stream used by larger R values.",
    )
    parser.add_argument(
        "--solver-timeout-seconds",
        type=float,
        default=None,
        help="Optional hang guard per solve. Leave unset for the solver-ablation table.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data/results/noise/solver_restart_ablation_n12",
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "solver_restart_ablation_raw.csv"
    summary_path = output_dir / "solver_restart_ablation_summary.csv"
    config_path = output_dir / "solver_restart_ablation_config.json"
    latex_path = output_dir / "solver_restart_ablation_table.tex"

    restarts = sorted({int(value) for value in args.restarts})
    reference_restarts = max(restarts)
    betas = list(args.betas) if args.betas is not None else [float(args.beta)]
    sigmas = list(args.sigmas) if args.sigmas is not None else [float(args.sigma)]
    rows: list[dict[str, object]] = []
    existing = pd.DataFrame()
    done: set[tuple[int, int, float, float, int]] = set()
    if args.resume and raw_path.exists():
        existing = pd.read_csv(raw_path)
        if not existing.empty:
            done = {
                (
                    int(row.problem_seed),
                    int(row.solver_seed),
                    float(row.beta),
                    float(row.sigma),
                    int(row.solver_restarts),
                )
                for row in existing.itertuples(index=False)
            }
    total = len(args.problem_seeds) * len(args.solver_seeds) * len(restarts) * len(betas) * len(sigmas)
    job_index = 0

    nontrivial_patterns = int(args.n_support * (args.n_support + 1) / 2)
    zero_dimensional_patterns = int(args.n_support + 1)
    total_patterns = nontrivial_patterns + zero_dimensional_patterns
    print(
        f"n={args.n_support}: total_patterns={total_patterns}, "
        f"nontrivial_systems={nontrivial_patterns}, zero_dimensional={zero_dimensional_patterns}",
        flush=True,
    )

    for problem_seed in args.problem_seeds:
        support, probs = _make_prior(
            n_support=int(args.n_support),
            problem_seed=int(problem_seed),
            prior_kind=str(args.prior_kind),
            dirichlet_concentration=float(args.dirichlet_concentration),
        )
        for beta in betas:
            for sigma in sigmas:
                for restart_count in restarts:
                    for solver_seed in args.solver_seeds:
                        key = (int(problem_seed), int(solver_seed), float(beta), float(sigma), int(restart_count))
                        if key in done:
                            continue
                        job_index += 1
                        print(
                            f"[{job_index}/{total}] problem_seed={problem_seed} "
                            f"solver_seed={solver_seed} beta={beta:g} sigma={sigma:g} R={restart_count}",
                            flush=True,
                        )
                        started = time.perf_counter()
                        solution = solve_noisy_gaussian_scalar(
                            support,
                            probs,
                            beta=float(beta),
                            sigma=float(sigma),
                            solver_restarts=int(restart_count),
                            quadrature_points=int(args.quadrature_points),
                            feasibility_tol=float(args.feasibility_tol),
                            random_seed=int(solver_seed),
                            max_seconds=args.solver_timeout_seconds,
                            restart_until_timeout=bool(args.nested_restarts),
                        )
                        elapsed = time.perf_counter() - started
                        rows.append(
                            {
                                "problem_seed": int(problem_seed),
                                "solver_seed": int(solver_seed),
                                "n_support": int(args.n_support),
                                "prior_kind": str(args.prior_kind),
                                "nested_restarts": bool(args.nested_restarts),
                                "beta": float(beta),
                                "sigma": float(sigma),
                                "solver_restarts": int(restart_count),
                                "reference_restarts": int(reference_restarts),
                                "objective": float(solution.objective),
                                "solver_success": bool(solution.solver_success),
                                "solver_timed_out": bool(solution.timed_out),
                                "solver_attempts": int(solution.solver_attempts),
                                "restart_passes": int(solution.restart_passes),
                                "expected_nontrivial_attempts": int(nontrivial_patterns * restart_count),
                                "expected_total_attempts": int(
                                    nontrivial_patterns * restart_count + zero_dimensional_patterns
                                ),
                                "verified_candidates": int(solution.verified_candidates),
                                "foc_residual_max": float(solution.foc_residual_max),
                                "best_response_violation": float(solution.best_response_violation),
                                "selected_pattern_t": int(solution.pattern[0]),
                                "selected_pattern_t_prime": int(solution.pattern[1]),
                                "time_solver": float(elapsed),
                            }
                        )
                        combined = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
                        combined = combined.drop_duplicates(
                            ["problem_seed", "solver_seed", "beta", "sigma", "solver_restarts"],
                            keep="last",
                        )
                        combined.to_csv(raw_path, index=False)
                        if combined["solver_restarts"].eq(reference_restarts).any():
                            summary_partial = _summarize(combined)
                            summary_partial.to_csv(summary_path, index=False)
                            _write_latex_table(summary_partial, latex_path)

    raw = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
    raw = raw.drop_duplicates(["problem_seed", "solver_seed", "beta", "sigma", "solver_restarts"], keep="last")
    if raw.empty:
        print("No rows available.")
        return 0
    summary = _summarize(raw)
    raw.to_csv(raw_path, index=False)
    summary.to_csv(summary_path, index=False)
    config_payload = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config_payload.update(
        {
            "total_patterns": total_patterns,
            "nontrivial_systems": nontrivial_patterns,
            "zero_dimensional_patterns": zero_dimensional_patterns,
            "reference_restarts": reference_restarts,
            "betas": betas,
            "sigmas": sigmas,
        }
    )
    config_path.write_text(json.dumps(config_payload, indent=2, sort_keys=True), encoding="utf-8")
    _write_latex_table(summary, latex_path)

    print(f"\nWrote {raw_path.relative_to(ROOT)}")
    print(f"Wrote {summary_path.relative_to(ROOT)}")
    print(f"Wrote {latex_path.relative_to(ROOT)}")
    print(f"Wrote {config_path.relative_to(ROOT)}")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

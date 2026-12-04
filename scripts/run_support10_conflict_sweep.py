#!/usr/bin/env python3
"""Matched support-10 exact-versus-RtM conflict sweep.

Each model/dataset has three saved empirical prior banks.  We pair each bank
with four reproducible isotropic Gaussian directions, giving 12 matched trials
per setting.  Every matched trial is evaluated at the same conflict scales.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_ic_repair_conflict_sweep import (  # noqa: E402
    DATASET_LABELS,
    DATASET_ORDER,
    MODEL_LABELS,
    MODEL_ORDER,
    _load_direction,
    _resolve,
)
from run_support10_optimal_greedy import (  # noqa: E402
    DEFAULT_RAW,
    EXPECTED_PARTITIONS,
    MATCH_TOL,
    SUPPORT_SIZE,
    TOL,
    _evaluate,
)


DEFAULT_OUTPUT = ROOT / "data/results/support10_conflict_sweep_20261026"
DEFAULT_ALPHAS = (0.5, 1.5, 2.0, 4.0, 8.0)
DEFAULT_DIRECTIONS_PER_BANK = 4


def _stable_seed(model: str, dataset: str, run: int, direction_index: int) -> int:
    token = (
        f"support10-conflict-sweep-v1|{model}|{dataset}|{run}|{direction_index}"
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(token).digest()[:8], "little")


def _new_direction(dim: int, seed: int) -> np.ndarray:
    vector = np.random.default_rng(seed).normal(size=dim)
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise RuntimeError("Sampled a zero conflict direction.")
    return vector / norm


def _collect_tasks(
    raw_paths: list[Path],
    alphas: tuple[float, ...],
    directions_per_bank: int,
    output_dir: Path,
) -> list[dict[str, object]]:
    raw = pd.concat([pd.read_csv(_resolve(path)) for path in raw_paths], ignore_index=True)
    report = raw[raw["outcome"].eq("report")].copy()
    keys = ["model", "dataset", "run"]
    for column in ("prior_bank_path", "bias_direction_sha256"):
        if not report.groupby(keys)[column].nunique().eq(1).all():
            raise RuntimeError(f"{column} changes across saved conflict magnitudes.")
    unique = report.sort_values(keys + ["bias_scale"]).drop_duplicates(keys)
    if len(unique) != 24:
        raise RuntimeError(f"Expected 24 saved prior banks, found {len(unique)}.")

    tasks: list[dict[str, object]] = []
    for row in unique.itertuples(index=False):
        saved_direction = _load_direction(row.conflict_vector_path)
        for direction_index in range(directions_per_bank):
            if direction_index == 0:
                direction = saved_direction
                direction_seed = int(row.bias_seed)
                direction_source = str(row.conflict_vector_path)
            else:
                direction_seed = _stable_seed(
                    str(row.model), str(row.dataset), int(row.run), direction_index
                )
                direction = _new_direction(len(saved_direction), direction_seed)
                direction_source = (
                    "normalized_standard_gaussian:"
                    f"support10-conflict-sweep-v1:{direction_seed}"
                )
            matched_trial = f"run_{int(row.run):03d}_direction_{direction_index:03d}"
            direction_token = f"direction_{direction_index:03d}"
            for alpha in alphas:
                alpha_token = f"{alpha:g}".replace(".", "p")
                tasks.append(
                    {
                        "model": row.model,
                        "dataset": row.dataset,
                        "run": int(row.run),
                        "alpha": float(alpha),
                        "require_full_revelation_violation": bool(alpha > 1.0),
                        "prior_bank_path": row.prior_bank_path,
                        "direction": direction,
                        "direction_source": direction_source,
                        "direction_index": direction_index,
                        "direction_seed": direction_seed,
                        "matched_trial": matched_trial,
                        "artifact_path": str(
                            output_dir
                            / "artifacts"
                            / str(row.model)
                            / str(row.dataset)
                            / matched_trial
                            / f"alpha_{alpha_token}.npz"
                        ),
                        "direction_token": direction_token,
                    }
                )
    return tasks


def _sample_std(values: pd.Series) -> float:
    return float(values.std(ddof=1)) if len(values) > 1 else float("nan")


def _summarize(raw: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    grouper: str | list[str] = keys[0] if len(keys) == 1 else keys
    for group_key, group in raw.groupby(grouper, sort=False):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        informative = group[group["optimal_gain_over_uninformative"] > TOL]
        if len(informative) != len(group):
            raise RuntimeError("At least one exhaustive optimum equals babbling.")
        row = dict(zip(keys, group_key))
        row.update(
            {
                "n_trials": len(group),
                "rtm_welfare_mean": float(group["normalized_greedy"].mean()),
                "rtm_welfare_std": _sample_std(group["normalized_greedy"]),
                "rtm_welfare_median": float(group["normalized_greedy"].median()),
                "rtm_welfare_worst": float(group["normalized_greedy"].min()),
                "zero_welfare_trials": int(
                    (group["normalized_greedy"].abs() <= 1e-12).sum()
                ),
                "exact_match_trials": int(group["exact_utility_match"].sum()),
                "exact_match_rate": float(group["exact_utility_match"].mean()),
                "rtm_time_ms_mean": 1_000.0 * float(group["greedy_solve_time"].mean()),
                "rtm_time_ms_std": 1_000.0 * _sample_std(group["greedy_solve_time"]),
                "exhaustive_time_ms_mean": 1_000.0 * float(group["solve_time"].mean()),
                "exhaustive_time_ms_std": 1_000.0 * _sample_std(group["solve_time"]),
                "rtm_cells_mean": float(group["greedy_cells"].mean()),
                "rtm_cells_std": _sample_std(group["greedy_cells"]),
                "fallback_rate": float(group["greedy_fallback_used"].mean()),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _fmt_pm(mean: float, std: float, digits: int = 3) -> str:
    return f"${mean:.{digits}f} \\pm {std:.{digits}f}$"


def _write_pooled_latex(summary: pd.DataFrame, path: Path) -> None:
    total_evaluations = int(summary["n_trials"].sum())
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}rrrrrr@{}}",
        r"\toprule",
        r"$\boldsymbol{\alpha}$ & \textbf{Greedy welfare} & \textbf{Exact match (\%)} & \textbf{Worst welfare} & \textbf{Greedy time (ms)} & \textbf{Exhaustive time (ms)} \\",
        r"\midrule",
    ]
    for row in summary.sort_values("alpha").itertuples(index=False):
        lines.append(
            f"${row.alpha:g}$ & {_fmt_pm(row.rtm_welfare_mean, row.rtm_welfare_std)} & "
            f"${100.0 * row.exact_match_rate:.1f}$ & "
            f"${row.rtm_welfare_worst:.3f}$ & "
            f"{_fmt_pm(row.rtm_time_ms_mean, row.rtm_time_ms_std, 1)} & "
            f"{_fmt_pm(row.exhaustive_time_ms_mean, row.exhaustive_time_ms_std, 0)} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}",
            rf"\caption{{Conflict sweep on support-10 empirical priors with $c=\alpha\beta_{{\mathrm{{crit}}}}\hat c$, where $\hat c$ and $\beta_{{\mathrm{{crit}}}}$ are as in Table~\ref{{tab:support10-strategies}}. Each conflict level pools 96 trials: for each of the eight model--dataset pairs, three independently trained prior banks $\times$ four conflict directions, with the same trials reused at every $\alpha$. At $\alpha=0.5$, full revelation is strictly IC and welfare-optimal, so Greedy retains all 10 singleton cells and matches the Strategic optimum in every trial. Welfare is normalized as in Table~\ref{{tab:support10-strategies}}. Exact match is the percentage of trials in which the Greedy strategy's utility is within $10^{{-9}}$ of the Strategic optimum's, and worst welfare is the minimum over the 96 trials. All strategies are exact equilibria ($\varepsilon_{{\mathrm{{IC}}}}=0$) in every trial. Moreover, $U^*>U_{{\mathrm{{ns}}}}$ in all {total_evaluations} evaluations, so the zero worst-welfare values at $\alpha=4$ and $8$ are genuine Greedy misses rather than undefined $0/0$ cases. Values are mean $\pm$ sample standard deviation.}}",
            r"\label{tab:support10-conflict-sweep}",
            r"\end{table*}",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def _write_detailed_latex(summary: pd.DataFrame, path: Path) -> None:
    ordered = summary.copy()
    ordered["_model_order"] = ordered["model"].map(MODEL_ORDER)
    ordered["_dataset_order"] = ordered["dataset"].map(DATASET_ORDER)
    ordered = ordered.sort_values(["_model_order", "_dataset_order", "alpha"])
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Dataset} & $\boldsymbol{\alpha}$ & \textbf{Greedy-strategy welfare} & \textbf{Exact match (\%)} & \textbf{Worst welfare} & \textbf{Greedy-strategy time (ms)} & \textbf{Exhaustive time (ms)} \\",
        r"\midrule",
    ]
    last_model = None
    last_dataset = None
    for row in ordered.itertuples(index=False):
        model = MODEL_LABELS[row.model] if row.model != last_model else ""
        dataset = (
            DATASET_LABELS[row.dataset]
            if row.model != last_model or row.dataset != last_dataset
            else ""
        )
        lines.append(
            f"{model} & {dataset} & ${row.alpha:g}$ & "
            f"{_fmt_pm(row.rtm_welfare_mean, row.rtm_welfare_std)} & "
            f"{100.0 * row.exact_match_rate:.1f} & "
            f"{row.rtm_welfare_worst:.3f} & "
            f"{_fmt_pm(row.rtm_time_ms_mean, row.rtm_time_ms_std, 1)} & "
            f"{_fmt_pm(row.exhaustive_time_ms_mean, row.exhaustive_time_ms_std, 0)} \\\\"
        )
        last_model = row.model
        last_dataset = row.dataset
        if row.alpha == ordered["alpha"].max() and row.dataset == "prosper" and row.model == "linear_svm":
            lines.append(r"\midrule")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{Detailed support-10 conflict sweep. Each entry summarizes 12 matched trials. Welfare normalization, exact-match tolerance, and IC verification are as in Table~\ref{tab:support10-conflict-sweep}.}",
            r"\label{tab:support10-conflict-sweep-detailed}",
            r"\end{table*}",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def _write_alpha_two_latex(summary: pd.DataFrame, path: Path) -> None:
    selected = summary[np.isclose(summary["alpha"], 2.0)].copy()
    selected["_model_order"] = selected["model"].map(MODEL_ORDER)
    selected["_dataset_order"] = selected["dataset"].map(DATASET_ORDER)
    selected = selected.sort_values(["_model_order", "_dataset_order"])
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrr@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Dataset} & \textbf{Greedy time (ms)} & \textbf{Exhaustive time (ms)} & \textbf{Greedy welfare} \\",
        r"\midrule",
    ]
    for model_index, model in enumerate(("linear_svm", "torch_mlp")):
        model_rows = selected[selected["model"].eq(model)]
        for dataset_index, row in enumerate(model_rows.itertuples(index=False)):
            model_cell = (
                rf"\multirow{{4}}{{*}}{{{MODEL_LABELS[model]}}}"
                if dataset_index == 0
                else ""
            )
            lines.append(
                f"{model_cell} & {DATASET_LABELS[row.dataset]} & "
                f"{_fmt_pm(row.rtm_time_ms_mean, row.rtm_time_ms_std, 1)} & "
                f"{_fmt_pm(row.exhaustive_time_ms_mean, row.exhaustive_time_ms_std, 0)} & "
                f"{_fmt_pm(row.rtm_welfare_mean, row.rtm_welfare_std)} \\\\"
            )
        if model_index == 0:
            lines.append(r"\midrule")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{Normalized user welfare of the Greedy strategy on empirical priors with support size 10, at conflict $c=2\beta_{\mathrm{crit}}\hat c$. Here $\hat c$ is sampled for each trial by normalizing an i.i.d.\ standard-Gaussian vector, and $\beta_{\mathrm{crit}}=\min_{j,l:\,\hat c^\top(w_l-w_j)>0}\|w_l-w_j\|^2/\bigl(2\,\hat c^\top(w_l-w_j)\bigr)$ is the weak-IC boundary along $\hat c$: full revelation is weakly IC at $\beta_{\mathrm{crit}}$ and ceases to be an equilibrium strictly above it. Welfare is normalized as $(U-U_{\mathrm{ns}})/(U^*-U_{\mathrm{ns}})$, where $U_{\mathrm{ns}}$ is the Non-strategic equilibrium, scored 0, and $U^*$ is the Strategic optimum, scored 1, found by enumerating all $B_{10}=115{,}975$ deterministic partitions. All reported strategies are exact equilibria under the true empirical prior ($\varepsilon_{\mathrm{IC}}=0$) in every trial. Each model--dataset pair has 12 matched trials: three independently trained prior banks $\times$ four conflict directions. Times exclude model training and prior construction. Values are mean $\pm$ sample standard deviation.}",
            r"\label{tab:support10-strategies}",
            r"\end{table*}",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, nargs="+", default=list(DEFAULT_RAW))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--alphas", type=float, nargs="+", default=list(DEFAULT_ALPHAS))
    parser.add_argument("--directions-per-bank", type=int, default=DEFAULT_DIRECTIONS_PER_BANK)
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument(
        "--reuse-raw",
        action="store_true",
        help="Regenerate summaries and tables from the saved raw CSV without rerunning.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Run only evaluations missing from the saved raw CSV, then regenerate outputs.",
    )
    args = parser.parse_args()
    alphas = tuple(dict.fromkeys(float(alpha) for alpha in args.alphas))
    if not alphas or any(alpha <= 0.0 for alpha in alphas):
        raise SystemExit("Every alpha must be positive.")
    if args.directions_per_bank < 1 or args.jobs < 1:
        raise SystemExit("directions-per-bank and jobs must be positive.")
    if args.reuse_raw and args.resume:
        raise SystemExit("Choose at most one of --reuse-raw and --resume.")
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if args.reuse_raw:
        raw_path = output_dir / "support10_conflict_sweep_raw.csv"
        if not raw_path.exists():
            raise SystemExit(f"Cannot reuse missing raw results: {raw_path}")
        raw = pd.read_csv(raw_path)
    else:
        tasks = _collect_tasks(args.raw, alphas, args.directions_per_bank, output_dir)
        existing = pd.DataFrame()
        if args.resume:
            raw_path = output_dir / "support10_conflict_sweep_raw.csv"
            if raw_path.exists():
                existing = pd.read_csv(raw_path)
                existing_keys = set(
                    zip(
                        existing["model"],
                        existing["dataset"],
                        existing["run"].astype(int),
                        existing["direction_index"].astype(int),
                        existing["alpha"].astype(float),
                    )
                )
                tasks = [
                    task
                    for task in tasks
                    if (
                        str(task["model"]),
                        str(task["dataset"]),
                        int(task["run"]),
                        int(task["direction_index"]),
                        float(task["alpha"]),
                    )
                    not in existing_keys
                ]
                print(
                    f"resuming with {len(tasks)} missing evaluations "
                    f"({len(existing)} already saved)",
                    flush=True,
                )
        rows: list[dict[str, object]] = []
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            futures = {executor.submit(_evaluate, task): task for task in tasks}
            for index, future in enumerate(as_completed(futures), start=1):
                task = futures[future]
                try:
                    rows.append(future.result())
                except Exception as exc:
                    raise RuntimeError(
                        f"Failed {task['model']}/{task['dataset']}/"
                        f"{task['matched_trial']}/alpha={task['alpha']}"
                    ) from exc
                if index % 24 == 0 or index == len(tasks):
                    print(f"completed {index}/{len(tasks)}", flush=True)
        frames = [frame for frame in (existing, pd.DataFrame(rows)) if not frame.empty]
        raw = pd.concat(frames, ignore_index=True).sort_values(
            ["model", "dataset", "run", "direction_index", "alpha"]
        ).reset_index(drop=True)
    expected = 24 * args.directions_per_bank * len(alphas)
    if len(raw) != expected or not raw["partitions_checked"].eq(EXPECTED_PARTITIONS).all():
        raise RuntimeError("The exhaustive conflict sweep is incomplete.")
    if not raw["epsilon_greedy"].eq(0.0).all() or not (raw["epsilon_optimal"] <= TOL).all():
        raise RuntimeError("At least one reported mechanism failed IC.")
    if not (raw["optimal_gain_over_uninformative"] > TOL).all():
        raise RuntimeError("At least one trial has no informative welfare gain.")
    raw["exact_utility_match"] = (
        (raw["normalized_greedy"] - 1.0).abs() <= MATCH_TOL
    ).astype(int)

    detailed = _summarize(raw, ["model", "dataset", "alpha"])
    pooled = _summarize(raw, ["alpha"])
    worst_trials = (
        raw.sort_values(
            ["alpha", "normalized_greedy", "model", "dataset", "run", "direction_index"]
        )
        .groupby("alpha", as_index=False, sort=True)
        .first()
    )
    raw.to_csv(output_dir / "support10_conflict_sweep_raw.csv", index=False)
    detailed.to_csv(output_dir / "support10_conflict_sweep_detailed.csv", index=False)
    pooled.to_csv(output_dir / "support10_conflict_sweep_pooled.csv", index=False)
    worst_trials.to_csv(output_dir / "support10_conflict_sweep_worst_trials.csv", index=False)
    raw[raw["normalized_greedy"].abs() <= 1e-12].to_csv(
        output_dir / "support10_zero_welfare_trials.csv", index=False
    )
    _write_pooled_latex(pooled, output_dir / "support10_conflict_sweep.tex")
    _write_detailed_latex(detailed, output_dir / "support10_conflict_sweep_detailed.tex")
    strategies_path = output_dir / "support10_strategies_alpha_two.tex"
    sweep_path = output_dir / "support10_conflict_sweep.tex"
    _write_alpha_two_latex(detailed, strategies_path)
    (output_dir / "support10_strategy_tables.tex").write_text(
        strategies_path.read_text() + "\n" + sweep_path.read_text()
    )

    manifest = {
        "support_size": SUPPORT_SIZE,
        "support_selection": "first 10 atoms of each saved 50-atom bank",
        "alphas": list(alphas),
        "directions_per_bank": args.directions_per_bank,
        "saved_prior_banks_per_setting": 3,
        "matched_trials_per_model_dataset": 3 * args.directions_per_bank,
        "total_evaluations": len(raw),
        "partitions_per_evaluation": EXPECTED_PARTITIONS,
        "exact_match_normalized_welfare_tolerance": MATCH_TOL,
        "wall_time_seconds": time.perf_counter() - started,
        "jobs": args.jobs,
        "move_budget": 10 * SUPPORT_SIZE,
        "ic_tolerance_exhaustive": TOL,
        "ic_tolerance_rtm": 0.0,
        "conflict_rule": "c = alpha * beta_critical * unit_direction",
        "direction_rule": (
            "direction 0 reuses the saved normalized-Gaussian direction; additional "
            "directions are reproducible normalized standard-Gaussian draws"
        ),
        "raw_inputs": [str(path) for path in args.raw],
        "saved_artifacts": [str(path) for path in raw["artifact_path"]],
    }
    manifest_path = output_dir / "manifest.json"
    if not args.reuse_raw or not manifest_path.exists():
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    checksums: dict[str, str] = {}
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path.name != "sha256.json":
            checksums[str(path.relative_to(output_dir))] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    (output_dir / "sha256.json").write_text(
        json.dumps(checksums, indent=2, sort_keys=True) + "\n"
    )
    print(pooled.to_string(index=False), flush=True)
    print(f"Wrote results to {output_dir}", flush=True)


if __name__ == "__main__":
    main()

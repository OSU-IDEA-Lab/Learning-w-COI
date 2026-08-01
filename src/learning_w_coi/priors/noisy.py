from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
from scipy.optimize import least_squares, minimize_scalar


@dataclass
class NoisyScalarSolution:
    reports: np.ndarray
    objective: float
    expected_posteriors: np.ndarray
    utilities: np.ndarray
    best_response_reports: np.ndarray
    best_response_utilities: np.ndarray
    best_response_violation: float
    foc_residual_max: float
    verified_candidates: int
    solver_attempts: int
    solver_success: bool
    pattern: tuple[int, int]
    timed_out: bool = False
    restart_passes: int = 0
    restart_until_timeout: bool = False


def compress_scalar_prior_quantiles(
    values: np.ndarray,
    *,
    max_support: int,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("values must be a nonempty one-dimensional array.")
    if max_support < 2:
        raise ValueError("max_support must be at least 2.")

    values = np.sort(values)
    if len(values) <= max_support:
        unique, counts = np.unique(np.round(values, 12), return_counts=True)
        probs = counts.astype(float) / np.sum(counts)
        return unique.astype(float), probs

    bins = np.array_split(values, max_support)
    support = np.array([float(np.mean(bin_values)) for bin_values in bins if len(bin_values) > 0])
    probs = np.array([len(bin_values) for bin_values in bins if len(bin_values) > 0], dtype=float)
    probs = probs / np.sum(probs)
    return support, probs


def normalize_scalar_support(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    values = np.asarray(values, dtype=float)
    lo = float(np.min(values))
    hi = float(np.max(values))
    scale = hi - lo
    if scale <= 0:
        raise ValueError("Need at least two distinct scalar support values for noisy reporting.")
    return (values - lo) / scale, lo, scale


class NoisyGaussianScalarProblem:
    def __init__(
        self,
        support: np.ndarray,
        probs: np.ndarray,
        *,
        beta: float,
        sigma: float,
        quadrature_points: int = 41,
    ):
        self.support = np.asarray(support, dtype=float)
        self.probs = np.asarray(probs, dtype=float)
        self.probs = self.probs / np.sum(self.probs)
        self.beta = float(beta)
        self.sigma = float(sigma)
        if self.sigma <= 0:
            raise ValueError("sigma must be positive.")
        if self.support.ndim != 1 or self.probs.shape != self.support.shape:
            raise ValueError("support and probs must be one-dimensional arrays with matching shape.")
        if np.any(np.diff(self.support) < 0):
            raise ValueError("support must be sorted.")

        nodes, weights = np.polynomial.hermite.hermgauss(quadrature_points)
        self._normal_offsets = np.sqrt(2.0) * self.sigma * nodes
        self._normal_weights = weights / np.sqrt(np.pi)

    def posterior_mean(self, observed_report: np.ndarray | float, reports: np.ndarray) -> np.ndarray:
        observed = np.asarray(observed_report, dtype=float)
        reports = np.asarray(reports, dtype=float)
        z = (observed[..., None] - reports[None, :]) / self.sigma
        log_weighted = np.log(self.probs)[None, :] - 0.5 * z**2
        log_shift = np.max(log_weighted, axis=-1, keepdims=True)
        weights = np.exp(log_weighted - log_shift)
        denom = np.sum(weights, axis=-1)
        posterior = np.sum(weights * self.support, axis=-1) / denom
        return posterior

    def _posterior_moments(
        self,
        observed_report: np.ndarray | float,
        reports: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        observed = np.asarray(observed_report, dtype=float)
        reports = np.asarray(reports, dtype=float)
        z = (observed[..., None] - reports[None, :]) / self.sigma
        log_weighted = np.log(self.probs)[None, :] - 0.5 * z**2
        log_shift = np.max(log_weighted, axis=-1, keepdims=True)
        weights = np.exp(log_weighted - log_shift)
        alphas = weights / np.sum(weights, axis=-1, keepdims=True)

        posterior_s = np.sum(alphas * self.support, axis=-1)
        posterior_report = np.sum(alphas * reports, axis=-1)
        centered_reports = reports[None, :] - posterior_report[..., None]
        posterior_s_y = np.sum(alphas * self.support * centered_reports, axis=-1) / (self.sigma**2)

        var_reports = np.sum(alphas * centered_reports**2, axis=-1)
        posterior_s_yy = (
            np.sum(alphas * self.support * centered_reports**2, axis=-1)
            - posterior_s * var_reports
        ) / (self.sigma**4)
        return posterior_s, posterior_s_y, posterior_s_yy

    def utility_derivative(self, state_index: int, report: float, reports: np.ndarray) -> float:
        observed = report + self._normal_offsets
        posterior, posterior_y, _ = self._posterior_moments(observed, reports)
        ideal = self.support[state_index] + self.beta
        return float(2.0 * np.sum(self._normal_weights * (ideal - posterior) * posterior_y))

    def utility_derivative_report_jacobian(
        self,
        state_index: int,
        report: float,
        reports: np.ndarray,
        *,
        variable_indices: np.ndarray,
        shifted_variable_index: int | None = None,
    ) -> np.ndarray:
        observed = report + self._normal_offsets
        reports = np.asarray(reports, dtype=float)
        variable_indices = np.asarray(variable_indices, dtype=int)

        z = (observed[:, None] - reports[None, :]) / self.sigma
        log_weighted = np.log(self.probs)[None, :] - 0.5 * z**2
        log_shift = np.max(log_weighted, axis=-1, keepdims=True)
        weights = np.exp(log_weighted - log_shift)
        alphas = weights / np.sum(weights, axis=-1, keepdims=True)

        posterior = np.sum(alphas * self.support, axis=-1)
        posterior_report = np.sum(alphas * reports, axis=-1)
        centered_reports = reports[None, :] - posterior_report[:, None]
        posterior_y = np.sum(alphas * self.support * centered_reports, axis=-1) / (self.sigma**2)

        selected_alpha = alphas[:, variable_indices]
        selected_support = self.support[variable_indices]
        selected_reports = reports[variable_indices]
        t = (observed[:, None] - selected_reports[None, :]) / (self.sigma**2)
        centered_selected_reports = selected_reports[None, :] - posterior_report[:, None]
        posterior_report_j = selected_alpha * t * (selected_support[None, :] - posterior[:, None])
        posterior_y_j = (
            selected_alpha
            * (selected_support[None, :] - posterior[:, None])
            * (centered_selected_reports / (self.sigma**2) * t + 1.0 / (self.sigma**2))
            - selected_alpha * t * posterior_y[:, None]
        )

        ideal = self.support[state_index] + self.beta
        jacobian = 2.0 * np.sum(
            self._normal_weights[:, None]
            * (-posterior_report_j * posterior_y[:, None] + (ideal - posterior[:, None]) * posterior_y_j),
            axis=0,
        )

        if shifted_variable_index is not None:
            matches = np.flatnonzero(variable_indices == shifted_variable_index)
            if len(matches) > 0:
                var_reports = np.sum(alphas * centered_reports**2, axis=-1)
                posterior_yy = (
                    np.sum(alphas * self.support * centered_reports**2, axis=-1)
                    - posterior * var_reports
                ) / (self.sigma**4)
                shift_term = 2.0 * np.sum(
                    self._normal_weights * (-(posterior_y**2) + (ideal - posterior) * posterior_yy)
                )
                jacobian[int(matches[0])] += float(shift_term)
        return jacobian

    def expected_posterior(self, report: float, reports: np.ndarray) -> float:
        observed = report + self._normal_offsets
        posterior = self.posterior_mean(observed, reports)
        return float(np.sum(self._normal_weights * posterior))

    def utility(self, state_index: int, report: float, reports: np.ndarray) -> float:
        observed = report + self._normal_offsets
        posterior = self.posterior_mean(observed, reports)
        ideal = self.support[state_index] + self.beta
        loss = (posterior - ideal) ** 2
        return -float(np.sum(self._normal_weights * loss))

    def derivative(self, state_index: int, report: float, reports: np.ndarray, h: float = 1e-5) -> float:
        lo = max(0.0, report - h)
        hi = min(1.0, report + h)
        if hi <= lo:
            return 0.0
        return (self.utility(state_index, hi, reports) - self.utility(state_index, lo, reports)) / (hi - lo)

    def best_response(self, state_index: int, reports: np.ndarray) -> tuple[float, float]:
        result = minimize_scalar(
            lambda r: -self.utility(state_index, float(r), reports),
            bounds=(0.0, 1.0),
            method="bounded",
            options={"xatol": 1e-5},
        )
        endpoint_reports = np.array([0.0, 1.0, float(result.x)])
        endpoint_utils = np.array([self.utility(state_index, r, reports) for r in endpoint_reports])
        best_idx = int(np.argmax(endpoint_utils))
        return float(endpoint_reports[best_idx]), float(endpoint_utils[best_idx])


def _reports_from_pattern(n: int, t: int, t_prime: int, interior: np.ndarray) -> np.ndarray:
    reports = np.empty(n, dtype=float)
    q = n - t - t_prime
    if t > 0:
        reports[:t] = 0.0
    if q > 0:
        reports[t : t + q] = interior
    if t_prime > 0:
        reports[n - t_prime :] = 1.0
    return reports


def _candidate_residuals(
    x: np.ndarray,
    *,
    problem: NoisyGaussianScalarProblem,
    n: int,
    t: int,
    t_prime: int,
    monotonic_penalty: float,
) -> np.ndarray:
    q = n - t - t_prime
    reports = _reports_from_pattern(n, t, t_prime, x)
    residuals = [problem.utility_derivative(i, reports[i], reports) for i in range(t, t + q)]

    diffs = np.diff(reports)
    violations = np.maximum(-diffs, 0.0)
    if len(violations) > 0:
        residuals.extend(monotonic_penalty * violations)

    if t > 0:
        residuals.append(max(problem.utility_derivative(t - 1, 0.0, reports), 0.0))
    if t_prime > 0:
        residuals.append(min(problem.utility_derivative(n - t_prime, 1.0, reports), 0.0))
    return np.asarray(residuals, dtype=float)


def _candidate_jacobian(
    x: np.ndarray,
    *,
    problem: NoisyGaussianScalarProblem,
    n: int,
    t: int,
    t_prime: int,
    monotonic_penalty: float,
) -> np.ndarray:
    q = n - t - t_prime
    reports = _reports_from_pattern(n, t, t_prime, x)
    variable_indices = np.arange(t, t + q, dtype=int)
    rows: list[np.ndarray] = []

    for state_index in range(t, t + q):
        rows.append(
            problem.utility_derivative_report_jacobian(
                state_index,
                reports[state_index],
                reports,
                variable_indices=variable_indices,
                shifted_variable_index=state_index,
            )
        )

    diffs = np.diff(reports)
    for diff_index, diff in enumerate(diffs):
        row = np.zeros(q, dtype=float)
        if diff < 0.0:
            left = diff_index
            right = diff_index + 1
            if t <= left < t + q:
                row[left - t] += monotonic_penalty
            if t <= right < t + q:
                row[right - t] -= monotonic_penalty
        rows.append(row)

    if t > 0:
        derivative = problem.utility_derivative(t - 1, 0.0, reports)
        if derivative > 0.0:
            rows.append(
                problem.utility_derivative_report_jacobian(
                    t - 1,
                    0.0,
                    reports,
                    variable_indices=variable_indices,
                )
            )
        else:
            rows.append(np.zeros(q, dtype=float))
    if t_prime > 0:
        state_index = n - t_prime
        derivative = problem.utility_derivative(state_index, 1.0, reports)
        if derivative < 0.0:
            rows.append(
                problem.utility_derivative_report_jacobian(
                    state_index,
                    1.0,
                    reports,
                    variable_indices=variable_indices,
                )
            )
        else:
            rows.append(np.zeros(q, dtype=float))
    return np.vstack(rows) if rows else np.zeros((0, q), dtype=float)


def solve_noisy_gaussian_scalar(
    support: np.ndarray,
    probs: np.ndarray,
    *,
    beta: float,
    sigma: float,
    solver_restarts: int = 10,
    quadrature_points: int = 41,
    feasibility_tol: float = 1e-4,
    random_seed: int = 0,
    max_seconds: float | None = None,
    restart_until_timeout: bool = False,
) -> NoisyScalarSolution:
    support = np.asarray(support, dtype=float)
    probs = np.asarray(probs, dtype=float)
    n = len(support)
    if n < 2:
        raise ValueError("Noisy scalar solver requires at least two support points.")

    problem = NoisyGaussianScalarProblem(
        support,
        probs,
        beta=beta,
        sigma=sigma,
        quadrature_points=quadrature_points,
    )
    rng = np.random.default_rng(random_seed)
    best: NoisyScalarSolution | None = None
    verified_candidates = 0
    solver_attempts = 0
    started_at = time.perf_counter()
    timed_out = False
    restart_passes_completed = 0

    def _attempt_candidate(
        t: int,
        t_prime: int,
        q: int,
        x0: np.ndarray,
        *,
        enforce_timeout: bool = True,
    ) -> None:
        nonlocal best, solver_attempts, timed_out, verified_candidates
        if enforce_timeout and max_seconds is not None and time.perf_counter() - started_at >= max_seconds:
            timed_out = True
            return
        solver_attempts += 1
        if q == 0:
            reports = _reports_from_pattern(n, t, t_prime, x0)
            foc_residual_max = 0.0
        else:
            try:
                result = least_squares(
                    _candidate_residuals,
                    x0,
                    jac=_candidate_jacobian,
                    bounds=(np.full(q, 0.0), np.full(q, 1.0)),
                    args=(),
                    kwargs={
                        "problem": problem,
                        "n": n,
                        "t": t,
                        "t_prime": t_prime,
                        "monotonic_penalty": 10.0,
                    },
                    max_nfev=500,
                    xtol=1e-7,
                    ftol=1e-7,
                    gtol=1e-7,
                    tr_solver="exact" if q < 2 else "lsmr",
                )
            except (np.linalg.LinAlgError, ValueError, FloatingPointError, IndexError):
                return
            reports = _reports_from_pattern(n, t, t_prime, result.x)
            if np.any(np.diff(reports) < -1e-5):
                return
            foc = [problem.utility_derivative(i, reports[i], reports) for i in range(t, t + q)]
            foc_residual_max = float(np.max(np.abs(foc))) if foc else 0.0

        utilities = np.array([problem.utility(i, reports[i], reports) for i in range(n)])
        br_pairs = [problem.best_response(i, reports) for i in range(n)]
        br_reports = np.array([pair[0] for pair in br_pairs], dtype=float)
        br_utils = np.array([pair[1] for pair in br_pairs], dtype=float)
        violation = float(np.max(br_utils - utilities))
        if violation > feasibility_tol:
            return

        verified_candidates += 1
        objective = float(np.dot(problem.probs, utilities))
        expected_posteriors = np.array(
            [problem.expected_posterior(reports[i], reports) for i in range(n)],
            dtype=float,
        )
        candidate = NoisyScalarSolution(
            reports=reports,
            objective=objective,
            expected_posteriors=expected_posteriors,
            utilities=utilities,
            best_response_reports=br_reports,
            best_response_utilities=br_utils,
            best_response_violation=violation,
            foc_residual_max=foc_residual_max,
            verified_candidates=verified_candidates,
            solver_attempts=solver_attempts,
            solver_success=True,
            pattern=(t, t_prime),
            timed_out=False,
        )
        if best is None or candidate.objective > best.objective:
            best = candidate

    if restart_until_timeout:
        pass_index = 0
        while True:
            attempted_in_pass = False
            for t in range(n + 1):
                if timed_out:
                    break
                for t_prime in range(n - t + 1):
                    if timed_out:
                        break
                    q = n - t - t_prime
                    if q == 0:
                        if pass_index > 0:
                            continue
                        x0 = np.array([], dtype=float)
                    elif pass_index == 0:
                        x0 = np.linspace(0.0, 1.0, q + 2)[1:-1]
                    else:
                        x0 = np.sort(rng.uniform(0.02, 0.98, size=q))
                    attempted_in_pass = True
                    _attempt_candidate(
                        t,
                        t_prime,
                        q,
                        x0,
                        enforce_timeout=pass_index > 0,
                    )
            if attempted_in_pass:
                restart_passes_completed = pass_index + 1
            if timed_out:
                break
            pass_index += 1
            if max_seconds is None and pass_index >= max(1, solver_restarts):
                break
            if max_seconds is not None and time.perf_counter() - started_at >= max_seconds:
                timed_out = True
                break
    else:
        for t in range(n + 1):
            if timed_out:
                break
            for t_prime in range(n - t + 1):
                if timed_out:
                    break
                q = n - t - t_prime
                if q == 0:
                    interiors = [np.array([], dtype=float)]
                else:
                    base = np.linspace(0.0, 1.0, q + 2)[1:-1]
                    interiors = [base]
                    for _ in range(max(0, solver_restarts - 1)):
                        interiors.append(np.sort(rng.uniform(0.02, 0.98, size=q)))

                for x0 in interiors:
                    _attempt_candidate(t, t_prime, q, x0)
                    if timed_out:
                        break
        restart_passes_completed = max(1, solver_restarts)

    if best is None:
        mean = float(np.dot(probs / np.sum(probs), support))
        reports = np.full(n, mean, dtype=float)
        utilities = np.array([problem.utility(i, reports[i], reports) for i in range(n)])
        br_pairs = [problem.best_response(i, reports) for i in range(n)]
        br_reports = np.array([pair[0] for pair in br_pairs], dtype=float)
        br_utils = np.array([pair[1] for pair in br_pairs], dtype=float)
        best = NoisyScalarSolution(
            reports=reports,
            objective=float(np.dot(problem.probs, utilities)),
            expected_posteriors=np.full(n, mean, dtype=float),
            utilities=utilities,
            best_response_reports=br_reports,
            best_response_utilities=br_utils,
            best_response_violation=float(np.max(br_utils - utilities)),
            foc_residual_max=float("nan"),
            verified_candidates=0,
            solver_attempts=solver_attempts,
            solver_success=False,
            pattern=(n, 0),
            timed_out=timed_out,
            restart_passes=restart_passes_completed,
            restart_until_timeout=restart_until_timeout,
        )
    else:
        best.verified_candidates = verified_candidates
        best.solver_attempts = solver_attempts
        best.timed_out = timed_out
        best.restart_passes = restart_passes_completed
        best.restart_until_timeout = restart_until_timeout
    return best

"""Prior-specific report computations."""

from learning_w_coi.priors.gaussian import (
    FactorizedGaussianReport,
    GaussianScalarPartition,
    factorized_gaussian_report,
    find_finest_gaussian_partition,
    gaussian_partition_diagnostics,
)
from learning_w_coi.priors.finite import (
    FactorizedFiniteReport,
    FiniteScalarPartition,
    aggregate_support,
    empirical_s_prior_from_weight_bank,
    factorized_finite_report,
    finite_prior_block_stats,
    solve_finite_scalar_prior_dp,
)
from learning_w_coi.priors.geometry import decompose_weight, unit_vector
from learning_w_coi.priors.ic_repair import (
    batch_merge_ic_repair,
    reassign_then_merge_ic_repair,
)
from learning_w_coi.priors.noisy import (
    NoisyScalarSolution,
    compress_scalar_prior_quantiles,
    normalize_scalar_support,
    solve_noisy_gaussian_scalar,
)
from learning_w_coi.priors.uniform import FactorizedUniformReport, factorized_uniform_report
from learning_w_coi.priors.types import ICRepairResult, ReassignThenMergeResult

__all__ = [
    "FactorizedFiniteReport",
    "FactorizedGaussianReport",
    "FactorizedUniformReport",
    "FiniteScalarPartition",
    "GaussianScalarPartition",
    "ICRepairResult",
    "NoisyScalarSolution",
    "ReassignThenMergeResult",
    "aggregate_support",
    "batch_merge_ic_repair",
    "compress_scalar_prior_quantiles",
    "decompose_weight",
    "empirical_s_prior_from_weight_bank",
    "factorized_finite_report",
    "factorized_gaussian_report",
    "factorized_uniform_report",
    "finite_prior_block_stats",
    "find_finest_gaussian_partition",
    "gaussian_partition_diagnostics",
    "normalize_scalar_support",
    "reassign_then_merge_ic_repair",
    "solve_noisy_gaussian_scalar",
    "solve_finite_scalar_prior_dp",
    "unit_vector",
]

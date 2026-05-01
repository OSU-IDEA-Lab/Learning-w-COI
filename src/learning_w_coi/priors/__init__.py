"""Prior-specific report computations."""

from learning_w_coi.priors.gaussian import (
    FactorizedGaussianReport,
    GaussianScalarPartition,
    factorized_gaussian_report,
    find_finest_gaussian_partition,
    gaussian_partition_diagnostics,
)
from learning_w_coi.priors.geometry import decompose_weight, unit_vector
from learning_w_coi.priors.uniform import FactorizedUniformReport, factorized_uniform_report

__all__ = [
    "FactorizedGaussianReport",
    "FactorizedUniformReport",
    "GaussianScalarPartition",
    "decompose_weight",
    "factorized_gaussian_report",
    "factorized_uniform_report",
    "find_finest_gaussian_partition",
    "gaussian_partition_diagnostics",
    "unit_vector",
]

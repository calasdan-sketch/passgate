"""passgate — statistical pass^N reliability gate for evals."""

from .gate import GateResult, Round, compare, evaluate_rounds
from .stats import (
    fisher_exact_2x2,
    mcnemar_exact,
    min_trials,
    two_proportion_z,
    wilson_interval,
    wilson_lower,
)

__version__ = "0.2.2"
__all__ = [
    "Round",
    "GateResult",
    "evaluate_rounds",
    "compare",
    "wilson_lower",
    "wilson_interval",
    "two_proportion_z",
    "fisher_exact_2x2",
    "min_trials",
    "mcnemar_exact",
    "__version__",
]

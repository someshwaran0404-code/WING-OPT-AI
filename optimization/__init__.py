"""Optimization package: GA, DE, Bayesian, NSGA-II-lite and the legacy GA."""
from optimization.problem import (  # noqa: F401
    DesignVariable, Constraints, OptimizationProblem, CandidateEvaluation,
    OBJECTIVES, default_variables, jsonable,
)
from optimization.algorithms import (  # noqa: F401
    OptimizationOutput, run_ga as run_wide_ga, run_de, run_bayesian,
)
from optimization.multiobjective import (  # noqa: F401
    MultiObjectiveOutput, run_nsga2, MO_LABELS,
)
from optimization.legacy import run_ga  # noqa: F401  (preserved legacy signature)

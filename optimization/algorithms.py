"""Single-objective optimisers: Genetic Algorithm, Differential Evolution and
Gaussian-Process Bayesian optimisation (expected improvement).

All algorithms share the same ``OptimizationProblem`` contract (maximise
``evaluation.fitness`` over the unit hypercube) and return an
``OptimizationOutput`` with full convergence history and the best design.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
import json
import math
import time
import warnings
from typing import Any, Callable

import numpy as np

from optimization.problem import OptimizationProblem, CandidateEvaluation, jsonable

ProgressCallback = Callable[[dict[str, Any]], None]


@dataclass
class OptimizationOutput:
    algorithm: str
    algorithm_label: str
    problem_name: str
    objective: str
    objective_label: str
    best_design: dict[str, Any]
    best_flight: dict[str, Any]
    best_metrics: dict[str, Any]
    best_objective: float | None
    best_fitness: float
    feasible: bool
    violations: list[str]
    history: list[dict[str, Any]]
    top_candidates: list[dict[str, Any]]
    n_evaluations: int
    runtime_s: float
    seed: int
    settings: dict[str, Any]
    population_size: int | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    provenance: str = "PRELIMINARY_MODEL_OPTIMIZATION_ESTIMATE"
    disclaimer: str = (
        "Optimised using the preliminary aerodynamic model and user constraints only. "
        "Structural, flutter, aeroelastic, control and detailed compressibility checks are NOT performed."
    )

    def to_dict(self) -> dict[str, Any]:
        return jsonable(asdict(self))

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    def history_arrays(self) -> dict[str, list[float | None]]:
        return {
            "generation": [h.get("generation", 0) for h in self.history],
            "best_fitness": [h.get("best_fitness") for h in self.history],
            "best_objective": [h.get("best_objective") for h in self.history],
            "mean_fitness": [h.get("mean_fitness") for h in self.history],
            "feasible_fraction": [h.get("feasible_fraction") for h in self.history],
        }


def _safe_call(cb: ProgressCallback | None, record: dict[str, Any]) -> None:
    if cb is None:
        return
    try:
        cb(dict(record))
    except Exception:  # noqa: BLE001 - a UI callback must never kill an optimisation
        pass


def _record(generation: int, evals: list[CandidateEvaluation], n_evals: int) -> dict[str, Any]:
    fits = np.array([e.fitness for e in evals], dtype=float)
    best_i = int(np.argmax(fits))
    best = evals[best_i]
    feas = [e for e in evals if e.feasible]
    best_feas_obj = None
    if feas:
        best_feas_obj = float(max(e.objective for e in feas if e.objective is not None))
    return {
        "generation": int(generation),
        "best_fitness": float(best.fitness),
        "best_objective": float(best.objective) if best.objective is not None else None,
        "best_feasible_objective": best_feas_obj,
        "mean_fitness": float(np.mean(fits)),
        "feasible_fraction": float(len(feas) / max(1, len(evals))),
        "best_feasible": bool(best.feasible),
        "best_violations": list(best.violations),
        "n_evaluations": int(n_evals),
    }


def _top_candidates(archive: dict[bytes, CandidateEvaluation], n: int = 12) -> list[dict[str, Any]]:
    cand = sorted(archive.values(), key=lambda e: e.fitness, reverse=True)
    out: list[dict[str, Any]] = []
    seen_metrics: set[tuple] = set()
    for ev in cand:
        if ev.result is not None:
            sig = (round(ev.result.cl_cd, 2), round(ev.result.drag_n, 2), round(ev.result.lift_n, 1),
                   round(ev.design.span_m, 3), round(ev.design.root_chord_m, 3), ev.design.winglet_type)
            if sig in seen_metrics:
                continue
            seen_metrics.add(sig)
        out.append(ev.to_summary(rank=len(out) + 1))
        if len(out) >= n:
            break
    return out


def _build_output(algorithm: str, label: str, problem: OptimizationProblem, best: CandidateEvaluation,
                  archive: dict[bytes, CandidateEvaluation], history: list[dict[str, Any]],
                  settings: dict[str, Any], seed: int, runtime_s: float,
                  population_size: int | None) -> OptimizationOutput:
    return OptimizationOutput(
        algorithm=algorithm,
        algorithm_label=label,
        problem_name=problem.name,
        objective=problem.objective,
        objective_label=problem.objective_label,
        best_design=jsonable(best.design.to_dict()),
        best_flight=jsonable(best.flight.to_dict()),
        best_metrics=jsonable(best.metrics_dict()),
        best_objective=float(best.objective) if best.objective is not None else None,
        best_fitness=float(best.fitness),
        feasible=bool(best.feasible),
        violations=list(best.violations),
        history=jsonable(history),
        top_candidates=jsonable(_top_candidates(archive)),
        n_evaluations=int(problem.n_evaluations),
        runtime_s=float(runtime_s),
        seed=int(seed),
        settings=jsonable(settings),
        population_size=population_size,
    )


# ---------------------------------------------------------------------------
# Genetic Algorithm (real-coded, elitist, tournament selection, BLX crossover)
# ---------------------------------------------------------------------------
def run_ga(problem: OptimizationProblem, population_size: int = 40, generations: int = 40,
           crossover_rate: float = 0.85, mutation_rate: float = 0.18,
           mutation_scale: float = 0.12, elite_fraction: float = 0.10,
           tournament_size: int = 3, seed: int = 42,
           callback: ProgressCallback | None = None) -> OptimizationOutput:
    """Real-coded elitist genetic algorithm over the unit hypercube."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(int(seed))
    population_size = max(6, int(population_size))
    generations = max(1, int(generations))
    d = problem.dimension
    pop = rng.random((population_size, d))
    pop[0] = problem.base_vector()
    evals = [problem.evaluate(pop[i]) for i in range(population_size)]
    archive: dict[bytes, CandidateEvaluation] = {np.round(pop[i], 10).tobytes(): evals[i] for i in range(population_size)}
    history: list[dict[str, Any]] = []
    n_elite = max(1, min(population_size - 2, int(round(elite_fraction * population_size))))

    for gen in range(1, generations + 1):
        rec = _record(gen, evals, problem.n_evaluations)
        history.append(rec)
        _safe_call(callback, rec)
        if gen == generations:
            break
        fitness = np.array([e.fitness for e in evals], dtype=float)
        # -- elitism
        order = np.argsort(-fitness)
        new_pop = [pop[i].copy() for i in order[:n_elite]]
        sigma = mutation_scale * (1.0 - 0.70 * (gen - 1) / max(1, generations - 1)) + 0.01
        while len(new_pop) < population_size:
            # -- tournament selection
            def pick() -> np.ndarray:
                idx = rng.integers(0, population_size, size=max(2, int(tournament_size)))
                return pop[int(idx[np.argmax(fitness[idx])])]

            p1, p2 = pick(), pick()
            if rng.random() < crossover_rate:
                # BLX-alpha blend crossover (alpha = 0.30), per gene
                lo = np.minimum(p1, p2)
                hi = np.maximum(p1, p2)
                span = hi - lo
                a = 0.30
                child = rng.uniform(lo - a * span, hi + a * span)
            else:
                child = p1.copy()
            # -- Gaussian mutation, occasional uniform jump
            mask = rng.random(d) < mutation_rate
            if mask.any():
                child[mask] += rng.normal(0.0, sigma, size=int(mask.sum()))
            jump = rng.random(d) < 0.04
            if jump.any():
                child[jump] = rng.random(int(jump.sum()))
            new_pop.append(np.clip(child, 0.0, 1.0))
        pop = np.array(new_pop, dtype=float)
        evals = [problem.evaluate(pop[i]) for i in range(population_size)]
        for i in range(population_size):
            archive[np.round(pop[i], 10).tobytes()] = evals[i]

    best = max(evals, key=lambda e: e.fitness)
    settings = dict(population_size=population_size, generations=generations,
                    crossover_rate=crossover_rate, mutation_rate=mutation_rate,
                    mutation_scale=mutation_scale, elite_fraction=elite_fraction,
                    tournament_size=tournament_size, representation="unit hypercube [0,1]^d")
    return _build_output("ga", "Genetic Algorithm (real-coded, elitist)", problem, best, archive,
                         history, settings, seed, time.perf_counter() - t0, population_size)


# ---------------------------------------------------------------------------
# Differential Evolution (DE/rand/1/bin with dithering)
# ---------------------------------------------------------------------------
def run_de(problem: OptimizationProblem, population_size: int = 40, generations: int = 50,
           F: float = 0.6, CR: float = 0.9, dither: float = 0.05,
           seed: int = 42, callback: ProgressCallback | None = None) -> OptimizationOutput:
    """Classic DE/rand/1/bin with jittered mutation factor."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(int(seed))
    population_size = max(6, int(population_size))
    generations = max(1, int(generations))
    d = problem.dimension
    pop = rng.random((population_size, d))
    pop[0] = problem.base_vector()
    evals = [problem.evaluate(pop[i]) for i in range(population_size)]
    archive: dict[bytes, CandidateEvaluation] = {np.round(pop[i], 10).tobytes(): evals[i] for i in range(population_size)}
    history: list[dict[str, Any]] = []
    F = float(F)
    CR = float(CR)

    for gen in range(1, generations + 1):
        rec = _record(gen, evals, problem.n_evaluations)
        history.append(rec)
        _safe_call(callback, rec)
        if gen == generations:
            break
        new_pop = pop.copy()
        new_evals = list(evals)
        for i in range(population_size):
            # pick three distinct indices different from i
            candidates = np.delete(np.arange(population_size), i)
            r1, r2, r3 = rng.choice(candidates, size=3, replace=False)
            F_i = float(np.clip(F + dither * rng.normal(), 0.1, 1.0))
            mutant = pop[r1] + F_i * (pop[r2] - pop[r3])
            # bouncing repair into [0, 1]
            mutant = np.where(mutant < 0.0, -mutant, mutant)
            mutant = np.where(mutant > 1.0, 2.0 - mutant, mutant)
            mutant = np.clip(mutant, 0.0, 1.0)
            trial = pop[i].copy()
            mask = rng.random(d) < CR
            j_rand = int(rng.integers(0, d))
            mask[j_rand] = True
            trial[mask] = mutant[mask]
            ev = problem.evaluate(trial)
            if ev.fitness > evals[i].fitness:
                new_pop[i] = trial
                new_evals[i] = ev
            archive[np.round(trial, 10).tobytes()] = ev
            archive[np.round(pop[i], 10).tobytes()] = evals[i]
        pop, evals = new_pop, new_evals
        best = max(evals, key=lambda e: e.fitness)
        archive[np.round(best.vector, 10).tobytes()] = best

    best = max(evals, key=lambda e: e.fitness)
    settings = dict(population_size=population_size, generations=generations, F=F, CR=CR,
                    dither=dither, strategy="DE/rand/1/bin", representation="unit hypercube [0,1]^d")
    return _build_output("de", "Differential Evolution (DE/rand/1/bin)", problem, best, archive,
                         history, settings, seed, time.perf_counter() - t0, population_size)


# ---------------------------------------------------------------------------
# Bayesian optimisation: Gaussian Process + Expected Improvement
# ---------------------------------------------------------------------------
def _expected_improvement(mu: np.ndarray, sigma: np.ndarray, best: float, xi: float = 0.01) -> np.ndarray:
    from scipy.stats import norm

    sigma_safe = np.maximum(sigma, 1e-12)
    imp = mu - best - xi
    z = imp / sigma_safe
    ei = imp * norm.cdf(z) + sigma_safe * norm.pdf(z)
    return np.maximum(ei, 0.0)


def run_bayesian(problem: OptimizationProblem, n_init: int = 24, n_iter: int = 24,
                 candidate_pool: int = 3072, xi: float = 0.01, seed: int = 42,
                 callback: ProgressCallback | None = None) -> OptimizationOutput:
    """GP-EI Bayesian optimisation (sklearn GaussianProcessRegressor, Matern 5/2)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(int(seed))
    try:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Bayesian optimisation needs scikit-learn: {exc}") from exc

    d = problem.dimension
    n_init = max(6, int(n_init))
    n_iter = max(1, int(n_iter))
    X = rng.random((n_init, d))
    X[0] = problem.base_vector()
    evals: list[CandidateEvaluation] = []
    archive: dict[bytes, CandidateEvaluation] = {}
    for i in range(n_init):
        ev = problem.evaluate(X[i])
        evals.append(ev)
        archive[np.round(X[i], 10).tobytes()] = ev
    history: list[dict[str, Any]] = [_record(0, evals, problem.n_evaluations)]
    kernel = ConstantKernel(1.0, (1e-2, 1e3)) * Matern(
        length_scale=np.full(d, 0.35), length_scale_bounds=(1e-2, 20.0), nu=2.5
    ) + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-8, 1e-1))
    best_ev = max(evals, key=lambda e: e.fitness)

    for it in range(1, n_iter + 1):
        y = np.array([e.fitness for e in evals], dtype=float)
        # If everything is identical (e.g. every sample infeasible with same penalty) add tiny jitter
        if np.std(y) < 1e-12:
            y = y + rng.normal(0.0, 1e-6, size=len(y))
        gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True,
                                      n_restarts_optimizer=0, random_state=int(seed) + it)
        try:
            from sklearn.exceptions import ConvergenceWarning
            with warnings.catch_warnings():
                # Kernel hyperparameter bounds warnings are common because the
                # penalty-based fitness surface is flat over large regions.
                warnings.simplefilter("ignore", category=ConvergenceWarning)
                gp.fit(X, y)
        except Exception:  # noqa: BLE001 - fall back to random exploration step
            gp = None
        # Candidate set: global random + multi-scale local search around the incumbent best
        best_x = best_ev.vector
        pool = [rng.random((candidate_pool, d))]
        for scale, count in ((0.15, 512), (0.06, 512), (0.02, 256)):
            pool.append(np.clip(best_x + rng.normal(0.0, scale, size=(count, d)), 0.0, 1.0))
        top_idx = np.argsort(-y)[:5]
        for idx in top_idx:
            pool.append(np.clip(X[idx] + rng.normal(0.0, 0.04, size=(128, d)), 0.0, 1.0))
        cand = np.vstack(pool)
        if gp is not None:
            mu, sigma = gp.predict(cand, return_std=True)
            ei = _expected_improvement(mu, sigma, float(np.max(y)), xi)
            order = np.argsort(-ei)
            x_next = None
            for idx in order[:200]:
                key = np.round(cand[idx], 10).tobytes()
                if key not in archive:
                    x_next = cand[idx]
                    break
            if x_next is None:
                x_next = cand[int(order[0])]
        else:
            x_next = rng.random(d)
        ev = problem.evaluate(x_next)
        X = np.vstack([X, x_next])
        evals.append(ev)
        archive[np.round(x_next, 10).tobytes()] = ev
        if ev.fitness > best_ev.fitness:
            best_ev = ev
        rec = _record(it, evals, problem.n_evaluations)
        history.append(rec)
        _safe_call(callback, rec)

    best = max(evals, key=lambda e: e.fitness)
    settings = dict(n_init=n_init, n_iter=n_iter, candidate_pool=candidate_pool, xi=xi,
                    acquisition="Expected Improvement", surrogate="Gaussian Process (Matern nu=2.5 + WhiteKernel)",
                    initial_design="uniform random (first sample = base design)")
    return _build_output("bayesian", "Bayesian Optimisation (GP-EI)", problem, best, archive,
                         history, settings, seed, time.perf_counter() - t0, None)

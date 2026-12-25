"""Multi-objective wing optimisation (NSGA-II-lite, constrained).

Objectives (minimise both internally, reported as L/D max and area min):
    f1 = -L/D        (maximise cruise efficiency)
    f2 = +Area [m2]  (minimise wing reference area)

Constraint handling uses feasibility-first domination:
    feasible dominates infeasible; among infeasible, lower total constraint
    violation dominates; among feasible, standard Pareto dominance applies.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
import json
import time
from typing import Any, Callable

import numpy as np

from optimization.problem import OptimizationProblem, CandidateEvaluation, jsonable

MO_LABELS = {
    "objectives": ["f1 = -L/D (minimise, i.e. maximise L/D)", "f2 = Area [m2] (minimise)"],
    "display_objectives": ["L/D", "Area [m2]"],
}


@dataclass
class MOIndividual:
    u: np.ndarray
    ev: CandidateEvaluation
    rank: int = 0
    crowding: float = 0.0

    @property
    def feasible(self) -> bool:
        return self.ev.feasible

    @property
    def violation(self) -> float:
        return self.ev.violation_norm

    def f(self) -> np.ndarray:
        if self.ev.result is None:
            return np.array([1e9, 1e9], dtype=float)
        return np.array([-float(self.ev.result.cl_cd), float(self.ev.result.area_m2)], dtype=float)


def _dominates(a: MOIndividual, b: MOIndividual) -> bool:
    if a.feasible and not b.feasible:
        return True
    if (not a.feasible) and b.feasible:
        return False
    if (not a.feasible) and (not b.feasible):
        return a.violation < b.violation - 1e-12
    fa, fb = a.f(), b.f()
    return bool(np.all(fa <= fb + 1e-12) and np.any(fa < fb - 1e-12))


def _fast_nondominated_sort(pop: list[MOIndividual]) -> list[list[int]]:
    n = len(pop)
    dominated_by: list[list[int]] = [[] for _ in range(n)]
    dom_count = np.zeros(n, dtype=int)
    fronts: list[list[int]] = [[]]
    eps = 1e-12
    for p in range(n):
        # Explicit pairwise loop for clarity and correctness on small populations
        for q in range(n):
            if p == q:
                continue
            if _dominates(pop[p], pop[q]):
                dominated_by[p].append(q)
            elif _dominates(pop[q], pop[p]):
                dom_count[p] += 1
        if dom_count[p] == 0:
            pop[p].rank = 0
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        nxt: list[int] = []
        for p in fronts[i]:
            for q in dominated_by[p]:
                dom_count[q] -= 1
                if dom_count[q] == 0:
                    pop[q].rank = i + 1
                    nxt.append(q)
        if nxt:
            fronts.append(nxt)
        i += 1
    return fronts


def _assign_crowding(pop: list[MOIndividual], fronts: list[list[int]]) -> None:
    for ind in pop:
        ind.crowding = 0.0
    for front in fronts:
        if not front:
            continue
        if len(front) <= 2:
            for i in front:
                pop[i].crowding = float("inf")
            continue
        F = np.array([pop[i].f() for i in front], dtype=float)
        d = F.shape[1]
        dist = np.zeros(len(front), dtype=float)
        for m in range(d):
            order = np.argsort(F[:, m], kind="stable")
            dist[order[0]] = float("inf")
            dist[order[-1]] = float("inf")
            fmin, fmax = float(F[order[0], m]), float(F[order[-1], m])
            span = fmax - fmin
            if span <= 1e-15:
                continue
            for k in range(1, len(front) - 1):
                dist[order[k]] += (F[order[k + 1], m] - F[order[k - 1], m]) / span
        for k, i in enumerate(front):
            pop[i].crowding = float(dist[k])


def _sbx(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator,
         eta: float = 15.0, prob: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
    c1, c2 = p1.copy(), p2.copy()
    if rng.random() > prob:
        return c1, c2
    for j in range(len(p1)):
        if rng.random() < 0.5 and abs(p1[j] - p2[j]) > 1e-12:
            y1, y2 = (p1[j], p2[j]) if p1[j] <= p2[j] else (p2[j], p1[j])
            u = rng.random()
            beta = (2.0 * u) ** (1.0 / (eta + 1.0)) if u <= 0.5 else (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta + 1.0))
            v1 = 0.5 * ((1.0 + beta) * y1 + (1.0 - beta) * y2)
            v2 = 0.5 * ((1.0 - beta) * y1 + (1.0 + beta) * y2)
            v1, v2 = float(np.clip(v1, 0.0, 1.0)), float(np.clip(v2, 0.0, 1.0))
            if rng.random() < 0.5:
                v1, v2 = v2, v1
            c1[j], c2[j] = v1, v2
    return c1, c2


def _poly_mutation(c: np.ndarray, rng: np.random.Generator,
                   eta: float = 20.0, prob: float | None = None) -> np.ndarray:
    out = c.copy()
    p = (1.0 / len(out)) if prob is None else prob
    for j in range(len(out)):
        if rng.random() < p:
            u = rng.random()
            delta = (2.0 * u) ** (1.0 / (eta + 1.0)) - 1.0 if u < 0.5 else 1.0 - (2.0 * (1.0 - u)) ** (1.0 / (eta + 1.0))
            out[j] = float(np.clip(out[j] + delta, 0.0, 1.0))
    return out


def _tournament(pop: list[MOIndividual], rng: np.random.Generator) -> MOIndividual:
    a, b = rng.integers(0, len(pop), size=2)
    ia, ib = pop[int(a)], pop[int(b)]
    if ia.rank != ib.rank:
        return ia if ia.rank < ib.rank else ib
    if ia.crowding != ib.crowding:
        return ia if ia.crowding > ib.crowding else ib
    return ia if rng.random() < 0.5 else ib


def _front_summary(pop: list[MOIndividual]) -> list[dict[str, Any]]:
    front = [ind for ind in pop if ind.rank == 0]
    feasible = [ind for ind in front if ind.feasible]
    chosen = feasible if feasible else front
    # sort by Area ascending, then L/D descending
    chosen = sorted(chosen, key=lambda ind: (ind.ev.result.area_m2 if ind.ev.result else 1e9,
                                             -(ind.ev.result.cl_cd if ind.ev.result else -1e9)))
    out: list[dict[str, Any]] = []
    seen: set[tuple] = set()
    for ind in chosen:
        r = ind.ev.result
        sig = (round(r.area_m2, 4), round(r.cl_cd, 3)) if r else (0, 0)
        if sig in seen:
            continue
        seen.add(sig)
        out.append({
            "index": len(out) + 1,
            "feasible": bool(ind.feasible),
            "violations": list(ind.ev.violations),
            "ld": float(r.cl_cd) if r else None,
            "area_m2": float(r.area_m2) if r else None,
            "lift_n": float(r.lift_n) if r else None,
            "drag_n": float(r.drag_n) if r else None,
            "metrics": ind.ev.metrics_dict(),
            "design": jsonable(ind.ev.design.to_dict()),
            "flight": jsonable(ind.ev.flight.to_dict()),
            "objectives_min": [float(v) for v in ind.f()],
        })
        if len(out) >= 30:
            break
    return out


@dataclass
class MultiObjectiveOutput:
    algorithm: str
    algorithm_label: str
    problem_name: str
    front: list[dict[str, Any]]
    front_size: int
    history: list[dict[str, Any]]
    n_evaluations: int
    runtime_s: float
    seed: int
    settings: dict[str, Any]
    objectives: dict[str, Any] = field(default_factory=lambda: dict(MO_LABELS))
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    provenance: str = "PRELIMINARY_MODEL_MULTIOBJECTIVE_ESTIMATE"
    disclaimer: str = (
        "Pareto front computed with the preliminary aerodynamic model and user constraints. "
        "It shows the trade-off between L/D and wing area only within the sampled variable bounds; "
        "structural and aeroelastic feasibility are not assessed."
    )

    def to_dict(self) -> dict[str, Any]:
        return jsonable(asdict(self))

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    def front_arrays(self) -> dict[str, list[float]]:
        return {
            "ld": [float(p["ld"]) for p in self.front if p.get("ld") is not None],
            "area_m2": [float(p["area_m2"]) for p in self.front if p.get("area_m2") is not None],
        }


def run_nsga2(problem: OptimizationProblem, population_size: int = 48, generations: int = 30,
              crossover_prob: float = 0.9, eta_c: float = 15.0, eta_m: float = 20.0,
              seed: int = 42, callback: Callable[[dict[str, Any]], None] | None = None
              ) -> MultiObjectiveOutput:
    """Constrained NSGA-II-lite for the (L/D max, Area min) trade-off."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(int(seed))
    N = max(8, int(population_size))
    generations = max(1, int(generations))
    d = problem.dimension

    def make(u: np.ndarray) -> MOIndividual:
        return MOIndividual(u=np.clip(np.asarray(u, dtype=float), 0.0, 1.0), ev=problem.evaluate(u))

    pop = [make(u) for u in rng.random((N, d))]
    pop[0] = make(problem.base_vector())
    fronts = _fast_nondominated_sort(pop)
    _assign_crowding(pop, fronts)
    history: list[dict[str, Any]] = []

    for gen in range(1, generations + 1):
        feas = [ind for ind in pop if ind.feasible]
        rec = {
            "generation": int(gen),
            "front_size": int(len(fronts[0])) if fronts else 0,
            "feasible_front_size": int(sum(1 for ind in (fronts[0] if fronts else []) if pop[ind].feasible)),
            "feasible_fraction": float(len(feas) / max(1, len(pop))),
            "best_ld": float(max((ind.ev.result.cl_cd for ind in feas if ind.ev.result), default=float("nan"))),
            "min_area_m2": float(min((ind.ev.result.area_m2 for ind in feas if ind.ev.result), default=float("nan"))),
            "n_evaluations": int(problem.n_evaluations),
        }
        # NaN → None for JSON
        for k in ("best_ld", "min_area_m2"):
            if isinstance(rec[k], float) and not np.isfinite(rec[k]):
                rec[k] = None
        history.append(rec)
        if callback is not None:
            try:
                callback(dict(rec))
            except Exception:  # noqa: BLE001
                pass
        if gen == generations:
            break
        # ---- offspring
        offspring: list[MOIndividual] = []
        while len(offspring) < N:
            p1 = _tournament(pop, rng)
            p2 = _tournament(pop, rng)
            c1, c2 = _sbx(p1.u, p2.u, rng, eta=eta_c, prob=crossover_prob)
            c1 = _poly_mutation(c1, rng, eta=eta_m)
            c2 = _poly_mutation(c2, rng, eta=eta_m)
            offspring.append(make(c1))
            if len(offspring) < N:
                offspring.append(make(c2))
        # ---- environmental selection (mu + lambda)
        combined = pop + offspring
        fronts_c = _fast_nondominated_sort(combined)
        _assign_crowding(combined, fronts_c)
        new_pop: list[MOIndividual] = []
        for front in fronts_c:
            if len(new_pop) + len(front) <= N:
                new_pop.extend(combined[i] for i in front)
            else:
                remaining = N - len(new_pop)
                order = sorted(front, key=lambda i: combined[i].crowding, reverse=True)
                new_pop.extend(combined[i] for i in order[:remaining])
                break
            if len(new_pop) >= N:
                break
        pop = new_pop
        fronts = _fast_nondominated_sort(pop)
        _assign_crowding(pop, fronts)

    front = _front_summary(pop)
    settings = dict(population_size=N, generations=generations, crossover_prob=crossover_prob,
                    eta_c=eta_c, eta_m=eta_m, selection="binary tournament on (rank, crowding)",
                    environmental_selection="mu+lambda non-dominated sorting with crowding distance",
                    variation="SBX crossover + polynomial mutation on unit hypercube",
                    constraint_handling="feasibility-first constrained domination")
    del d
    return MultiObjectiveOutput(
        algorithm="nsga2_lite", algorithm_label="NSGA-II-lite (constrained, 2 objectives)",
        problem_name=problem.name, front=front, front_size=len(front), history=history,
        n_evaluations=int(problem.n_evaluations), runtime_s=float(time.perf_counter() - t0),
        seed=int(seed), settings=settings,
    )

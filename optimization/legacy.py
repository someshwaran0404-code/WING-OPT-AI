"""Preserved legacy Genetic Algorithm from the original AI UAV Optimizer.

This is the original ``optimizer/genetic_algorithm.py`` logic ported with the
same constants, operators, random-number call sequence, return value
``(best_history, best, result)`` and report output. The original file is kept
in ``legacy_migration/legacy_genetic_algorithm_original.py``.

Optimises ``[span, chord, aoa]`` for the simple legacy L/D model with the
legacy constraints. For the modern multi-variable optimiser see
``optimization.algorithms``.
"""
from __future__ import annotations

import random

from aerodynamics.legacy import evaluate_design

DEFAULT_POPULATION_SIZE = 30
DEFAULT_GENERATIONS = 50
MUTATION_RATE = 0.15

MIN_SPAN = 1.0
MAX_SPAN = 3.0
MIN_CHORD = 0.20
MAX_CHORD = 0.60
MIN_AOA = 2.0
MAX_AOA = 12.0

MIN_LIFT = 100.0
MIN_AREA = 0.40
MAX_AREA = 1.20
MIN_ASPECT_RATIO = 5.0
MAX_ASPECT_RATIO = 12.0


def random_individual():
    """Generate a random UAV wing design ``[span, chord, angle_of_attack]``."""
    return [
        random.uniform(MIN_SPAN, MAX_SPAN),
        random.uniform(MIN_CHORD, MAX_CHORD),
        random.uniform(MIN_AOA, MAX_AOA),
    ]


def check_constraints(individual, velocity=20.0):
    """Return ``(valid, result)`` for the legacy engineering constraints."""
    span, chord, aoa = individual
    if not (MIN_SPAN <= span <= MAX_SPAN):
        return False, None
    if not (MIN_CHORD <= chord <= MAX_CHORD):
        return False, None
    if not (MIN_AOA <= aoa <= MAX_AOA):
        return False, None
    result = evaluate_design(span=span, chord=chord, aoa_deg=aoa, velocity=velocity)
    area = result["Area"]
    aspect_ratio = result["Aspect Ratio"]
    lift = result["Lift"]
    if lift < MIN_LIFT:
        return False, result
    if area < MIN_AREA:
        return False, result
    if area > MAX_AREA:
        return False, result
    if aspect_ratio < MIN_ASPECT_RATIO:
        return False, result
    if aspect_ratio > MAX_ASPECT_RATIO:
        return False, result
    return True, result


def fitness(individual, velocity=20.0):
    """Legacy fitness = L/D, or 0 for invalid designs."""
    valid, result = check_constraints(individual, velocity)
    if not valid or result is None:
        return 0.0
    return float(result["L/D"])


def crossover(parent1, parent2):
    """Average two parent designs."""
    return [(a + b) / 2.0 for a, b in zip(parent1, parent2)]


def mutate(individual):
    """Randomly modify wing parameters with the legacy mutation operator."""
    if random.random() < MUTATION_RATE:
        individual[0] += random.uniform(-0.20, 0.20)
    if random.random() < MUTATION_RATE:
        individual[1] += random.uniform(-0.05, 0.05)
    if random.random() < MUTATION_RATE:
        individual[2] += random.uniform(-1.0, 1.0)
    individual[0] = min(max(individual[0], MIN_SPAN), MAX_SPAN)
    individual[1] = min(max(individual[1], MIN_CHORD), MAX_CHORD)
    individual[2] = min(max(individual[2], MIN_AOA), MAX_AOA)
    return individual


def create_valid_individual(velocity=20.0):
    """Generate a valid engineering design (legacy fallback behaviour)."""
    for _ in range(1000):
        individual = random_individual()
        valid, _ = check_constraints(individual, velocity)
        if valid:
            return individual
    fallback = [2.0, 0.35, 6.0]
    valid, _ = check_constraints(fallback, velocity)
    if valid:
        return fallback
    return fallback


def run_ga(population_size=DEFAULT_POPULATION_SIZE, generations=DEFAULT_GENERATIONS,
           velocity=20.0, initial_span=2.0, initial_chord=0.35, initial_aoa=6.0,
           verbose=True):
    """Run the original UAV wing genetic algorithm.

    Returns
    -------
    best_history : list[float]
        Best L/D value from every generation.
    best : list[float]
        Optimised ``[span, chord, aoa]``.
    result : dict
        Legacy aerodynamic result dictionary (``evaluate_design`` keys).
    """
    population_size = max(10, int(population_size))
    generations = max(1, int(generations))
    velocity = max(1.0, float(velocity))

    population = [create_valid_individual(velocity) for _ in range(population_size)]

    initial_design = [
        min(max(float(initial_span), MIN_SPAN), MAX_SPAN),
        min(max(float(initial_chord), MIN_CHORD), MAX_CHORD),
        min(max(float(initial_aoa), MIN_AOA), MAX_AOA),
    ]
    population[0] = initial_design
    best_history = []

    for generation in range(generations):
        population.sort(key=lambda individual: fitness(individual, velocity), reverse=True)
        best = population[0]
        best_score = fitness(best, velocity)
        best_history.append(best_score)

        if verbose:
            print(
                f"Generation {generation + 1:03d} | "
                f"Best L/D = {best_score:.3f} | "
                f"Span = {best[0]:.3f} m | "
                f"Chord = {best[1]:.3f} m | "
                f"AoA = {best[2]:.3f} deg"
            )

        elite_count = max(2, int(population_size * 0.15))
        elite_count = min(elite_count, population_size)
        new_population = [individual[:] for individual in population[:elite_count]]

        parent_count = max(2, int(population_size * 0.40))
        parent_count = min(parent_count, population_size)
        parents = population[:parent_count]

        attempts = 0
        max_attempts = population_size * 100
        while len(new_population) < population_size:
            attempts += 1
            if attempts > max_attempts:
                child = create_valid_individual(velocity)
                new_population.append(child)
                continue
            parent1 = random.choice(parents)
            parent2 = random.choice(parents)
            child = crossover(parent1, parent2)
            child = mutate(child)
            valid, _ = check_constraints(child, velocity)
            if valid:
                new_population.append(child)
        population = new_population

    population.sort(key=lambda individual: fitness(individual, velocity), reverse=True)
    best = population[0]
    result = evaluate_design(span=best[0], chord=best[1], aoa_deg=best[2], velocity=velocity)

    if verbose:
        print()
        print("======================================")
        print("       BEST UAV WING DESIGN")
        print("======================================")
        print(f"Span       : {best[0]:.3f} m")
        print(f"Chord      : {best[1]:.3f} m")
        print(f"AoA        : {best[2]:.3f} deg")
        print(f"Velocity   : {velocity:.2f} m/s")
        print(f"Area       : {result['Area']:.3f} m\u00b2")
        print(f"Aspect Ratio : {result['Aspect Ratio']:.3f}")
        print(f"CL         : {result['CL']:.3f}")
        print(f"CD         : {result['CD']:.4f}")
        print(f"Lift       : {result['Lift']:.2f} N")
        print(f"Drag       : {result['Drag']:.2f} N")
        print(f"L/D Ratio  : {result['L/D']:.2f}")
        print("======================================")

    return best_history, best, result

import random

from physics.aerodynamics import evaluate_design


# ============================================================
# DEFAULT GA SETTINGS
# ============================================================

DEFAULT_POPULATION_SIZE = 30
DEFAULT_GENERATIONS = 50

MUTATION_RATE = 0.15


# ============================================================
# WING DESIGN LIMITS
# ============================================================

MIN_SPAN = 1.0
MAX_SPAN = 3.0

MIN_CHORD = 0.20
MAX_CHORD = 0.60

MIN_AOA = 2.0
MAX_AOA = 12.0


# ============================================================
# ENGINEERING CONSTRAINTS
# ============================================================

# Minimum required lift
MIN_LIFT = 100.0       # N

# Wing area limits
MIN_AREA = 0.40        # m^2
MAX_AREA = 1.20        # m^2

# Aspect ratio limits
MIN_ASPECT_RATIO = 5.0
MAX_ASPECT_RATIO = 12.0


# ============================================================
# RANDOM INDIVIDUAL
# ============================================================

def random_individual():
    """
    Generate a random UAV wing design.

    Individual:
        [span, chord, angle_of_attack]
    """

    return [
        random.uniform(MIN_SPAN, MAX_SPAN),
        random.uniform(MIN_CHORD, MAX_CHORD),
        random.uniform(MIN_AOA, MAX_AOA)
    ]


# ============================================================
# CONSTRAINT CHECK
# ============================================================

def check_constraints(individual, velocity=20.0):
    """
    Check whether a wing design satisfies
    the engineering constraints.

    Returns
    -------
    valid : bool
        True if all constraints are satisfied.

    result : dict
        Aerodynamic analysis result.
    """

    span, chord, aoa = individual

    # --------------------------------------------------------
    # Basic geometry limits
    # --------------------------------------------------------

    if not (
        MIN_SPAN <= span <= MAX_SPAN
    ):
        return False, None

    if not (
        MIN_CHORD <= chord <= MAX_CHORD
    ):
        return False, None

    if not (
        MIN_AOA <= aoa <= MAX_AOA
    ):
        return False, None

    # --------------------------------------------------------
    # Aerodynamic analysis
    # --------------------------------------------------------

    result = evaluate_design(
        span=span,
        chord=chord,
        aoa_deg=aoa,
        velocity=velocity
    )

    area = result["Area"]
    aspect_ratio = result["Aspect Ratio"]
    lift = result["Lift"]

    # --------------------------------------------------------
    # Minimum lift
    # --------------------------------------------------------

    if lift < MIN_LIFT:
        return False, result

    # --------------------------------------------------------
    # Wing area
    # --------------------------------------------------------

    if area < MIN_AREA:
        return False, result

    if area > MAX_AREA:
        return False, result

    # --------------------------------------------------------
    # Aspect ratio
    # --------------------------------------------------------

    if aspect_ratio < MIN_ASPECT_RATIO:
        return False, result

    if aspect_ratio > MAX_ASPECT_RATIO:
        return False, result

    return True, result


# ============================================================
# FITNESS
# ============================================================

def fitness(individual, velocity=20.0):
    """
    Calculate fitness using L/D.

    Invalid designs receive zero fitness.
    """

    valid, result = check_constraints(
        individual,
        velocity
    )

    if not valid or result is None:
        return 0.0

    return float(result["L/D"])


# ============================================================
# CROSSOVER
# ============================================================

def crossover(parent1, parent2):
    """
    Average two parent designs to create a child.
    """

    child = []

    for a, b in zip(parent1, parent2):

        child.append(
            (a + b) / 2.0
        )

    return child


# ============================================================
# MUTATION
# ============================================================

def mutate(individual):
    """
    Randomly modify wing parameters.
    """

    # Span mutation
    if random.random() < MUTATION_RATE:

        individual[0] += random.uniform(
            -0.20,
            0.20
        )

    # Chord mutation
    if random.random() < MUTATION_RATE:

        individual[1] += random.uniform(
            -0.05,
            0.05
        )

    # AoA mutation
    if random.random() < MUTATION_RATE:

        individual[2] += random.uniform(
            -1.0,
            1.0
        )

    # --------------------------------------------------------
    # Keep values inside geometry limits
    # --------------------------------------------------------

    individual[0] = min(
        max(individual[0], MIN_SPAN),
        MAX_SPAN
    )

    individual[1] = min(
        max(individual[1], MIN_CHORD),
        MAX_CHORD
    )

    individual[2] = min(
        max(individual[2], MIN_AOA),
        MAX_AOA
    )

    return individual


# ============================================================
# CREATE VALID DESIGN
# ============================================================

def create_valid_individual(velocity=20.0):
    """
    Generate a valid engineering design.

    A maximum number of attempts prevents an
    infinite loop if the constraints are too strict.
    """

    for _ in range(1000):

        individual = random_individual()

        valid, _ = check_constraints(
            individual,
            velocity
        )

        if valid:
            return individual

    # --------------------------------------------------------
    # Fallback design
    # --------------------------------------------------------

    fallback = [
        2.0,
        0.35,
        6.0
    ]

    valid, _ = check_constraints(
        fallback,
        velocity
    )

    if valid:
        return fallback

    # If even the fallback is invalid,
    # return it so the GA can still run.
    return fallback


# ============================================================
# GENETIC ALGORITHM
# ============================================================

def run_ga(
    population_size=DEFAULT_POPULATION_SIZE,
    generations=DEFAULT_GENERATIONS,
    velocity=20.0,
    initial_span=2.0,
    initial_chord=0.35,
    initial_aoa=6.0
):
    """
    Run the UAV wing genetic algorithm.

    Parameters
    ----------
    population_size : int
        Number of designs in each generation.

    generations : int
        Number of optimization generations.

    velocity : float
        Flight velocity in m/s.

    initial_span : float
        Initial wing span.

    initial_chord : float
        Initial wing chord.

    initial_aoa : float
        Initial angle of attack.

    Returns
    -------
    best_history
        Best L/D value from every generation.

    best
        Optimized [span, chord, aoa].

    result
        Aerodynamic result dictionary.
    """

    # ========================================================
    # SAFETY CHECKS
    # ========================================================

    population_size = max(
        10,
        int(population_size)
    )

    generations = max(
        1,
        int(generations)
    )

    velocity = max(
        1.0,
        float(velocity)
    )

    # ========================================================
    # INITIAL POPULATION
    # ========================================================

    population = []

    for _ in range(population_size):

        population.append(
            create_valid_individual(
                velocity
            )
        )

    # ========================================================
    # USER INITIAL DESIGN
    # ========================================================

    initial_design = [

        min(
            max(
                float(initial_span),
                MIN_SPAN
            ),
            MAX_SPAN
        ),

        min(
            max(
                float(initial_chord),
                MIN_CHORD
            ),
            MAX_CHORD
        ),

        min(
            max(
                float(initial_aoa),
                MIN_AOA
            ),
            MAX_AOA
        )
    ]

    # Put initial design into population
    population[0] = initial_design

    # ========================================================
    # HISTORY
    # ========================================================

    best_history = []

    # ========================================================
    # GENERATIONS
    # ========================================================

    for generation in range(generations):

        # ----------------------------------------------------
        # Evaluate population
        # ----------------------------------------------------

        population.sort(
            key=lambda individual: fitness(
                individual,
                velocity
            ),
            reverse=True
        )

        # ----------------------------------------------------
        # Find best
        # ----------------------------------------------------

        best = population[0]

        best_score = fitness(
            best,
            velocity
        )

        best_history.append(
            best_score
        )

        # ----------------------------------------------------
        # Print generation
        # ----------------------------------------------------

        print(
            f"Generation {generation + 1:03d} | "
            f"Best L/D = {best_score:.3f} | "
            f"Span = {best[0]:.3f} m | "
            f"Chord = {best[1]:.3f} m | "
            f"AoA = {best[2]:.3f} deg"
        )

        # ----------------------------------------------------
        # Elitism
        # ----------------------------------------------------

        elite_count = max(
            2,
            int(population_size * 0.15)
        )

        elite_count = min(
            elite_count,
            population_size
        )

        new_population = [

            individual[:]

            for individual
            in population[:elite_count]

        ]

        # ----------------------------------------------------
        # Parent selection
        # ----------------------------------------------------

        parent_count = max(
            2,
            int(population_size * 0.40)
        )

        parent_count = min(
            parent_count,
            population_size
        )

        parents = population[
            :parent_count
        ]

        # ----------------------------------------------------
        # Generate children
        # ----------------------------------------------------

        attempts = 0

        max_attempts = population_size * 100

        while (
            len(new_population)
            < population_size
        ):

            attempts += 1

            if attempts > max_attempts:

                # If constraints become too restrictive,
                # generate a valid random design.

                child = create_valid_individual(
                    velocity
                )

                new_population.append(
                    child
                )

                continue

            # Choose parents

            parent1 = random.choice(
                parents
            )

            parent2 = random.choice(
                parents
            )

            # Crossover

            child = crossover(
                parent1,
                parent2
            )

            # Mutation

            child = mutate(
                child
            )

            # Check engineering constraints

            valid, _ = check_constraints(
                child,
                velocity
            )

            if valid:

                new_population.append(
                    child
                )

        population = new_population

    # ========================================================
    # FINAL BEST DESIGN
    # ========================================================

    population.sort(
        key=lambda individual: fitness(
            individual,
            velocity
        ),
        reverse=True
    )

    best = population[0]

    result = evaluate_design(
        span=best[0],
        chord=best[1],
        aoa_deg=best[2],
        velocity=velocity
    )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print()
    print(
        "======================================"
    )

    print(
        "       BEST UAV WING DESIGN"
    )

    print(
        "======================================"
    )

    print(
        f"Span       : "
        f"{best[0]:.3f} m"
    )

    print(
        f"Chord      : "
        f"{best[1]:.3f} m"
    )

    print(
        f"AoA        : "
        f"{best[2]:.3f} deg"
    )

    print(
        f"Velocity   : "
        f"{velocity:.2f} m/s"
    )

    print(
        f"Area       : "
        f"{result['Area']:.3f} m²"
    )

    print(
        f"Aspect Ratio : "
        f"{result['Aspect Ratio']:.3f}"
    )

    print(
        f"CL         : "
        f"{result['CL']:.3f}"
    )

    print(
        f"CD         : "
        f"{result['CD']:.4f}"
    )

    print(
        f"Lift       : "
        f"{result['Lift']:.2f} N"
    )

    print(
        f"Drag       : "
        f"{result['Drag']:.2f} N"
    )

    print(
        f"L/D Ratio  : "
        f"{result['L/D']:.2f}"
    )

    print(
        "======================================"
    )

    return (
        best_history,
        best,
        result
    )
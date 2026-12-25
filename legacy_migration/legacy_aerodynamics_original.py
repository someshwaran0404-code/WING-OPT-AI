import math

# Air density (kg/m^3)
RHO = 1.225

# Zero-lift drag coefficient
CD0 = 0.02

# Oswald efficiency factor
E = 0.85


def evaluate_design(span, chord, aoa_deg, velocity):
    """
    Evaluate wing performance.

    Parameters:
        span (m)
        chord (m)
        aoa_deg (degrees)
        velocity (m/s)

    Returns:
        Dictionary containing Lift, Drag, L/D ratio, etc.
    """

    # Wing area
    area = span * chord

    # Aspect ratio
    aspect_ratio = span ** 2 / area

    # Approximate lift coefficient
    cl = 0.11 * aoa_deg

    # Drag coefficient
    cd = CD0 + (cl ** 2) / (math.pi * E * aspect_ratio)

    # Lift
    lift = 0.5 * RHO * velocity ** 2 * area * cl

    # Drag
    drag = 0.5 * RHO * velocity ** 2 * area * cd

    # Lift-to-drag ratio
    if drag != 0:
        ld_ratio = lift / drag
    else:
        ld_ratio = 0

    return {
        "Area": area,
        "Aspect Ratio": aspect_ratio,
        "CL": cl,
        "CD": cd,
        "Lift": lift,
        "Drag": drag,
        "L/D": ld_ratio
    }

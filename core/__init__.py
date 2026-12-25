"""Core package: constants, atmosphere, units, models and logging."""
from core.constants import *  # noqa: F401,F403
from core.atmosphere import (  # noqa: F401
    AtmosphereState, isa_atmosphere, dynamic_pressure, mach_number,
    reynolds_number, geometric_to_geopotential, geopotential_to_geometric,
)
from core.models import (  # noqa: F401
    WingDesign, FlightCondition, AeroResult, ValidationError,
    AI_FEATURES, AI_TARGETS, result_to_json,
)
from core.units import convert, UnitError, deg_to_rad, rad_to_deg  # noqa: F401
from core.logging_config import setup_logging, get_logger  # noqa: F401

__version__ = "2.0.0"
APP_NAME = "WING-OPT AI"

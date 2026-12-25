"""Shared pytest configuration and fixtures for WING-OPT AI."""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

warnings.filterwarnings("ignore")

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture()
def uav_design():
    from core.models import WingDesign

    return WingDesign.preset("UAV")


@pytest.fixture()
def flight():
    from core.models import FlightCondition

    return FlightCondition(20.0, 200.0, 5.0)


@pytest.fixture()
def uav_result(uav_design, flight):
    from aerodynamics.solver import analyze

    return analyze(uav_design, flight)


@pytest.fixture()
def tmp_store(tmp_path):
    from database.db import ProjectStore

    return ProjectStore(tmp_path / "test.sqlite3")

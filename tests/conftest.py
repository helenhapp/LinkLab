"""Спільні фікстури для локальної верифікації фізичного ядра та експорту LinkLab."""

from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import build_setup, load_config  # noqa: E402
from models import ExperimentSetup  # noqa: E402


@pytest.fixture
def make_setup():
    """Фабрика ExperimentSetup поверх базового конфігу проєкту з точковими перевизначеннями."""
    base_cfg_path = PROJECT_ROOT / "configs" / "set1_compare_n5.json"

    def _factory(**overrides: Any) -> ExperimentSetup:
        overrides.setdefault("scenario", "single")
        cfg = load_config(base_cfg_path, overrides)
        return build_setup(cfg)

    return _factory


@pytest.fixture
def sample_manipulator_record():
    """Мінімальний об'єкт-замінник ManipulatorRecord для тестів експорту."""
    return SimpleNamespace(
        id=1,
        name="Test Manipulator",
        link_1_length=0.8,
        link_2_length=0.5,
        diameter_outer=0.1,
        diameter_inner=0.094,
        material_density=7850.0,
        c1_min=0.0,
        c1_max=50.0,
        theta1_min=0.0,
        theta1_max=1.5707963,
        k1_min=0.0,
        k1_max=10.0,
        c2_min=0.0,
        c2_max=25.0,
        theta2_min=0.0,
        theta2_max=3.1415927,
        k2_min=0.0,
        k2_max=5.0,
    )
    
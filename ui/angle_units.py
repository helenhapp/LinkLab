"""Утиліти перетворення та форматування одиниць вимірювання кутів (° ↔ рад)."""

import math

ANGLE_DEG = "deg"
ANGLE_RAD = "rad"
VALID_ANGLE_UNITS = (ANGLE_DEG, ANGLE_RAD)


def normalize_angle_unit(unit: str | None) -> str:
    """Повертає коректний ключ одиниць ('deg' або 'rad')."""
    return ANGLE_RAD if unit == ANGLE_RAD else ANGLE_DEG


def angle_symbol(unit: str) -> str:
    return "рад" if unit == ANGLE_RAD else "°"


def velocity_symbol(unit: str) -> str:
    return "рад/с" if unit == ANGLE_RAD else "°/с"


def rad_to_display(rad: float, unit: str) -> float:
    return float(rad) if unit == ANGLE_RAD else math.degrees(float(rad))


def display_to_rad(val: float, unit: str) -> float:
    return float(val) if unit == ANGLE_RAD else math.radians(float(val))


def convert_angle(val: float, from_unit: str, to_unit: str) -> float:
    if from_unit == to_unit:
        return float(val)
    return rad_to_display(display_to_rad(val, from_unit), to_unit)


def round_angle_for_input(val: float, unit: str) -> float:
    """Акуратно округлює кут для поля вводу (без -0.0 і зайвих знаків)."""
    decimals = 4 if unit == ANGLE_RAD else 2
    rounded = round(float(val), decimals)
    if abs(rounded) < 10 ** (-decimals):
        return 0.0
    return rounded


def format_angle_value(rad: float, unit: str, decimals_deg: int = 2, decimals_rad: int = 4) -> str:
    """Форматує кут (переданий у радіанах) для відображення без зайвих нулів."""
    val = rad_to_display(rad, unit)
    decimals = decimals_rad if unit == ANGLE_RAD else decimals_deg
    rounded = round(val, decimals)
    if abs(rounded) < 10 ** (-decimals):
        rounded = 0.0
    text = f"{rounded:.{decimals}f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text

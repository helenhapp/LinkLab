"""Завантаження, перевірка та розгортання конфігурації експерименту.

Налаштування збираються з трьох джерел, кожне наступне перекриває попереднє:
    DEFAULT_CONFIG  ->  JSON-файл  ->  прапорці командного рядка.
Потім функція build_setup перетворює конфігурацію (де можуть бути назви пресетів
і словники) на готові об'єкти для розрахунку.
"""

import copy
import json
import os

import numpy as np

from cases import ANGLE_SETS, DRIVE_SETUPS, MANIPULATORS
from models import (BoundaryAngles, ExperimentSetup, ManipulatorParams, OperationConfig,
                    PassiveDrive, PassiveDriveSetup, TrajectoryLimits)
from optimization import OptimizerOptions

DEFAULT_CONFIG = {
    "scenario": "single",  # "single" | "comparison" | "table"
    "manipulator": "standard_steel",  # назва пресету з cases.py або словник
    "angle_set": "Set_1",  # назва пресету з cases.py або словник
    "mode": "phase1",  # "phase1" | "phase2" | "cycle"
    "T_1": 4.0,
    "T_2": 2.0,
    "payload_mass": 4.0,
    "g": 9.81,
    "n_harmonics": 5,
    "n_values": [1, 2, 3, 4, 5],
    "drive_setup": "standard",  # назва пресету з cases.py або словник
    "use_drive_1": None,  # None -> False для single, True для comparison і table
    "use_drive_2": None,
    "limits": None,  # необов'язкові обмеження на рух (словник), див. resolve_limits
    "restarts": 0,  # додаткові випадкові старти оптимізатора (0 — без них)
    "seed": None,  # зерно випадкових стартів (None — щоразу нове)
    "start_scale": 0.1,  # σ випадкових гармонік, рад
    "num_points": 200,
    "time_step": 0.5,
    "results_dir": "results",
    "save_results": True,
    "show_plots": False,
    "print_coefficients": True,  # друкувати в терміналі таблиці коефіцієнтів (у report.txt вони є завжди)
}

VALID_SCENARIOS = ("single", "comparison", "table")
VALID_MODES = ("phase1", "phase2", "cycle")


# ---------------------------------------------------------------------------
# Дрібні допоміжні перевірки
# ---------------------------------------------------------------------------
def is_int(value):
    """Ціле число (True/False за ціле не вважаємо)."""
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(value):
    """Число int або float (True/False за число не вважаємо)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check_number(value, name):
    """Повертає value як float; якщо це не число — кидає зрозумілу помилку."""
    if not is_number(value):
        raise ValueError("Значення '" + name + "' має бути числом.")
    return float(value)


def check_unknown_keys(data, allowed, where):
    """Кидає помилку, якщо у словнику data є ключі, яких немає у списку allowed."""
    for key in data:
        if key not in allowed:
            raise ValueError("Невідоме поле '" + str(key) + "' у " + where + ". Допустимі: " + str(sorted(allowed)))


def read_number(data, name, default):
    """Число з data[name]; якщо ключа немає — default."""
    if name in data:
        return check_number(data[name], name)
    return default


def read_angle(data, name, default, where):
    """Кут із ключа name (радіани) або name_deg (градуси). Повертає радіани; якщо ключів немає — default."""
    name_deg = name + "_deg"
    if name in data and name_deg in data:
        raise ValueError("Конфлікт у " + where + ": '" + name + "' і '" + name_deg + "' задані одночасно.")
    if name in data:
        return check_number(data[name], name)
    if name_deg in data:
        return float(np.radians(check_number(data[name_deg], name_deg)))
    return default


def check_pair(value, name):
    """Перевіряє, що value — пара чисел [min, max]; повертає (min, max) як float."""
    if not isinstance(value, (list, tuple)) or len(value) != 2 or not is_number(value[0]) or not is_number(value[1]):
        raise ValueError("Поле '" + name + "' має бути парою чисел [min, max].")
    return float(value[0]), float(value[1])


def read_pair(data, name, default, allow_degrees, where):
    """Пара [min, max] із ключа name або (якщо allow_degrees) name_deg у градусах. Результат — у радіанах для _deg."""
    name_deg = name + "_deg"
    if allow_degrees and name in data and name_deg in data:
        raise ValueError("Конфлікт у " + where + ": '" + name + "' і '" + name_deg + "' задані одночасно.")
    if name in data:
        return check_pair(data[name], name)
    if allow_degrees and name_deg in data:
        lo, hi = check_pair(data[name_deg], name_deg)
        return float(np.radians(lo)), float(np.radians(hi))
    return default


def lookup_preset(presets, name, what):
    """Знаходить пресет за назвою; якщо його немає — кидає помилку з переліком доступних."""
    if name not in presets:
        raise ValueError("Невідомий " + what + " '" + str(name) + "'. Доступні: " + str(list(presets)))
    return presets[name]


# ---------------------------------------------------------------------------
# Завантаження й перевірка конфігурації
# ---------------------------------------------------------------------------
def validate_config(cfg):
    """Перевіряє значення й діапазони параметрів конфігурації."""
    if cfg["scenario"] not in VALID_SCENARIOS:
        raise ValueError("Невідомий сценарій '" + str(cfg["scenario"]) + "'. Допустимі: " + str(VALID_SCENARIOS))
    if cfg["mode"] not in VALID_MODES:
        raise ValueError("Невідомий режим '" + str(cfg["mode"]) + "'. Допустимі: " + str(VALID_MODES))

    for key in ("T_1", "T_2", "time_step"):
        if not is_number(cfg[key]) or cfg[key] <= 0:
            raise ValueError("Параметр '" + key + "' має бути додатним числом.")

    for key in ("payload_mass", "g"):
        if not is_number(cfg[key]) or cfg[key] < 0:
            raise ValueError("Параметр '" + key + "' має бути невід'ємним числом.")

    if not is_int(cfg["n_harmonics"]) or cfg["n_harmonics"] < 0:
        raise ValueError("Параметр 'n_harmonics' має бути невід'ємним цілим числом.")
    if not is_int(cfg["num_points"]) or cfg["num_points"] < 2:
        raise ValueError("Параметр 'num_points' має бути цілим числом >= 2.")

    n_values = cfg["n_values"]
    if not isinstance(n_values, (list, tuple)) or len(n_values) == 0:
        raise ValueError("Параметр 'n_values' має бути непорожнім списком невід'ємних цілих чисел.")
    for value in n_values:
        if not is_int(value) or value < 0:
            raise ValueError("Параметр 'n_values' має бути непорожнім списком невід'ємних цілих чисел.")

    if not is_int(cfg["restarts"]) or cfg["restarts"] < 0:
        raise ValueError("Параметр 'restarts' має бути невід'ємним цілим числом.")
    if cfg["seed"] is not None and not is_int(cfg["seed"]):
        raise ValueError("Параметр 'seed' має бути цілим числом або null.")
    if not is_number(cfg["start_scale"]) or cfg["start_scale"] <= 0:
        raise ValueError("Параметр 'start_scale' має бути додатним числом.")

    for key in ("use_drive_1", "use_drive_2", "save_results", "show_plots", "print_coefficients"):
        if not isinstance(cfg[key], bool):
            raise ValueError("Параметр '" + key + "' має бути булевим (true/false).")

    if cfg["scenario"] == "comparison" and not (cfg["use_drive_1"] or cfg["use_drive_2"]):
        raise ValueError("Сценарій 'comparison' потребує хоча б одного пасивного приводу "
                         "(--d1 / --d2 або use_drive_1 / use_drive_2). "
                         "Для запуску лише з активними приводами оберіть 'single'.")

    if cfg["limits"] is not None and not isinstance(cfg["limits"], dict):
        raise ValueError("Поле 'limits' має бути null або словником.")


def load_config(config_path=None, cli_overrides=None):
    """Збирає конфігурацію: DEFAULT_CONFIG -> JSON-файл -> cli_overrides (словник з терміналу)."""
    cfg = copy.deepcopy(DEFAULT_CONFIG)

    if config_path is not None:
        if not os.path.exists(config_path):
            raise FileNotFoundError("Файл конфігурації не знайдено: " + str(config_path))
        with open(config_path, encoding="utf-8") as file:
            raw = json.load(file)
        if not isinstance(raw, dict):
            raise ValueError("Корінь JSON-конфігурації має бути об'єктом {...}.")
        check_unknown_keys(raw, DEFAULT_CONFIG, "JSON-файлі " + os.path.basename(str(config_path)))
        cfg.update(raw)

    if cli_overrides is not None:
        for key, value in cli_overrides.items():
            if value is not None:
                cfg[key] = value

    # Приводи, не задані явно ні в JSON, ні в терміналі: вимкнені для single, увімкнені для інших
    default_drives = cfg["scenario"] in ("comparison", "table")
    if cfg["use_drive_1"] is None:
        cfg["use_drive_1"] = default_drives
    if cfg["use_drive_2"] is None:
        cfg["use_drive_2"] = default_drives

    validate_config(cfg)
    return cfg


# ---------------------------------------------------------------------------
# Розгортання пресетів і словників
# ---------------------------------------------------------------------------
def resolve_manipulator(spec):
    """ManipulatorParams із назви пресету або зі словника.

    У словнику можна вказати "base" (пресет-основа, за замовчуванням standard_steel)
    і будь-які поля, які треба змінити відносно нього.
    """
    if isinstance(spec, str):
        return lookup_preset(MANIPULATORS, spec, "маніпулятор")

    if not isinstance(spec, dict):
        raise TypeError("Поле 'manipulator' має бути назвою пресету (рядок) або словником.")

    data = dict(spec)
    base = lookup_preset(MANIPULATORS, data.pop("base", "standard_steel"), "базовий маніпулятор")
    allowed = ["link_1_length", "link_2_length", "diameter_outer", "diameter_inner", "material_density", "name"]
    check_unknown_keys(data, allowed, "описі маніпулятора")

    return ManipulatorParams(
        link_1_length=read_number(data, "link_1_length", base.link_1_length),
        link_2_length=read_number(data, "link_2_length", base.link_2_length),
        diameter_outer=read_number(data, "diameter_outer", base.diameter_outer),
        diameter_inner=read_number(data, "diameter_inner", base.diameter_inner),
        material_density=read_number(data, "material_density", base.material_density),
        name=str(data.get("name", base.name)),
    )


def resolve_angles(spec):
    """Пара (підпис, BoundaryAngles) із назви пресету або словника (підтримує суфікс _deg)."""
    if isinstance(spec, str):
        return spec, lookup_preset(ANGLE_SETS, spec, "набір кутів")

    if not isinstance(spec, dict):
        raise TypeError("Поле 'angle_set' має бути назвою пресету (рядок) або словником.")

    data = dict(spec)
    label = str(data.pop("label", "custom")).strip()
    if label == "":
        label = "custom"
    base = lookup_preset(ANGLE_SETS, data.pop("base", next(iter(ANGLE_SETS))), "базовий набір кутів")

    names = ["alpha_1_start", "alpha_1_end", "alpha_2_start", "alpha_2_end"]
    allowed = list(names)
    for name in names:
        allowed.append(name + "_deg")
    check_unknown_keys(data, allowed, "описі набору кутів")

    where = "наборі кутів"
    angles = BoundaryAngles(
        alpha_1_start=read_angle(data, "alpha_1_start", base.alpha_1_start, where),
        alpha_1_end=read_angle(data, "alpha_1_end", base.alpha_1_end, where),
        alpha_2_start=read_angle(data, "alpha_2_start", base.alpha_2_start, where),
        alpha_2_end=read_angle(data, "alpha_2_end", base.alpha_2_end, where),
    )
    return label, angles


def resolve_one_drive(base, override, drive_name):
    """PassiveDriveSetup одного приводу: пресет base з точковими змінами зі словника override."""
    if override is None or override == {}:
        return base
    if not isinstance(override, dict):
        raise TypeError("Налаштування " + drive_name + " мають бути словником.")

    data = dict(override)
    initial_data = data.pop("initial", {})
    if not isinstance(initial_data, dict):
        raise TypeError("Поле 'initial' (" + drive_name + ") має бути словником.")

    # Стартові значення q^(0) = (c, theta, k)
    check_unknown_keys(initial_data, ["c", "theta", "theta_deg", "k"], "'initial' (" + drive_name + ")")
    where = "'initial' (" + drive_name + ")"
    initial = PassiveDrive(
        c=read_number(initial_data, "c", base.initial.c),
        theta=read_angle(initial_data, "theta", base.initial.theta, where),
        k=read_number(initial_data, "k", base.initial.k),
    )

    # Межі області Omega
    check_unknown_keys(data, ["c_bounds", "theta_bounds", "theta_bounds_deg", "k_bounds"], drive_name)
    return PassiveDriveSetup(
        initial=initial,
        c_bounds=read_pair(data, "c_bounds", base.c_bounds, False, drive_name),
        theta_bounds=read_pair(data, "theta_bounds", base.theta_bounds, True, drive_name),
        k_bounds=read_pair(data, "k_bounds", base.k_bounds, False, drive_name),
    )


def resolve_drive_setups(spec):
    """Пара (налаштування приводу 1, налаштування приводу 2) із пресету або словника."""
    if isinstance(spec, str):
        return lookup_preset(DRIVE_SETUPS, spec, "пресет приводів")

    if not isinstance(spec, dict):
        raise TypeError("Поле 'drive_setup' має бути назвою пресету (рядок) або словником.")

    data = dict(spec)
    base_1, base_2 = lookup_preset(DRIVE_SETUPS, data.pop("base", "standard"), "базовий пресет приводів")
    check_unknown_keys(data, ["drive_1", "drive_2"], "drive_setup")

    drive_1 = resolve_one_drive(base_1, data.get("drive_1"), "приводу 1")
    drive_2 = resolve_one_drive(base_2, data.get("drive_2"), "приводу 2")
    return drive_1, drive_2


def resolve_limits(spec):
    """TrajectoryLimits зі словника (або None, якщо обмежень немає).

    Ключі: alpha_1_range, alpha_2_range (пара [min, max], рад) або з суфіксом _deg (градуси);
    max_d_alpha_1, max_d_alpha_2 (рад/с); max_u_1, max_u_2 (Н*м).
    """
    if spec is None or spec == {}:
        return None
    if not isinstance(spec, dict):
        raise TypeError("Поле 'limits' має бути словником або null.")

    allowed = ["alpha_1_range", "alpha_1_range_deg", "alpha_2_range", "alpha_2_range_deg",
               "max_d_alpha_1", "max_d_alpha_2", "max_u_1", "max_u_2"]
    check_unknown_keys(spec, allowed, "обмеженнях")

    return TrajectoryLimits(
        alpha_1_range=read_pair(spec, "alpha_1_range", None, True, "обмеженнях"),
        alpha_2_range=read_pair(spec, "alpha_2_range", None, True, "обмеженнях"),
        max_d_alpha_1=read_number(spec, "max_d_alpha_1", None),
        max_d_alpha_2=read_number(spec, "max_d_alpha_2", None),
        max_u_1=read_number(spec, "max_u_1", None),
        max_u_2=read_number(spec, "max_u_2", None),
    )


def build_setup(cfg):
    """Збирає ExperimentSetup із конфігурації (пресети й словники стають об'єктами)."""
    manipulator = resolve_manipulator(cfg["manipulator"])
    angle_label, angles = resolve_angles(cfg["angle_set"])
    drive_1, drive_2 = resolve_drive_setups(cfg["drive_setup"])

    operation = OperationConfig(angles, cfg["T_1"], cfg["T_2"], cfg["payload_mass"], cfg["g"])

    # Вимкнений привід позначається значенням None
    if not cfg["use_drive_1"]:
        drive_1 = None
    if not cfg["use_drive_2"]:
        drive_2 = None

    return ExperimentSetup(
        manipulator=manipulator,
        operation=operation,
        mode=cfg["mode"],
        angle_label=angle_label,
        drive_1=drive_1,
        drive_2=drive_2,
        num_points=cfg["num_points"],
        limits=resolve_limits(cfg["limits"]),
    )


def build_options(cfg, verbose=False):
    """Налаштування оптимізатора (випадкові старти) з конфігурації."""
    return OptimizerOptions(restarts=cfg["restarts"], seed=cfg["seed"],
                            start_scale=cfg["start_scale"], verbose=verbose)


def format_available_presets():
    """Текстовий список усіх доступних пресетів із cases.py."""
    lines = [
        "Доступні пресети з cases.py:",
        "  Маніпулятори (--manipulator):   " + ", ".join(MANIPULATORS),
        "  Набори кутів (--angles):        " + ", ".join(ANGLE_SETS),
        "  Приводи      (--drive-preset):  " + ", ".join(DRIVE_SETUPS),
    ]
    return "\n".join(lines)

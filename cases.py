"""Готові пресети для числового моделювання: маніпулятори, набори кутів, межі приводів.

Щоб додати новий варіант, допишіть новий запис у відповідний словник — він одразу
стане доступним у CLI (`--manipulator`, `--angles`, `--drive-preset`) і в JSON-конфігах.
Тривалості фаз, маса вантажу та g задаються окремо (конфіг або CLI).
"""

import numpy as np
from models import BoundaryAngles, ManipulatorParams, PassiveDrive, PassiveDriveSetup

# ---------------------------------------------------------------------------
# 1. Маніпулятори (геометрія та матеріал ланок)
# ---------------------------------------------------------------------------
MANIPULATORS = {
    "standard_steel": ManipulatorParams(
        link_1_length=0.8,
        link_2_length=0.5,
        diameter_outer=0.1,
        diameter_inner=0.094,
        material_density=7850.0,
        name="Стандартний",
    ),
    # Приклад додавання іншого маніпулятора:
    # "equal_links": ManipulatorParams(
    #     link_1_length=0.6,
    #     link_2_length=0.6,
    #     diameter_outer=0.1,
    #     diameter_inner=0.094,
    #     material_density=7850.0,
    #     name="Рівні ланки (0.6 м )",
    # ),
}


# ---------------------------------------------------------------------------
# 2. Набори крайових кутів
# ---------------------------------------------------------------------------
ANGLE_SETS = {
    # Набір 1: перша ланка проходить нижнє положення рівноваги
    "Set_1": BoundaryAngles(
        alpha_1_start=np.radians(-45),
        alpha_1_end=np.radians(45),
        alpha_2_start=np.radians(0),
        alpha_2_end=np.radians(100),
    ),
    # Набір 2: кути монотонно зростають (підйом проти сили тяжіння)
    "Set_2": BoundaryAngles(
        alpha_1_start=np.radians(0),
        alpha_1_end=np.radians(60),
        alpha_2_start=np.radians(18),
        alpha_2_end=np.radians(120),
    ),
}


# ---------------------------------------------------------------------------
# 3. Стартові наближення та межі Omega_i для пасивних приводів
# ---------------------------------------------------------------------------
DRIVE_SETUPS = {
    "standard": (
        # Привід 1: q_1^(0) = (25; 45°; 5), Omega_1 = [0, 50] x [0, 90°] x [0, 10]
        PassiveDriveSetup(
            initial=PassiveDrive(c=25.0, theta=np.radians(45), k=5.0),
            c_bounds=(0.0, 50.0),
            theta_bounds=(0.0, np.radians(90)),
            k_bounds=(0.0, 10.0),
        ),
        # Привід 2: q_2^(0) = (10; 90°; 2.5), Omega_2 = [0, 50] x [0, 180°] x [0, 5]
        PassiveDriveSetup(
            initial=PassiveDrive(c=10.0, theta=np.radians(90), k=2.5),
            c_bounds=(0.0, 50.0),
            theta_bounds=(0.0, np.radians(180)),
            k_bounds=(0.0, 5.0),
        ),
    ),
}

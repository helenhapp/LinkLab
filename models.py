"""Структури даних проєкту: маніпулятор, фази руху, пасивні приводи, гармоніки, результати.

Про @dataclass: цей декоратор сам створює метод __init__, який приймає значення полів
класу в тому порядку, в якому вони перелічені. Тобто
    PassiveDrive(c=1.0, theta=0.5, k=0.2)
просто записує три числа в поля c, theta, k. Жодної іншої магії в ньому немає.
Класи, у яких при створенні щось перевіряється або обчислюється, записані як звичайні класи.
"""

from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# Маніпулятор
# ---------------------------------------------------------------------------
class ManipulatorParams:
    """Геометрія й матеріал двох трубчастих ланок; з них обчислюються маси та моменти інерції."""

    def __init__(self, link_1_length, link_2_length, diameter_outer, diameter_inner,
                 material_density, name=""):
        if diameter_inner < 0 or diameter_inner >= diameter_outer:
            raise ValueError("Внутрішній діаметр має бути невід'ємним і меншим за зовнішній.")
        if link_1_length <= 0 or link_2_length <= 0 or material_density <= 0:
            raise ValueError("Довжини ланок і густина матеріалу мають бути додатними.")

        # Вхідні параметри
        self.link_1_length = link_1_length  # l_1, м
        self.link_2_length = link_2_length  # l_2, м
        self.diameter_outer = diameter_outer  # d_1, м
        self.diameter_inner = diameter_inner  # d_2, м
        self.material_density = material_density  # rho, кг/м^3
        self.name = name  # назва (для графіків і таблиць)

        # Обчислювані величини
        # Площа кільцевого перерізу s = pi (d_1^2 - d_2^2) / 4
        self.area = np.pi * (diameter_outer**2 - diameter_inner**2) / 4.0
        # Маси ланок m_i = l_i * s * rho
        self.link_1_mass = link_1_length * self.area * material_density
        self.link_2_mass = link_2_length * self.area * material_density
        # Момент інерції труби відносно її кінця: J = m (l^2 / 3 + (d_1^2 + d_2^2) / 16)
        d_term = (diameter_outer**2 + diameter_inner**2) / 16.0
        self.link_1_inertia = self.link_1_mass * (link_1_length**2 / 3.0 + d_term)
        self.link_2_inertia = self.link_2_mass * (link_2_length**2 / 3.0 + d_term)
        # Відстань від шарніра до центра мас ланки (ланка однорідна)
        self.link_1_com_distance = link_1_length / 2.0  # r_1
        self.link_2_com_distance = link_2_length / 2.0  # r_2


# ---------------------------------------------------------------------------
# Крайові кути, фази й операція
# ---------------------------------------------------------------------------
@dataclass
class BoundaryAngles:
    """Крайові кути (рад) ланок 1 і 2 для однієї фази руху."""

    alpha_1_start: float  # alpha_1^(0)
    alpha_1_end: float  # alpha_1^(1)
    alpha_2_start: float  # alpha_2^(0)
    alpha_2_end: float  # alpha_2^(1)

    def reversed(self):
        """Кути для фази повернення: початок і кінець міняються місцями."""
        return BoundaryAngles(
            alpha_1_start=self.alpha_1_end,
            alpha_1_end=self.alpha_1_start,
            alpha_2_start=self.alpha_2_end,
            alpha_2_end=self.alpha_2_start,
        )


class PhaseSpec:
    """Опис однієї фази руху: тривалість, маса вантажу, крайові кути."""

    def __init__(self, duration, payload_mass, angles):
        if duration <= 0:
            raise ValueError("Тривалість фази має бути додатною.")
        if payload_mass < 0:
            raise ValueError("Маса вантажу має бути невід'ємною.")
        self.duration = duration  # T_tau, с
        self.payload_mass = payload_mass  # m (або 0 без вантажу), кг
        self.angles = angles  # BoundaryAngles


class OperationConfig:
    """Умови транспортної операції: кути, тривалості фаз, вантаж, гравітація."""

    def __init__(self, angles, T_1, T_2, payload_mass, g=9.81):
        if T_1 <= 0 or T_2 <= 0:
            raise ValueError("Тривалості фаз T_1 і T_2 мають бути додатними.")
        if payload_mass < 0:
            raise ValueError("Маса вантажу має бути невід'ємною.")
        if g < 0:
            raise ValueError("Прискорення вільного падіння g має бути невід'ємним.")
        self.angles = angles  # BoundaryAngles для фази 1
        self.T_1 = T_1  # фаза 1: перенесення вантажу, с
        self.T_2 = T_2  # фаза 2: повернення без вантажу, с
        self.payload_mass = payload_mass  # m, кг
        self.g = g  # м/с^2

    def phase_1(self):
        """Фаза 1: рух із вантажем від початкових кутів до кінцевих."""
        return PhaseSpec(self.T_1, self.payload_mass, self.angles)

    def phase_2(self):
        """Фаза 2: повернення без вантажу від кінцевих кутів до початкових."""
        return PhaseSpec(self.T_2, 0.0, self.angles.reversed())

    def get_phases(self, mode):
        """Список фаз для режиму 'phase1', 'phase2' або 'cycle'."""
        if mode == "phase1":
            return [self.phase_1()]
        if mode == "phase2":
            return [self.phase_2()]
        if mode == "cycle":
            return [self.phase_1(), self.phase_2()]
        raise ValueError("Невідомий режим '" + str(mode) + "'. Очікується: phase1, phase2 або cycle.")


# ---------------------------------------------------------------------------
# Пасивні приводи
# ---------------------------------------------------------------------------
@dataclass
class PassiveDrive:
    """Параметри одного пружинно-демпферного приводу q = (c, theta, k)."""

    c: float = 0.0  # жорсткість пружини, Н*м/рад
    theta: float = 0.0  # кут ненапруженого стану пружини, рад
    k: float = 0.0  # коефіцієнт в'язкості демпфера, Н*м*с/рад

    def to_array(self):
        return np.array([self.c, self.theta, self.k], dtype=float)


def disabled_drive():
    """Вимкнений пасивний привід: c = 0 і k = 0, тож його момент p = 0."""
    return PassiveDrive(0.0, 0.0, 0.0)


def drive_from_array(arr):
    """Збирає PassiveDrive з масиву [c, theta, k]."""
    return PassiveDrive(c=float(arr[0]), theta=float(arr[1]), k=float(arr[2]))


class PassiveDriveSetup:
    """Стартове наближення q^(0), область Omega та прапорці оптимізації одного приводу."""

    def __init__(self, initial, c_bounds, theta_bounds, k_bounds,
                 optimize_c=True, optimize_theta=True, optimize_k=True):
        for name, bounds in (("c_bounds", c_bounds), ("theta_bounds", theta_bounds), ("k_bounds", k_bounds)):
            if len(bounds) != 2 or bounds[0] > bounds[1]:
                raise ValueError("Межі " + name + " мають бути парою (min, max), min <= max; отримано: " + str(bounds))
        self.initial = initial  # PassiveDrive
        self.c_bounds = c_bounds  # (min, max)
        self.theta_bounds = theta_bounds  # (min, max), рад
        self.k_bounds = k_bounds  # (min, max)
        self.optimize_c = bool(optimize_c)
        self.optimize_theta = bool(optimize_theta)
        self.optimize_k = bool(optimize_k)

    def bounds_list(self):
        """Межі в порядку [c, theta, k]."""
        return [self.c_bounds, self.theta_bounds, self.k_bounds]

    def optimize_flags(self):
        """Прапорці оптимізації в порядку [c, theta, k]."""
        return [self.optimize_c, self.optimize_theta, self.optimize_k]
    

# ---------------------------------------------------------------------------
# Гармоніки (змінні оптимізації траєкторії)
# ---------------------------------------------------------------------------
class PhaseHarmonics:
    """Коефіцієнти тригонометричного ряду (a_k, b_k) для ланок 1 і 2 на одній фазі.

    Кожен з чотирьох масивів має довжину n — кількість гармонік.
    """

    def __init__(self, a_1, b_1, a_2, b_2):
        self.a_1 = a_1
        self.b_1 = b_1
        self.a_2 = a_2
        self.b_2 = b_2
        self.n = len(a_1)

    def to_array(self):
        """Склеює коефіцієнти в один вектор довжини 4n: [a_1, b_1, a_2, b_2]."""
        return np.concatenate([self.a_1, self.b_1, self.a_2, self.b_2])

    def padded(self, n):
        """Копія, доповнена нулями до n гармонік (траєкторія при цьому не змінюється)."""
        if n < self.n:
            raise ValueError("Неможливо скоротити " + str(self.n) + " гармонік до " + str(n) + ".")
        zeros = np.zeros(n - self.n)
        return PhaseHarmonics(
            np.concatenate([self.a_1, zeros]),
            np.concatenate([self.b_1, zeros]),
            np.concatenate([self.a_2, zeros]),
            np.concatenate([self.b_2, zeros]),
        )


def zero_harmonics(n):
    """n нульових гармонік: траєкторія — чистий кубічний поліном."""
    if n < 0:
        raise ValueError("Кількість гармонік n має бути невід'ємною.")
    return PhaseHarmonics(np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n))


def harmonics_from_array(arr, n):
    """Розпаковує вектор довжини 4n у PhaseHarmonics (обернена до to_array)."""
    return PhaseHarmonics(
        np.array(arr[0:n], dtype=float),
        np.array(arr[n:2 * n], dtype=float),
        np.array(arr[2 * n:3 * n], dtype=float),
        np.array(arr[3 * n:4 * n], dtype=float),
    )


# ---------------------------------------------------------------------------
# Обмеження на рух (необов'язкові)
# ---------------------------------------------------------------------------
class TrajectoryLimits:
    """Необов'язкові обмеження на рух. Значення None означає "без обмеження".

    Кути задаються парою (min, max) у радіанах; швидкості (рад/с) і моменти (Н*м)
    обмежуються за модулем. Обмеження діють на кожній фазі й враховуються
    в оптимізації штрафними функціями.
    """

    def __init__(self, alpha_1_range=None, alpha_2_range=None,
                 max_d_alpha_1=None, max_d_alpha_2=None, max_u_1=None, max_u_2=None):
        for name, bounds in (("alpha_1_range", alpha_1_range), ("alpha_2_range", alpha_2_range)):
            if bounds is not None and not bounds[0] < bounds[1]:
                raise ValueError("Діапазон " + name + " має вигляд (min, max), min < max; отримано: " + str(bounds))
        for name, value in (("max_d_alpha_1", max_d_alpha_1), ("max_d_alpha_2", max_d_alpha_2),
                            ("max_u_1", max_u_1), ("max_u_2", max_u_2)):
            if value is not None and value <= 0:
                raise ValueError("Обмеження " + name + " має бути додатним, отримано: " + str(value))
        self.alpha_1_range = alpha_1_range
        self.alpha_2_range = alpha_2_range
        self.max_d_alpha_1 = max_d_alpha_1
        self.max_d_alpha_2 = max_d_alpha_2
        self.max_u_1 = max_u_1
        self.max_u_2 = max_u_2


# ---------------------------------------------------------------------------
# Експеримент і його результат
# ---------------------------------------------------------------------------
class ExperimentSetup:
    """Повний опис експерименту: об'єкт, операція, режим фаз, пасивні приводи, обмеження."""

    def __init__(self, manipulator, operation, mode="cycle", angle_label="custom",
                 drive_1=None, drive_2=None, num_points=200, limits=None):
        if num_points < 2:
            raise ValueError("Кількість точок сітки num_points має бути не меншою за 2.")
        operation.get_phases(mode)  # лише перевіряє, що режим коректний
        self.manipulator = manipulator  # ManipulatorParams
        self.operation = operation  # OperationConfig
        self.mode = mode  # 'phase1' | 'phase2' | 'cycle'
        self.angle_label = angle_label  # підпис набору кутів (для звітів і назв папок)
        self.drive_1 = drive_1  # PassiveDriveSetup або None (привід вимкнений)
        self.drive_2 = drive_2  # PassiveDriveSetup або None (привід вимкнений)
        self.num_points = num_points  # кількість точок сітки інтегрування
        self.limits = limits  # TrajectoryLimits або None

    def get_phases(self):
        return self.operation.get_phases(self.mode)

    def get_g(self):
        return self.operation.g

    def has_drives(self):
        """True, якщо ввімкнений хоча б один пасивний привід."""
        return self.drive_1 is not None or self.drive_2 is not None

    def drives_tag(self):
        """Короткий тег увімкнених приводів: d00, d10, d01 або d11."""
        tag = "d"
        tag += "1" if self.drive_1 is not None else "0"
        tag += "1" if self.drive_2 is not None else "0"
        return tag

    def without_drives(self):
        """Той самий експеримент, але без пасивних приводів (лише активні)."""
        return ExperimentSetup(self.manipulator, self.operation, self.mode, self.angle_label,
                               None, None, self.num_points, self.limits)


@dataclass
class ExperimentResult:
    """Підсумок одного запуску моделювання або оптимізації."""

    initial_energy: float  # стартові енерговитрати E_0, Дж
    optimal_energy: float  # отримані енерговитрати E*, Дж
    phase_energies: list  # енерговитрати окремо по кожній фазі, Дж
    harmonics: list  # коефіцієнти ряду для кожної фази (список PhaseHarmonics)
    drive_1: PassiveDrive  # параметри пасивного приводу 1
    drive_2: PassiveDrive  # параметри пасивного приводу 2
    iterations: int = 0  # кількість ітерацій методу Розенброка
    func_evals: int = 0  # кількість обчислень цільової функції
    elapsed_time: float = 0.0  # час оптимізації, с
    starts: int = 1  # кількість стартових точок (1 детермінована + випадкові)
    best_start: int = 0  # номер найкращого старту (0 — детермінований)
    converged: bool = True  # чи зійшлася оптимізація в межах ліміту ітерацій і штрафів
    start_energies: list[float] = field(default_factory=list)
    convergence_history: list[tuple[int, float]] = field(default_factory=list)
    warm_iterations: int = 0

"""Динаміка та енерговитрати дволанкового маніпулятора.

Рівняння руху (1) записані в одному місці — у функціях `drive_torques` і `active_torques`.
Їх використовують і цей "еталонний" розрахунок (compute_phase_dynamics),
і швидкий обчислювач енергії в оптимізаторі (optimization.FastPhaseEnergy),
тож фізика не дублюється.

Позначення: α₁, α₂ — абсолютні кути ланок; u₁, u₂ — керуючі моменти активних приводів;
p₁, p₂ — моменти пасивних приводів; φ = α₁ − α₂.
"""

from dataclasses import dataclass

import numpy as np

from kinematics import PhaseKinematics, compute_phase_kinematics
from models import disabled_drive


class ReducedCoefficients:
    """Зведені інерційні та статичні коефіцієнти рівнянь (1) для однієї фази.

    Залежать від маси вантажу m, тому для різних фаз (з вантажем і без) вони різні.
    """

    def __init__(self, manipulator, payload_mass, g):
        l1 = manipulator.link_1_length
        m1 = manipulator.link_1_mass
        r1 = manipulator.link_1_com_distance
        J1 = manipulator.link_1_inertia
        l2 = manipulator.link_2_length
        m2 = manipulator.link_2_mass
        r2 = manipulator.link_2_com_distance
        J2 = manipulator.link_2_inertia
        m = payload_mass

        F = r1 * m1 + l1 * (m2 + m)
        K = r2 * m2 + l2 * m

        self.I_1 = J1 + l1**2 * (m2 + m)  # зведений момент інерції ланки 1
        self.I_2 = J2 + l2**2 * m  # зведений момент інерції ланки 2
        self.l1_K = l1 * K  # коефіцієнт зв'язку ланок: l₁·K
        self.g_K = g * K  # гравітація, ланка 2: g·K
        self.g_F = g * F  # гравітація, ланка 1: g·F


def drive_torques(al1, dal1, al2, dal2, c1, th1, k1, c2, th2, k2):
    """Моменти пасивних пружинно-демпферних приводів p₁ і p₂.

    Привід 1 діє на кут α₁, привід 2 — на відносний кут α₂ − α₁.
    Вимкнений привід має c = k = 0, тоді його момент дорівнює нулю.
    """
    p_1 = c1 * (al1 - th1) + k1 * dal1
    p_2 = c2 * (al2 - al1 - th2) + k2 * (dal2 - dal1)
    return p_1, p_2


def active_torques(coef, al1, dal1, ddal1, al2, dal2, ddal2, p_1, p_2):
    """Керуючі моменти активних приводів u₁, u₂ з рівнянь Лагранжа (1)."""
    phi = al1 - al2
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)

    u_2 = (coef.I_2 * ddal2
           + coef.l1_K * (ddal1 * cos_phi - dal1**2 * sin_phi)
           + coef.g_K * np.sin(al2)
           + p_2)
    u_1 = (coef.I_1 * ddal1
           + coef.l1_K * (ddal2 * cos_phi + dal2**2 * sin_phi)
           + coef.g_F * np.sin(al1)
           + u_2 + p_1 - p_2)
    return u_1, u_2


def actuator_power(u_1, u_2, dal1, dal2):
    """Підінтегральна функція з формули (3): |u₁·α̇₁| + |u₂·(α̇₂ − α̇₁)|."""
    return np.abs(u_1 * dal1) + np.abs(u_2 * (dal2 - dal1))


@dataclass
class PhaseDynamics:
    """Повні динамічні характеристики однієї фази на сітці часу."""

    kinematics: PhaseKinematics  # t, кути, швидкості, прискорення
    p_1: np.ndarray  # момент пасивного приводу 1, Н*м
    p_2: np.ndarray  # момент пасивного приводу 2, Н*м
    u_1: np.ndarray  # керуючий момент активного приводу 1, Н*м
    u_2: np.ndarray  # керуючий момент активного приводу 2, Н*м
    power: np.ndarray  # миттєва потужність активних приводів, Вт


def compute_phase_dynamics(t, manipulator, phase, harmonics, drive_1=None, drive_2=None, g=9.81):
    """Моменти p₁, p₂, u₁, u₂ та потужність на фазі. drive_1/drive_2 — PassiveDrive або None."""
    kin = compute_phase_kinematics(t, phase, harmonics)
    coef = ReducedCoefficients(manipulator, phase.payload_mass, g)

    if drive_1 is None:
        drive_1 = disabled_drive()
    if drive_2 is None:
        drive_2 = disabled_drive()

    p_1, p_2 = drive_torques(
        kin.alpha_1, kin.d_alpha_1, kin.alpha_2, kin.d_alpha_2,
        drive_1.c, drive_1.theta, drive_1.k, drive_2.c, drive_2.theta, drive_2.k,
    )
    u_1, u_2 = active_torques(
        coef, kin.alpha_1, kin.d_alpha_1, kin.dd_alpha_1,
        kin.alpha_2, kin.d_alpha_2, kin.dd_alpha_2, p_1, p_2,
    )
    power = actuator_power(u_1, u_2, kin.d_alpha_1, kin.d_alpha_2)
    return PhaseDynamics(kin, p_1, p_2, u_1, u_2, power)


def compute_phase_energy(manipulator, phase, harmonics, num_points=200, drive_1=None, drive_2=None, g=9.81):
    """Енерговитрати на одній фазі: інтеграл потужності за складеною формулою Сімпсона."""
    if num_points < 2:
        raise ValueError("Кількість точок сітки num_points має бути не меншою за 2.")
    n_pts = num_points if num_points % 2 == 1 else num_points + 1
    t = np.linspace(0.0, phase.duration, n_pts)
    dt = phase.duration / (n_pts - 1)
    dyn = compute_phase_dynamics(t, manipulator, phase, harmonics, drive_1, drive_2, g)
    p = dyn.power
    return float((dt / 3.0) * (p[0] + p[-1] + 4.0 * p[1:-1:2].sum() + 2.0 * p[2:-2:2].sum()))


def compute_phase_energies(manipulator, phases, harmonics_list, num_points=200, drive_1=None, drive_2=None, g=9.81):
    """Енерговитрати окремо для кожної фази зі списку (1 або 2 фази)."""
    if len(phases) != len(harmonics_list):
        raise ValueError("Кількість фаз і наборів гармонік має збігатися.")

    energies = []
    for i in range(len(phases)):
        energy = compute_phase_energy(manipulator, phases[i], harmonics_list[i], num_points, drive_1, drive_2, g)
        energies.append(energy)
    return energies


def compute_total_energy(manipulator, phases, harmonics_list, num_points=200, drive_1=None, drive_2=None, g=9.81):
    """Сумарні енерговитрати E для списку фаз ('phase1', 'phase2' або 'cycle')."""
    return sum(compute_phase_energies(manipulator, phases, harmonics_list, num_points, drive_1, drive_2, g))


def compute_phase_potential_energy(manipulator, payload_mass, alpha_1, alpha_2, g=9.81):
    """Потенціальна енергія V(α₁, α₂) = −g·F·cos(α₁) − g·K·cos(α₂) у вертикальній площині."""
    coef = ReducedCoefficients(manipulator, payload_mass, g)
    return float(-coef.g_F * np.cos(alpha_1) - coef.g_K * np.cos(alpha_2))


def compute_phase_delta_v(manipulator, phase, g=9.81):
    """Теоретична нижня межа |ΔV| енерговитрат на одній фазі без пасивних приводів."""
    if g == 0.0:
        return 0.0
    ang = phase.angles
    v_start = compute_phase_potential_energy(
        manipulator, phase.payload_mass, ang.alpha_1_start, ang.alpha_2_start, g
    )
    v_end = compute_phase_potential_energy(
        manipulator, phase.payload_mass, ang.alpha_1_end, ang.alpha_2_end, g
    )
    return float(abs(v_end - v_start))


def compute_potential_energy_bounds(manipulator, phases, g=9.81):
    """Повертає (сумарна межа Σ|ΔV_i|, список |ΔV_i| по фазах).

    Для руху без пасивних приводів із нульовими крайовими швидкостями завжди E >= Σ|ΔV_i|.
    У горизонтальній площині (g = 0) межа дорівнює 0.
    """
    phase_bounds = [compute_phase_delta_v(manipulator, phase, g) for phase in phases]
    return float(sum(phase_bounds)), phase_bounds


# ---------------------------------------------------------------------------
# Діагностика: крайні кути, пікові швидкості й моменти (для таблиць у звіті)
# ---------------------------------------------------------------------------
@dataclass
class PhaseDiagnostics:
    """Крайні значення кутів, швидкостей та активних моментів для однієї фази (або циклу)."""

    alpha_1_min: float
    alpha_1_max: float
    alpha_2_min: float
    alpha_2_max: float
    max_d_alpha_1: float  # максимум |α̇₁|
    max_d_alpha_2: float  # максимум |α̇₂|
    max_u_1: float  # максимум |u₁|
    max_u_2: float  # максимум |u₂|


@dataclass
class RunDiagnostics:
    """Діагностика всього запуску: загальна (overall) і пофазна (phases)."""

    overall: PhaseDiagnostics
    phases: list


def summarize(al1, al2, dal1, dal2, u1, u2):
    """Знаходить крайні значення з масивів кутів, швидкостей і моментів."""
    return PhaseDiagnostics(
        alpha_1_min=float(al1.min()),
        alpha_1_max=float(al1.max()),
        alpha_2_min=float(al2.min()),
        alpha_2_max=float(al2.max()),
        max_d_alpha_1=float(np.max(np.abs(dal1))),
        max_d_alpha_2=float(np.max(np.abs(dal2))),
        max_u_1=float(np.max(np.abs(u1))),
        max_u_2=float(np.max(np.abs(u2))),
    )


def compute_diagnostics(manipulator, phases, result, g=9.81, num_points=200):
    """Діагностика запуску (result — ExperimentResult) окремо по фазах і загалом."""
    phase_diags = []
    # Списки масивів по всіх фазах; з них потім склеюємо загальну діагностику
    all_al1, all_al2, all_dal1, all_dal2, all_u1, all_u2 = [], [], [], [], [], []

    for i in range(len(phases)):
        phase = phases[i]
        n_pts = num_points if num_points % 2 == 1 else num_points + 1
        t = np.linspace(0.0, phase.duration, n_pts)
        dyn = compute_phase_dynamics(t, manipulator, phase, result.harmonics[i],
                                     result.drive_1, result.drive_2, g)
        kin = dyn.kinematics

        phase_diags.append(summarize(kin.alpha_1, kin.alpha_2, kin.d_alpha_1, kin.d_alpha_2, dyn.u_1, dyn.u_2))

        all_al1.append(kin.alpha_1)
        all_al2.append(kin.alpha_2)
        all_dal1.append(kin.d_alpha_1)
        all_dal2.append(kin.d_alpha_2)
        all_u1.append(dyn.u_1)
        all_u2.append(dyn.u_2)

    overall = summarize(
        np.concatenate(all_al1), np.concatenate(all_al2),
        np.concatenate(all_dal1), np.concatenate(all_dal2),
        np.concatenate(all_u1), np.concatenate(all_u2),
    )
    return RunDiagnostics(overall, phase_diags)

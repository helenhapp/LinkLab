"""Верифікація фізичного ядра: рівняння Лагранжа, збереження енергії та межа |ΔV|."""

import math

import numpy as np
import pytest

from dynamics import (
    ReducedCoefficients,
    active_torques,
    compute_phase_dynamics,
    compute_phase_energy,
    compute_phase_potential_energy,
    compute_potential_energy_bounds,
    compute_total_energy,
    drive_torques,
)
from models import PhaseHarmonics, zero_harmonics


def _simpson(values: np.ndarray, duration: float) -> float:
    n_pts = len(values)
    assert n_pts % 2 == 1
    dt = duration / (n_pts - 1)
    return float((dt / 3.0) * (values[0] + values[-1] + 4.0 * values[1:-1:2].sum() + 2.0 * values[2:-2:2].sum()))


def test_static_gravitational_torques(make_setup):
    """У стані спокою без приводів активні моменти дорівнюють точним статичним гравітаційним моментам."""
    setup = make_setup(mode="phase1", g=9.81, use_drive_1=False, use_drive_2=False)
    phase = setup.get_phases()[0]
    coef = ReducedCoefficients(setup.manipulator, phase.payload_mass, 9.81)

    al1 = np.array([math.radians(30.0), math.radians(-45.0)])
    al2 = np.array([math.radians(60.0), math.radians(90.0)])
    zeros = np.zeros_like(al1)

    p1, p2 = drive_torques(al1, zeros, al2, zeros, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    u1, u2 = active_torques(coef, al1, zeros, zeros, al2, zeros, zeros, p1, p2)

    expected_u2 = coef.g_K * np.sin(al2)
    expected_u1 = coef.g_F * np.sin(al1) + expected_u2

    np.testing.assert_allclose(p1, 0.0, atol=1e-15)
    np.testing.assert_allclose(p2, 0.0, atol=1e-15)
    np.testing.assert_allclose(u2, expected_u2, atol=1e-12)
    np.testing.assert_allclose(u1, expected_u1, atol=1e-12)


def test_work_energy_theorem_without_drives(make_setup):
    """Теорема про зміну механічної енергії: знакова робота активних моментів дорівнює ΔV.

    Оскільки на кінцях фази швидкості нульові (K(0) = K(T) = 0) і пасивні приводи вимкнені,
    інтеграл знакової потужності u₁·α̇₁ + u₂·(α̇₂ − α̇₁) має точно дорівнювати V(T) − V(0).
    """
    setup = make_setup(mode="phase1", g=9.81, use_drive_1=False, use_drive_2=False)
    phase = setup.get_phases()[0]

    rng = np.random.default_rng(123)
    harm = PhaseHarmonics(
        a_1=rng.normal(0.0, 0.15, size=3),
        b_1=rng.normal(0.0, 0.15, size=3),
        a_2=rng.normal(0.0, 0.15, size=3),
        b_2=rng.normal(0.0, 0.15, size=3),
    )

    t = np.linspace(0.0, phase.duration, 1001)
    dyn = compute_phase_dynamics(t, setup.manipulator, phase, harm, drive_1=None, drive_2=None, g=9.81)
    signed_power = dyn.u_1 * dyn.kinematics.d_alpha_1 + dyn.u_2 * (
        dyn.kinematics.d_alpha_2 - dyn.kinematics.d_alpha_1
    )
    signed_work = _simpson(signed_power, phase.duration)

    ang = phase.angles
    v_start = compute_phase_potential_energy(
        setup.manipulator, phase.payload_mass, ang.alpha_1_start, ang.alpha_2_start, g=9.81
    )
    v_end = compute_phase_potential_energy(
        setup.manipulator, phase.payload_mass, ang.alpha_1_end, ang.alpha_2_end, g=9.81
    )

    assert signed_work == pytest.approx(v_end - v_start, rel=1e-5, abs=1e-5)


@pytest.mark.parametrize("mode", ["phase1", "phase2", "cycle"])
def test_energy_never_below_delta_v_without_drives(make_setup, mode: str):
    """Без пасивних приводів для будь-якої траєкторії виконується нерівність E >= Σ|ΔV_i|."""
    setup = make_setup(mode=mode, g=9.81, use_drive_1=False, use_drive_2=False, num_points=200)
    phases = setup.get_phases()
    dv_total, _dv_phases = compute_potential_energy_bounds(setup.manipulator, phases, g=9.81)

    e_base = compute_total_energy(
        setup.manipulator, phases, [zero_harmonics(0) for _ in phases], num_points=200, g=9.81
    )
    assert e_base >= dv_total - 1e-6

    rng = np.random.default_rng(55)
    for _ in range(5):
        harms = [
            PhaseHarmonics(
                rng.normal(0.0, 0.2, size=4),
                rng.normal(0.0, 0.2, size=4),
                rng.normal(0.0, 0.2, size=4),
                rng.normal(0.0, 0.2, size=4),
            )
            for _ in phases
        ]
        e_val = compute_total_energy(setup.manipulator, phases, harms, num_points=200, g=9.81)
        assert e_val >= dv_total - 1e-6


def test_potential_bound_zero_in_horizontal_and_symmetric_cases(make_setup):
    """У горизонтальній площині (g = 0) і для симетричних кутів −α → +α межа |ΔV| = 0."""
    setup_horiz = make_setup(mode="cycle", g=0.0, use_drive_1=False, use_drive_2=False)
    dv_h, _ = compute_potential_energy_bounds(setup_horiz.manipulator, setup_horiz.get_phases(), g=0.0)
    assert dv_h == pytest.approx(0.0, abs=1e-12)

    setup_sym = make_setup(
        mode="cycle",
        g=9.81,
        use_drive_1=False,
        use_drive_2=False,
        angle_set={
            "alpha_1_start_deg": -45.0,
            "alpha_1_end_deg": 45.0,
            "alpha_2_start_deg": -60.0,
            "alpha_2_end_deg": 60.0,
        },
    )
    dv_s, _ = compute_potential_energy_bounds(setup_sym.manipulator, setup_sym.get_phases(), g=9.81)
    assert dv_s == pytest.approx(0.0, abs=1e-12)


def test_simpson_grid_refinement_stability(make_setup):
    """Уточнення сітки Сімпсона (200 -> 400 -> 800 точок) дає збіжне значення енергії."""
    setup = make_setup(mode="phase1", g=9.81, use_drive_1=False, use_drive_2=False)
    phase = setup.get_phases()[0]
    harm = PhaseHarmonics(
        np.array([0.1, -0.05]),
        np.array([-0.08, 0.03]),
        np.array([0.07, 0.02]),
        np.array([0.05, -0.02]),
    )

    e200 = compute_phase_energy(setup.manipulator, phase, harm, num_points=200, g=9.81)
    e400 = compute_phase_energy(setup.manipulator, phase, harm, num_points=400, g=9.81)
    e800 = compute_phase_energy(setup.manipulator, phase, harm, num_points=800, g=9.81)

    assert e200 == pytest.approx(e800, rel=1e-3)
    assert e400 == pytest.approx(e800, rel=5e-4)
    
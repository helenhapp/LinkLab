"""Верифікація кінематики: крайові умови, нульові швидкості та точність похідних."""

import math

import numpy as np
import pytest

from kinematics import compute_link_kinematics, compute_phase_kinematics, compute_poly_coeffs
from models import PhaseHarmonics, zero_harmonics


@pytest.mark.parametrize("n_harmonics", [0, 1, 3, 6])
def test_boundary_conditions_exact(n_harmonics: int):
    """За будь-яких гармонік крайові кути й нульові крайові швидкості виконуються точно."""
    rng = np.random.default_rng(100 + n_harmonics)
    a = rng.normal(0.0, 0.2, size=n_harmonics)
    b = rng.normal(0.0, 0.2, size=n_harmonics)

    alpha_start = math.radians(-45.0)
    alpha_end = math.radians(60.0)
    duration = 4.0
    t = np.array([0.0, duration])

    al, dal, _ddal = compute_link_kinematics(t, alpha_start, alpha_end, duration, a, b)

    assert al[0] == pytest.approx(alpha_start, abs=1e-12)
    assert al[-1] == pytest.approx(alpha_end, abs=1e-12)
    assert dal[0] == pytest.approx(0.0, abs=1e-12)
    assert dal[-1] == pytest.approx(0.0, abs=1e-12)


def test_analytical_derivatives_match_finite_differences():
    """Аналітичні α̇(t) і α̈(t) збігаються з чисельними похідними центральними різницями."""
    rng = np.random.default_rng(7)
    a = rng.normal(0.0, 0.15, size=4)
    b = rng.normal(0.0, 0.15, size=4)

    alpha_start = math.radians(-30.0)
    alpha_end = math.radians(80.0)
    duration = 3.5

    t = np.linspace(0.0, duration, 2001)
    dt = t[1] - t[0]
    al, dal, ddal = compute_link_kinematics(t, alpha_start, alpha_end, duration, a, b)

    num_dal = (al[2:] - al[:-2]) / (2.0 * dt)
    num_ddal = (dal[2:] - dal[:-2]) / (2.0 * dt)

    assert np.max(np.abs(dal[1:-1] - num_dal)) < 1e-4
    assert np.max(np.abs(ddal[1:-1] - num_ddal)) < 1e-3


def test_cubic_polynomial_when_zero_harmonics():
    """При n = 0 коефіцієнти кубічного полінома d0..d3 відповідають ермітовому поліному."""
    alpha_start = math.radians(10.0)
    alpha_end = math.radians(70.0)
    duration = 4.0
    delta = alpha_end - alpha_start

    d0, d1, d2, d3 = compute_poly_coeffs(
        alpha_start, alpha_end, duration, np.zeros(0), np.zeros(0)
    )

    assert d0 == pytest.approx(alpha_start, abs=1e-12)
    assert d1 == pytest.approx(0.0, abs=1e-12)
    assert d2 == pytest.approx(3.0 * delta / duration**2, abs=1e-12)
    assert d3 == pytest.approx(-2.0 * delta / duration**3, abs=1e-12)


def test_phase_kinematics_matches_link_kinematics(make_setup):
    """compute_phase_kinematics узгоджується з окремими викликами compute_link_kinematics."""
    setup = make_setup(mode="phase1", use_drive_1=False, use_drive_2=False)
    phase = setup.get_phases()[0]
    harm = PhaseHarmonics(
        a_1=np.array([0.05, -0.02]),
        b_1=np.array([-0.04, 0.01]),
        a_2=np.array([0.03, 0.02]),
        b_2=np.array([0.06, -0.01]),
    )
    t = np.linspace(0.0, phase.duration, 101)
    kin = compute_phase_kinematics(t, phase, harm)

    ang = phase.angles
    al1, dal1, ddal1 = compute_link_kinematics(
        t, ang.alpha_1_start, ang.alpha_1_end, phase.duration, harm.a_1, harm.b_1
    )
    al2, dal2, ddal2 = compute_link_kinematics(
        t, ang.alpha_2_start, ang.alpha_2_end, phase.duration, harm.a_2, harm.b_2
    )

    np.testing.assert_allclose(kin.alpha_1, al1, atol=1e-12)
    np.testing.assert_allclose(kin.d_alpha_1, dal1, atol=1e-12)
    np.testing.assert_allclose(kin.dd_alpha_1, ddal1, atol=1e-12)
    np.testing.assert_allclose(kin.alpha_2, al2, atol=1e-12)
    np.testing.assert_allclose(kin.d_alpha_2, dal2, atol=1e-12)
    np.testing.assert_allclose(kin.dd_alpha_2, ddal2, atol=1e-12)

    kin0 = compute_phase_kinematics(np.array([0.0, phase.duration]), phase, zero_harmonics(0))
    assert kin0.d_alpha_1[0] == pytest.approx(0.0, abs=1e-12)
    assert kin0.d_alpha_2[-1] == pytest.approx(0.0, abs=1e-12)
    
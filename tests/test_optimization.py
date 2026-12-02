"""Верифікація оптимізатора: 3 методи, межі Ω, прямий розрахунок, відтворюваність і зупинка."""

import math

import pytest

from dynamics import compute_potential_energy_bounds, compute_total_energy
from optimization import (
    OptimizerOptions,
    VALID_METHODS,
    build_baseline_result,
    build_bounds_map,
    compute_penalty,
    evaluate_fixed_operation,
    optimize_operation,
    pack_params,
)
from rosenbrock import OptimizationCancelled


@pytest.mark.parametrize("method", VALID_METHODS)
def test_all_methods_improve_or_keep_energy_and_match_exact_dynamics(make_setup, method: str):
    """Усі 3 методи не погіршують енергію, дотримуються E* >= |ΔV| і збігаються з dynamics.py."""
    setup = make_setup(mode="phase1", g=9.81, use_drive_1=False, use_drive_2=False, num_points=120)
    opts = OptimizerOptions(method=method, max_iter=60, epsilon=1e-3, restarts=0)

    res = optimize_operation(setup, n_harmonics=2, options=opts)
    dv_total, _ = compute_potential_energy_bounds(setup.manipulator, setup.get_phases(), g=setup.get_g())

    assert res.optimal_energy <= res.initial_energy + 1e-9
    assert res.optimal_energy >= dv_total - 1e-5

    exact_e = compute_total_energy(
        setup.manipulator,
        setup.get_phases(),
        res.harmonics,
        num_points=setup.num_points,
        drive_1=None,
        drive_2=None,
        g=setup.get_g(),
    )
    assert res.optimal_energy == pytest.approx(exact_e, rel=1e-9, abs=1e-9)


def test_passive_drives_stay_within_omega_bounds(make_setup):
    """Синусоїдальне відображення BoxTransform суворо утримує (c, θ, k) у межах Ω."""
    setup = make_setup(mode="cycle", g=9.81, use_drive_1=True, use_drive_2=True, num_points=120)
    opts = OptimizerOptions(method="rosenbrock", max_iter=50, epsilon=1e-3)

    res = optimize_operation(setup, n_harmonics=1, options=opts)

    x_opt = pack_params(res.harmonics, res.drive_1, res.drive_2)
    bounds_map = build_bounds_map(len(setup.get_phases()), 1, setup.drive_1, setup.drive_2)
    assert bounds_map, "Для активних приводів мають існувати межі Ω"

    assert compute_penalty(x_opt, bounds_map) == pytest.approx(0.0, abs=1e-12)


def test_passive_drives_can_beat_delta_v_bound(make_setup):
    """Із пасивними пружинами на вертикальному циклі підйому можливе E* < Σ|ΔV_i|."""
    setup = make_setup(
        mode="cycle",
        g=9.81,
        use_drive_1=True,
        use_drive_2=True,
        num_points=120,
        angle_set={
            "alpha_1_start_deg": 0.0,
            "alpha_1_end_deg": 60.0,
            "alpha_2_start_deg": 0.0,
            "alpha_2_end_deg": 120.0,
        },
    )
    dv_total, _ = compute_potential_energy_bounds(setup.manipulator, setup.get_phases(), g=9.81)
    opts = OptimizerOptions(method="rosenbrock", max_iter=80, epsilon=1e-3)

    res = optimize_operation(setup, n_harmonics=2, options=opts)
    assert res.optimal_energy < dv_total


def test_multistart_reproducible_with_same_seed(make_setup):
    """Однаковий seed гарантує відтворювані результати мультистарту."""
    setup = make_setup(mode="phase1", g=9.81, use_drive_1=False, use_drive_2=False, num_points=100)

    opts_a = OptimizerOptions(method="rosenbrock", max_iter=35, epsilon=1e-3, restarts=2, seed=42)
    opts_b = OptimizerOptions(method="rosenbrock", max_iter=35, epsilon=1e-3, restarts=2, seed=42)

    res_a = optimize_operation(setup, n_harmonics=2, options=opts_a)
    res_b = optimize_operation(setup, n_harmonics=2, options=opts_b)

    assert res_a.optimal_energy == pytest.approx(res_b.optimal_energy, abs=1e-12)
    assert res_a.start_energies == pytest.approx(res_b.start_energies, abs=1e-12)


def test_evaluate_fixed_operation_matches_baseline_and_sensitivity(make_setup):
    """Прямий розрахунок без оптимізації відтворює базу, знайдений розв'язок і чутливість до маси m."""
    setup = make_setup(mode="phase1", g=9.81, use_drive_1=False, use_drive_2=False, num_points=120)

    base = build_baseline_result(setup)
    eval_zero = evaluate_fixed_operation(setup, n_harmonics=0, harmonics_override=None)
    assert eval_zero.iterations == 0
    assert eval_zero.func_evals == 1
    assert eval_zero.optimal_energy == pytest.approx(base.optimal_energy, abs=1e-12)

    opt_res = optimize_operation(
        setup,
        n_harmonics=2,
        options=OptimizerOptions(method="rosenbrock", max_iter=40, epsilon=1e-3),
    )
    eval_opt = evaluate_fixed_operation(setup, n_harmonics=2, harmonics_override=opt_res.harmonics)
    assert eval_opt.iterations == 0
    assert eval_opt.optimal_energy == pytest.approx(opt_res.optimal_energy, rel=1e-9, abs=1e-9)

    heavier_setup = make_setup(
        mode="phase1",
        g=9.81,
        use_drive_1=False,
        use_drive_2=False,
        num_points=120,
        payload_mass=setup.operation.payload_mass + 5.0,
    )
    eval_heavy = evaluate_fixed_operation(heavier_setup, n_harmonics=2, harmonics_override=opt_res.harmonics)
    assert not math.isclose(eval_heavy.optimal_energy, eval_opt.optimal_energy, rel_tol=1e-3)


def test_should_stop_cancels_cleanly(make_setup):
    """Передача should_stop=True коректно перериває оптимізацію через OptimizationCancelled."""
    setup = make_setup(mode="phase1", g=9.81, use_drive_1=False, use_drive_2=False, num_points=100)
    opts = OptimizerOptions(method="rosenbrock", max_iter=50, should_stop=lambda: True)

    with pytest.raises(OptimizationCancelled):
        optimize_operation(setup, n_harmonics=2, options=opts)


def test_contradictory_boundary_angle_limits_raise_in_optimization(make_setup):
    """Суперечливі обмеження на крайові кути відхиляються до запуску оптимізатора."""
    setup = make_setup(
        mode="phase1",
        g=9.81,
        use_drive_1=False,
        use_drive_2=False,
        angle_set={
            "alpha_1_start_deg": 0.0,
            "alpha_1_end_deg": 45.0,
            "alpha_2_start_deg": 0.0,
            "alpha_2_end_deg": 60.0,
        },
        limits={"alpha_1_range_deg": [-10.0, 40.0]},
    )

    with pytest.raises(ValueError, match="Крайові кути"):
        optimize_operation(setup, n_harmonics=1, options=OptimizerOptions(max_iter=20))

    # Прямий розрахунок при цьому лишається доступним для діагностики порушень
    eval_res = evaluate_fixed_operation(setup, n_harmonics=0)
    assert eval_res.optimal_energy > 0.0
           
"""Верифікація імпорту/експорту JSON, TXT, CSV і конвертації одиниць кутів."""

import math

import pytest

from dynamics import compute_diagnostics
from optimization import OptimizerOptions, build_baseline_result, optimize_operation
from storage.io_exchange import (
    export_run_json,
    export_run_txt,
    export_trajectory_csv,
    load_import_config,
)
from ui.angle_units import ANGLE_DEG, ANGLE_RAD, convert_angle, display_to_rad, rad_to_display
from ui.worker import OptimizationRunPayload


def test_angle_units_roundtrip():
    """Конвертація град ↔ рад оборотна без втрати точності."""
    for deg in (-90.0, -45.0, 0.0, 30.0, 120.0):
        rad = display_to_rad(deg, ANGLE_DEG)
        assert rad == pytest.approx(math.radians(deg), abs=1e-12)
        assert rad_to_display(rad, ANGLE_DEG) == pytest.approx(deg, abs=1e-12)
        assert convert_angle(convert_angle(deg, ANGLE_DEG, ANGLE_RAD), ANGLE_RAD, ANGLE_DEG) == pytest.approx(
            deg, abs=1e-12
        )


def test_json_export_and_import_preserves_inputs_and_solution(tmp_path, make_setup, sample_manipulator_record):
    """Експорт у JSON (linklab_run_v1) і повторний імпорт зберігають умови, гармоніки z і приводи."""
    setup = make_setup(mode="cycle", g=9.81, use_drive_1=True, use_drive_2=True, num_points=100)
    opts = OptimizerOptions(method="rosenbrock", max_iter=30, epsilon=1e-3)
    baseline = build_baseline_result(setup)
    result = optimize_operation(setup, n_harmonics=2, options=opts)

    phases = setup.get_phases()
    payload = OptimizationRunPayload(
        manipulator_record=sample_manipulator_record,
        setup=setup,
        n_harmonics=2,
        options=opts,
        method_name="Метод Розенброка",
        baseline=baseline,
        result=result,
        diag_before=compute_diagnostics(setup.manipulator, phases, baseline, g=setup.get_g(), num_points=100),
        diag_after=compute_diagnostics(setup.manipulator, phases, result, g=setup.get_g(), num_points=100),
    )

    json_path = tmp_path / "run_export.json"
    export_run_json(json_path, payload, kinogram_step=0.5)
    loaded = load_import_config(json_path)

    assert loaded["mode"] == "cycle"
    assert loaded["n_harmonics"] == 2
    assert loaded["payload_mass"] == pytest.approx(setup.operation.payload_mass)
    assert loaded["use_drive_1"] is True
    assert loaded["use_drive_2"] is True

    solved_harms = loaded["solved_harmonics"]
    assert solved_harms is not None and len(solved_harms) == 2
    assert solved_harms[0]["a_1"] == pytest.approx(list(result.harmonics[0].a_1), abs=1e-9)
    assert loaded["solved_drive_1"]["c"] == pytest.approx(result.drive_1.c, abs=1e-9)
    assert loaded["solved_drive_2"]["theta"] == pytest.approx(result.drive_2.theta, abs=1e-9)

    txt_path = tmp_path / "run_report.txt"
    csv_path = tmp_path / "run_traj.csv"
    export_run_txt(txt_path, payload, angle_unit=ANGLE_DEG)
    export_trajectory_csv(payload, csv_path, angle_unit=ANGLE_RAD)

    assert txt_path.exists() and txt_path.stat().st_size > 200
    csv_lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert len(csv_lines) > 100
    
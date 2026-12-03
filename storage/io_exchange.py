"""Імпорт параметрів запуску (GUI та CLI JSON) і експорт результатів (JSON, TXT)."""

from __future__ import annotations

from datetime import datetime
import json
import csv
from pathlib import Path
from typing import Any, Optional
import numpy as np

from dynamics import ReducedCoefficients, active_torques, drive_torques
from kinematics import compute_poly_coeffs, compute_link_kinematics
from models import ExperimentResult, ExperimentSetup, PassiveDriveSetup
from optimization import HARMONIC_SCALING_LABELS, VALID_HARMONIC_SCALINGS
from reporting import format_limit_violations
from ui.plotting_gui import (
    find_series_n_best_index,
    find_series_n_plateau_index,
    series_n_effective_costs,
)
from ui.worker import (
    AngleSeriesRunPayload,
    MethodsComparePayload,
    OptimizationRunPayload,
    SeriesNRunPayload,
)

from ui.angle_units import (
    ANGLE_DEG,
    ANGLE_RAD,
    angle_symbol,
    format_angle_value,
    normalize_angle_unit,
)

FORMAT_VERSION = "linklab_run_v1"

_CLI_ANGLE_PRESETS: dict[str, dict[str, float]] = {
    "set1": {
        "alpha_1_start": -45.0,
        "alpha_1_end": 45.0,
        "alpha_2_start": 0.0,
        "alpha_2_end": 100.0,
    },
    "set2": {
        "alpha_1_start": -45.0,
        "alpha_1_end": 45.0,
        "alpha_2_start": -90.0,
        "alpha_2_end": 0.0,
    },
    "set3": {
        "alpha_1_start": 0.0,
        "alpha_1_end": 90.0,
        "alpha_2_start": -45.0,
        "alpha_2_end": 45.0,
    },
}


def _round_deg(rad: float) -> float:
    return round(float(np.rad2deg(rad)), 6)


def _drive_setup_to_dict(ds: Optional[PassiveDriveSetup]) -> Optional[dict[str, Any]]:
    if ds is None:
        return None
    flags = ds.optimize_flags()
    return {
        "c": float(ds.initial.c),
        "theta": float(ds.initial.theta),
        "k": float(ds.initial.k),
        "optimize_c": bool(flags[0]),
        "optimize_theta": bool(flags[1]),
        "optimize_k": bool(flags[2]),
    }


def _serialize_limits(setup: ExperimentSetup) -> Optional[dict[str, float]]:
    lim = setup.limits
    if lim is None:
        return None
    out: dict[str, float] = {}
    if lim.alpha_1_range is not None:
        out["alpha_1_min_deg"] = _round_deg(lim.alpha_1_range[0])
        out["alpha_1_max_deg"] = _round_deg(lim.alpha_1_range[1])
    if lim.alpha_2_range is not None:
        out["alpha_2_min_deg"] = _round_deg(lim.alpha_2_range[0])
        out["alpha_2_max_deg"] = _round_deg(lim.alpha_2_range[1])
    if lim.max_d_alpha_1 is not None:
        out["max_d_alpha_1"] = float(lim.max_d_alpha_1)
    if lim.max_d_alpha_2 is not None:
        out["max_d_alpha_2"] = float(lim.max_d_alpha_2)
    if lim.max_u_1 is not None:
        out["max_u_1"] = float(lim.max_u_1)
    if lim.max_u_2 is not None:
        out["max_u_2"] = float(lim.max_u_2)
    return out or None


def build_export_dict(
    payload: OptimizationRunPayload,
    kinogram_step: float = 0.5,
) -> dict[str, Any]:
    """Формує повний словник експорту формату linklab_run_v1."""
    rec = payload.manipulator_record
    setup = payload.setup
    op = setup.operation
    ang = op.angles
    opts = payload.options
    base = payload.baseline
    res = payload.result
    phases = setup.get_phases()

    reduction_pct = (
        round(
            (res.optimal_energy - base.optimal_energy) / base.optimal_energy * 100.0, 2
        )
        if base.optimal_energy > 1e-12
        else 0.0
    )

    harmonics_out: list[dict[str, Any]] = []
    poly_out: list[dict[str, Any]] = []
    for idx, (phase, harm) in enumerate(zip(phases, res.harmonics), start=1):
        harmonics_out.append(
            {
                "phase": idx,
                "a_1": [float(v) for v in harm.a_1],
                "b_1": [float(v) for v in harm.b_1],
                "a_2": [float(v) for v in harm.a_2],
                "b_2": [float(v) for v in harm.b_2],
            }
        )
        c1 = compute_poly_coeffs(
            phase.angles.alpha_1_start,
            phase.angles.alpha_1_end,
            phase.duration,
            harm.a_1,
            harm.b_1,
        )
        c2 = compute_poly_coeffs(
            phase.angles.alpha_2_start,
            phase.angles.alpha_2_end,
            phase.duration,
            harm.a_2,
            harm.b_2,
        )
        poly_out.append(
            {"phase": idx, "d_1": [float(v) for v in c1], "d_2": [float(v) for v in c2]}
        )

    active_only_dict: Optional[dict[str, Any]] = None
    if payload.active_only_result is not None:
        act = payload.active_only_result
        active_only_dict = {
            "optimal_energy": float(act.optimal_energy),
            "phase_energies": [float(e) for e in act.phase_energies],
            "iterations": int(act.iterations),
            "func_evals": int(act.func_evals),
            "elapsed_time": float(act.elapsed_time),
        }

    return {
        "format": FORMAT_VERSION,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "method": payload.method_name,
        "method_key": str(opts.method),
        "manipulator": {
            "id": rec.id,
            "name": rec.name,
            "link_1_length": float(rec.link_1_length),
            "link_2_length": float(rec.link_2_length),
            "diameter_outer": float(rec.diameter_outer),
            "diameter_inner": float(rec.diameter_inner),
            "material_density": float(rec.material_density),
            "c1_min": float(rec.c1_min),
            "c1_max": float(rec.c1_max),
            "theta1_min": float(rec.theta1_min),
            "theta1_max": float(rec.theta1_max),
            "k1_min": float(rec.k1_min),
            "k1_max": float(rec.k1_max),
            "c2_min": float(rec.c2_min),
            "c2_max": float(rec.c2_max),
            "theta2_min": float(rec.theta2_min),
            "theta2_max": float(rec.theta2_max),
            "k2_min": float(rec.k2_min),
            "k2_max": float(rec.k2_max),
        },
        "inputs": {
            "mode": setup.mode,
            "g": float(op.g),
            "angles_deg": {
                "alpha_1_start": _round_deg(ang.alpha_1_start),
                "alpha_1_end": _round_deg(ang.alpha_1_end),
                "alpha_2_start": _round_deg(ang.alpha_2_start),
                "alpha_2_end": _round_deg(ang.alpha_2_end),
            },
            "T_1": float(op.T_1),
            "T_2": float(op.T_2),
            "payload_mass": float(op.payload_mass),
            "n_harmonics": int(payload.n_harmonics),
            "use_drive_1": setup.drive_1 is not None,
            "use_drive_2": setup.drive_2 is not None,
            "drive_1": _drive_setup_to_dict(setup.drive_1),
            "drive_2": _drive_setup_to_dict(setup.drive_2),
            "compare_without_drives": payload.active_only_result is not None,
            "num_points": int(setup.num_points),
            "max_iter": int(opts.max_iter),
            "tol": float(opts.epsilon),
            "harmonic_scaling": str(getattr(opts, "harmonic_scaling", "none")),
            "restarts": int(opts.restarts),
            "seed": opts.seed,
            "start_scale": float(opts.start_scale),
            "kinogram_step": float(kinogram_step),
            "limits": _serialize_limits(setup),
        },
        "results": {
            "baseline_energy": float(base.optimal_energy),
            "baseline_phase_energies": [float(e) for e in base.phase_energies],
            "optimal_energy": float(res.optimal_energy),
            "phase_energies": [float(e) for e in res.phase_energies],
            "change_pct": reduction_pct,
            "converged": bool(res.converged),
            "iterations": int(res.iterations),
            "func_evals": int(res.func_evals),
            "elapsed_time": float(res.elapsed_time),
            "starts": int(res.starts),
            "best_start": int(res.best_start),
            "start_energies": [float(e) for e in res.start_energies],
            "limit_violations": format_limit_violations(
                setup.limits, payload.diag_after
            ),
            "drive_1": (
                {
                    "c": float(res.drive_1.c),
                    "theta": float(res.drive_1.theta),
                    "k": float(res.drive_1.k),
                }
                if setup.drive_1 is not None and res.drive_1 is not None
                else None
            ),
            "drive_2": (
                {
                    "c": float(res.drive_2.c),
                    "theta": float(res.drive_2.theta),
                    "k": float(res.drive_2.k),
                }
                if setup.drive_2 is not None and res.drive_2 is not None
                else None
            ),
            "harmonics": harmonics_out,
            "poly_coeffs": poly_out,
            "active_only": active_only_dict,
        },
    }


def export_run_json(
    filepath: Path,
    payload: OptimizationRunPayload,
    kinogram_step: float = 0.5,
) -> None:
    """Зберігає повний знімок запуску у JSON-файл."""
    data = build_export_dict(payload, kinogram_step=kinogram_step)
    filepath.write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _fmt_pct(before: float, after: float) -> str:
    if before <= 1e-12:
        return "—"
    return f"{(after - before) / before * 100.0:+.1f}%"


def export_run_txt(
    filepath: Path, payload: OptimizationRunPayload, angle_unit: str = ANGLE_DEG
) -> None:
    """Формує читабельний текстовий звіт українською мовою."""
    rec = payload.manipulator_record
    setup = payload.setup
    op = setup.operation
    ang = op.angles
    res: ExperimentResult = payload.result
    base: ExperimentResult = payload.baseline
    phases = setup.get_phases()
    unit = normalize_angle_unit(angle_unit)
    a_sym = angle_symbol(unit)

    mode_names = {
        "cycle": "Повний цикл",
        "phase1": "Лише фаза 1",
        "phase2": "Лише фаза 2",
    }
    lines: list[str] = [
        "LinkLab — Звіт про оптимізацію траєкторії маніпулятора",
        "=" * 64,
        f"Дата формування: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Метод оптимізації: {payload.method_name}",
        "",
        "1. МАНІПУЛЯТОР",
        "-" * 64,
        f"Назва: {rec.name}",
        (
            f"Геометрія: l1 = {rec.link_1_length} м, l2 = {rec.link_2_length} м, "
            f"D = {rec.diameter_outer} м, d = {rec.diameter_inner} м, "
            f"rho = {rec.material_density} кг/м^3"
        ),
        "",
        "2. ТРАНСПОРТНА ОПЕРАЦІЯ ТА НАЛАШТУВАННЯ",
        "-" * 64,
        f"Тип руху: {mode_names.get(setup.mode, setup.mode)}",
        f"Площина руху: {'горизонтальна (g = 0 м/с^2)' if op.g == 0 else f'вертикальна (g = {op.g:g} м/с^2)'}",
        f"alpha_1: {format_angle_value(ang.alpha_1_start, unit)} {a_sym} -> {format_angle_value(ang.alpha_1_end, unit)} {a_sym}",
        f"alpha_2: {format_angle_value(ang.alpha_2_start, unit)} {a_sym} -> {format_angle_value(ang.alpha_2_end, unit)} {a_sym}",
    ]
    if setup.mode in ("cycle", "phase1"):
        lines.append(
            f"Тривалість фази 1 (T1): {op.T_1:g} с, маса вантажу m: {op.payload_mass:g} кг"
        )
    if setup.mode in ("cycle", "phase2"):
        lines.append(f"Тривалість фази 2 (T2): {op.T_2:g} с")
    lines.extend(
        [
            f"Кількість гармонік n: {payload.n_harmonics}",
            f"Масштабування гармонік: {HARMONIC_SCALING_LABELS.get(payload.options.harmonic_scaling, payload.options.harmonic_scaling)}",
            f"Точок дискретизації: {setup.num_points}",
            (
                f"Збіжність: {'так' if res.converged else 'досягнуто ліміт ітерацій'} | "
                f"Ітерацій: {res.iterations} | Обчислень функції: {res.func_evals} | "
                f"Час: {res.elapsed_time:.2f} с"
            ),
        ]
    )

    if res.starts > 1 and res.start_energies:
        lines.append(f"Мультистарт: кращий старт #{res.best_start + 1} із {res.starts}")
        for idx, en in enumerate(res.start_energies, start=1):
            tag = " (детермінований)" if idx == 1 else " (випадковий)"
            best_mark = " <-- найкращий" if (idx - 1) == res.best_start else ""
            lines.append(f"  Старт #{idx}{tag}: {en:.4f} Дж{best_mark}")

    lines.extend(
        [
            "",
            "3. ВИТРАТИ ЕНЕРГІЇ АКТИВНИХ ПРИВОДІВ",
            "-" * 64,
            f"До оптимізації (z = 0):   {base.optimal_energy:.4f} Дж",
            f"Після оптимізації:        {res.optimal_energy:.4f} Дж ({_fmt_pct(base.optimal_energy, res.optimal_energy)})",
        ]
    )
    if len(phases) > 1:
        for idx, (e_b, e_a) in enumerate(
            zip(base.phase_energies, res.phase_energies), start=1
        ):
            lines.append(
                f"  Фаза {idx}: {e_b:.4f} -> {e_a:.4f} Дж ({_fmt_pct(e_b, e_a)})"
            )

    if payload.active_only_result is not None:
        act = payload.active_only_result
        diff_j = res.optimal_energy - act.optimal_energy
        lines.append(
            f"Оптимізація без пасивних приводів: {act.optimal_energy:.4f} Дж "
            f"(внесок приводів: {diff_j:+.4f} Дж, {_fmt_pct(act.optimal_energy, res.optimal_energy)})"
        )

    violations = format_limit_violations(setup.limits, payload.diag_after)
    if setup.limits is not None:
        lines.append("")
        if violations:
            lines.append("УВАГА — порушення обмежень на рух:")
            for v in violations:
                lines.append(f"  - {v}")
        else:
            lines.append("Обмеження на рух: усі задані обмеження виконано.")

    lines.extend(["", "4. ПАСИВНІ ПРИВОДИ", "-" * 64])
    if setup.drive_1 is None and setup.drive_2 is None:
        lines.append("Пасивні приводи не використовувалися.")
    else:
        for j_num, d_setup, d_res in (
            (1, setup.drive_1, res.drive_1),
            (2, setup.drive_2, res.drive_2),
        ):
            if d_setup is None or d_res is None:
                lines.append(f"Шарнір O{j_num}: вимкнено")
                continue
            flags = d_setup.optimize_flags()
            tags = ["опт." if f else "фікс." for f in flags]
            lines.append(
                f"Шарнір O{j_num}: "
                f"c{j_num} = {d_res.c:.4f} Н*м/рад [{tags[0]}], "
                f"theta{j_num} = {format_angle_value(d_res.theta, unit)} {a_sym} [{tags[1]}], "
                f"k{j_num} = {d_res.k:.4f} Н*м*с/рад [{tags[2]}]"
            )

    lines.extend(["", "5. ОПТИМІЗОВАНИЙ ВЕКТОР z (ГАРМОНІКИ)", "-" * 64])
    for p_idx, harm in enumerate(res.harmonics, start=1):
        lines.append(f"Фаза {p_idx}:")
        lines.append(
            f"  {'k':>2} | {'a_k (л.1)':>11} {'b_k (л.1)':>11} | {'a_k (л.2)':>11} {'b_k (л.2)':>11}"
        )
        for k_i in range(harm.n):
            lines.append(
                f"  {k_i + 1:>2} | {harm.a_1[k_i]:>11.5f} {harm.b_1[k_i]:>11.5f} | "
                f"{harm.a_2[k_i]:>11.5f} {harm.b_2[k_i]:>11.5f}"
            )

    lines.extend(["", "6. КОЕФІЦІЄНТИ КУБІЧНИХ ПОЛІНОМІВ (d_j при t^j)", "-" * 64])
    for p_idx, (phase, harm) in enumerate(zip(phases, res.harmonics), start=1):
        c1 = compute_poly_coeffs(
            phase.angles.alpha_1_start,
            phase.angles.alpha_1_end,
            phase.duration,
            harm.a_1,
            harm.b_1,
        )
        c2 = compute_poly_coeffs(
            phase.angles.alpha_2_start,
            phase.angles.alpha_2_end,
            phase.duration,
            harm.a_2,
            harm.b_2,
        )
        lines.append(f"Фаза {p_idx}:")
        lines.append(f"  {'j':>2} | {'d_1j':>12} | {'d_2j':>12}")
        for j in range(4):
            lines.append(f"  {j:>2} | {c1[j]:>12.5f} | {c2[j]:>12.5f}")

    filepath.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _to_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _to_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _parse_drive_dict(raw: Any) -> Optional[dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    raw_init = raw.get("initial")
    src: dict[str, Any] = raw_init if isinstance(raw_init, dict) else raw
    return {
        "c": _to_float(src.get("c")),
        "theta": _to_float(src.get("theta")),
        "k": _to_float(src.get("k")),
        "optimize_c": bool(raw.get("optimize_c", True)),
        "optimize_theta": bool(raw.get("optimize_theta", True)),
        "optimize_k": bool(raw.get("optimize_k", True)),
    }


def _parse_limits_dict(raw: Any) -> dict[str, Optional[float]]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Optional[float]] = {}

    for idx in (1, 2):
        rng_deg = raw.get(f"alpha_{idx}_range_deg")
        rng_rad = raw.get(f"alpha_{idx}_range")
        if isinstance(rng_deg, (list, tuple)) and len(rng_deg) == 2:
            lo, hi = _to_float(rng_deg[0]), _to_float(rng_deg[1])
            if lo is not None:
                out[f"alpha_{idx}_min_deg"] = lo
            if hi is not None:
                out[f"alpha_{idx}_max_deg"] = hi
        elif isinstance(rng_rad, (list, tuple)) and len(rng_rad) == 2:
            lo, hi = _to_float(rng_rad[0]), _to_float(rng_rad[1])
            if lo is not None:
                out[f"alpha_{idx}_min_deg"] = _round_deg(lo)
            if hi is not None:
                out[f"alpha_{idx}_max_deg"] = _round_deg(hi)

        for bound in ("min", "max"):
            k_deg = f"alpha_{idx}_{bound}_deg"
            k_rad = f"alpha_{idx}_{bound}"
            v_deg = _to_float(raw.get(k_deg))
            if v_deg is not None:
                out[k_deg] = v_deg
            elif k_deg not in out:
                v_rad = _to_float(raw.get(k_rad))
                if v_rad is not None:
                    out[k_deg] = _round_deg(v_rad)

    for canonical, alias in (
        ("max_d_alpha_1", "max_dalpha_1"),
        ("max_d_alpha_2", "max_dalpha_2"),
        ("max_u_1", None),
        ("max_u_2", None),
    ):
        val = _to_float(raw.get(canonical))
        if val is None and alias is not None:
            val = _to_float(raw.get(alias))
        if val is not None:
            out[canonical] = val

    return out


def load_import_config(filepath: Path) -> dict[str, Any]:
    """Зчитує JSON формату linklab_run_v1 або конфіг консольної версії (configs/*.json)."""
    raw = json.loads(filepath.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("JSON-файл має містити об'єкт на верхньому рівні.")

    warnings: list[str] = []

    # 1. Формат GUI (linklab_run_v1)
    raw_inp = raw.get("inputs")
    if raw.get("format") == FORMAT_VERSION or isinstance(raw_inp, dict):
        inp: dict[str, Any] = raw_inp if isinstance(raw_inp, dict) else {}
        raw_manip = raw.get("manipulator")
        manip: dict[str, Any] = raw_manip if isinstance(raw_manip, dict) else {}
        raw_ang = inp.get("angles_deg")
        ang: dict[str, Any] = raw_ang if isinstance(raw_ang, dict) else {}

        use_d1 = inp.get("use_drive_1")
        use_d2 = inp.get("use_drive_2")
        tol_val = _to_float(inp.get("tol"))
        if tol_val is None:
            tol_val = _to_float(inp.get("epsilon"))

        raw_res = raw.get("results")
        res_dict: dict[str, Any] = raw_res if isinstance(raw_res, dict) else {}
        solved_harmonics: list[dict[str, Any]] = []
        raw_harms = res_dict.get("harmonics")
        if isinstance(raw_harms, list):
            for idx_h, item in enumerate(raw_harms, start=1):
                if not isinstance(item, dict):
                    continue
                a1_list = [_to_float(v) for v in (item.get("a_1") or [])]
                b1_list = [_to_float(v) for v in (item.get("b_1") or [])]
                a2_list = [_to_float(v) for v in (item.get("a_2") or [])]
                b2_list = [_to_float(v) for v in (item.get("b_2") or [])]
                solved_harmonics.append(
                    {
                        "phase": _to_int(item.get("phase")) or idx_h,
                        "a_1": [v if v is not None else 0.0 for v in a1_list],
                        "b_1": [v if v is not None else 0.0 for v in b1_list],
                        "a_2": [v if v is not None else 0.0 for v in a2_list],
                        "b_2": [v if v is not None else 0.0 for v in b2_list],
                    }
                )

        solved_d1 = _parse_drive_dict(res_dict.get("drive_1"))
        solved_d2 = _parse_drive_dict(res_dict.get("drive_2"))

        return {
            "manipulator_id": _to_int(manip.get("id")),
            "manipulator_name": str(manip.get("name", "")).strip() or None,
            "mode": str(inp.get("mode", "cycle")),
            "g": _to_float(inp.get("g")),
            "angles_deg": {
                "alpha_1_start": _to_float(ang.get("alpha_1_start")),
                "alpha_1_end": _to_float(ang.get("alpha_1_end")),
                "alpha_2_start": _to_float(ang.get("alpha_2_start")),
                "alpha_2_end": _to_float(ang.get("alpha_2_end")),
            },
            "T_1": _to_float(inp.get("T_1")),
            "T_2": _to_float(inp.get("T_2")),
            "payload_mass": _to_float(inp.get("payload_mass")),
            "n_harmonics": _to_int(inp.get("n_harmonics")),
            "use_drive_1": use_d1 if isinstance(use_d1, bool) else None,
            "use_drive_2": use_d2 if isinstance(use_d2, bool) else None,
            "drive_1": _parse_drive_dict(inp.get("drive_1")),
            "drive_2": _parse_drive_dict(inp.get("drive_2")),
            "compare_without_drives": bool(inp.get("compare_without_drives", False)),
            "num_points": _to_int(inp.get("num_points")),
            "max_iter": _to_int(inp.get("max_iter")),
            "tol": tol_val,
            "harmonic_scaling": (
                str(inp.get("harmonic_scaling"))
                if inp.get("harmonic_scaling") in VALID_HARMONIC_SCALINGS
                else "none"
            ),
            "restarts": _to_int(inp.get("restarts")),
            "seed": _to_int(inp.get("seed")),
            "start_scale": _to_float(inp.get("start_scale")),
            "kinogram_step": _to_float(inp.get("kinogram_step")),
            "limits": _parse_limits_dict(inp.get("limits")),
            "warnings": warnings,
            "method": raw.get("method"),
            "method_key": raw.get("method_key"),
            "solved_harmonics": solved_harmonics or None,
            "solved_drive_1": solved_d1,
            "solved_drive_2": solved_d2,
        }

    # 2. Формат консольних конфігів (configs/*.json)
    manip_name: Optional[str] = None
    raw_manip = raw.get("manipulator")
    if isinstance(raw_manip, str):
        manip_name = raw_manip.strip() or None
    elif isinstance(raw_manip, dict):
        manip_name = (
            str(raw_manip.get("name") or raw_manip.get("base") or "").strip() or None
        )
        custom_keys = set(raw_manip.keys()) - {"name", "base"}
        if custom_keys:
            warnings.append(
                'У CLI-конфігу задано власні параметри маніпулятора — створіть його на сторінці "Маніпулятори", якщо потрібен точний збіг.'
            )

    angles_deg: dict[str, Optional[float]] = {
        "alpha_1_start": None,
        "alpha_1_end": None,
        "alpha_2_start": None,
        "alpha_2_end": None,
    }
    raw_ang = raw.get("angle_set")
    if isinstance(raw_ang, str) and raw_ang in _CLI_ANGLE_PRESETS:
        angles_deg.update(_CLI_ANGLE_PRESETS[raw_ang])
    elif isinstance(raw_ang, dict):
        for k in ("alpha_1_start", "alpha_1_end", "alpha_2_start", "alpha_2_end"):
            val = _to_float(raw_ang.get(f"{k}_deg"))
            if val is None:
                val = _to_float(raw_ang.get(k))
            angles_deg[k] = val

    n_val = _to_int(raw.get("n_harmonics"))
    raw_n_vals = raw.get("n_values")
    if n_val is None and isinstance(raw_n_vals, list) and raw_n_vals:
        n_val = _to_int(raw_n_vals[0])
        if len(raw_n_vals) > 1:
            warnings.append(
                f"Конфіг містить серію n_values — підставлено перше значення (n = {n_val})."
            )

    mode = str(raw.get("mode", "cycle"))
    if mode not in ("cycle", "phase1", "phase2"):
        mode = "cycle"

    tol_val = _to_float(raw.get("tol"))
    if tol_val is None:
        tol_val = _to_float(raw.get("epsilon"))

    use_d1 = raw.get("use_drive_1")
    use_d2 = raw.get("use_drive_2")

    return {
        "manipulator_id": None,
        "manipulator_name": manip_name,
        "mode": mode,
        "g": _to_float(raw.get("g")),
        "angles_deg": angles_deg,
        "T_1": _to_float(raw.get("T_1")),
        "T_2": _to_float(raw.get("T_2")),
        "payload_mass": _to_float(raw.get("payload_mass")),
        "n_harmonics": n_val,
        "use_drive_1": use_d1 if isinstance(use_d1, bool) else None,
        "use_drive_2": use_d2 if isinstance(use_d2, bool) else None,
        "drive_1": _parse_drive_dict(raw.get("drive_1")),
        "drive_2": _parse_drive_dict(raw.get("drive_2")),
        "compare_without_drives": str(raw.get("scenario", "")).lower() == "compare",
        "num_points": _to_int(raw.get("num_points")),
        "max_iter": _to_int(raw.get("max_iter")),
        "tol": tol_val,
        "harmonic_scaling": (
            str(raw.get("harmonic_scaling"))
            if raw.get("harmonic_scaling") in VALID_HARMONIC_SCALINGS
            else "none"
        ),
        "restarts": _to_int(raw.get("restarts")),
        "seed": _to_int(raw.get("seed")),
        "start_scale": _to_float(raw.get("start_scale")),
        "kinogram_step": _to_float(raw.get("time_step")),
        "limits": _parse_limits_dict(raw.get("limits")),
        "warnings": warnings,
        "method": raw.get("method"),
        "method_key": raw.get("method_key") or raw.get("method"),
    }


def _sample_phase_arrays(
    setup: ExperimentSetup,
    result: ExperimentResult,
    use_drives: bool,
) -> list[dict[str, np.ndarray]]:
    """Обчислює масиви t, α₁, α̇₁, α₂, α̇₂, u₁, u₂ на сітці num_points для кожної фази."""
    phases = setup.get_phases()
    g = setup.get_g()
    num_points = setup.num_points

    if use_drives:
        d1, d2 = result.drive_1, result.drive_2
        c1, th1, k1 = float(d1.c), float(d1.theta), float(d1.k)
        c2, th2, k2 = float(d2.c), float(d2.theta), float(d2.k)
    else:
        c1 = th1 = k1 = c2 = th2 = k2 = 0.0

    sampled: list[dict[str, np.ndarray]] = []
    t_offset = 0.0

    for phase, harm in zip(phases, result.harmonics):
        t_local = np.linspace(0.0, phase.duration, num_points)
        ang = phase.angles

        al1, dal1, ddal1 = compute_link_kinematics(
            t_local,
            ang.alpha_1_start,
            ang.alpha_1_end,
            phase.duration,
            harm.a_1,
            harm.b_1,
        )
        al2, dal2, ddal2 = compute_link_kinematics(
            t_local,
            ang.alpha_2_start,
            ang.alpha_2_end,
            phase.duration,
            harm.a_2,
            harm.b_2,
        )

        coef = ReducedCoefficients(setup.manipulator, phase.payload_mass, g)
        p1, p2 = drive_torques(al1, dal1, al2, dal2, c1, th1, k1, c2, th2, k2)
        u1, u2 = active_torques(coef, al1, dal1, ddal1, al2, dal2, ddal2, p1, p2)

        sampled.append(
            {
                "t_s": t_local + t_offset,
                "t_phase_s": t_local,
                "alpha1": al1,
                "d_alpha1": dal1,
                "alpha2": al2,
                "d_alpha2": dal2,
                "u1": u1,
                "u2": u2,
            }
        )
        t_offset += phase.duration

    return sampled


def export_trajectory_csv(
    payload: OptimizationRunPayload,
    filepath: str | Path,
    angle_unit: str = ANGLE_DEG,
) -> None:
    """Зберігає часові ряди графіків (кути, швидкості, активні моменти) у CSV-файл."""
    unit = normalize_angle_unit(angle_unit)
    scale = 1.0 if unit == ANGLE_RAD else float(180.0 / np.pi)
    a_sfx = "rad" if unit == ANGLE_RAD else "deg"
    v_sfx = "rad_s" if unit == ANGLE_RAD else "deg_s"

    setup = payload.setup
    before_phases = _sample_phase_arrays(setup, payload.baseline, use_drives=False)
    after_phases = _sample_phase_arrays(
        setup, payload.result, use_drives=setup.has_drives()
    )

    no_drives_phases: list[dict[str, np.ndarray]] | None = None
    if payload.active_only_result is not None:
        no_drives_phases = _sample_phase_arrays(
            setup.without_drives(), payload.active_only_result, use_drives=False
        )

    headers = [
        "phase",
        "t_s",
        "t_phase_s",
        f"alpha1_before_{a_sfx}",
        f"d_alpha1_before_{v_sfx}",
        f"alpha2_before_{a_sfx}",
        f"d_alpha2_before_{v_sfx}",
        "u1_before_Nm",
        "u2_before_Nm",
        f"alpha1_after_{a_sfx}",
        f"d_alpha1_after_{v_sfx}",
        f"alpha2_after_{a_sfx}",
        f"d_alpha2_after_{v_sfx}",
        "u1_after_Nm",
        "u2_after_Nm",
    ]
    if no_drives_phases is not None:
        headers.extend(
            [
                f"alpha1_no_drives_{a_sfx}",
                f"d_alpha1_no_drives_{v_sfx}",
                f"alpha2_no_drives_{a_sfx}",
                f"d_alpha2_no_drives_{v_sfx}",
                "u1_no_drives_Nm",
                "u2_no_drives_Nm",
            ]
        )

    def _fmt(val: float) -> str:
        return f"{float(val):.6f}"

    out_path = Path(filepath)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)

        for phase_idx, (bef, aft) in enumerate(
            zip(before_phases, after_phases), start=1
        ):
            nd = (
                no_drives_phases[phase_idx - 1]
                if no_drives_phases is not None
                else None
            )
            n_pts = len(aft["t_s"])
            for i in range(n_pts):
                row = [
                    str(phase_idx),
                    _fmt(aft["t_s"][i]),
                    _fmt(aft["t_phase_s"][i]),
                    _fmt(bef["alpha1"][i] * scale),
                    _fmt(bef["d_alpha1"][i] * scale),
                    _fmt(bef["alpha2"][i] * scale),
                    _fmt(bef["d_alpha2"][i] * scale),
                    _fmt(bef["u1"][i]),
                    _fmt(bef["u2"][i]),
                    _fmt(aft["alpha1"][i] * scale),
                    _fmt(aft["d_alpha1"][i] * scale),
                    _fmt(aft["alpha2"][i] * scale),
                    _fmt(aft["d_alpha2"][i] * scale),
                    _fmt(aft["u1"][i]),
                    _fmt(aft["u2"][i]),
                ]
                if nd is not None:
                    row.extend(
                        [
                            _fmt(nd["alpha1"][i] * scale),
                            _fmt(nd["d_alpha1"][i] * scale),
                            _fmt(nd["alpha2"][i] * scale),
                            _fmt(nd["d_alpha2"][i] * scale),
                            _fmt(nd["u1"][i]),
                            _fmt(nd["u2"][i]),
                        ]
                    )
                writer.writerow(row)


def export_series_n_txt(
    filepath: Path,
    series: SeriesNRunPayload,
    angle_unit: str = ANGLE_DEG,
) -> None:
    """Зберігає зведений текстовий звіт для серії запусків за n."""
    rec = series.manipulator_record
    setup = series.setup
    op = setup.operation
    ang = op.angles
    unit = normalize_angle_unit(angle_unit)
    a_sym = angle_symbol(unit)

    mode_names = {
        "cycle": "Повний цикл",
        "phase1": "Лише фаза 1",
        "phase2": "Лише фаза 2",
    }
    has_nd = any(r.active_only_result is not None for r in series.runs)
    eff_iters, eff_evals, eff_times = series_n_effective_costs(series)
    ws_note = (
        "увімкнено (ітерації, обчислення та час у таблиці — накопичені)"
        if series.warm_start
        else "вимкнено"
    )

    lines: list[str] = [
        "LinkLab — Зведений звіт серії оптимізацій за кількістю гармонік n",
        "=" * 76,
        f"Дата формування: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Метод оптимізації: {series.method_name}",
        f"Warm Start: {ws_note}",
        f"Масштабування гармонік: {HARMONIC_SCALING_LABELS.get(series.options.harmonic_scaling, series.options.harmonic_scaling)}",
        f"Значення n: {', '.join(str(v) for v in series.n_values)}",
        f"Загальний час розрахунку: {series.total_elapsed_time:.2f} с",
        "",
        f"Маніпулятор: {rec.name} (l1={rec.link_1_length} м, l2={rec.link_2_length} м)",
        f"Тип руху: {mode_names.get(setup.mode, setup.mode)} "
        f"({'горизонтальна, g = 0' if op.g == 0 else f'вертикальна, g = {op.g:g}'}) | "
        f"alpha_1: {format_angle_value(ang.alpha_1_start, unit)} {a_sym} -> {format_angle_value(ang.alpha_1_end, unit)} {a_sym} | "
        f"alpha_2: {format_angle_value(ang.alpha_2_start, unit)} {a_sym} -> {format_angle_value(ang.alpha_2_end, unit)} {a_sym}",
        f"Базова енергія (z = 0, без приводів): {series.baseline.optimal_energy:.4f} Дж",
        "",
        "ЗВЕДЕНА ТАБЛИЦЯ РЕЗУЛЬТАТІВ",
        "-" * 76,
    ]

    it_h = "Ітер. Σ" if series.warm_start else "Ітер."
    ev_h = "Обчисл. Σ" if series.warm_start else "Обчисл."
    tm_h = "Час Σ, с" if series.warm_start else "Час, с"
    if has_nd:
        lines.append(
            f"{'n':>3} | {'E*, Дж':>10} | {'Без прив.':>10} | {'Зміна':>8} | {it_h:>7} | {ev_h:>9} | {tm_h:>8}"
        )
    else:
        lines.append(
            f"{'n':>3} | {'E*, Дж':>10} | {'Зміна':>8} | {it_h:>7} | {ev_h:>9} | {tm_h:>8}"
        )
    lines.append("-" * 76)

    base_e = series.baseline.optimal_energy
    for idx, run in enumerate(series.runs):
        res = run.result
        pct = _fmt_pct(base_e, res.optimal_energy)
        if has_nd:
            nd_s = (
                f"{run.active_only_result.optimal_energy:.4f}"
                if run.active_only_result is not None
                else "—"
            )
            lines.append(
                f"{run.n_harmonics:>3} | {res.optimal_energy:>10.4f} | {nd_s:>10} | {pct:>8} | "
                f"{eff_iters[idx]:>7} | {eff_evals[idx]:>9} | {eff_times[idx]:>8.2f}"
            )
        else:
            lines.append(
                f"{run.n_harmonics:>3} | {res.optimal_energy:>10.4f} | {pct:>8} | "
                f"{eff_iters[idx]:>7} | {eff_evals[idx]:>9} | {eff_times[idx]:>8.2f}"
            )

    best_idx = find_series_n_best_index(series)
    best_run = series.runs[best_idx]
    plateau_idx = find_series_n_plateau_index(series)
    lines.extend(
        [
            "-" * 76,
            f"Найкращий результат: n = {best_run.n_harmonics}, "
            f"E* = {best_run.result.optimal_energy:.4f} Дж ({_fmt_pct(base_e, best_run.result.optimal_energy)})",
        ]
    )
    if plateau_idx is not None:
        p_run = series.runs[plateau_idx]
        lines.append(
            f"Точка насичення (плато): n = {p_run.n_harmonics}, "
            f"E* = {p_run.result.optimal_energy:.4f} Дж ({_fmt_pct(base_e, p_run.result.optimal_energy)})"
        )

    filepath.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_series_n_csv(
    series: SeriesNRunPayload,
    filepath: str | Path,
    angle_unit: str = ANGLE_DEG,
) -> None:
    """Зберігає зведену таблицю серії за n у CSV-файл."""
    unit = normalize_angle_unit(angle_unit)
    th_sfx = "rad" if unit == ANGLE_RAD else "deg"
    scale = 1.0 if unit == ANGLE_RAD else float(180.0 / np.pi)
    has_nd = any(r.active_only_result is not None for r in series.runs)
    has_d1 = series.setup.drive_1 is not None
    has_d2 = series.setup.drive_2 is not None

    eff_iters, eff_evals, eff_times = series_n_effective_costs(series)

    headers = ["n", "baseline_energy_J", "optimal_energy_J", "change_pct"]
    if has_nd:
        headers.append("no_drives_energy_J")
    headers.extend(["iterations", "func_evals", "elapsed_s"])
    if series.warm_start:
        headers.extend(["cum_iterations", "cum_func_evals", "cum_elapsed_s"])
    headers.append("converged")
    if has_d1:
        headers.extend(["c1_Nm_rad", f"theta1_{th_sfx}", "k1_Nms_rad"])
    if has_d2:
        headers.extend(["c2_Nm_rad", f"theta2_{th_sfx}", "k2_Nms_rad"])

    base_e = series.baseline.optimal_energy
    with Path(filepath).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for idx, run in enumerate(series.runs):
            res = run.result
            pct = (
                ((res.optimal_energy - base_e) / base_e * 100.0)
                if base_e > 1e-12
                else 0.0
            )
            row = [
                str(run.n_harmonics),
                f"{base_e:.6f}",
                f"{res.optimal_energy:.6f}",
                f"{pct:.2f}",
            ]
            if has_nd:
                nd_val = (
                    run.active_only_result.optimal_energy
                    if run.active_only_result is not None
                    else float("nan")
                )
                row.append(f"{nd_val:.6f}")
            row.extend(
                [
                    str(res.iterations),
                    str(res.func_evals),
                    f"{res.elapsed_time:.3f}",
                ]
            )
            if series.warm_start:
                row.extend(
                    [
                        str(eff_iters[idx]),
                        str(eff_evals[idx]),
                        f"{eff_times[idx]:.3f}",
                    ]
                )
            row.append("1" if res.converged else "0")

            if has_d1:
                row.extend(
                    [
                        f"{res.drive_1.c:.6f}",
                        f"{res.drive_1.theta * scale:.6f}",
                        f"{res.drive_1.k:.6f}",
                    ]
                )
            if has_d2:
                row.extend(
                    [
                        f"{res.drive_2.c:.6f}",
                        f"{res.drive_2.theta * scale:.6f}",
                        f"{res.drive_2.k:.6f}",
                    ]
                )
            writer.writerow(row)


def export_methods_compare_txt(
    filepath: Path,
    cmp_payload: MethodsComparePayload,
    angle_unit: str = ANGLE_DEG,
) -> None:
    """Експортує зведений текстовий звіт порівняння методів оптимізації."""
    unit = normalize_angle_unit(angle_unit)
    setup = cmp_payload.setup
    op = setup.operation
    rec = cmp_payload.manipulator_record
    mode_names = {
        "cycle": "Повний цикл",
        "phase1": "Лише фаза 1",
        "phase2": "Лише фаза 2",
    }
    ws_text = (
        "Warm Start (1 -> n)" if cmp_payload.warm_start else "старт з нуля (z = 0)"
    )
    base_e = cmp_payload.baseline.optimal_energy
    best_run = min(cmp_payload.runs, key=lambda r: r.result.optimal_energy)

    lines = [
        "=== LinkLab: Порівняння методів оптимізації ===",
        f"Маніпулятор: {rec.name}",
        f"Тип руху: {mode_names.get(setup.mode, setup.mode)} "
        f"({'горизонтальна, g = 0' if op.g == 0 else f'вертикальна, g = {op.g:g}'}) | "
        f"n = {cmp_payload.n_harmonics} | {ws_text}",
        f"Чисельні параметри: точок сітки = {setup.num_points}, "
        f"макс. ітерацій = {cmp_payload.options.max_iter}, tol = {cmp_payload.options.epsilon:g}, "
        f"масштабування = {HARMONIC_SCALING_LABELS.get(cmp_payload.options.harmonic_scaling, cmp_payload.options.harmonic_scaling)}, "
        f"мультистарт = +{cmp_payload.options.restarts}",
        f"Базова енергія (до оптимізації): {base_e:.4f} Дж",
        f"Найкращий метод: {best_run.method_name} ({best_run.result.optimal_energy:.4f} Дж)",
        f"Загальний час виконання: {cmp_payload.total_elapsed_time:.2f} с",
        "",
        f"{'Метод':<22} | {'E*, Дж':>10} | {'Зміна':>8} | {'Ітер.':>6} | {'Обчисл.':>9} | {'Час, с':>7} | {'Збіжність'}",
        "-" * 88,
    ]
    for run in cmp_payload.runs:
        res = run.result
        pct = (
            ((res.optimal_energy - base_e) / base_e * 100.0) if base_e > 1e-12 else 0.0
        )
        conv = "так" if res.converged else "ліміт"
        lines.append(
            f"{run.method_name:<22} | {res.optimal_energy:>10.4f} | {pct:>+7.1f}% | "
            f"{res.iterations:>6d} | {res.func_evals:>9d} | {res.elapsed_time:>7.2f} | {conv}"
        )

    if setup.drive_1 is not None or setup.drive_2 is not None:
        th_sym = angle_symbol(unit)
        lines.append("")
        lines.append(f"--- Знайдені параметри пасивних приводів (кути в {th_sym}) ---")
        for run in cmp_payload.runs:
            res = run.result
            parts = []
            if setup.drive_1 is not None:
                parts.append(
                    f"O1: c1={res.drive_1.c:.3f}, th1={format_angle_value(res.drive_1.theta, unit)}, k1={res.drive_1.k:.3f}"
                )
            if setup.drive_2 is not None:
                parts.append(
                    f"O2: c2={res.drive_2.c:.3f}, th2={format_angle_value(res.drive_2.theta, unit)}, k2={res.drive_2.k:.3f}"
                )
            lines.append(f"  {run.method_name}: " + " | ".join(parts))

    Path(filepath).write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_methods_compare_csv(
    cmp_payload: MethodsComparePayload,
    filepath: Path,
    angle_unit: str = ANGLE_DEG,
) -> None:
    """Експортує зведену таблицю порівняння методів оптимізації у CSV."""
    unit = normalize_angle_unit(angle_unit)
    th_sfx = "rad" if unit == ANGLE_RAD else "deg"
    scale = 1.0 if unit == ANGLE_RAD else float(180.0 / np.pi)
    has_d1 = cmp_payload.setup.drive_1 is not None
    has_d2 = cmp_payload.setup.drive_2 is not None

    headers = [
        "method_key",
        "method_name",
        "n",
        "baseline_energy_J",
        "optimal_energy_J",
        "change_pct",
        "iterations",
        "func_evals",
        "elapsed_s",
        "converged",
    ]
    if has_d1:
        headers.extend(["c1_Nm_rad", f"theta1_{th_sfx}", "k1_Nms_rad"])
    if has_d2:
        headers.extend(["c2_Nm_rad", f"theta2_{th_sfx}", "k2_Nms_rad"])

    base_e = cmp_payload.baseline.optimal_energy
    with Path(filepath).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for run in cmp_payload.runs:
            res = run.result
            pct = (
                ((res.optimal_energy - base_e) / base_e * 100.0)
                if base_e > 1e-12
                else 0.0
            )
            row = [
                run.options.method,
                run.method_name,
                str(run.n_harmonics),
                f"{base_e:.6f}",
                f"{res.optimal_energy:.6f}",
                f"{pct:.2f}",
                str(res.iterations),
                str(res.func_evals),
                f"{res.elapsed_time:.3f}",
                "1" if res.converged else "0",
            ]
            if has_d1:
                row.extend(
                    [
                        f"{res.drive_1.c:.6f}",
                        f"{res.drive_1.theta * scale:.6f}",
                        f"{res.drive_1.k:.6f}",
                    ]
                )
            if has_d2:
                row.extend(
                    [
                        f"{res.drive_2.c:.6f}",
                        f"{res.drive_2.theta * scale:.6f}",
                        f"{res.drive_2.k:.6f}",
                    ]
                )
            writer.writerow(row)


def export_angle_series_txt(
    filepath: Path,
    angle_series: AngleSeriesRunPayload,
    angle_unit: str = ANGLE_DEG,
) -> None:
    """Експортує зведений текстовий звіт дослідження за наборами крайових кутів."""
    unit = normalize_angle_unit(angle_unit)
    a_sym = angle_symbol(unit)
    setup = angle_series.base_setup
    op = setup.operation
    rec = angle_series.manipulator_record
    is_vertical = setup.get_g() > 0.0
    has_nd = any(e.run.active_only_result is not None for e in angle_series.entries)

    mode_names = {
        "cycle": "Повний цикл",
        "phase1": "Лише фаза 1",
        "phase2": "Лише фаза 2",
    }
    ws_text = (
        "Warm Start (1 -> n)" if angle_series.warm_start else "старт з нуля (z = 0)"
    )

    lines: list[str] = [
        "LinkLab — Зведений звіт дослідження за наборами крайових кутів",
        "=" * 92,
        f"Дата формування: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Маніпулятор: {rec.name} (l1={rec.link_1_length} м, l2={rec.link_2_length} м)",
        f"Тип руху: {mode_names.get(setup.mode, setup.mode)} "
        f"({'горизонтальна, g = 0' if op.g == 0 else f'вертикальна, g = {op.g:g}'}) | "
        f"Метод: {angle_series.method_name} | n = {angle_series.n_harmonics} | {ws_text}",
        f"Чисельні параметри: точок сітки = {setup.num_points}, "
        f"макс. ітерацій = {angle_series.options.max_iter}, tol = {angle_series.options.epsilon:g}, "
        f"масштабування = {HARMONIC_SCALING_LABELS.get(angle_series.options.harmonic_scaling, angle_series.options.harmonic_scaling)}, "
        f"мультистарт = +{angle_series.options.restarts}",
        f"Загальний час виконання: {angle_series.total_elapsed_time:.2f} с",
        "",
        f"ЗВЕДЕНА ТАБЛИЦЯ РЕЗУЛЬТАТІВ (кути у {a_sym})",
        "-" * 92,
    ]

    hdr_parts = [
        f"{'Набір':<14}",
        f"{'alpha_1':<15}",
        f"{'alpha_2':<15}",
        f"{'E0, Дж':>9}",
        f"{'E*, Дж':>9}",
    ]
    if has_nd:
        hdr_parts.append(f"{'Без прив.':>9}")
    if is_vertical:
        hdr_parts.extend([f"{'|dV|, Дж':>9}", f"{'E*/|dV|':>8}"])
    hdr_parts.extend(
        [f"{'Зміна':>8}", f"{'Ітер.':>6}", f"{'Обчисл.':>8}", f"{'Час, с':>7}"]
    )
    lines.append(" | ".join(hdr_parts))
    lines.append("-" * 92)

    for entry in angle_series.entries:
        ang = entry.angles
        a1_s = f"{format_angle_value(ang.alpha_1_start, unit)}->{format_angle_value(ang.alpha_1_end, unit)}"
        a2_s = f"{format_angle_value(ang.alpha_2_start, unit)}->{format_angle_value(ang.alpha_2_end, unit)}"
        e0 = entry.run.baseline.optimal_energy
        res = entry.run.result
        e1 = res.optimal_energy
        pct = _fmt_pct(e0, e1)

        row_parts = [
            f"{entry.label:<14}",
            f"{a1_s:<15}",
            f"{a2_s:<15}",
            f"{e0:>9.3f}",
            f"{e1:>9.3f}",
        ]
        if has_nd:
            nd_s = (
                f"{entry.run.active_only_result.optimal_energy:.3f}"
                if entry.run.active_only_result
                else "—"
            )
            row_parts.append(f"{nd_s:>9}")
        if is_vertical:
            dv = entry.delta_v_bound
            ratio_s = f"{e1 / dv:.2f}x" if dv > 1e-9 else "—"
            row_parts.extend([f"{dv:>9.3f}", f"{ratio_s:>8}"])
        row_parts.extend(
            [
                f"{pct:>8}",
                f"{res.iterations:>6d}",
                f"{res.func_evals:>8d}",
                f"{res.elapsed_time:>7.2f}",
            ]
        )
        lines.append(" | ".join(row_parts))

    lines.append("-" * 92)
    if is_vertical:
        lines.append(
            "Примітка: |dV| — теоретична нижня межа витрат енергії без пасивних приводів "
            "(сума |Delta V| за активними фазами). Із пасивними приводами можливе E* < |dV|."
        )
    else:
        lines.append(
            "Примітка: рух у горизонтальній площині (g = 0), тому потенціальна межа |dV| = 0."
        )

    if setup.drive_1 is not None or setup.drive_2 is not None:
        lines.append("")
        lines.append(f"--- Знайдені параметри пасивних приводів (кути у {a_sym}) ---")
        for entry in angle_series.entries:
            res = entry.run.result
            parts: list[str] = []
            if setup.drive_1 is not None and res.drive_1 is not None:
                parts.append(
                    f"O1: c1={res.drive_1.c:.3f}, th1={format_angle_value(res.drive_1.theta, unit)}, k1={res.drive_1.k:.3f}"
                )
            if setup.drive_2 is not None and res.drive_2 is not None:
                parts.append(
                    f"O2: c2={res.drive_2.c:.3f}, th2={format_angle_value(res.drive_2.theta, unit)}, k2={res.drive_2.k:.3f}"
                )
            lines.append(f"  {entry.label}: " + " | ".join(parts))

    Path(filepath).write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_angle_series_csv(
    angle_series: AngleSeriesRunPayload,
    filepath: str | Path,
    angle_unit: str = ANGLE_DEG,
) -> None:
    """Експортує зведену таблицю дослідження за наборами крайових кутів у CSV."""
    unit = normalize_angle_unit(angle_unit)
    a_sfx = "rad" if unit == ANGLE_RAD else "deg"
    scale = 1.0 if unit == ANGLE_RAD else float(180.0 / np.pi)
    has_nd = any(e.run.active_only_result is not None for e in angle_series.entries)
    has_d1 = angle_series.base_setup.drive_1 is not None
    has_d2 = angle_series.base_setup.drive_2 is not None

    headers = [
        "label",
        f"alpha1_start_{a_sfx}",
        f"alpha1_end_{a_sfx}",
        f"alpha2_start_{a_sfx}",
        f"alpha2_end_{a_sfx}",
        "n",
        "baseline_energy_J",
        "optimal_energy_J",
    ]
    if has_nd:
        headers.append("no_drives_energy_J")
    headers.extend(
        [
            "delta_v_bound_J",
            "ratio_e_to_delta_v",
            "change_pct",
            "iterations",
            "func_evals",
            "elapsed_s",
            "converged",
        ]
    )
    if has_d1:
        headers.extend(["c1_Nm_rad", f"theta1_{a_sfx}", "k1_Nms_rad"])
    if has_d2:
        headers.extend(["c2_Nm_rad", f"theta2_{a_sfx}", "k2_Nms_rad"])

    with Path(filepath).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for entry in angle_series.entries:
            ang = entry.angles
            e0 = entry.run.baseline.optimal_energy
            res = entry.run.result
            e1 = res.optimal_energy
            dv = entry.delta_v_bound
            ratio_s = f"{e1 / dv:.4f}" if dv > 1e-9 else ""
            pct = ((e1 - e0) / e0 * 100.0) if e0 > 1e-12 else 0.0
            row = [
                entry.label,
                f"{ang.alpha_1_start * scale:.6f}",
                f"{ang.alpha_1_end * scale:.6f}",
                f"{ang.alpha_2_start * scale:.6f}",
                f"{ang.alpha_2_end * scale:.6f}",
                str(entry.run.n_harmonics),
                f"{e0:.6f}",
                f"{e1:.6f}",
            ]
            if has_nd:
                nd_val = (
                    entry.run.active_only_result.optimal_energy
                    if entry.run.active_only_result is not None
                    else float("nan")
                )
                row.append(f"{nd_val:.6f}")
            row.extend(
                [
                    f"{dv:.6f}",
                    ratio_s,
                    f"{pct:.2f}",
                    str(res.iterations),
                    str(res.func_evals),
                    f"{res.elapsed_time:.3f}",
                    "1" if res.converged else "0",
                ]
            )
            if has_d1:
                if res.drive_1 is not None:
                    row.extend(
                        [
                            f"{res.drive_1.c:.6f}",
                            f"{res.drive_1.theta * scale:.6f}",
                            f"{res.drive_1.k:.6f}",
                        ]
                    )
                else:
                    row.extend(["", "", ""])
            if has_d2:
                if res.drive_2 is not None:
                    row.extend(
                        [
                            f"{res.drive_2.c:.6f}",
                            f"{res.drive_2.theta * scale:.6f}",
                            f"{res.drive_2.k:.6f}",
                        ]
                    )
                else:
                    row.extend(["", "", ""])
            writer.writerow(row)

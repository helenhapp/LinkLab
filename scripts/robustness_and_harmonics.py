"""Аналіз спадання гармонік |a_k|, |b_k| та пакетна перевірка робастності
знайденого розв'язку за експортованим JSON-файлом LinkLab (linklab_run_v1).

Режими:
  1. harmonics  — таблиця коефіцієнтів (a_k, b_k) та амплітуд A_k = sqrt(a_k² + b_k²) по k = 1..n.
  2. robustness — чутливість зафіксованих (z*, c*, θ*, k*) до змін маси m, тривалостей T₁/T₂,
                  виробничих допусків пружин (c, θ) та в'язкого тертя k (із опцією --reoptimize).
"""

from __future__ import annotations

import argparse
import copy
import csv
import inspect
import json
import math
import sys
import unicodedata
from pathlib import Path
from typing import Any, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dynamics import compute_phase_dynamics  # noqa: E402
from models import (  # noqa: E402
    BoundaryAngles,
    ExperimentSetup,
    OperationConfig,
    PassiveDrive,
    PhaseHarmonics,
    TrajectoryLimits,
)
from optimization import (  # noqa: E402
    OptimizerOptions,
    evaluate_fixed_operation,
    limit_violation,
    optimize_operation,
)
from storage.database import ManipulatorDatabase, ManipulatorRecord  # noqa: E402
from storage.io_exchange import load_import_config  # noqa: E402


def _display_len(text: str) -> int:
    return sum(0 if unicodedata.combining(ch) else 1 for ch in text)


def _pad(text: str, width: int, right: bool = False) -> str:
    gap = max(0, width - _display_len(text))
    return (" " * gap + text) if right else (text + " " * gap)


def _print_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [_display_len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], _display_len(cell))
    print(" | ".join(_pad(h, widths[i], right=False) for i, h in enumerate(headers)))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(" | ".join(_pad(cell, widths[i], right=(i > 0)) for i, cell in enumerate(row)))


def _as_float(val: Any, default: float) -> float:
    return float(val) if val is not None else default


def _parse_float_list(raw: Optional[str]) -> list[float]:
    if not raw or not raw.strip():
        return []
    return [float(tok.strip()) for tok in raw.split(",") if tok.strip()]


def _record_from_json_snapshot(json_path: Path) -> Optional[ManipulatorRecord]:
    """Відновлює ManipulatorRecord безпосередньо зі знімка 'manipulator' у linklab_run_v1."""
    try:
        raw = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    m = raw.get("manipulator")
    if not isinstance(m, dict):
        return None

    sig = inspect.signature(ManipulatorRecord)
    kwargs: dict[str, Any] = {}
    for name, param in sig.parameters.items():
        if name in m and m[name] is not None:
            kwargs[name] = m[name]
        elif param.default is inspect.Parameter.empty:
            return None
    try:
        return ManipulatorRecord(**kwargs)
    except Exception:
        return None
    

def _open_database(db_path: Optional[Path] = None) -> ManipulatorDatabase:
    if db_path is not None:
        return ManipulatorDatabase(db_path)

    sig = inspect.signature(ManipulatorDatabase.__init__)
    required = [
        p for p in list(sig.parameters.values())[1:]
        if p.default is inspect.Parameter.empty
        and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    if not required:
        return ManipulatorDatabase()

    candidates = sorted(
        p for p in PROJECT_ROOT.rglob("*.db")
        if ".venv" not in p.parts
    )
    if not candidates:
        raise FileNotFoundError(
            "Не вдалося автоматично знайти SQLite-базу (*.db). Передайте шлях через --db."
        )
    return ManipulatorDatabase(candidates[0])


def _resolve_manipulator_record(
    json_path: Path,
    cfg: dict[str, Any],
    db_path: Optional[Path] = None,
) -> ManipulatorRecord:
    if db_path is None:
        snap = _record_from_json_snapshot(json_path)
        if snap is not None:
            return snap
    db = _open_database(db_path)
    records = db.list_all()
    if not records:
        raise RuntimeError("У базі даних LinkLab немає жодного маніпулятора.")

    m_id = cfg.get("manipulator_id")
    if m_id is not None:
        for rec in records:
            if rec.id == m_id:
                return rec

    m_name = cfg.get("manipulator_name")
    if m_name:
        low = str(m_name).strip().lower()
        for rec in records:
            if rec.name.strip().lower() == low:
                return rec

    print(
        f"Попередження: маніпулятор '{m_name or m_id}' не знайдено в БД; "
        f"використано перший запис '{records[0].name}'."
    )
    return records[0]


def _extract_solved_harmonics(cfg: dict[str, Any]) -> list[PhaseHarmonics]:
    solved = cfg.get("solved_harmonics")
    if not solved:
        raise ValueError(
            "У JSON-файлі відсутній блок збереженого розв'язку 'solved_harmonics'. "
            "Експортуйте файл із вкладки 'Розрахунок' після виконання оптимізації."
        )
    result: list[PhaseHarmonics] = []
    for item in solved:
        result.append(
            PhaseHarmonics(
                a_1=np.asarray(item.get("a_1", []), dtype=float),
                b_1=np.asarray(item.get("b_1", []), dtype=float),
                a_2=np.asarray(item.get("a_2", []), dtype=float),
                b_2=np.asarray(item.get("b_2", []), dtype=float),
            )
        )
    return result


def _build_setup_from_import(
    cfg: dict[str, Any],
    rec: ManipulatorRecord,
) -> tuple[ExperimentSetup, list[PhaseHarmonics], OptimizerOptions]:
    mode = str(cfg.get("mode", "cycle"))
    if mode not in ("cycle", "phase1", "phase2"):
        mode = "cycle"

    ang_rad = cfg.get("angles_rad")
    if isinstance(ang_rad, dict) and all(
        ang_rad.get(k) is not None
        for k in ("alpha_1_start", "alpha_1_end", "alpha_2_start", "alpha_2_end")
    ):
        angles = BoundaryAngles(
            alpha_1_start=float(ang_rad["alpha_1_start"]),
            alpha_1_end=float(ang_rad["alpha_1_end"]),
            alpha_2_start=float(ang_rad["alpha_2_start"]),
            alpha_2_end=float(ang_rad["alpha_2_end"]),
        )
    else:
        ang = cfg.get("angles_deg") or {}
        angles = BoundaryAngles(
            alpha_1_start=math.radians(float(ang["alpha_1_start"])),
            alpha_1_end=math.radians(float(ang["alpha_1_end"])),
            alpha_2_start=math.radians(float(ang["alpha_2_start"])),
            alpha_2_end=math.radians(float(ang["alpha_2_end"])),
        )

    t1 = _as_float(cfg.get("T_1"), 4.0)
    t2 = _as_float(cfg.get("T_2"), 2.0)
    mass = _as_float(cfg.get("payload_mass"), 4.0)
    g_val = _as_float(cfg.get("g"), 9.81)

    def make_drive(joint: int):
        used = bool(cfg.get(f"use_drive_{joint}", False))
        if not used:
            return None
        solved_d = cfg.get(f"solved_drive_{joint}")
        raw_d = cfg.get(f"drive_{joint}") or {}
        src = solved_d if isinstance(solved_d, dict) else raw_d
        drive = PassiveDrive(
            c=_as_float(src.get("c"), 0.0),
            theta=_as_float(src.get("theta"), 0.0),
            k=_as_float(src.get("k"), 0.0),
        )
        return rec.make_drive_setup(
            joint,
            drive,
            optimize_c=bool(raw_d.get("optimize_c", True)),
            optimize_theta=bool(raw_d.get("optimize_theta", True)),
            optimize_k=bool(raw_d.get("optimize_k", True)),
        )

    raw_lim = cfg.get("limits")
    limits: Optional[TrajectoryLimits] = None
    if isinstance(raw_lim, dict):
        a1_lo, a1_hi = raw_lim.get("alpha_1_min_deg"), raw_lim.get("alpha_1_max_deg")
        a2_lo, a2_hi = raw_lim.get("alpha_2_min_deg"), raw_lim.get("alpha_2_max_deg")
        a1_rng = (math.radians(float(a1_lo)), math.radians(float(a1_hi))) if a1_lo is not None and a1_hi is not None else None
        a2_rng = (math.radians(float(a2_lo)), math.radians(float(a2_hi))) if a2_lo is not None and a2_hi is not None else None
        lim_cand = TrajectoryLimits(
            alpha_1_range=a1_rng,
            alpha_2_range=a2_rng,
            max_d_alpha_1=float(raw_lim["max_d_alpha_1"]) if raw_lim.get("max_d_alpha_1") is not None else None,
            max_d_alpha_2=float(raw_lim["max_d_alpha_2"]) if raw_lim.get("max_d_alpha_2") is not None else None,
            max_u_1=float(raw_lim["max_u_1"]) if raw_lim.get("max_u_1") is not None else None,
            max_u_2=float(raw_lim["max_u_2"]) if raw_lim.get("max_u_2") is not None else None,
        )
        if any(
            v is not None
            for v in (
                lim_cand.alpha_1_range,
                lim_cand.alpha_2_range,
                lim_cand.max_d_alpha_1,
                lim_cand.max_d_alpha_2,
                lim_cand.max_u_1,
                lim_cand.max_u_2,
            )
        ):
            limits = lim_cand

    setup = ExperimentSetup(
        manipulator=rec.to_manipulator_params(),
        operation=OperationConfig(angles=angles, T_1=t1, T_2=t2, payload_mass=mass, g=g_val),
        mode=mode,
        angle_label="imported",
        drive_1=make_drive(1),
        drive_2=make_drive(2),
        num_points=int(cfg.get("num_points") or 200),
        limits=limits,
    )

    harms = _extract_solved_harmonics(cfg)
    opts = OptimizerOptions(
        method=str(cfg.get("method_key") or "rosenbrock"),
        epsilon=float(cfg.get("tol") or 1e-4),
        max_iter=int(cfg.get("max_iter") or 200),
        restarts=int(cfg.get("restarts") or 0),
        seed=cfg.get("seed"),
        start_scale=float(cfg.get("start_scale") or 0.1),
    )
    return setup, harms, opts


def _evaluate_peaks(
    setup: ExperimentSetup,
    harms: list[PhaseHarmonics],
) -> tuple[float, float, float, float, float]:
    """Повертає (max|da1| °/с, max|da2| °/с, max|u1| Н·м, max|u2| Н·м, max_violation)."""
    phases = setup.get_phases()
    n_pts = setup.num_points if setup.num_points % 2 == 1 else setup.num_points + 1
    d1 = setup.drive_1.initial if setup.drive_1 is not None else None
    d2 = setup.drive_2.initial if setup.drive_2 is not None else None

    max_da1 = max_da2 = max_u1 = max_u2 = max_viol = 0.0
    for phase, harm in zip(phases, harms):
        t = np.linspace(0.0, phase.duration, n_pts)
        dyn = compute_phase_dynamics(
            t, setup.manipulator, phase, harm, drive_1=d1, drive_2=d2, g=setup.get_g()
        )
        max_da1 = max(max_da1, float(np.rad2deg(np.max(np.abs(dyn.kinematics.d_alpha_1)))))
        max_da2 = max(max_da2, float(np.rad2deg(np.max(np.abs(dyn.kinematics.d_alpha_2)))))
        max_u1 = max(max_u1, float(np.max(np.abs(dyn.u_1))))
        max_u2 = max(max_u2, float(np.max(np.abs(dyn.u_2))))
        if setup.limits is not None:
            v = limit_violation(
                setup.limits,
                dyn.kinematics.alpha_1,
                dyn.kinematics.alpha_2,
                dyn.kinematics.d_alpha_1,
                dyn.kinematics.d_alpha_2,
                dyn.u_1,
                dyn.u_2,
            )
            max_viol = max(max_viol, float(v))
    return max_da1, max_da2, max_u1, max_u2, max_viol


_KEEP: Any = object()


def _clone_setup(
    base: ExperimentSetup,
    *,
    payload_mass: Optional[float] = None,
    t1: Optional[float] = None,
    t2: Optional[float] = None,
    drive_1: Any = _KEEP,
    drive_2: Any = _KEEP,
) -> ExperimentSetup:
    op = OperationConfig(
        angles=base.operation.angles,
        T_1=base.operation.T_1 if t1 is None else float(t1),
        T_2=base.operation.T_2 if t2 is None else float(t2),
        payload_mass=base.operation.payload_mass if payload_mass is None else float(payload_mass),
        g=base.operation.g,
    )
    return ExperimentSetup(
        manipulator=base.manipulator,
        operation=op,
        mode=base.mode,
        angle_label=base.angle_label,
        drive_1=base.drive_1 if drive_1 is _KEEP else drive_1,
        drive_2=base.drive_2 if drive_2 is _KEEP else drive_2,
        num_points=base.num_points,
        limits=base.limits,
    )


def _perturbed_drive(
    drive_setup,
    *,
    c_factor: float = 1.0,
    theta_delta_rad: float = 0.0,
    k_override: Optional[float] = None,
    freeze_c: bool = False,
    freeze_theta: bool = False,
    freeze_k: bool = False,
):
    if drive_setup is None:
        return None
    cloned = copy.copy(drive_setup)
    d = drive_setup.initial
    cloned.initial = PassiveDrive(
        c=float(d.c * c_factor),
        theta=float(d.theta + theta_delta_rad),
        k=float(d.k if k_override is None else k_override),
    )
    if freeze_c:
        cloned.optimize_c = False
    if freeze_theta:
        cloned.optimize_theta = False
    if freeze_k:
        cloned.optimize_k = False
    return cloned


# ------------------------------------------------------------------
# Команда 1: Таблиця спадання амплітуд гармонік
# ------------------------------------------------------------------
def run_harmonics_command(args: argparse.Namespace) -> None:
    json_path = Path(args.json_file)
    cfg = load_import_config(json_path)
    harms = _extract_solved_harmonics(cfg)
    mode = str(cfg.get("mode", "cycle"))
    phase_names = (
        ["Фаза 1 (з вантажем)", "Фаза 2 (без вантажу)"]
        if mode == "cycle"
        else (["Фаза 1 (з вантажем)"] if mode == "phase1" else ["Фаза 2 (без вантажу)"])
    )

    csv_rows: list[dict[str, object]] = []
    for p_idx, harm in enumerate(harms):
        n = len(harm.a_1)
        p_name = phase_names[p_idx] if p_idx < len(phase_names) else f"Фаза {p_idx + 1}"
        print(f"\n=== Коефіцієнти та амплітуди гармонік: {p_name} (n = {n}) ===")
        if n == 0:
            print("Гармоніки відсутні (n = 0).")
            continue

        amp1 = np.hypot(harm.a_1, harm.b_1)
        amp2 = np.hypot(harm.a_2, harm.b_2)

        headers = ["k", "a_k(α₁)", "b_k(α₁)", "A_k(α₁)", "a_k(α₂)", "b_k(α₂)", "A_k(α₂)"]
        rows: list[list[str]] = []
        for k in range(n):
            rows.append(
                [
                    str(k + 1),
                    f"{harm.a_1[k]:+.6f}",
                    f"{harm.b_1[k]:+.6f}",
                    f"{amp1[k]:.6f}",
                    f"{harm.a_2[k]:+.6f}",
                    f"{harm.b_2[k]:+.6f}",
                    f"{amp2[k]:.6f}",
                ]
            )
            csv_rows.append(
                {
                    "phase": p_idx + 1,
                    "phase_name": p_name,
                    "k": k + 1,
                    "a_1": float(harm.a_1[k]),
                    "b_1": float(harm.b_1[k]),
                    "amp_1": float(amp1[k]),
                    "a_2": float(harm.a_2[k]),
                    "b_2": float(harm.b_2[k]),
                    "amp_2": float(amp2[k]),
                }
            )
        _print_table(headers, rows)

    if args.out and csv_rows:
        out_path = Path(args.out)
        with out_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\nТаблицю гармонік збережено у: {out_path}")


# ------------------------------------------------------------------
# Команда 2: Пакетна перевірка робастності
# ------------------------------------------------------------------
def run_robustness_command(args: argparse.Namespace) -> None:
    json_path = Path(args.json_file)
    cfg = load_import_config(json_path)
    rec = _resolve_manipulator_record(json_path, cfg, Path(args.db) if args.db else None)
    base_setup, harms, opts = _build_setup_from_import(cfg, rec)
    n_harm = len(harms[0].a_1) if harms else 0

    scenarios: list[tuple[str, str, ExperimentSetup]] = []

    # 1. Варіація маси вантажу m (лише якщо задіяна Фаза 1)
    if base_setup.mode in ("cycle", "phase1"):
        if args.masses:
            for m_val in _parse_float_list(args.masses):
                tag = f"m = {m_val:g} кг" + (
                    " (номінал)" if math.isclose(m_val, base_setup.operation.payload_mass) else ""
                )
                scenarios.append(("Маса m", tag, _clone_setup(base_setup, payload_mass=m_val)))
        else:
            m0 = base_setup.operation.payload_mass
            factors = _parse_float_list(args.mass_factors)
            if factors and math.isclose(m0, 0.0):
                print("Примітка: номінальна маса m₀ = 0 кг; для серії за масою передайте явні значення через --masses.")
            else:
                for fac in factors:
                    m_val = m0 * fac
                    tag = f"{fac:.2f}·m₀ ({m_val:.2f} кг)"
                    scenarios.append(("Маса m", tag, _clone_setup(base_setup, payload_mass=m_val)))

    # 2. Варіація тривалостей фаз T₁, T₂
    for fac in _parse_float_list(args.time_factors):
        t1_new = base_setup.operation.T_1 * fac
        t2_new = base_setup.operation.T_2 * fac
        tag = f"{fac:.2f}·T (T₁={t1_new:.2f}с, T₂={t2_new:.2f}с)"
        scenarios.append(("Час T", tag, _clone_setup(base_setup, t1=t1_new, t2=t2_new)))

    # 3. Виробничі допуски жорсткості c та кута рівноваги θ
    if base_setup.has_drives():
        for fac in _parse_float_list(args.c_factors):
            d1 = _perturbed_drive(base_setup.drive_1, c_factor=fac, freeze_c=True)
            d2 = _perturbed_drive(base_setup.drive_2, c_factor=fac, freeze_c=True)
            scenarios.append(("Пружина c", f"{fac:.2f}·c*", _clone_setup(base_setup, drive_1=d1, drive_2=d2)))

        for d_deg in _parse_float_list(args.theta_deltas_deg):
            d_rad = math.radians(d_deg)
            d1 = _perturbed_drive(base_setup.drive_1, theta_delta_rad=d_rad, freeze_theta=True)
            d2 = _perturbed_drive(base_setup.drive_2, theta_delta_rad=d_rad, freeze_theta=True)
            scenarios.append(("Кут θ", f"θ* {d_deg:+g}°", _clone_setup(base_setup, drive_1=d1, drive_2=d2)))

    # 4. Перевірка в'язкого тертя k в обох шарнірах
    for k_val in _parse_float_list(args.friction_k):
        d1 = (
            _perturbed_drive(base_setup.drive_1, k_override=k_val, freeze_k=True)
            if base_setup.drive_1 is not None
            else rec.make_drive_setup(
                1, PassiveDrive(0.0, 0.0, k_val), optimize_c=False, optimize_theta=False, optimize_k=False
            )
        )
        d2 = (
            _perturbed_drive(base_setup.drive_2, k_override=k_val, freeze_k=True)
            if base_setup.drive_2 is not None
            else rec.make_drive_setup(
                2, PassiveDrive(0.0, 0.0, k_val), optimize_c=False, optimize_theta=False, optimize_k=False
            )
        )
        scenarios.append(("Тертя k", f"k₁=k₂={k_val:g}", _clone_setup(base_setup, drive_1=d1, drive_2=d2)))
        
    print(
        f"\n=== Аналіз робастності: {rec.name} | режим={base_setup.mode} | n={n_harm} | "
        f"m₀={base_setup.operation.payload_mass:g} кг | "
        f"приводи={'O1' if base_setup.drive_1 else ''}{'+' if base_setup.drive_1 and base_setup.drive_2 else ''}"
        f"{'O2' if base_setup.drive_2 else ('немає' if not base_setup.has_drives() else '')} ==="
    )

    headers = ["Група", "Варіант", "E₀, Дж", "E_fix, Дж", "Зміна vs E₀"]
    if args.reoptimize:
        headers.extend(["E_reopt*, Дж", "Втрата, %"])
    headers.extend(["max|u₁|", "max|u₂|", "max|α̇₁|,°/с", "max|α̇₂|,°/с"])
    if base_setup.limits is not None:
        headers.append("Обмеження")

    table_rows: list[list[str]] = []
    csv_rows: list[dict[str, object]] = []

    reopt_opts = copy.copy(opts)
    if args.reopt_max_iter is not None:
        reopt_opts.max_iter = args.reopt_max_iter

    for group, variant, setup in scenarios:
        fixed_res = evaluate_fixed_operation(setup, n_harmonics=n_harm, harmonics_override=harms)
        e0 = float(fixed_res.initial_energy)
        e_fix = float(fixed_res.optimal_energy)
        change_pct = ((e_fix - e0) / e0 * 100.0) if e0 > 1e-12 else 0.0
        max_da1, max_da2, max_u1, max_u2, viol = _evaluate_peaks(setup, harms)

        e_reopt: Optional[float] = None
        overhead_pct: Optional[float] = None
        if args.reoptimize:
            reopt_res = optimize_operation(
                setup,
                n_harmonics=n_harm,
                options=reopt_opts,
                start_harmonics_override=harms if n_harm > 0 else None,
            )
            e_reopt = float(reopt_res.optimal_energy)
            overhead_pct = ((e_fix - e_reopt) / max(abs(e_reopt), 1e-12) * 100.0)

        row = [group, variant, f"{e0:.2f}", f"{e_fix:.2f}", f"{change_pct:+.1f}%"]
        if args.reoptimize and e_reopt is not None and overhead_pct is not None:
            row.extend([f"{e_reopt:.2f}", f"{overhead_pct:+.1f}%"])
        row.extend([f"{max_u1:.2f}", f"{max_u2:.2f}", f"{max_da1:.1f}", f"{max_da2:.1f}"])
        if base_setup.limits is not None:
            row.append("OK" if viol <= 1e-6 else f"V={viol:.1e}")
        table_rows.append(row)

        csv_rows.append(
            {
                "group": group,
                "variant": variant,
                "E0_baseline_J": e0,
                "E_fixed_J": e_fix,
                "change_vs_E0_pct": change_pct,
                "E_reopt_J": e_reopt,
                "overhead_vs_reopt_pct": overhead_pct,
                "max_u1_Nm": max_u1,
                "max_u2_Nm": max_u2,
                "max_da1_deg_s": max_da1,
                "max_da2_deg_s": max_da2,
                "limit_violation": viol if base_setup.limits is not None else None,
            }
        )

    _print_table(headers, table_rows)

    if args.out:
        out_path = Path(args.out)
        with out_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\nТаблицю робастності збережено у: {out_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Спадання амплітуд гармонік і перевірка робастності за JSON-файлом LinkLab."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_harm = sub.add_parser("harmonics", help="Таблиця коефіцієнтів (a_k, b_k) та амплітуд A_k по k = 1..n.")
    p_harm.add_argument("json_file", help="Шлях до експортованого JSON із LinkLab (linklab_run_v1).")
    p_harm.add_argument("--out", help="Шлях для збереження таблиці у CSV.")
    p_harm.set_defaults(func=run_harmonics_command)

    p_rob = sub.add_parser("robustness", help="Перевірка чутливості зафіксованих (z*, c*, θ*, k*).")
    p_rob.add_argument("json_file", help="Шлях до експортованого JSON із LinkLab (linklab_run_v1).")
    p_rob.add_argument("--db", help="Шлях до SQLite-бази LinkLab (якщо не знаходиться автоматично).")
    p_rob.add_argument("--mass-factors", default="0,0.5,0.75,1.0,1.25,1.5", help="Множники маси m (через кому; '' щоб пропустити).")
    p_rob.add_argument("--masses", help="Явні значення маси m у кг через кому (перекриває --mass-factors).")
    p_rob.add_argument("--time-factors", default="0.8,0.9,1.0,1.1,1.2", help="Множники тривалостей T₁, T₂ ('' щоб пропустити).")
    p_rob.add_argument("--c-factors", default="0.9,0.95,1.0,1.05,1.1", help="Множники жорсткості пружин c ('' щоб пропустити).")
    p_rob.add_argument("--theta-deltas-deg", default="-5,-2,0,2,5", help="Відхилення кутів рівноваги θ у градусах ('' щоб пропустити).")
    p_rob.add_argument("--friction-k", default="", help="Опціональні значення в'язкого тертя k₁=k₂ (напр. '0,0.2,0.5,1.0').")
    p_rob.add_argument("--reoptimize", action="store_true", help="Додатково переоптимізувати кожен варіант для порівняння.")
    p_rob.add_argument("--reopt-max-iter", type=int, help="Ліміт max_iter для переоптимізації.")
    p_rob.add_argument("--out", help="Шлях для збереження результатів у CSV.")
    p_rob.set_defaults(func=run_robustness_command)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
    
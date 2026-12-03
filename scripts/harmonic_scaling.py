"""Порівняльний бенчмарк масштабування гармонік (1, 1/k, 1/k²) поверх ядра LinkLab.

Перевіряє ефект перемасштабування змінних a_k = u_k / k^p, b_k = v_k / k^p
для всіх трьох методів (Розенброк, Хук–Дживс, Пауелл) без редагування коду застосунку:
  - без пасивних приводів і з пасивними приводами (повний цикл / одна фаза);
  - із холодного старту (z̃ = 0), із Warm Start (1 → n) або в обох режимах;
  - із порівнянням E*, E*/|ΔV|, ΔE відносно базового масштабу 1, ітерацій, обчислень,
    часу, пікових швидкостей та моментів.

Приклади запуску:
  python3 scripts/harmonic_scaling.py configs/set1_compare_n5.json --n 6
  python3 scripts/harmonic_scaling.py exp/my_cycle.json --n 6 --start both --drives both
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import math
import sys
import unicodedata
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import optimization  # noqa: E402
from dynamics import (  # noqa: E402
    active_torques,
    compute_potential_energy_bounds,
    drive_torques,
)
from models import (  # noqa: E402
    BoundaryAngles,
    ExperimentResult,
    ExperimentSetup,
    OperationConfig,
    PassiveDrive,
    PassiveDriveSetup,
    TrajectoryLimits,
)
from optimization import (  # noqa: E402
    FastPhaseEnergy,
    OptimizerOptions,
    VALID_METHODS,
    optimize_operation,
)
from storage.database import ManipulatorDatabase, ManipulatorRecord  # noqa: E402
from storage.io_exchange import load_import_config  # noqa: E402


METHOD_LABELS: dict[str, str] = {
    "rosenbrock": "Розенброк",
    "hooke_jeeves": "Хук–Дживс",
    "powell": "Пауелл",
}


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
        print(" | ".join(_pad(cell, widths[i], right=(i >= 4)) for i, cell in enumerate(row)))


def _as_float(val: Any, default: float) -> float:
    return float(val) if val is not None else default


def _opt_float(val: Any) -> Optional[float]:
    return float(val) if val is not None else None


def _power_label(power: float) -> str:
    if math.isclose(power, 0.0):
        return "1 (без)"
    if math.isclose(power, 1.0):
        return "1/k"
    if math.isclose(power, 2.0):
        return "1/k²"
    return f"1/k^{power:g}"


@contextmanager
def _harmonic_scaling(num_phases: int, n_harmonics: int, power: float) -> Iterator[None]:
    """Тимчасово задає масштаби гармонік 1 / k^power у optimization.build_scales.

    Параметри пасивних приводів ідуть через синусоїдальний BoxTransform і не змінюються.
    """
    orig_build_scales = optimization.build_scales

    def _scaled_build_scales(vector_len: Any, bounds_map: Any) -> np.ndarray:
        scales = np.asarray(orig_build_scales(vector_len, bounds_map), dtype=float)
        if not math.isclose(power, 0.0) and n_harmonics > 0:
            k_vals = np.arange(1, n_harmonics + 1, dtype=float)
            k_decay = 1.0 / (k_vals ** power)
            phase_scale = np.tile(k_decay, 4)  # [a1, b1, a2, b2]
            phase_size = 4 * n_harmonics
            for p_i in range(num_phases):
                start = p_i * phase_size
                scales[start : start + phase_size] = phase_scale
        return scales

    setattr(optimization, "build_scales", _scaled_build_scales)
    try:
        yield
    finally:
        setattr(optimization, "build_scales", orig_build_scales)


def _record_from_json_snapshot(json_path: Path) -> Optional[ManipulatorRecord]:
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
        p
        for p in list(sig.parameters.values())[1:]
        if p.default is inspect.Parameter.empty
        and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    if not required:
        return ManipulatorDatabase()

    candidates = sorted(p for p in PROJECT_ROOT.rglob("*.db") if ".venv" not in p.parts)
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

    return records[0]


def _make_midpoint_drive(rec: ManipulatorRecord, joint: int) -> PassiveDriveSetup:
    if joint == 1:
        c_mid = 0.5 * (rec.c1_min + rec.c1_max)
        th_mid = 0.5 * (rec.theta1_min + rec.theta1_max)
        k_mid = 0.5 * (rec.k1_min + rec.k1_max)
    else:
        c_mid = 0.5 * (rec.c2_min + rec.c2_max)
        th_mid = 0.5 * (rec.theta2_min + rec.theta2_max)
        k_mid = 0.5 * (rec.k2_min + rec.k2_max)
    return rec.make_drive_setup(
        joint,
        PassiveDrive(c=float(c_mid), theta=float(th_mid), k=float(k_mid)),
        optimize_c=True,
        optimize_theta=True,
        optimize_k=True,
    )


def _build_setup_from_import(
    cfg: dict[str, Any],
    rec: ManipulatorRecord,
) -> tuple[ExperimentSetup, OptimizerOptions]:
    mode = str(cfg.get("mode") or "cycle")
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
            alpha_1_start=math.radians(_as_float(ang.get("alpha_1_start"), -45.0)),
            alpha_1_end=math.radians(_as_float(ang.get("alpha_1_end"), 45.0)),
            alpha_2_start=math.radians(_as_float(ang.get("alpha_2_start"), 0.0)),
            alpha_2_end=math.radians(_as_float(ang.get("alpha_2_end"), 100.0)),
        )

    t1 = _as_float(cfg.get("T_1"), 4.0)
    t2 = _as_float(cfg.get("T_2"), 2.0)
    mass = _as_float(cfg.get("payload_mass"), 4.0)
    g_val = _as_float(cfg.get("g"), 9.81)

    def build_drive(joint: int) -> Optional[PassiveDriveSetup]:
        flag = cfg.get(f"use_drive_{joint}")
        raw_d = cfg.get(f"drive_{joint}")
        if flag is None:
            flag = raw_d is not None if mode == "cycle" else False
        if not flag:
            return None
        d_dict = raw_d if isinstance(raw_d, dict) else {}
        bounds = (
            ((rec.c1_min, rec.c1_max), (rec.theta1_min, rec.theta1_max), (rec.k1_min, rec.k1_max))
            if joint == 1
            else ((rec.c2_min, rec.c2_max), (rec.theta2_min, rec.theta2_max), (rec.k2_min, rec.k2_max))
        )
        vals: list[float] = []
        for key, (lo, hi) in zip(("c", "theta", "k"), bounds):
            raw_v = d_dict.get(key)
            fv = 0.5 * (lo + hi) if raw_v is None else float(raw_v)
            vals.append(min(max(fv, lo), hi))
        return rec.make_drive_setup(
            joint,
            PassiveDrive(c=vals[0], theta=vals[1], k=vals[2]),
            optimize_c=bool(d_dict.get("optimize_c", True)),
            optimize_theta=bool(d_dict.get("optimize_theta", True)),
            optimize_k=bool(d_dict.get("optimize_k", True)),
        )

    raw_lim = cfg.get("limits")
    limits: Optional[TrajectoryLimits] = None
    if isinstance(raw_lim, dict):
        a1_lo = _opt_float(raw_lim.get("alpha_1_min_deg"))
        a1_hi = _opt_float(raw_lim.get("alpha_1_max_deg"))
        a2_lo = _opt_float(raw_lim.get("alpha_2_min_deg"))
        a2_hi = _opt_float(raw_lim.get("alpha_2_max_deg"))
        a1_rng = (math.radians(a1_lo), math.radians(a1_hi)) if a1_lo is not None and a1_hi is not None else None
        a2_rng = (math.radians(a2_lo), math.radians(a2_hi)) if a2_lo is not None and a2_hi is not None else None
        lim_cand = TrajectoryLimits(
            alpha_1_range=a1_rng,
            alpha_2_range=a2_rng,
            max_d_alpha_1=_opt_float(raw_lim.get("max_d_alpha_1")),
            max_d_alpha_2=_opt_float(raw_lim.get("max_d_alpha_2")),
            max_u_1=_opt_float(raw_lim.get("max_u_1")),
            max_u_2=_opt_float(raw_lim.get("max_u_2")),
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
        angle_label="benchmark",
        drive_1=build_drive(1),
        drive_2=build_drive(2),
        num_points=int(cfg.get("num_points") or 200),
        limits=limits,
    )

    opts = OptimizerOptions(
        epsilon=_as_float(cfg.get("tol"), 1e-4),
        max_iter=int(cfg.get("max_iter") or 200),
        restarts=int(cfg.get("restarts") or 0),
        seed=cfg.get("seed"),
        start_scale=_as_float(cfg.get("start_scale"), 0.1),
    )
    return setup, opts


def _compute_peaks(setup: ExperimentSetup, result: ExperimentResult) -> tuple[float, float]:
    """Повертає (max|α̇| у °/с, max|u| у Н·м) по обох ланках і всіх фазах."""
    phases = setup.get_phases()
    d1 = result.drive_1
    d2 = result.drive_2
    max_da_deg = 0.0
    max_u = 0.0
    for phase, harm in zip(phases, result.harmonics):
        n_h = len(harm.a_1)
        ev = FastPhaseEnergy(setup.manipulator, phase, n_h, setup.num_points, setup.get_g())
        al1, dal1, ddal1 = ev.link_motion(ev.a1_start, ev.mu_1, harm.a_1, harm.b_1)
        al2, dal2, ddal2 = ev.link_motion(ev.a2_start, ev.mu_2, harm.a_2, harm.b_2)
        p1, p2 = drive_torques(al1, dal1, al2, dal2, d1.c, d1.theta, d1.k, d2.c, d2.theta, d2.k)
        u1, u2 = active_torques(ev.coef, al1, dal1, ddal1, al2, dal2, ddal2, p1, p2)
        max_da_deg = max(
            max_da_deg,
            float(np.rad2deg(np.max(np.abs(dal1)))),
            float(np.rad2deg(np.max(np.abs(dal2)))),
        )
        max_u = max(max_u, float(np.max(np.abs(u1))), float(np.max(np.abs(u2))))
    return max_da_deg, max_u


def _run_case(
    setup: ExperimentSetup,
    n_harmonics: int,
    method: str,
    power: float,
    start_mode: str,
    base_opts: OptimizerOptions,
) -> tuple[ExperimentResult, int, int, float]:
    """Запускає один тест і повертає (фінальний result, сумарні ітерації, обчислення, час)."""
    num_phases = len(setup.get_phases())
    opts = OptimizerOptions(
        method=method,
        epsilon=base_opts.epsilon,
        max_iter=base_opts.max_iter,
        restarts=base_opts.restarts,
        seed=base_opts.seed,
        start_scale=base_opts.start_scale,
    )

    if start_mode == "cold":
        with _harmonic_scaling(num_phases, n_harmonics, power):
            res = optimize_operation(setup, n_harmonics=n_harmonics, options=opts)
        return res, int(res.iterations), int(res.func_evals), float(res.elapsed_time)

    # Warm Start (1 -> n)
    prev_res: Optional[ExperimentResult] = None
    tot_iters = 0
    tot_evals = 0
    tot_time = 0.0
    for step_n in range(1, n_harmonics + 1):
        with _harmonic_scaling(num_phases, step_n, power):
            res = optimize_operation(
                setup,
                n_harmonics=step_n,
                initial_guess=prev_res,
                options=opts,
            )
        prev_res = res
        tot_iters += int(res.iterations)
        tot_evals += int(res.func_evals)
        tot_time += float(res.elapsed_time)
    assert prev_res is not None
    return prev_res, tot_iters, tot_evals, tot_time


def _parse_str_list(raw: str) -> list[str]:
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


def main() -> None:
    default_cfg = PROJECT_ROOT / "configs" / "set1_compare_n5.json"

    parser = argparse.ArgumentParser(
        description="Порівняння масштабування гармонік (1, 1/k, 1/k²) на ядрі LinkLab."
    )
    parser.add_argument(
        "json_file",
        nargs="?",
        default=str(default_cfg) if default_cfg.exists() else None,
        help="Шлях до JSON із LinkLab (linklab_run_v1 або configs/*.json).",
    )
    parser.add_argument("--db", help="Шлях до SQLite-бази LinkLab (якщо потрібно перекрити знімок JSON).")
    parser.add_argument("--n", type=int, default=6, help="Кількість гармонік n >= 1 (за замовч. 6).")
    parser.add_argument(
        "--methods",
        default="rosenbrock,hooke_jeeves,powell",
        help="Методи через кому: rosenbrock,hooke_jeeves,powell.",
    )
    parser.add_argument(
        "--powers",
        default="0,1,2",
        help="Степені p у масштабі 1/k^p через кому (за замовч. '0,1,2').",
    )
    parser.add_argument(
        "--start",
        choices=("cold", "warm", "both"),
        default="cold",
        help="Стратегія старту: cold (z̃=0), warm (1→n) або both (за замовч. cold).",
    )
    parser.add_argument(
        "--drives",
        choices=("keep", "off", "on", "both"),
        default="both",
        help="Режим приводів: keep (як у JSON), off, on (O1+O2) або both (за замовч. both).",
    )
    parser.add_argument("--max-iter", type=int, help="Перекрити max_iter для всіх методів.")
    parser.add_argument("--restarts", type=int, help="Перекрити кількість випадкових стартів (за замовч. як у JSON).")
    parser.add_argument("--seed", type=int, default=42, help="Зерно для мультистарту (за замовч. 42).")
    parser.add_argument("--out", help="Шлях для збереження зведеної таблиці у CSV.")
    args = parser.parse_args()

    if args.n < 1:
        raise SystemExit("Помилка: кількість гармонік --n має бути >= 1.")

    if not args.json_file:
        raise SystemExit(
            "Передайте шлях до експортованого JSON із LinkLab (напр. configs/set1_compare_n5.json)."
        )
    json_path = Path(args.json_file)
    if not json_path.exists():
        raise SystemExit(f"Файл не знайдено: {json_path}")

    methods = _parse_str_list(args.methods)
    for m in methods:
        if m not in VALID_METHODS:
            raise SystemExit(f"Невідомий метод '{m}'. Доступні: {VALID_METHODS}.")

    raw_powers = [float(tok) for tok in _parse_str_list(args.powers)]
    powers = [0.0] + [p for p in raw_powers if not math.isclose(p, 0.0)]

    cfg = load_import_config(json_path)
    rec = _resolve_manipulator_record(json_path, cfg, Path(args.db) if args.db else None)
    base_setup, base_opts = _build_setup_from_import(cfg, rec)

    if args.max_iter is not None:
        base_opts.max_iter = args.max_iter
    if args.restarts is not None:
        base_opts.restarts = args.restarts
    if base_opts.restarts > 0 and base_opts.seed is None:
        base_opts.seed = args.seed

    # Готуємо конфігурації приводів
    setup_no_drives = base_setup.without_drives()
    if base_setup.has_drives():
        setup_with_drives = base_setup
    else:
        setup_with_drives = ExperimentSetup(
            manipulator=base_setup.manipulator,
            operation=base_setup.operation,
            mode=base_setup.mode,
            angle_label=base_setup.angle_label,
            drive_1=_make_midpoint_drive(rec, 1),
            drive_2=_make_midpoint_drive(rec, 2),
            num_points=base_setup.num_points,
            limits=base_setup.limits,
        )

    drive_variants: list[tuple[str, ExperimentSetup]] = []
    if args.drives == "keep":
        tag = "З приводами" if base_setup.has_drives() else "Без приводів"
        drive_variants.append((tag, base_setup))
    elif args.drives == "off":
        drive_variants.append(("Без приводів", setup_no_drives))
    elif args.drives == "on":
        drive_variants.append(("З приводами", setup_with_drives))
    else:
        drive_variants.append(("Без приводів", setup_no_drives))
        drive_variants.append(("З приводами", setup_with_drives))

    start_modes = ["cold", "warm"] if args.start == "both" else [args.start]

    g_val = base_setup.get_g()
    dv_total = 0.0
    if g_val > 0.0:
        dv_total, _ = compute_potential_energy_bounds(
            base_setup.manipulator, base_setup.get_phases(), g=g_val
        )

    print(
        f"\n=== Перевірка масштабування гармонік (1/k^p) ===\n"
        f"Задача: {json_path.name} | {rec.name} | режим={base_setup.mode} | n={args.n} | "
        f"max_iter={base_opts.max_iter} | restarts={base_opts.restarts}"
        + (f" | |ΔV|={dv_total:.2f} Дж" if dv_total > 0.0 else " | g=0")
    )

    headers = [
        "Приводи",
        "Старт",
        "Метод",
        "Масштаб",
        "E*, Дж",
        "ΔE vs 1",
        "Ітер.",
        "Обчисл.",
        "Час, с",
        "Збіжн.",
        "max|α̇|,°/с",
        "max|u|,Н·м",
    ]
    if dv_total > 1e-6:
        headers.insert(5, "E*/|ΔV|")

    table_rows: list[list[str]] = []
    csv_rows: list[dict[str, object]] = []
    summary_stats: dict[float, dict[str, int]] = {
        p: {"better": 0, "worse": 0, "same": 0} for p in powers if not math.isclose(p, 0.0)
    }

    for drv_tag, setup in drive_variants:
        for st_mode in start_modes:
            for method in methods:
                baseline_e: Optional[float] = None
                done_runs = 0
                for power in powers:
                    res, iters, evals, elapsed = _run_case(
                        setup, args.n, method, power, st_mode, base_opts
                    )
                    total_runs = len(drive_variants) * len(start_modes) * len(methods) * len(powers)
                    e_val = float(res.optimal_energy)
                    done_runs += 1
                    print(
                        f"[{done_runs:2d}/{total_runs}] {drv_tag} | {st_mode} | "
                        f"{METHOD_LABELS.get(method, method)} | {_power_label(power)} -> "
                        f"E* = {e_val:.2f} Дж ({elapsed:.1f} с)",
                        flush=True,
                    )
                    max_da, max_u = _compute_peaks(setup, res)

                    if math.isclose(power, 0.0):
                        baseline_e = e_val
                        delta_str = "база"
                        delta_e = 0.0
                        delta_pct = 0.0
                    else:
                        assert baseline_e is not None
                        delta_e = e_val - baseline_e
                        delta_pct = (delta_e / max(abs(baseline_e), 1e-12)) * 100.0
                        delta_str = f"{delta_e:+.2f} ({delta_pct:+.1f}%)"
                        if delta_e < -0.05:
                            summary_stats[power]["better"] += 1
                        elif delta_e > 0.05:
                            summary_stats[power]["worse"] += 1
                        else:
                            summary_stats[power]["same"] += 1

                    row = [
                        drv_tag,
                        st_mode,
                        METHOD_LABELS.get(method, method),
                        _power_label(power),
                        f"{e_val:.2f}",
                    ]
                    if dv_total > 1e-6:
                        row.append(f"{e_val / dv_total:.2f}")
                    row.extend(
                        [
                            delta_str,
                            str(iters),
                            str(evals),
                            f"{elapsed:.2f}",
                            "так" if res.converged else "ліміт",
                            f"{max_da:.1f}",
                            f"{max_u:.2f}",
                        ]
                    )
                    table_rows.append(row)

                    csv_rows.append(
                        {
                            "drives": drv_tag,
                            "start_mode": st_mode,
                            "method": method,
                            "power": power,
                            "scale_label": _power_label(power),
                            "n_harmonics": args.n,
                            "E_baseline_J": float(res.initial_energy),
                            "E_opt_J": e_val,
                            "delta_V_J": dv_total if dv_total > 1e-6 else None,
                            "E_to_delta_V": (e_val / dv_total) if dv_total > 1e-6 else None,
                            "delta_E_vs_unscaled_J": delta_e,
                            "delta_E_vs_unscaled_pct": delta_pct,
                            "iterations": iters,
                            "func_evals": evals,
                            "elapsed_s": elapsed,
                            "converged": bool(res.converged),
                            "max_d_alpha_deg_s": max_da,
                            "max_u_Nm": max_u,
                            "c1": float(res.drive_1.c),
                            "theta1_rad": float(res.drive_1.theta),
                            "k1": float(res.drive_1.k),
                            "c2": float(res.drive_2.c),
                            "theta2_rad": float(res.drive_2.theta),
                            "k2": float(res.drive_2.k),
                        }
                    )

    print()
    _print_table(headers, table_rows)

    print("\n--- Підсумок відносно масштабу 1 (поріг значущості ±0.05 Дж) ---")
    for p, st in summary_stats.items():
        print(
            f"  {_power_label(p):>5}: краще у {st['better']}, "
            f"майже однаково у {st['same']}, гірше у {st['worse']}"
        )

    if args.out and csv_rows:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\nТаблицю збережено у: {out_path}")


if __name__ == "__main__":
    main()
    
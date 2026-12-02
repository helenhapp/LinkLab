"""Обчислення L2-метрик збіжності ε_ω (по n) та інтегрального коефіцієнта
варіації V[ω] (між методами або стартами) за CSV-траєкторіями з LinkLab.

Формули відповідають методиці Демидюка М. В. і Гошовської Н. В. (2017):
  - Відносна L2-різниця між сусідніми n:
        ε_ω = ||ω_{k-1} - ω_k||_{L2} / ||ω_{k-1}||_{L2} * 100%
  - Інтегральний коефіцієнт варіації для M траєкторій ω_1..ω_M:
        V[ω] = (σ / s) * 100%, де
        ω̄(t) = (1/M) Σ ω_k(t),
        σ² = (1/M) Σ ∫ (ω̄(t) - ω_k(t))² dt,
        s² = ∫ ω̄(t)² dt.
"""

from __future__ import annotations

import argparse
import csv
import math
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np


SIGNAL_ORDER = ("alpha1", "alpha2", "d_alpha1", "d_alpha2", "u1", "u2")
SIGNAL_LABELS = {
    "alpha1": "α₁",
    "alpha2": "α₂",
    "d_alpha1": "α̇₁",
    "d_alpha2": "α̇₂",
    "u1": "u₁",
    "u2": "u₂",
}


@dataclass
class TrajectoryData:
    """Нормалізовані часові ряди однієї траєкторії (кути в рад, швидкості в рад/с, моменти в Н·м)."""

    label: str
    path: Path
    t: np.ndarray
    phases: Optional[np.ndarray]
    signals: dict[str, np.ndarray]


def _normalize_col_name(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def _find_column(
    headers: list[str],
    candidates: Iterable[str],
    exclude_tokens: tuple[str, ...] = (),
) -> Optional[str]:
    norm_map = {_normalize_col_name(h): h for h in headers}

    # 1. Точний збіг із кандидатами в порядку пріоритету
    for cand in candidates:
        c_norm = _normalize_col_name(cand)
        if c_norm in norm_map:
            if not any(tok in c_norm for tok in exclude_tokens):
                return norm_map[c_norm]

    # 2. Префіксний пошук (наприклад, alpha1_after_deg або u1_after_nm)
    for cand in candidates:
        c_norm = _normalize_col_name(cand)
        for h_norm, orig in norm_map.items():
            if any(tok in h_norm for tok in exclude_tokens):
                continue
            if h_norm.startswith(c_norm):
                return orig

    return None


def _detect_columns(headers: list[str], stage: str = "after") -> dict[str, Optional[str]]:
    """Автоматично знаходить колонки часу, фази, кутів, швидкостей і моментів у CSV з LinkLab."""
    if stage == "before":
        excl = ("after", "opt", "no_drives", "active_only")
        pref = ("before", "base", "initial")
    elif stage == "no_drives":
        excl = ("before", "base", "initial", "after")
        pref = ("no_drives", "active_only")
    else:
        excl = ("before", "base", "initial", "no_drives", "active_only")
        pref = ("after", "opt")

    def build_candidates(bases: tuple[str, ...], units: tuple[str, ...] = ()) -> list[str]:
        out: list[str] = []
        for p in pref:
            for b in bases:
                for u in units:
                    out.append(f"{b}_{p}_{u}")
                out.append(f"{b}_{p}")
        for b in bases:
            for u in units:
                out.append(f"{b}_{u}")
            out.append(b)
        return out

    return {
        "t": _find_column(headers, ("t_s", "t", "time_s", "time", "t_phase_s")),
        "phase": _find_column(headers, ("phase", "phase_idx", "phase_id")),
        "alpha1": _find_column(
            headers,
            build_candidates(("alpha1", "alpha_1", "al1"), ("rad", "deg")),
            exclude_tokens=excl + ("d_alpha", "dalpha", "dd_alpha", "start", "end"),
        ),
        "alpha2": _find_column(
            headers,
            build_candidates(("alpha2", "alpha_2", "al2"), ("rad", "deg")),
            exclude_tokens=excl + ("d_alpha", "dalpha", "dd_alpha", "start", "end"),
        ),
        "d_alpha1": _find_column(
            headers,
            build_candidates(("d_alpha1", "d_alpha_1", "dalpha1", "dal1"), ("rad_s", "deg_s", "rad", "deg")),
            exclude_tokens=excl + ("dd_alpha", "ddalpha"),
        ),
        "d_alpha2": _find_column(
            headers,
            build_candidates(("d_alpha2", "d_alpha_2", "dalpha2", "dal2"), ("rad_s", "deg_s", "rad", "deg")),
            exclude_tokens=excl + ("dd_alpha", "ddalpha"),
        ),
        "u1": _find_column(
            headers,
            build_candidates(("u1", "u_1"), ("nm",)),
            exclude_tokens=excl,
        ),
        "u2": _find_column(
            headers,
            build_candidates(("u2", "u_2"), ("nm",)),
            exclude_tokens=excl,
        ),
    }


def load_trajectory_csv(
    filepath: Path,
    stage: str = "after",
    phase_filter: Optional[str] = None,
    label: Optional[str] = None,
) -> TrajectoryData:
    """Читає CSV-траєкторію з LinkLab та приводить кути й швидкості до радіан."""
    raw_lines = [
        line for line in filepath.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(raw_lines) < 2:
        raise ValueError(f"Файл '{filepath}' порожній або не містить рядків даних.")

    header_line = raw_lines[0]
    delimiter = ";" if header_line.count(";") > header_line.count(",") else ","
    reader = csv.DictReader(raw_lines, delimiter=delimiter)
    headers = list(reader.fieldnames or [])
    cols = _detect_columns(headers, stage=stage)

    missing = [k for k in ("t", "alpha1", "alpha2", "u1", "u2") if cols[k] is None]
    if missing:
        raise ValueError(
            f"У файлі '{filepath.name}' не знайдено колонки {missing}. "
            f"Наявні заголовки: {headers}"
        )

    rows = list(reader)
    if phase_filter is not None:
        if cols["phase"] is None:
            raise ValueError(f"У файлі '{filepath.name}' немає колонки 'phase' для фільтрації.")
        p_col = cols["phase"]
        target = phase_filter.strip().lower()
        rows = [
            r for r in rows
            if r[p_col].strip().lower() == target
            or r[p_col].strip().lower().endswith(target)
        ]
        if not rows:
            raise ValueError(f"У файлі '{filepath.name}' немає рядків для фази '{phase_filter}'.")

    def read_array(col_name: str, is_angle_like: bool = False) -> np.ndarray:
        vals = np.array([float(r[col_name].replace(",", ".")) for r in rows], dtype=float)
        if is_angle_like and "deg" in col_name.lower():
            vals = np.deg2rad(vals)
        return vals

    t_col = cols["t"]
    a1_col = cols["alpha1"]
    a2_col = cols["alpha2"]
    u1_col = cols["u1"]
    u2_col = cols["u2"]
    assert t_col is not None and a1_col is not None and a2_col is not None
    assert u1_col is not None and u2_col is not None

    phase_col = cols["phase"]
    da1_col = cols["d_alpha1"]
    da2_col = cols["d_alpha2"]

    t = read_array(t_col)
    phases = np.array([r[phase_col].strip() for r in rows]) if phase_col is not None else None

    signals: dict[str, np.ndarray] = {
        "alpha1": read_array(a1_col, is_angle_like=True),
        "alpha2": read_array(a2_col, is_angle_like=True),
        "u1": read_array(u1_col, is_angle_like=False),
        "u2": read_array(u2_col, is_angle_like=False),
    }
    if da1_col is not None:
        signals["d_alpha1"] = read_array(da1_col, is_angle_like=True)
    if da2_col is not None:
        signals["d_alpha2"] = read_array(da2_col, is_angle_like=True)

    return TrajectoryData(
        label=label or filepath.stem,
        path=filepath,
        t=t,
        phases=phases,
        signals=signals,
    )


def _segment_slices(t: np.ndarray, phases: Optional[np.ndarray]) -> list[slice]:
    """Розбиває ряд на неперервні сегменти за фазами (або по точках розриву dt <= 0)."""
    n = len(t)
    if n == 0:
        return []
    cuts = [0]
    if phases is not None:
        for i in range(1, n):
            if phases[i] != phases[i - 1]:
                cuts.append(i)
    else:
        dt = np.diff(t)
        for i in range(len(dt)):
            if dt[i] <= 0.0:
                cuts.append(i + 1)
    cuts.append(n)
    return [slice(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]


def integrate_signal(t: np.ndarray, y: np.ndarray, phases: Optional[np.ndarray] = None) -> float:
    """Інтегрує y(t) по [0, T] пофазно (Сімпсон на рівномірній непарній сітці, інакше трапеції)."""
    total = 0.0
    for sl in _segment_slices(t, phases):
        ts = t[sl]
        ys = y[sl]
        if len(ts) < 2:
            continue
        dt = np.diff(ts)
        is_uniform = bool(np.allclose(dt, dt[0], rtol=1e-6, atol=1e-12))
        if is_uniform and len(ts) >= 3 and len(ts) % 2 == 1:
            h = float(dt[0])
            seg = (h / 3.0) * (ys[0] + ys[-1] + 4.0 * ys[1:-1:2].sum() + 2.0 * ys[2:-2:2].sum())
        else:
            seg = 0.5 * np.sum((ys[:-1] + ys[1:]) * dt)
        total += float(seg)
    return total


def align_trajectory(ref: TrajectoryData, other: TrajectoryData) -> TrajectoryData:
    """Приводить траєкторію other до часової сітки ref (пофазна лінійна інтерполяція за потреби)."""
    if len(ref.t) == len(other.t) and np.allclose(ref.t, other.t, rtol=1e-7, atol=1e-9):
        return other

    ref_slices = _segment_slices(ref.t, ref.phases)
    oth_slices = _segment_slices(other.t, other.phases)
    if len(ref_slices) != len(oth_slices):
        raise ValueError(
            f"Різна кількість фаз у '{ref.path.name}' ({len(ref_slices)}) "
            f"та '{other.path.name}' ({len(oth_slices)})."
        )

    aligned_signals: dict[str, np.ndarray] = {}
    for key, arr in other.signals.items():
        out = np.empty_like(ref.t, dtype=float)
        for s_ref, s_oth in zip(ref_slices, oth_slices):
            out[s_ref] = np.interp(ref.t[s_ref], other.t[s_oth], arr[s_oth])
        aligned_signals[key] = out

    return TrajectoryData(
        label=other.label,
        path=other.path,
        t=ref.t,
        phases=ref.phases,
        signals=aligned_signals,
    )


def l2_norm(t: np.ndarray, y: np.ndarray, phases: Optional[np.ndarray] = None) -> float:
    return math.sqrt(max(0.0, integrate_signal(t, y * y, phases)))


def relative_l2_diff(
    prev_traj: TrajectoryData,
    curr_traj: TrajectoryData,
    signal_key: str,
    as_percent: bool = True,
) -> float:
    """ε_ω = ||ω_{k-1} - ω_k||_{L2} / ||ω_{k-1}||_{L2}."""
    aligned = align_trajectory(prev_traj, curr_traj)
    y_prev = prev_traj.signals[signal_key]
    y_curr = aligned.signals[signal_key]
    denom = l2_norm(prev_traj.t, y_prev, prev_traj.phases)
    if denom <= 1e-15:
        return float("nan")
    num = l2_norm(prev_traj.t, y_prev - y_curr, prev_traj.phases)
    ratio = num / denom
    return ratio * 100.0 if as_percent else ratio


def integral_variation_coeff(
    trajectories: list[TrajectoryData],
    signal_key: str,
) -> float:
    """Інтегральний коефіцієнт варіації V[ω] (у %) для M >= 2 траєкторій (DH-45, стор. 10)."""
    if len(trajectories) < 2:
        raise ValueError("Для обчислення V[ω] потрібно щонайменше 2 траєкторії.")

    ref = trajectories[0]
    aligned_list = [ref] + [align_trajectory(ref, tr) for tr in trajectories[1:]]
    matrix = np.vstack([tr.signals[signal_key] for tr in aligned_list])

    mean_curve = np.mean(matrix, axis=0)
    s_sq = integrate_signal(ref.t, mean_curve * mean_curve, ref.phases)
    if s_sq <= 1e-15:
        return float("nan")

    sq_dev_mean = np.mean((matrix - mean_curve) ** 2, axis=0)
    sigma_sq = integrate_signal(ref.t, sq_dev_mean, ref.phases)
    return math.sqrt(max(0.0, sigma_sq) / s_sq) * 100.0


def compute_energy_from_csv(traj: TrajectoryData) -> Optional[float]:
    """Оцінює витрати енергії E = ∫(|u₁·α̇₁| + |u₂·(α̇₂ − α̇₁)|) dt безпосередньо з CSV."""
    if "d_alpha1" not in traj.signals or "d_alpha2" not in traj.signals:
        return None
    dal1 = traj.signals["d_alpha1"]
    dal2 = traj.signals["d_alpha2"]
    u1 = traj.signals["u1"]
    u2 = traj.signals["u2"]
    power = np.abs(u1 * dal1) + np.abs(u2 * (dal2 - dal1))
    return integrate_signal(traj.t, power, traj.phases)


def _display_len(text: str) -> int:
    return sum(0 if unicodedata.combining(ch) else 1 for ch in text)


def _pad(text: str, width: int, right: bool = False) -> str:
    pad = max(0, width - _display_len(text))
    return (" " * pad + text) if right else (text + " " * pad)


def _fmt(val: Optional[float], digits: int = 2) -> str:
    if val is None or math.isnan(val):
        return "—"
    return f"{val:.{digits}f}"


def _print_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [_display_len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], _display_len(cell))

    print(" | ".join(_pad(h, widths[i], right=False) for i, h in enumerate(headers)))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(" | ".join(_pad(cell, widths[i], right=(i > 0)) for i, cell in enumerate(row)))


def run_series_command(args: argparse.Namespace) -> None:
    files = [Path(p) for p in args.files]
    if len(files) < 2:
        raise SystemExit("Помилка: для режиму 'series' передайте щонайменше 2 CSV-файли у порядку зростання n.")

    labels = [s.strip() for s in args.labels.split(",")] if args.labels else [None] * len(files)
    if len(labels) != len(files):
        raise SystemExit("Помилка: кількість підписів у --labels має збігатися з кількістю файлів.")

    trajs = [
        load_trajectory_csv(fp, stage=args.stage, phase_filter=args.phase, label=lbl)
        for fp, lbl in zip(files, labels)
    ]

    as_pct = not args.fraction
    unit_tag = ",%" if as_pct else ""
    digits = 2 if as_pct else 6
    has_vel = all("d_alpha1" in tr.signals and "d_alpha2" in tr.signals for tr in trajs)

    headers = ["Файл / n", f"eps_a1{unit_tag}", f"eps_a2{unit_tag}"]
    if has_vel and args.include_vel:
        headers.extend([f"eps_da1{unit_tag}", f"eps_da2{unit_tag}"])
    headers.extend([f"eps_u1{unit_tag}", f"eps_u2{unit_tag}"])
    if has_vel:
        headers.extend(["E*, Дж", "max|da1|,°/с", "max|da2|,°/с"])
    headers.extend(["u1 [min; max], Н·м", "u2 [min; max], Н·м"])

    table_rows: list[list[str]] = []
    csv_rows: list[dict[str, object]] = []

    for i, tr in enumerate(trajs):
        if i == 0:
            eps_a1 = eps_a2 = eps_da1 = eps_da2 = eps_u1 = eps_u2 = None
        else:
            prev = trajs[i - 1]
            eps_a1 = relative_l2_diff(prev, tr, "alpha1", as_percent=as_pct)
            eps_a2 = relative_l2_diff(prev, tr, "alpha2", as_percent=as_pct)
            eps_u1 = relative_l2_diff(prev, tr, "u1", as_percent=as_pct)
            eps_u2 = relative_l2_diff(prev, tr, "u2", as_percent=as_pct)
            eps_da1 = relative_l2_diff(prev, tr, "d_alpha1", as_percent=as_pct) if has_vel else None
            eps_da2 = relative_l2_diff(prev, tr, "d_alpha2", as_percent=as_pct) if has_vel else None

        energy = compute_energy_from_csv(tr) if has_vel else None
        max_da1 = float(np.rad2deg(np.max(np.abs(tr.signals["d_alpha1"])))) if has_vel else None
        max_da2 = float(np.rad2deg(np.max(np.abs(tr.signals["d_alpha2"])))) if has_vel else None
        u1_min, u1_max = float(np.min(tr.signals["u1"])), float(np.max(tr.signals["u1"]))
        u2_min, u2_max = float(np.min(tr.signals["u2"])), float(np.max(tr.signals["u2"]))

        row = [tr.label, _fmt(eps_a1, digits), _fmt(eps_a2, digits)]
        if has_vel and args.include_vel:
            row.extend([_fmt(eps_da1, digits), _fmt(eps_da2, digits)])
        row.extend([_fmt(eps_u1, digits), _fmt(eps_u2, digits)])
        if has_vel:
            row.extend([_fmt(energy, 3), _fmt(max_da1, 1), _fmt(max_da2, 1)])
        row.extend([f"[{u1_min:.2f}; {u1_max:.2f}]", f"[{u2_min:.2f}; {u2_max:.2f}]"])
        table_rows.append(row)

        csv_rows.append(
            {
                "label": tr.label,
                "eps_alpha1": eps_a1,
                "eps_alpha2": eps_a2,
                "eps_d_alpha1": eps_da1,
                "eps_d_alpha2": eps_da2,
                "eps_u1": eps_u1,
                "eps_u2": eps_u2,
                "energy_J": energy,
                "max_d_alpha1_deg_s": max_da1,
                "max_d_alpha2_deg_s": max_da2,
                "u1_min_Nm": u1_min,
                "u1_max_Nm": u1_max,
                "u2_min_Nm": u2_min,
                "u2_max_Nm": u2_max,
            }
        )

    print(f"\n=== L2-збіжність за серією ({len(trajs)} траєкторій) ===")
    _print_table(headers, table_rows)

    if args.out:
        out_path = Path(args.out)
        with out_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\nТаблицю збережено у: {out_path}")


def run_variation_command(args: argparse.Namespace) -> None:
    files = [Path(p) for p in args.files]
    if len(files) < 2:
        raise SystemExit("Помилка: для режиму 'variation' передайте щонайменше 2 CSV-файли.")

    labels = [s.strip() for s in args.labels.split(",")] if args.labels else [None] * len(files)
    if len(labels) != len(files):
        raise SystemExit("Помилка: кількість підписів у --labels має збігатися з кількістю файлів.")

    trajs = [
        load_trajectory_csv(fp, stage=args.stage, phase_filter=args.phase, label=lbl)
        for fp, lbl in zip(files, labels)
    ]

    available_signals = [k for k in SIGNAL_ORDER if all(k in tr.signals for tr in trajs)]

    print(f"\n=== Інтегральний коефіцієнт варіації V[ω] ({len(trajs)} траєкторій) ===")
    print("Файли:", ", ".join(tr.label for tr in trajs))

    var_rows: list[list[str]] = []
    csv_rows: list[dict[str, object]] = []
    for key in available_signals:
        v_pct = integral_variation_coeff(trajs, key)
        var_rows.append([SIGNAL_LABELS[key], _fmt(v_pct, 3)])
        csv_rows.append({"signal": key, "label": SIGNAL_LABELS[key], "V_percent": v_pct})

    _print_table(["Характеристика ω", "V[ω], %"], var_rows)

    print("\n--- Порівняння інтегральних показників кожної траєкторії ---")
    has_vel = all("d_alpha1" in tr.signals and "d_alpha2" in tr.signals for tr in trajs)
    stat_headers = ["Траєкторія"]
    if has_vel:
        stat_headers.extend(["E*, Дж", "max|da1|,°/с", "max|da2|,°/с"])
    stat_headers.extend(["u1 [min; max], Н·м", "u2 [min; max], Н·м"])

    stat_rows: list[list[str]] = []
    for tr in trajs:
        r = [tr.label]
        if has_vel:
            r.extend(
                [
                    _fmt(compute_energy_from_csv(tr), 3),
                    _fmt(float(np.rad2deg(np.max(np.abs(tr.signals["d_alpha1"])))), 1),
                    _fmt(float(np.rad2deg(np.max(np.abs(tr.signals["d_alpha2"])))), 1),
                ]
            )
        r.extend(
            [
                f"[{np.min(tr.signals['u1']):.2f}; {np.max(tr.signals['u1']):.2f}]",
                f"[{np.min(tr.signals['u2']):.2f}; {np.max(tr.signals['u2']):.2f}]",
            ]
        )
        stat_rows.append(r)
    _print_table(stat_headers, stat_rows)

    if args.out:
        out_path = Path(args.out)
        with out_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\nТаблицю V[ω] збережено у: {out_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Обчислення L2-метрик ε_ω та коефіцієнта варіації V[ω] за CSV-траєкторіями з LinkLab."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_series = sub.add_parser("series", help="Відносна L2-різниця ε_ω між сусідніми n у серії.")
    p_series.add_argument("files", nargs="+", help="CSV-файли траєкторій у порядку зростання n.")
    p_series.add_argument("--labels", help="Підписи рядків через кому (наприклад: n=1,n=2,n=3).")
    p_series.add_argument("--phase", help="Фільтр за фазою (наприклад: 1 або 2), якщо є колонка phase.")
    p_series.add_argument(
        "--stage",
        choices=("after", "before", "no_drives"),
        default="after",
        help="Які колонки брати (after, before або no_drives).",
    )
    p_series.add_argument("--fraction", action="store_true", help="Виводити ε_ω у частках (як у DH-45), а не у %.")
    p_series.add_argument("--include-vel", action="store_true", help="Додати колонки eps_da1 та eps_da2.")
    p_series.add_argument("--out", help="Шлях для збереження результатів у CSV.")
    p_series.set_defaults(func=run_series_command)

    p_var = sub.add_parser("variation", help="Інтегральний коефіцієнт варіації V[ω] між методами або стартами.")
    p_var.add_argument("files", nargs="+", help="CSV-файли траєкторій для порівняння (M >= 2).")
    p_var.add_argument("--labels", help="Підписи траєкторій через кому (наприклад: Rosenbrock,Hooke-Jeeves,Powell).")
    p_var.add_argument("--phase", help="Фільтр за фазою (наприклад: 1 або 2), якщо є колонка phase.")
    p_var.add_argument(
        "--stage",
        choices=("after", "before", "no_drives"),
        default="after",
        help="Які колонки брати (after, before або no_drives).",
    )
    p_var.add_argument("--out", help="Шлях для збереження V[ω] у CSV.")
    p_var.set_defaults(func=run_variation_command)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
    
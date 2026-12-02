"""Обернена кінематика дволанкового маніпулятора: 4 конфігурації (I)–(IV)
для заданих положень захоплювача (x0, y0) -> (xT, yT).

Система координат за замовчуванням ('linklab'):
    x =  l1 * sin(alpha1) + l2 * sin(alpha2)
    y = -l1 * cos(alpha1) - l2 * cos(alpha2)
(кути відраховуються від вертикалі вниз проти годинникової стрілки).

Альтернативна система ('xy', як у Демидюк і Гошовська, 2017):
    x = l1 * cos(alpha1) + l2 * cos(alpha2)
    y = l1 * sin(alpha1) + l2 * sin(alpha2)
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class JointPair:
    alpha1: float  # рад
    alpha2: float  # рад


@dataclass(frozen=True)
class ConfigSet:
    code: str
    description: str
    start: JointPair
    end: JointPair


def wrap_pi(angle_rad: float) -> float:
    """Приводить кут на інтервал (-π, π]."""
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def forward_kinematics(
    alpha1: float,
    alpha2: float,
    l1: float,
    l2: float,
    frame: str = "linklab",
) -> tuple[float, float]:
    """Пряма кінематика для перевірки точності знайдених кутів."""
    if frame == "linklab":
        x = l1 * math.sin(alpha1) + l2 * math.sin(alpha2)
        y = -l1 * math.cos(alpha1) - l2 * math.cos(alpha2)
    else:
        x = l1 * math.cos(alpha1) + l2 * math.cos(alpha2)
        y = l1 * math.sin(alpha1) + l2 * math.sin(alpha2)
    return x, y


def solve_point_ik(
    x: float,
    y: float,
    l1: float,
    l2: float,
    frame: str = "linklab",
) -> tuple[JointPair, JointPair]:
    """Повертає дві симетричні конфігурації ('+' і '−') для точки (x, y).

    Повертає (branch_plus, branch_minus):
      - branch_plus:  (psi + delta1, psi - delta2)
      - branch_minus: (psi - delta1, psi + delta2)
    """
    r = math.hypot(x, y)
    r_min = abs(l1 - l2)
    r_max = l1 + l2
    tol = 1e-9

    if r < r_min - tol or r > r_max + tol:
        raise ValueError(
            f"Точка ({x:g}, {y:g}) недосяжна: відстань r = {r:.4f} м "
            f"поза межами [{r_min:.4f}; {r_max:.4f}] м."
        )
    if r <= tol:
        raise ValueError(
            f"Точка ({x:g}, {y:g}) збігається з опорою O₁ (при l₁ = l₂ існує нескінченно багато розв'язків)."
        )

    psi = math.atan2(x, -y) if frame == "linklab" else math.atan2(y, x)

    cos_d1 = (r * r + l1 * l1 - l2 * l2) / (2.0 * l1 * r)
    cos_d2 = (r * r + l2 * l2 - l1 * l1) / (2.0 * l2 * r)
    delta1 = math.acos(max(-1.0, min(1.0, cos_d1)))
    delta2 = math.acos(max(-1.0, min(1.0, cos_d2)))

    branch_plus = JointPair(wrap_pi(psi + delta1), wrap_pi(psi - delta2))
    branch_minus = JointPair(wrap_pi(psi - delta1), wrap_pi(psi + delta2))

    # Перевірка прямої кінематики
    for pair in (branch_plus, branch_minus):
        fx, fy = forward_kinematics(pair.alpha1, pair.alpha2, l1, l2, frame=frame)
        err = math.hypot(fx - x, fy - y)
        if err > 1e-7:
            raise RuntimeError(f"Похибка прямої кінематики {err:.2e} м для ({x}, {y}).")

    return branch_plus, branch_minus


def unwrap_shortest(start_rad: float, end_rad: float) -> float:
    """Повертає еквівалентний end_rad (±2π), найближчий до start_rad."""
    diff = wrap_pi(end_rad - start_rad)
    return start_rad + diff


def build_four_configurations(
    x0: float,
    y0: float,
    xT: float,
    yT: float,
    l1: float,
    l2: float,
    frame: str = "linklab",
    shortest_turn: bool = False,
) -> list[ConfigSet]:
    """Формує 4 конфігураційні набори (I)–(IV) для переміщення (x0, y0) -> (xT, yT)."""
    s_plus, s_minus = solve_point_ik(x0, y0, l1, l2, frame=frame)
    e_plus, e_minus = solve_point_ik(xT, yT, l1, l2, frame=frame)

    raw_sets = [
        ("I", "однакова (+ -> +)", s_plus, e_plus),
        ("II", "зміна (+ -> -)", s_plus, e_minus),
        ("III", "зміна (- -> +)", s_minus, e_plus),
        ("IV", "однакова (- -> -)", s_minus, e_minus),
    ]

    result: list[ConfigSet] = []
    for code, desc, s_pair, e_pair in raw_sets:
        if shortest_turn:
            e_pair = JointPair(
                unwrap_shortest(s_pair.alpha1, e_pair.alpha1),
                unwrap_shortest(s_pair.alpha2, e_pair.alpha2),
            )
        result.append(ConfigSet(code=code, description=desc, start=s_pair, end=e_pair))
    return result


def _fmt_deg(rad: float) -> str:
    return f"{math.degrees(rad):.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Обчислення 4 конфігурацій (I)–(IV) дволанкового маніпулятора для (x0, y0) -> (xT, yT)."
    )
    parser.add_argument("--l1", type=float, default=0.8, help="Довжина першої ланки l1, м (за замовч. 0.8).")
    parser.add_argument("--l2", type=float, default=0.5, help="Довжина другої ланки l2, м (за замовч. 0.5).")
    parser.add_argument("--x0", type=float, required=True, help="Координата x0 початкової точки, м.")
    parser.add_argument("--y0", type=float, required=True, help="Координата y0 початкової точки, м.")
    parser.add_argument("--xT", type=float, required=True, help="Координата xT кінцевої точки, м.")
    parser.add_argument("--yT", type=float, required=True, help="Координата yT кінцевої точки, м.")
    parser.add_argument(
        "--frame",
        choices=("linklab", "xy"),
        default="linklab",
        help="Система відліку кутів: 'linklab' (від -y, за замовч.) або 'xy' (від +x, як у DH-45).",
    )
    parser.add_argument(
        "--shortest-turn",
        action="store_true",
        help="Прибирати стрибок через ±180°, обираючи найкоротший поворот (|Δα| <= 180°).",
    )
    parser.add_argument("--out", help="Необов'язковий шлях для збереження таблиці у CSV.")
    args = parser.parse_args()

    if args.l1 <= 0 or args.l2 <= 0:
        raise SystemExit("Помилка: довжини ланок l1 і l2 мають бути додатними.")

    configs = build_four_configurations(
        args.x0, args.y0, args.xT, args.yT,
        args.l1, args.l2,
        frame=args.frame,
        shortest_turn=args.shortest_turn,
    )

    print(
        f"\nОбернена кінематика ({args.frame}): l1 = {args.l1:g} м, l2 = {args.l2:g} м | "
        f"({args.x0:g}, {args.y0:g}) -> ({args.xT:g}, {args.yT:g})\n"
    )
    header = (
        f"{'Набір':<6} | {'Тип':<18} | {'α₁ поч. -> кін. (°)':<22} | "
        f"{'α₂ поч. -> кін. (°)':<22} | {'|Δα₁|+|Δα₂| (°)':>15}"
    )
    print(header)
    print("-" * len(header))

    csv_rows: list[dict[str, object]] = []
    warnings: list[str] = []

    for cfg in configs:
        a1s, a1e = cfg.start.alpha1, cfg.end.alpha1
        a2s, a2e = cfg.start.alpha2, cfg.end.alpha2
        da1 = abs(math.degrees(a1e - a1s))
        da2 = abs(math.degrees(a2e - a2s))
        if not args.shortest_turn and (da1 > 180.0 + 1e-6 or da2 > 180.0 + 1e-6):
            warnings.append(
                f"Набір {cfg.code}: поворот перевищує 180° (|Δα₁|={da1:.1f}°, |Δα₂|={da2:.1f}°). "
                "За потреби запустіть із --shortest-turn."
            )

        a1_str = f"{_fmt_deg(a1s)} -> {_fmt_deg(a1e)}"
        a2_str = f"{_fmt_deg(a2s)} -> {_fmt_deg(a2e)}"
        print(f"{cfg.code:<6} | {cfg.description:<18} | {a1_str:<22} | {a2_str:<22} | {da1 + da2:15.2f}")

        csv_rows.append(
            {
                "config": cfg.code,
                "type": cfg.description,
                "alpha_1_start_deg": round(math.degrees(a1s), 4),
                "alpha_1_end_deg": round(math.degrees(a1e), 4),
                "alpha_2_start_deg": round(math.degrees(a2s), 4),
                "alpha_2_end_deg": round(math.degrees(a2e), 4),
                "alpha_1_start_rad": round(a1s, 6),
                "alpha_1_end_rad": round(a1e, 6),
                "alpha_2_start_rad": round(a2s, 6),
                "alpha_2_end_rad": round(a2e, 6),
                "total_turn_deg": round(da1 + da2, 4),
            }
        )

    if warnings:
        print("\nПримітки:")
        for w in warnings:
            print("  -", w)

    if args.out:
        out_path = Path(args.out)
        with out_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\nТаблицю збережено у: {out_path}")


if __name__ == "__main__":
    main()
    
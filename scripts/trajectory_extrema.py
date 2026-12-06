#!/usr/bin/env python3
"""Мінімуми та максимуми кутів, кутових швидкостей, прискорень і моментів
до та після оптимізації за CSV з траєкторіями LinkLab (*_trajectories.csv).

Використання:
    python trajectory_extrema.py Main_cycle_n20_trajectories.csv
    python trajectory_extrema.py file.csv --rad                # кути в рад
    python trajectory_extrema.py file.csv --no-phases          # лише сумарно
    python trajectory_extrema.py file.csv --save-csv out.csv   # зберегти таблицю
    python trajectory_extrema.py file.csv --variants before after --md
    (колонка abs = максимум модуля значення)

Прискорення в CSV відсутні, тому обчислюються чисельним диференціюванням
кутової швидкості за часом (центральні різниці 2-го порядку, окремо на кожній
фазі, щоб не «зшивати» розрив прискорення на межі фаз).
Колонки *_no_drives_* (оптимізація без пасивних приводів) виводяться, якщо є.
"""

import argparse
import re
import sys

import numpy as np
import pandas as pd

# Варіанти: ключ у назвах колонок -> підпис
VARIANTS = {
    "before": "До оптимізації",
    "after": "Після оптимізації",
    "no_drives": "Без пасивних приводів",
}


def load(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    required = {"phase", "t_phase_s"}
    missing = required - set(df.columns)
    if missing:
        sys.exit(f"У файлі немає обов'язкових колонок: {sorted(missing)}")
    return df


def accel(df_phase, vel_col):
    """Кутове прискорення = d(швидкість)/dt на одній фазі."""
    t = df_phase["t_phase_s"].to_numpy(float)
    w = df_phase[vel_col].to_numpy(float)
    if len(t) < 3:
        return np.full(len(t), np.nan)
    return np.gradient(w, t, edge_order=2)


def build_signals(df, variant, rad, uni=False):
    """Повертає DataFrame сигналів одного варіанта (по рядках df)."""
    k = np.pi / 180.0 if rad else 1.0
    if uni:
        names = ("α{j}", "α̇{j}", "α̈{j}")
        a_u, v_u, acc_u, t_u = (
            ("рад" if rad else "°"),
            ("рад/с" if rad else "°/с"),
            ("рад/с²" if rad else "°/с²"),
            "Н·м",
        )
    else:  # ASCII: однакова ширина в будь-якому моноширинному шрифті
        names = ("alpha{j}", "d_alpha{j}", "dd_alpha{j}")
        a_u, v_u, acc_u, t_u = (
            ("rad" if rad else "deg"),
            ("rad/s" if rad else "deg/s"),
            ("rad/s^2" if rad else "deg/s^2"),
            "N*m",
        )
    out = {}
    for j in (1, 2):
        ang, vel = f"alpha{j}_{variant}_deg", f"d_alpha{j}_{variant}_deg_s"
        tq = f"u{j}_{variant}_Nm"
        if not {ang, vel, tq} <= set(df.columns):
            return None
        out[(names[0].format(j=j), a_u)] = df[ang].to_numpy(float) * k
        out[(names[1].format(j=j), v_u)] = df[vel].to_numpy(float) * k
        acc = np.empty(len(df))
        for ph, idx in df.groupby("phase").indices.items():
            acc[idx] = accel(df.iloc[idx], vel) * k
        out[(names[2].format(j=j), acc_u)] = acc
        out[(f"u{j}", t_u)] = df[tq].to_numpy(float)
    return pd.DataFrame(out)


def extrema_table(signals, mask):
    rows = []
    for (name, unit), col in signals.items():
        v = col[mask]
        rows.append((name, unit, np.nanmin(v), np.nanmax(v), np.nanmax(np.abs(v))))
    return rows


def print_table(header, rows, md=False):
    """Таблиця з вирівнюванням за найширшим значенням колонки (текст або Markdown)."""
    w = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]

    def fmt(r):
        cells = [str(r[0]).ljust(w[0]), str(r[1]).ljust(w[1])]
        cells += [str(r[i]).rjust(w[i]) for i in range(2, len(r))]
        return ("| " + " | ".join(cells) + " |") if md else "  ".join(cells)

    print(fmt(header))
    if md:
        print("|" + "|".join("-" * (x + 2) for x in w) + "|")
    else:
        print("  ".join("-" * x for x in w))
    for r in rows:
        print(fmt(r))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("csv", help="файл *_trajectories.csv")
    ap.add_argument(
        "--rad", action="store_true", help="кути в радіанах (за замовч. градуси)"
    )
    ap.add_argument(
        "--no-phases", action="store_true", help="не виводити розбивку за фазами"
    )
    ap.add_argument(
        "--variants",
        nargs="+",
        choices=list(VARIANTS),
        metavar="V",
        help="які варіанти виводити: before after no_drives (за замовч. усі наявні)",
    )
    ap.add_argument(
        "--md", action="store_true", help="вивід у форматі таблиць Markdown"
    )
    ap.add_argument(
        "--unicode",
        action="store_true",
        help="грецькі літери й одиниці кирилицею (може збивати вирівнювання)",
    )
    ap.add_argument("--save-csv", metavar="FILE", help="зберегти результат у CSV")
    args = ap.parse_args()

    df = load(args.csv)
    phases = sorted(df["phase"].unique())
    scopes = [("Весь цикл", np.ones(len(df), bool))]
    if not args.no_phases and len(phases) > 1:
        scopes += [(f"Фаза {int(p)}", (df["phase"] == p).to_numpy()) for p in phases]

    present = [
        (v, lab)
        for v, lab in VARIANTS.items()
        if re.search(rf"_{v}_", " ".join(df.columns))
    ]
    if args.variants:
        present = [(v, lab) for v, lab in present if v in args.variants]
    if not present:
        sys.exit("Не знайдено колонок before/after у файлі.")

    records = []
    for scope_name, mask in scopes:
        sigs = {v: build_signals(df, v, args.rad, args.unicode) for v, _ in present}
        sigs = {v: s for v, s in sigs.items() if s is not None}
        keys = list(next(iter(sigs.values())).columns)
        tables = {v: extrema_table(s, mask) for v, s in sigs.items()}

        header = ["quantity", "unit"]
        for v in sigs:
            header += [f"{v}:min", f"{v}:max", f"{v}:abs"]
        rows = []
        for i, (name, unit) in enumerate(keys):
            row = [name, unit]
            for v in sigs:
                _, _, lo, hi, ab = tables[v][i]
                row += [f"{lo + 0.0:.3f}", f"{hi + 0.0:.3f}", f"{ab + 0.0:.3f}"]
                records.append(
                    {
                        "scope": scope_name,
                        "variant": v,
                        "quantity": name,
                        "unit": unit,
                        "min": lo,
                        "max": hi,
                        "abs_max": ab,
                    }
                )
            rows.append(row)

        labels = ", ".join(f"{v} = {VARIANTS[v]}" for v in sigs)
        print(f"\n{('## ' if args.md else '')}{scope_name}  ({labels})")
        print_table(header, rows, args.md)

    if args.save_csv:
        pd.DataFrame(records).to_csv(args.save_csv, index=False)
        print(f"\nТаблицю збережено: {args.save_csv}")

    print(
        "\nNote: dd_alpha is computed by numerically differentiating d_alpha "
        "(less accurate at phase edges)."
    )


if __name__ == "__main__":
    main()
    
"""Форматування звітів і таблиць, створення папок запусків та збереження графіків."""

import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np

from kinematics import compute_poly_coeffs


# ---------------------------------------------------------------------------
# Папки запусків і збереження графіків
# ---------------------------------------------------------------------------
def make_safe_name(text):
    """Замінює в тексті всі символи, окрім літер, цифр, '-' і '_', на '_' (для назв папок)."""
    result = ""
    for ch in str(text).strip():
        if ch.isalnum() or ch in "-_":
            result += ch
        elif not result.endswith("_"):
            result += "_"
    result = result.strip("_")
    if result == "":
        result = "run"
    return result


def create_run_dir(tag, base_dir="results"):
    """Створює унікальну папку запуску: results/<дата_час>_<тег>. Повертає шлях до неї."""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    name = timestamp + "_" + make_safe_name(tag)

    run_dir = os.path.join(base_dir, name)
    suffix = 2
    while os.path.exists(run_dir):  # якщо папка вже є, додаємо номер
        run_dir = os.path.join(base_dir, name + "_" + str(suffix))
        suffix += 1

    os.makedirs(run_dir)
    return run_dir


class FigureSink:
    """Збирає графіки одного запуску: зберігає у папку run_dir і/або показує у вікнах.

    run_dir — шлях до папки або None (не зберігати); show — чи показувати вікна.
    Якщо немає ні папки, ні показу (enabled() == False), графіки можна не будувати зовсім.
    """

    def __init__(self, run_dir, show):
        self.run_dir = run_dir
        self.show = show

    def enabled(self):
        return self.run_dir is not None or self.show

    def add(self, fig, filename):
        """Зберігає фігуру у файл (якщо є папка) і закриває її, якщо показ вимкнений."""
        if self.run_dir is not None:
            fig.savefig(os.path.join(self.run_dir, filename), dpi=150, bbox_inches="tight")
        if not self.show:
            plt.close(fig)

    def finish(self):
        """Відкриває всі накопичені вікна (якщо показ увімкнений)."""
        if self.show:
            plt.show()


def get_phase_labels(mode):
    """Список (суфікс файлу, коротка назва, повна назва) для кожної фази обраного режиму."""
    phase_1 = ("phase1", "Фаза 1", "Фаза 1 (з вантажем)")
    phase_2 = ("phase2", "Фаза 2", "Фаза 2 (повернення без вантажу)")
    if mode == "phase1":
        return [phase_1]
    if mode == "phase2":
        return [phase_2]
    return [phase_1, phase_2]


# ---------------------------------------------------------------------------
# Таблиці й числа
# ---------------------------------------------------------------------------
def align_text(text, width, align):
    """Вирівнює текст у полі заданої ширини: 'l' — вліво, 'r' — вправо, 'c' — по центру."""
    if align == "r":
        return text.rjust(width)
    if align == "c":
        return text.center(width)
    return text.ljust(width)


def make_table_line(cells, widths, alignments, col_sep):
    """Один рядок таблиці: кожна клітинка вирівнюється у своїй колонці, колонки з'єднуються роздільником."""
    parts = []
    for i in range(len(widths)):
        parts.append(align_text(str(cells[i]), widths[i], alignments[i]))
    return col_sep.join(parts)


def format_table(headers, rows, alignments=None, col_sep="   "):
    """Будує компактну текстову таблицю без вертикальних рамок.

    headers — список заголовків; rows — список рядків, кожен рядок — список текстів:
      [""]             — порожній рядок-розділювач;
      ["Підзаголовок"] — рядок-підзаголовок групи (коли в таблиці більше однієї колонки);
      [c1, c2, ...]    — звичайний рядок даних.
    """
    num_cols = len(headers)
    if alignments is None:
        alignments = ["l"] + ["r"] * (num_cols - 1)

    # Ширина кожної колонки — за найдовшим вмістом
    widths = []
    for header in headers:
        widths.append(len(str(header)))
    for row in rows:
        if len(row) == num_cols:
            for i in range(num_cols):
                widths[i] = max(widths[i], len(str(row[i])))

    # Довжина горизонтальної лінії: ширина таблиці або найдовшого підзаголовка
    table_width = sum(widths) + len(col_sep) * (num_cols - 1)
    longest_subtitle = 0
    for row in rows:
        if len(row) == 1 and row[0] != "":
            longest_subtitle = max(longest_subtitle, len(str(row[0])))
    rule = "─" * max(table_width, longest_subtitle)

    lines = [make_table_line(headers, widths, alignments, col_sep), rule]
    for row in rows:
        if len(row) == 0 or (len(row) == 1 and row[0] == ""):
            lines.append("")
        elif len(row) == 1 and num_cols > 1:
            lines.append(str(row[0]))
        else:
            lines.append(make_table_line(row, widths, alignments, col_sep))
    lines.append(rule)
    return "\n".join(lines)


def format_saving(opt_energy, base_energy):
    """Економія енергії у відсотках відносно base_energy (з захистом від ділення на нуль)."""
    if base_energy <= 1e-12:
        return "—"
    return format((1.0 - opt_energy / base_energy) * 100.0, ".1f") + "%"


def fmt_num(value, decimals):
    """Число з заданою кількістю знаків без артефакту '-0.000' після округлення."""
    rounded = round(float(value), decimals)
    if rounded == 0.0:
        rounded = 0.0
    return format(rounded, "." + str(decimals) + "f")


def fmt_signed(value, decimals=6):
    """Число з пробілом замість плюса (для вирівнювання знаків у таблицях коефіцієнтів)."""
    rounded = round(float(value), decimals)
    if rounded == 0.0:
        rounded = 0.0
    return format(rounded, " ." + str(decimals) + "f")


def fmt_deg_range(min_rad, max_rad):
    return fmt_num(np.degrees(min_rad), 1) + " .. " + fmt_num(np.degrees(max_rad), 1)


# ---------------------------------------------------------------------------
# Заголовок звіту
# ---------------------------------------------------------------------------
def describe_drive(index, drive_setup):
    """Один рядок з описом приводу: стартові значення й межі області Ω."""
    if drive_setup is None:
        return "привід " + str(index) + ": вимкнений"
    q0 = drive_setup.initial
    theta_lo = fmt_num(np.degrees(drive_setup.theta_bounds[0]), 1)
    theta_hi = fmt_num(np.degrees(drive_setup.theta_bounds[1]), 1)
    return ("привід " + str(index) + ": q⁰ = (c=" + format(q0.c, "g")
            + ", θ=" + fmt_num(np.degrees(q0.theta), 1) + "°, k=" + format(q0.k, "g") + "); "
            + "Ω: c∈[" + format(drive_setup.c_bounds[0], "g") + ", " + format(drive_setup.c_bounds[1], "g") + "], "
            + "θ∈[" + theta_lo + "°, " + theta_hi + "°], "
            + "k∈[" + format(drive_setup.k_bounds[0], "g") + ", " + format(drive_setup.k_bounds[1], "g") + "]")


def describe_limits(limits):
    """Список текстів про задані обмеження на рух (порожній, якщо обмежень немає)."""
    parts = []
    if limits is None:
        return parts
    if limits.alpha_1_range is not None:
        parts.append("α1 ∈ [" + fmt_num(np.degrees(limits.alpha_1_range[0]), 1) + "°, "
                     + fmt_num(np.degrees(limits.alpha_1_range[1]), 1) + "°]")
    if limits.alpha_2_range is not None:
        parts.append("α2 ∈ [" + fmt_num(np.degrees(limits.alpha_2_range[0]), 1) + "°, "
                     + fmt_num(np.degrees(limits.alpha_2_range[1]), 1) + "°]")
    if limits.max_d_alpha_1 is not None:
        parts.append("|α̇₁| ≤ " + format(limits.max_d_alpha_1, "g") + " рад/с")
    if limits.max_d_alpha_2 is not None:
        parts.append("|α̇₂| ≤ " + format(limits.max_d_alpha_2, "g") + " рад/с")
    if limits.max_u_1 is not None:
        parts.append("|u₁| ≤ " + format(limits.max_u_1, "g") + " Н·м")
    if limits.max_u_2 is not None:
        parts.append("|u₂| ≤ " + format(limits.max_u_2, "g") + " Н·м")
    return parts


def format_experiment_header(setup, n_harmonics=None, n_values=None, options=None):
    """Блок вхідних параметрів експерименту для початку звіту.

    n_harmonics — для single і comparison; n_values — для table;
    options — OptimizerOptions (для опису випадкових стартів) або None.
    """
    op = setup.operation
    manipulator = setup.manipulator
    mode = setup.mode

    if mode == "phase2":
        angles = op.angles.reversed()
        arrow = "→"
        op_desc = "mode=phase2 | T2=" + str(op.T_2) + " с | m=0.0 кг (без вантажу) | g=" + str(op.g) + " м/с²"
    elif mode == "phase1":
        angles = op.angles
        arrow = "→"
        op_desc = ("mode=phase1 | T1=" + str(op.T_1) + " с | m=" + str(op.payload_mass)
                   + " кг | g=" + str(op.g) + " м/с²")
    else:
        angles = op.angles
        arrow = "↔"
        op_desc = ("mode=cycle | T1=" + str(op.T_1) + " с, T2=" + str(op.T_2) + " с | m="
                   + str(op.payload_mass) + " кг (Фаза 1) / 0 кг (Фаза 2) | g=" + str(op.g) + " м/с²")

    if n_values is not None:
        n_texts = []
        for value in n_values:
            n_texts.append(str(value))
        n_text = ", ".join(n_texts)
        param_desc = "n ∈ {" + n_text + "} | сітка=" + str(setup.num_points) + " точок"
    else:
        param_desc = "n=" + str(n_harmonics) + " гармонік | сітка=" + str(setup.num_points) + " точок"

    label = setup.angle_label
    indent = " " * 16
    a1_start = fmt_num(np.degrees(angles.alpha_1_start), 1)
    a1_end = fmt_num(np.degrees(angles.alpha_1_end), 1)
    a2_start = fmt_num(np.degrees(angles.alpha_2_start), 1)
    a2_end = fmt_num(np.degrees(angles.alpha_2_end), 1)

    lines = [
        "1. ВХІДНІ ПАРАМЕТРИ",
        "─" * 72,
        "Дата і час:     " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Маніпулятор:    " + (manipulator.name or "без назви")
        + " (l1=" + str(manipulator.link_1_length) + " м, l2=" + str(manipulator.link_2_length)
        + " м, m1=" + format(manipulator.link_1_mass, ".3f") + " кг, m2=" + format(manipulator.link_2_mass, ".3f") + " кг)",
        "Крайові кути:   " + label + " | α₁: " + fmt_num(angles.alpha_1_start, 3) + " " + arrow + " "
        + fmt_num(angles.alpha_1_end, 3) + " рад (" + a1_start + "° " + arrow + " " + a1_end + "°)",
        indent + " " * (len(label) + 3) + "α₂: " + fmt_num(angles.alpha_2_start, 3) + " " + arrow + " "
        + fmt_num(angles.alpha_2_end, 3) + " рад (" + a2_start + "° " + arrow + " " + a2_end + "°)",
        "Операція:       " + op_desc,
        "Параметризація: " + param_desc,
        "Пасивні прив.:  " + describe_drive(1, setup.drive_1),
        indent + describe_drive(2, setup.drive_2),
    ]

    limit_parts = describe_limits(setup.limits)
    if len(limit_parts) > 0:
        lines.append("Обмеження руху: " + "; ".join(limit_parts))
    else:
        lines.append("Обмеження руху: немає")

    if options is not None and options.restarts > 0:
        seed = "випадкове" if options.seed is None else str(options.seed)
        lines.append("Старти:         детермінований + " + str(options.restarts) + " випадкових (seed=" + seed
                     + ", σ=" + format(options.start_scale, "g") + " рад)")
    else:
        lines.append("Старти:         лише детермінований")
    return "\n".join(lines)


def format_limit_violations(limits, diagnostics, tol=1e-3):
    """Список повідомлень про обмеження на рух, перевищені більш ніж на tol (у частках ліміту).

    Обмеження в оптимізації "м'які" (штрафи), тож невелике перевищення можливе.
    diagnostics — RunDiagnostics.
    """
    messages = []
    if limits is None:
        return messages
    d = diagnostics.overall

    # Обмеження на діапазони кутів
    for index, bounds, low, high in ((1, limits.alpha_1_range, d.alpha_1_min, d.alpha_1_max),
                                     (2, limits.alpha_2_range, d.alpha_2_min, d.alpha_2_max)):
        if bounds is None:
            continue
        width = bounds[1] - bounds[0]
        if (bounds[0] - low) / width > tol or (high - bounds[1]) / width > tol:
            messages.append("α" + str(index) + " виходить за діапазон: " + fmt_deg_range(low, high)
                            + "° при ліміті " + fmt_deg_range(bounds[0], bounds[1]) + "°")

    # Обмеження на модулі швидкостей і моментів
    for symbol, cap, peak in (("|α̇₁|", limits.max_d_alpha_1, d.max_d_alpha_1),
                              ("|α̇₂|", limits.max_d_alpha_2, d.max_d_alpha_2),
                              ("|u₁|", limits.max_u_1, d.max_u_1),
                              ("|u₂|", limits.max_u_2, d.max_u_2)):
        if cap is not None and (peak - cap) / cap > tol:
            messages.append(symbol + " = " + format(peak, ".3f") + " перевищує ліміт " + format(cap, "g"))
    return messages


# ---------------------------------------------------------------------------
# Порівняльні таблиці
# ---------------------------------------------------------------------------
def energy_cells(result, mode, base_energy, is_first):
    """Клітинки стовпця таблиці "Енергія" як список пар (назва рядка, значення)."""
    phase_labels = get_phase_labels(mode)
    cells = [("Енергія E, Дж", fmt_num(result.optimal_energy, 2))]

    if len(phase_labels) > 1:  # для циклу показуємо внесок кожної фази
        for p in range(len(phase_labels)):
            cells.append(("  " + phase_labels[p][1] + ", Дж", fmt_num(result.phase_energies[p], 2)))

    if is_first:
        cells.append(("Економія, %", "—"))
    else:
        cells.append(("Економія, %", format_saving(result.optimal_energy, base_energy)))
    return cells


def motion_cells(diagnostics, mode):
    """Клітинки стовпця таблиці "Рух і навантаження": кути, швидкості, моменти (одиниці — у назвах рядків)."""
    phase_labels = get_phase_labels(mode)
    several_phases = len(phase_labels) > 1
    d = diagnostics.overall
    cells = []

    cells.append(("Кути (мін .. макс), °:", None))
    cells.append(("  α₁", fmt_deg_range(d.alpha_1_min, d.alpha_1_max)))
    cells.append(("  α₂", fmt_deg_range(d.alpha_2_min, d.alpha_2_max)))

    cells.append(("", None))
    cells.append(("Макс. швидкість |α̇|, рад/с:", None))
    if several_phases:
        for p in range(len(phase_labels)):
            name = phase_labels[p][1]
            cells.append(("  " + name + ", α̇₁", fmt_num(diagnostics.phases[p].max_d_alpha_1, 2)))
            cells.append(("  " + name + ", α̇₂", fmt_num(diagnostics.phases[p].max_d_alpha_2, 2)))
    else:
        cells.append(("  α̇₁", fmt_num(d.max_d_alpha_1, 2)))
        cells.append(("  α̇₂", fmt_num(d.max_d_alpha_2, 2)))

    cells.append(("", None))
    cells.append(("Макс. активний момент |u|, Н·м:", None))
    if several_phases:
        for p in range(len(phase_labels)):
            name = phase_labels[p][1]
            cells.append(("  " + name + ", u₁", fmt_num(diagnostics.phases[p].max_u_1, 2)))
            cells.append(("  " + name + ", u₂", fmt_num(diagnostics.phases[p].max_u_2, 2)))
    else:
        cells.append(("  u₁", fmt_num(d.max_u_1, 2)))
        cells.append(("  u₂", fmt_num(d.max_u_2, 2)))
    return cells


def table_from_columns(first_header, column_names, all_columns):
    """Збирає таблицю зі стовпців: all_columns[c] — список пар (назва рядка, значення) стовпця c.

    Назви рядків беруться з першого стовпця. Пара зі значенням None — підзаголовок
    (або порожній рядок) без даних.
    """
    rows = []
    for r in range(len(all_columns[0])):
        label, first_value = all_columns[0][r]
        if first_value is None:
            rows.append([label])
        else:
            row = [label]
            for column in all_columns:
                row.append(column[r][1])
            rows.append(row)
    return format_table([first_header] + column_names, rows)


def format_calculation_table(columns_data):
    """Таблиця витрат розрахунку: по рядку на кожен оптимізований варіант (порожній текст, якщо таких немає)."""
    rows = []
    for name, result, diagnostics in columns_data:
        if result.iterations == 0:  # базовий варіант без оптимізації — витрат немає
            continue
        calls = format(result.func_evals, ",").replace(",", " ")
        starts = str(result.starts) + " (№" + str(result.best_start + 1) + ")"
        rows.append([name, str(result.iterations), starts, calls, format(result.elapsed_time, ".2f")])
    if len(rows) == 0:
        return ""
    headers = ["Варіант", "Ітерацій", "Стартів (найкращий)", "Викликів функції", "Час, с"]
    return format_table(headers, rows, ["l", "r", "r", "r", "r"])


def format_comparison_table(columns_data, mode):
    """Порівняльні таблиці: "Енергія", "Рух і навантаження" та "Розрахунок".

    columns_data — список (назва варіанту, ExperimentResult, RunDiagnostics).
    Перший варіант вважається базовим для обчислення економії.
    """
    names = []
    energy_columns = []
    motion_columns = []
    base_energy = columns_data[0][1].initial_energy

    for i in range(len(columns_data)):
        name, result, diagnostics = columns_data[i]
        names.append(name)
        energy_columns.append(energy_cells(result, mode, base_energy, i == 0))
        motion_columns.append(motion_cells(diagnostics, mode))

    text = "Енергія\n" + table_from_columns("Показник", names, energy_columns)
    text += "\n\nРух і навантаження\n" + table_from_columns("Показник", names, motion_columns)

    calculation_table = format_calculation_table(columns_data)
    if calculation_table != "":
        text += "\n\nРозрахунок\n" + calculation_table
    return text


def format_drives_table(result, setup):
    """Таблиця оптимальних параметрів увімкнених пасивних приводів (порожній текст, якщо їх немає)."""
    rows = []
    for name, drive, enabled in (("Привід 1", result.drive_1, setup.drive_1 is not None),
                                 ("Привід 2", result.drive_2, setup.drive_2 is not None)):
        if enabled:
            rows.append([name, fmt_num(drive.c, 3), fmt_num(drive.theta, 3),
                         fmt_num(np.degrees(drive.theta), 1), fmt_num(drive.k, 3)])
    if len(rows) == 0:
        return ""
    headers = ["Привід", "c, Н·м/рад", "θ, рад", "θ, °", "k, Н·м·с/рад"]
    return format_table(headers, rows)


def format_coefficients_tables(phases, harmonics_list, mode):
    """Таблиці коефіцієнтів кубічного полінома (c0..c3) і тригонометричного ряду (a_k, b_k)."""
    phase_labels = get_phase_labels(mode)
    poly_rows = []
    harmonic_rows = []

    for p in range(len(phases)):
        short_name = phase_labels[p][1]
        angles = phases[p].angles
        harm = harmonics_list[p]
        duration = phases[p].duration

        c1 = compute_poly_coeffs(angles.alpha_1_start, angles.alpha_1_end, duration, harm.a_1, harm.b_1)
        c2 = compute_poly_coeffs(angles.alpha_2_start, angles.alpha_2_end, duration, harm.a_2, harm.b_2)
        for link_name, coeffs in (("Ланка 1", c1), ("Ланка 2", c2)):
            row = [short_name, link_name]
            for value in coeffs:
                row.append(fmt_signed(value))
            poly_rows.append(row)

        for k in range(harm.n):
            harmonic_rows.append([short_name, str(k + 1), fmt_signed(harm.a_1[k]), fmt_signed(harm.b_1[k]),
                                  fmt_signed(harm.a_2[k]), fmt_signed(harm.b_2[k])])

    poly_table = format_table(["Фаза", "Ланка", "c0", "c1", "c2", "c3"], poly_rows,
                              ["l", "l", "r", "r", "r", "r"])
    text = "Кубічний поліном:\n" + poly_table

    if len(harmonic_rows) > 0:
        harmonic_table = format_table(
            ["Фаза", "k", "a_k (л. 1)", "b_k (л. 1)", "a_k (л. 2)", "b_k (л. 2)"],
            harmonic_rows, ["l", "r", "r", "r", "r", "r"])
        text += "\n\nТригонометричний ряд:\n" + harmonic_table
    else:
        text += "\n\nТригонометричний ряд: відсутній (n = 0)."
    return text

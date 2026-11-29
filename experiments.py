"""Сценарії чисельного моделювання: одиночний запуск, порівняння та таблиця гармонік.

Кожен сценарій приймає ExperimentSetup (що рахувати), кількість гармонік, OutputOptions
(що зберігати й показувати) та OptimizerOptions (налаштування оптимізатора).
"""

import json
import os

from dynamics import compute_diagnostics
from optimization import build_baseline_result, optimize_operation
from plotting import plot_angles_and_velocities, plot_control_torques, plot_kinemogram_comparison
from reporting import (FigureSink, create_run_dir, format_coefficients_tables, format_comparison_table,
                       format_drives_table, format_experiment_header, format_limit_violations,
                       format_saving, format_table, get_phase_labels)

# Допуск (у частках E), з яким E(n) вважається таким, що не зросло відносно меншого n
MONOTONIC_TOL = 1e-3


class OutputOptions:
    """Що робити з результатами запуску: зберігати, показувати, куди класти."""

    def __init__(self, save_results=True, show_plots=False, results_dir="results",
                 time_step=0.5, config_snapshot=None, print_coefficients=True):
        self.save_results = save_results  # зберігати звіт і графіки у папку запуску
        self.show_plots = show_plots  # відкривати вікна з графіками
        self.print_coefficients = print_coefficients  # друкувати таблиці коефіцієнтів у терміналі
        self.results_dir = results_dir  # коренева папка результатів
        self.time_step = time_step  # крок часу кадрів кінемограми, с
        self.config_snapshot = config_snapshot  # повна конфігурація (словник) для config.json; None — не зберігати


# ---------------------------------------------------------------------------
# Допоміжні функції
# ---------------------------------------------------------------------------
def open_run_dir(output, tag):
    """Створює папку запуску й кладе в неї config.json. Повертає шлях, або None, якщо збереження вимкнене."""
    if not output.save_results:
        return None
    run_dir = create_run_dir(tag, output.results_dir)
    if output.config_snapshot is not None:
        text = json.dumps(output.config_snapshot, indent=2, ensure_ascii=False) + "\n"
        write_text_file(os.path.join(run_dir, "config.json"), text)
    return run_dir


def write_text_file(path, text):
    with open(path, "w", encoding="utf-8") as file:
        file.write(text)


def numbered_sections(sections, first_number=2):
    """Нумерує розділи звіту: список пар (заголовок, текст) -> список '2. ЗАГОЛОВОК\\n\\nтекст'."""
    result = []
    number = first_number
    for title, body in sections:
        result.append(str(number) + ". " + title + "\n\n" + body)
        number += 1
    return result


def save_report(run_dir, filename, header, sections):
    """Записує звіт: заголовок із вхідними параметрами і нумеровані розділи."""
    text = "\n\n".join([header] + numbered_sections(sections)) + "\n"
    write_text_file(os.path.join(run_dir, filename), text)


def diagnose(setup, result):
    """Діагностика результату: крайні кути, пікові швидкості й моменти."""
    return compute_diagnostics(setup.manipulator, setup.get_phases(), result, setup.get_g(), setup.num_points)


def warn_about_limits(setup, label, diagnostics):
    """Друкує попередження, якщо обмеження на рух порушені."""
    for message in format_limit_violations(setup.limits, diagnostics):
        print("Увага (" + label + "): " + message)


def print_summary(title, table, drives_table):
    print("\n" + title + "\n\n" + table)
    if drives_table != "":
        print("\nОПТИМАЛЬНІ ПАРАМЕТРИ ПАСИВНИХ ПРИВОДІВ\n\n" + drives_table)


def print_section(title, body):
    """Друкує розділ: порожній рядок, заголовок, порожній рядок, текст."""
    print("\n" + title + "\n\n" + body)


def print_run_dir(run_dir):
    if run_dir is not None:
        print("\nРезультати збережено у: " + run_dir)


# ---------------------------------------------------------------------------
# Сценарій single: до і після оптимізації
# ---------------------------------------------------------------------------
def run_single(setup, n_harmonics, output=None, options=None):
    """Одиночний запуск для будь-якої фази чи циклу: порівняння ДО (кубічний поліном) і ПІСЛЯ оптимізації.

    Повертає (результат до, результат після).
    """
    if output is None:
        output = OutputOptions()
    phases = setup.get_phases()

    res_before = build_baseline_result(setup)
    res_after = optimize_operation(setup, n_harmonics, options=options)

    diag_before = diagnose(setup, res_before)
    diag_after = diagnose(setup, res_after)
    warn_about_limits(setup, "після оптимізації", diag_after)

    has_optimization = n_harmonics > 0 or setup.has_drives()
    if has_optimization:
        columns = [("До оптимізації (поліном)", res_before, diag_before),
                   ("Після оптимізації", res_after, diag_after)]
    else:
        columns = [("Базовий поліном (n = 0)", res_before, diag_before)]

    summary_title = "РЕЗУЛЬТАТИ ПОРІВНЯННЯ (ДО / ПІСЛЯ)"
    summary_table = format_comparison_table(columns, setup.mode)
    drives_table = format_drives_table(res_after, setup)
    print_summary(summary_title, summary_table, drives_table)

    coefficients_title = "КОЕФІЦІЄНТИ ЗАКОНУ РУХУ (ПІСЛЯ ОПТИМІЗАЦІЇ)"
    coefficients_table = format_coefficients_tables(phases, res_after.harmonics, setup.mode)
    if output.print_coefficients:
        print_section(coefficients_title, coefficients_table)

    # Звіт у файл
    run_dir = open_run_dir(output, setup.angle_label + "_n" + str(n_harmonics) + "_" + setup.mode
                           + "_" + setup.drives_tag())
    if run_dir is not None:
        sections = [(summary_title, summary_table)]
        if drives_table != "":
            sections.append(("ОПТИМАЛЬНІ ПАРАМЕТРИ ПАСИВНИХ ПРИВОДІВ", drives_table))
        sections.append((coefficients_title, coefficients_table))
        header = format_experiment_header(setup, n_harmonics=n_harmonics, options=options)
        save_report(run_dir, "report.txt", header, sections)

    # Графіки
    sink = FigureSink(run_dir, output.show_plots)
    if sink.enabled():
        make_single_plots(sink, setup, n_harmonics, res_before, res_after, has_optimization, output.time_step)
        sink.finish()

    print_run_dir(run_dir)
    return res_before, res_after


def make_single_plots(sink, setup, n_harmonics, res_before, res_after, has_optimization, time_step):
    """Будує графіки для сценарію single і передає їх у sink."""
    phases = setup.get_phases()
    label = setup.angle_label + ", " + setup.mode + ", n=" + str(n_harmonics)

    fig, _ = plot_angles_and_velocities(phases, res_before.harmonics, setup.num_points,
                                        "Кути та швидкості — до оптимізації (" + label + ")")
    sink.add(fig, "angles_velocities_before.png")

    if has_optimization:
        fig, _ = plot_angles_and_velocities(phases, res_after.harmonics, setup.num_points,
                                            "Кути та швидкості — після оптимізації (" + label + ")")
        sink.add(fig, "angles_velocities_after.png")

    if has_optimization:
        torque_series = {
            "До оптимізації (" + format(res_before.optimal_energy, ".2f") + " Дж)": res_before,
            "Після оптимізації (" + format(res_after.optimal_energy, ".2f") + " Дж)": res_after,
        }
    else:
        torque_series = {"Активний момент": res_before}
    fig, _ = plot_control_torques(setup.manipulator, phases, torque_series, setup.get_g(),
                                  setup.num_points, "Активні моменти u₁, u₂ (" + label + ")")
    sink.add(fig, "control_torques_comparison.png")

    phase_labels = get_phase_labels(setup.mode)
    for i in range(len(phases)):
        slug, _, phase_title = phase_labels[i]
        fig, _ = plot_kinemogram_comparison(setup.manipulator, phases[i], res_after.harmonics[i],
                                            time_step, phase_title)
        sink.add(fig, "kinemogram_" + slug + ".png")


# ---------------------------------------------------------------------------
# Сценарій comparison: до / лише активні / активні + пасивні
# ---------------------------------------------------------------------------
def run_comparison(setup, n_harmonics, output=None, options=None):
    """Порівнює три варіанти: До оптимізації (поліном), Лише активні, Активні + пасивні.

    Повертає (результат до, лише активні, активні + пасивні).
    """
    if not setup.has_drives():
        raise ValueError("Для run_comparison увімкніть хоча б один пасивний привід "
                         "(або використайте run_single для режиму лише з активними приводами).")
    if output is None:
        output = OutputOptions()
    phases = setup.get_phases()

    res_before = build_baseline_result(setup)
    res_active = optimize_operation(setup.without_drives(), n_harmonics, options=options)
    res_passive = optimize_operation(setup, n_harmonics, options=options)

    diag_before = diagnose(setup, res_before)
    diag_active = diagnose(setup, res_active)
    diag_passive = diagnose(setup, res_passive)
    warn_about_limits(setup, "лише активні", diag_active)
    warn_about_limits(setup, "активні + пасивні", diag_passive)

    summary_title = "ЗВЕДЕНА ТАБЛИЦЯ ПОРІВНЯННЯ"
    summary_table = format_comparison_table(
        [("До опт. (поліном)", res_before, diag_before),
         ("Лише активні", res_active, diag_active),
         ("Активні + пасивні", res_passive, diag_passive)],
        setup.mode)
    drives_table = format_drives_table(res_passive, setup)
    print_summary(summary_title, summary_table, drives_table)

    active_title = "КОЕФІЦІЄНТИ — ЛИШЕ АКТИВНІ ПРИВОДИ"
    active_table = format_coefficients_tables(phases, res_active.harmonics, setup.mode)
    passive_title = "КОЕФІЦІЄНТИ — АКТИВНІ + ПАСИВНІ ПРИВОДИ"
    passive_table = format_coefficients_tables(phases, res_passive.harmonics, setup.mode)
    if output.print_coefficients:
        print_section(active_title, active_table)
        print_section(passive_title, passive_table)

    # Звіт у файл
    run_dir = open_run_dir(output, setup.angle_label + "_n" + str(n_harmonics) + "_" + setup.mode
                           + "_compare_" + setup.drives_tag())
    if run_dir is not None:
        sections = [
            (summary_title, summary_table),
            ("ОПТИМАЛЬНІ ПАРАМЕТРИ ПАСИВНИХ ПРИВОДІВ", drives_table),
            (active_title, active_table),
            (passive_title, passive_table),
        ]
        header = format_experiment_header(setup, n_harmonics=n_harmonics, options=options)
        save_report(run_dir, "report.txt", header, sections)

    # Графіки
    sink = FigureSink(run_dir, output.show_plots)
    if sink.enabled():
        make_comparison_plots(sink, setup, n_harmonics, res_before, res_active, res_passive, output.time_step)
        sink.finish()

    print_run_dir(run_dir)
    return res_before, res_active, res_passive


def make_comparison_plots(sink, setup, n_harmonics, res_before, res_active, res_passive, time_step):
    """Будує графіки для сценарію comparison і передає їх у sink."""
    phases = setup.get_phases()
    label = setup.angle_label + ", n=" + str(n_harmonics)

    # Кути й швидкості для кожного з трьох варіантів
    for result, tag, caption in ((res_before, "before", "до оптимізації"),
                                 (res_active, "active", "лише активні"),
                                 (res_passive, "passive", "активні + пасивні")):
        fig, _ = plot_angles_and_velocities(phases, result.harmonics, setup.num_points,
                                            label + ": кути та швидкості (" + caption + ")")
        sink.add(fig, "angles_velocities_" + tag + ".png")

    # Порівняння моментів
    torque_series = {
        "До оптимізації (" + format(res_before.optimal_energy, ".2f") + " Дж)": res_before,
        "Лише активні (" + format(res_active.optimal_energy, ".2f") + " Дж)": res_active,
        "Активні + пасивні (" + format(res_passive.optimal_energy, ".2f") + " Дж)": res_passive,
    }
    fig, _ = plot_control_torques(setup.manipulator, phases, torque_series, setup.get_g(),
                                  setup.num_points, label + ": порівняння активних моментів")
    sink.add(fig, "control_torques_comparison.png")

    # Кінемограми: для кожної фази окремо для варіантів "лише активні" і "активні + пасивні"
    phase_labels = get_phase_labels(setup.mode)
    for i in range(len(phases)):
        slug, _, phase_title = phase_labels[i]
        for harmonics, tag, caption in ((res_active.harmonics[i], "active", "лише активні"),
                                        (res_passive.harmonics[i], "passive", "активні + пасивні")):
            title = (setup.angle_label + ", " + phase_title + " —  " + caption
                     + " (n=" + str(n_harmonics) + ")")
            fig, _ = plot_kinemogram_comparison(setup.manipulator, phases[i], harmonics, time_step, title)
            sink.add(fig, "kinemogram_" + slug + "_" + tag + ".png")


# ---------------------------------------------------------------------------
# Сценарій table: перебір кількості гармонік
# ---------------------------------------------------------------------------
def check_monotonic(label, n, previous, current):
    """Попереджає, якщо енергія зросла відносно меншого n.

    Кожен розв'язок стартує з попереднього, тож зростання E(n) — ознака того, що
    оптимізатор не збігся.
    """
    if previous is not None and current.optimal_energy > previous.optimal_energy * (1.0 + MONOTONIC_TOL):
        print("Увага (" + label + "): E(n=" + str(n) + ") = " + format(current.optimal_energy, ".2f")
              + " Дж більша за E для меншого n (" + format(previous.optimal_energy, ".2f")
              + " Дж) — оптимізатор, імовірно, не збігся.")


def run_harmonics_table(setup, n_values, output=None, options=None):
    """Перебирає значення n з n_values, друкує і зберігає зведену таблицю.

    Значення n обробляються за зростанням, і кожен розв'язок стартує з попереднього
    (гармоніки доповнюються нулями) — тож E(n) не може зростати з n.
    Повертає словник {n: (результат лише активні, результат активні + пасивні або None)}.
    """
    if output is None:
        output = OutputOptions()
    sorted_n = sorted(set(n_values))
    use_passive = setup.has_drives()
    active_setup = setup.without_drives()

    rows = []
    results_by_n = {}
    previous_active = None
    previous_passive = None

    for n in sorted_n:
        res_active = optimize_operation(active_setup, n, initial_guess=previous_active, options=options)
        check_monotonic("лише активні", n, previous_active, res_active)
        row = [str(n), format(res_active.initial_energy, ".2f"), format(res_active.optimal_energy, ".2f"),
               format_saving(res_active.optimal_energy, res_active.initial_energy)]

        res_passive = None
        if use_passive:
            res_passive = optimize_operation(setup, n, initial_guess=previous_passive, options=options)
            check_monotonic("активні + пасивні", n, previous_passive, res_passive)
            row.append(format(res_passive.optimal_energy, ".2f"))
            row.append(format_saving(res_passive.optimal_energy, res_passive.initial_energy))

        rows.append(row)
        results_by_n[n] = (res_active, res_passive)
        previous_active = res_active
        previous_passive = res_passive

    headers = ["n", "E_0, Дж", "E_акт, Дж", "Екон. акт"]
    if use_passive:
        headers += ["E_пас, Дж", "Екон. пас"]

    drives_info = "d1=" + ("1" if setup.drive_1 is not None else "0") + ", d2=" + ("1" if setup.drive_2 is not None else "0")
    table_title = ("ЗВЕДЕНА ТАБЛИЦЯ ПО ГАРМОНІКАХ (" + setup.angle_label + " | mode=" + setup.mode
                   + " | " + drives_info + ")")
    table_body = format_table(headers, rows, ["r"] * len(headers))
    print("\n" + table_title + "\n\n" + table_body)

    run_dir = open_run_dir(output, setup.angle_label + "_" + setup.mode + "_" + setup.drives_tag() + "_table")
    if run_dir is not None:
        header = format_experiment_header(setup, n_values=sorted_n, options=options)
        save_report(run_dir, "table.txt", header, [(table_title, table_body)])
        print("\nТаблицю збережено у: " + run_dir)

    return results_by_n

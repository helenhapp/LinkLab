"""Точка входу: запускає моделювання з JSON-конфігурації та/або прапорців командного рядка.

Пріоритет налаштувань: значення за замовчуванням -> JSON-файл -> прапорці командного рядка.
Довідка про всі прапорці: python run_experiment.py --help
"""

import argparse
import sys

import matplotlib

from config import (DEFAULT_CONFIG, VALID_MODES, VALID_SCENARIOS, build_options, build_setup,
                    format_available_presets, load_config)
from experiments import OutputOptions, run_comparison, run_harmonics_table, run_single

D = DEFAULT_CONFIG  # скорочення: з нього в довідку беруться значення за замовчуванням


def build_parser():
    """Описує прапорці командного рядка (згруповані за призначенням)."""
    parser = argparse.ArgumentParser(
        description="Параметрична оптимізація руху дволанкового маніпулятора.",
        epilog=("Приклади:\n"
                "  python run_experiment.py --scenario single --mode phase1 --n 3\n"
                "  python run_experiment.py --scenario comparison --mode cycle --n 3\n"
                "  python run_experiment.py --scenario table --angles Set_2 --n-values 1 2 3 4\n"
                "  python run_experiment.py --scenario comparison --n 3 --restarts 5 --seed 1\n"
                "  python run_experiment.py configs/set1_compare_n5.json --n 3 --show\n"
                "\nПараметр, не заданий у терміналі, береться з JSON-файлу, "
                "а якщо його там немає — зі значень за замовчуванням."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("config", nargs="?", default=None,
                        help="Шлях до JSON-файлу сценарію (необов'язково). Прапорці мають вищий пріоритет за JSON.")

    group = parser.add_argument_group("сценарій і об'єкт")
    group.add_argument("--scenario", choices=VALID_SCENARIOS,
                       help="single | comparison | table (за замовч.: " + D["scenario"] + ").")
    group.add_argument("--mode", choices=VALID_MODES,
                       help="Фази руху: phase1 | phase2 | cycle (за замовч.: " + D["mode"] + ").")
    group.add_argument("--angles", dest="angle_set", metavar="ПРЕСЕТ",
                       help="Набір крайових кутів з cases.py (за замовч.: " + D["angle_set"] + ").")
    group.add_argument("--manipulator", metavar="ПРЕСЕТ",
                       help="Маніпулятор з cases.py (за замовч.: " + D["manipulator"] + ").")

    group = parser.add_argument_group("умови операції")
    group.add_argument("--T1", dest="T_1", type=float, metavar="С",
                       help="Тривалість фази 1 (за замовч.: " + str(D["T_1"]) + ").")
    group.add_argument("--T2", dest="T_2", type=float, metavar="С",
                       help="Тривалість фази 2 (за замовч.: " + str(D["T_2"]) + ").")
    group.add_argument("--mass", dest="payload_mass", type=float, metavar="КГ",
                       help="Маса вантажу m (за замовч.: " + str(D["payload_mass"]) + ").")
    group.add_argument("--g", type=float, metavar="М/С²",
                       help="Прискорення вільного падіння (за замовч.: " + str(D["g"]) + ").")

    group = parser.add_argument_group("оптимізація")
    group.add_argument("--n", dest="n_harmonics", type=int, metavar="N",
                       help="Кількість гармонік n для single і comparison (за замовч.: " + str(D["n_harmonics"]) + ").")
    group.add_argument("--n-values", nargs="+", type=int, metavar="N",
                       help="Значення n для сценарію table, напр.: --n-values 1 2 3 4 5.")
    group.add_argument("--d1", dest="use_drive_1", action="store_true", default=None,
                       help="Увімкнути пасивний привід 1. За замовч.: вимкнений для single, увімкнений для comparison і table.")
    group.add_argument("--no-d1", dest="use_drive_1", action="store_false", default=None,
                       help="Вимкнути пасивний привід 1.")
    group.add_argument("--d2", dest="use_drive_2", action="store_true", default=None,
                       help="Увімкнути пасивний привід 2 (за замовч. — як для --d1).")
    group.add_argument("--no-d2", dest="use_drive_2", action="store_false", default=None,
                       help="Вимкнути пасивний привід 2.")
    group.add_argument("--drive-preset", "--drives", dest="drive_setup", metavar="ПРЕСЕТ",
                       help="Стартові значення й межі приводів з cases.py (за замовч.: " + D["drive_setup"] + ").")
    group.add_argument("--points", dest="num_points", type=int, metavar="N",
                       help="Точок сітки інтегрування, >= 2 (за замовч.: " + str(D["num_points"]) + ").")

    group = parser.add_argument_group("випадкові старти (проти локальних мінімумів)")
    group.add_argument("--restarts", type=int, metavar="K",
                       help="Додаткові випадкові старти; 0 — лише детермінований старт (за замовч.: " + str(D["restarts"]) + ").")
    group.add_argument("--seed", type=int, metavar="S",
                       help="Зерно випадкових стартів для відтворюваності (за замовч.: щоразу нове).")
    group.add_argument("--start-scale", type=float, metavar="σ",
                       help="σ випадкових гармонік, рад (за замовч.: " + str(D["start_scale"]) + ").")

    group = parser.add_argument_group("результати")
    group.add_argument("--save", dest="save_results", action="store_true", default=None,
                       help="Зберігати звіт і графіки (за замовч.: так).")
    group.add_argument("--no-save", dest="save_results", action="store_false", default=None,
                       help="Не зберігати файли.")
    group.add_argument("--show", dest="show_plots", action="store_true", default=None,
                       help="Відкривати вікна з графіками (за замовч.: ні).")
    group.add_argument("--no-show", dest="show_plots", action="store_false", default=None,
                       help="Не відкривати вікна з графіками.")
    group.add_argument("--coeffs", dest="print_coefficients", action="store_true", default=None,
                       help="Друкувати в терміналі таблиці коефіцієнтів (за замовч.: так). У report.txt вони є завжди.")
    group.add_argument("--no-coeffs", dest="print_coefficients", action="store_false", default=None,
                       help="Не друкувати в терміналі таблиці коефіцієнтів (лише single і comparison).")
    group.add_argument("--results-dir", metavar="ПАПКА",
                       help="Коренева папка результатів (за замовч.: " + D["results_dir"] + ").")
    group.add_argument("--step", dest="time_step", type=float, metavar="С",
                       help="Крок часу кадрів кінемограми (за замовч.: " + str(D["time_step"]) + ").")

    group = parser.add_argument_group("службові")
    group.add_argument("--list-presets", action="store_true",
                       help="Показати доступні пресети з cases.py і завершити роботу.")
    group.add_argument("-v", "--verbose", action="store_true",
                       help="Докладний вивід ітерацій оптимізатора.")
    return parser


def collect_cli_overrides(args):
    """Збирає в словник лише ті параметри конфігурації, які явно задані в терміналі."""
    not_config = ["config", "list_presets", "verbose"]  # службові прапорці — не параметри конфігурації
    overrides = {}
    for key, value in vars(args).items():
        if key not in not_config and value is not None:
            overrides[key] = value
    return overrides


def main():
    args = build_parser().parse_args()

    if args.list_presets:
        print(format_available_presets())
        return

    # Збираємо конфігурацію й об'єкти; будь-яка помилка вводу — одним рядком, без трасування
    try:
        cfg = load_config(args.config, collect_cli_overrides(args))
        setup = build_setup(cfg)
        options = build_options(cfg, args.verbose)
    except (OSError, ValueError, TypeError) as error:
        print("Помилка: " + str(error), file=sys.stderr)
        sys.exit(2)

    # Без --show графіки лише зберігаються у файли: бекенд "Agg" не відкриває вікон
    if not cfg["show_plots"]:
        matplotlib.use("Agg")

    output = OutputOptions(
        save_results=cfg["save_results"],
        show_plots=cfg["show_plots"],
        print_coefficients=cfg["print_coefficients"],
        results_dir=cfg["results_dir"],
        time_step=cfg["time_step"],
        config_snapshot=cfg,
    )

    if cfg["scenario"] == "single":
        run_single(setup, cfg["n_harmonics"], output, options)
    elif cfg["scenario"] == "comparison":
        run_comparison(setup, cfg["n_harmonics"], output, options)
    else:
        run_harmonics_table(setup, cfg["n_values"], output, options)


if __name__ == "__main__":
    main()

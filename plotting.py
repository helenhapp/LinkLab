"""Побудова графіків: кути й швидкості, активні моменти u₁, u₂ та кінемограми руху."""

import matplotlib.pyplot as plt
import numpy as np

from dynamics import compute_phase_dynamics
from kinematics import compute_link_positions, compute_phase_kinematics
from models import zero_harmonics


# ---------------------------------------------------------------------------
# Збір даних з кількох фаз в один ряд за часом
# ---------------------------------------------------------------------------
def get_split_times(phases):
    """Моменти переходу між фазами (для вертикальних ліній на графіках)."""
    split_times = []
    t_offset = 0.0
    for i in range(len(phases) - 1):
        t_offset += phases[i].duration
        split_times.append(t_offset)
    return split_times


def collect_kinematics(phases, harmonics_list, num_points=200):
    """Склеює час, кути та кутові швидкості для 1 або 2 фаз поспіль (час наскрізний)."""
    t_all, a1_all, da1_all, a2_all, da2_all = [], [], [], [], []
    t_offset = 0.0

    for i in range(len(phases)):
        t_local = np.linspace(0.0, phases[i].duration, num_points)
        kin = compute_phase_kinematics(t_local, phases[i], harmonics_list[i])
        t_all.append(t_local + t_offset)
        a1_all.append(kin.alpha_1)
        da1_all.append(kin.d_alpha_1)
        a2_all.append(kin.alpha_2)
        da2_all.append(kin.d_alpha_2)
        t_offset += phases[i].duration

    return (np.concatenate(t_all), np.concatenate(a1_all), np.concatenate(da1_all),
            np.concatenate(a2_all), np.concatenate(da2_all), get_split_times(phases))


def collect_torques(manipulator, phases, result, g=9.81, num_points=200):
    """Склеює час і активні моменти u₁(t), u₂(t) для 1 або 2 фаз поспіль."""
    t_all, u1_all, u2_all = [], [], []
    t_offset = 0.0

    for i in range(len(phases)):
        t_local = np.linspace(0.0, phases[i].duration, num_points)
        dyn = compute_phase_dynamics(t_local, manipulator, phases[i], result.harmonics[i],
                                     result.drive_1, result.drive_2, g)
        t_all.append(t_local + t_offset)
        u1_all.append(dyn.u_1)
        u2_all.append(dyn.u_2)
        t_offset += phases[i].duration

    return np.concatenate(t_all), np.concatenate(u1_all), np.concatenate(u2_all), get_split_times(phases)


def decorate_axes(axes, split_times):
    """Спільне оформлення осей: лінії переходу між фазами, нульова лінія, сітка."""
    for ax in axes:
        for t_split in split_times:
            ax.axvline(t_split, color="gray", linestyle=":", linewidth=1.2, alpha=0.8)
        ax.axhline(0.0, color="black", linewidth=0.6, alpha=0.4)
        ax.grid(True, linestyle=":", alpha=0.6)


# ---------------------------------------------------------------------------
# Графіки
# ---------------------------------------------------------------------------
def plot_angles_and_velocities(phases, harmonics_list, num_points=200,
                               title="Зміна кутів та кутових швидкостей ланок"):
    """Два графіки (ланка 1 і ланка 2): суцільна лінія — кут αᵢ(t), пунктир — швидкість α̇ᵢ(t)."""
    t, a1, da1, a2, da2, split_times = collect_kinematics(phases, harmonics_list, num_points)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle(title, fontsize=12)

    ax1.plot(t, a1, color="tab:blue", linestyle="-", linewidth=2.0, label="α₁(t), рад")
    ax1.plot(t, da1, color="tab:orange", linestyle="--", linewidth=1.8, label="α̇₁(t), рад/с")
    ax1.set_title("Ланка 1")
    ax1.set_xlabel("t, с")
    ax1.set_ylabel("α₁ (рад), α̇₁ (рад/с)")

    ax2.plot(t, a2, color="tab:blue", linestyle="-", linewidth=2.0, label="α₂(t), рад")
    ax2.plot(t, da2, color="tab:orange", linestyle="--", linewidth=1.8, label="α̇₂(t), рад/с")
    ax2.set_title("Ланка 2")
    ax2.set_xlabel("t, с")
    ax2.set_ylabel("α₂ (рад), α̇₂ (рад/с)")

    decorate_axes([ax1, ax2], split_times)
    ax1.legend(loc="best")
    ax2.legend(loc="best")

    fig.tight_layout()
    return fig, (ax1, ax2)


def plot_control_torques(manipulator, phases, results, g=9.81, num_points=200,
                         title="Керуючі моменти активних приводів"):
    """Два графіки моментів u₁(t) і u₂(t).

    results — словник {"підпис": ExperimentResult}; кожен результат малюється своєю лінією,
    тож можна порівняти, наприклад, рух до оптимізації і після неї.
    """
    styles = [("tab:blue", "-"), ("tab:red", "--"), ("tab:green", "-."), ("tab:purple", ":")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle(title, fontsize=12)

    split_times = []
    index = 0
    for label, result in results.items():
        color, linestyle = styles[index % len(styles)]
        t, u1, u2, split_times = collect_torques(manipulator, phases, result, g, num_points)
        ax1.plot(t, u1, color=color, linestyle=linestyle, linewidth=1.9, label=label)
        ax2.plot(t, u2, color=color, linestyle=linestyle, linewidth=1.9, label=label)
        index += 1

    ax1.set_title("Ланка 1: момент u₁(t)")
    ax1.set_xlabel("t, с")
    ax1.set_ylabel("u₁, Н·м")
    ax2.set_title("Ланка 2: момент u₂(t)")
    ax2.set_xlabel("t, с")
    ax2.set_ylabel("u₂, Н·м")

    decorate_axes([ax1, ax2], split_times)
    if len(results) > 1:  # легенда потрібна лише коли ліній кілька
        ax1.legend(loc="best")
        ax2.legend(loc="best")

    fig.tight_layout()
    return fig, (ax1, ax2)


def place_time_label(ax, x_b, y_b, text, color, edge_color, offset, bold=False, zorder=5):
    """Підпис моменту часу біля захоплювача B, трохи зсунутий назовні від початку координат."""
    dist = np.hypot(x_b, y_b)
    if dist > 1e-6:
        dx = (x_b / dist) * offset
        dy = (y_b / dist) * offset
    else:
        dx, dy = 0.0, -offset

    if bold:
        font_size, font_weight, line_width = 8.5, "bold", 0.9
    else:
        font_size, font_weight, line_width = 7.5, "normal", 0.7

    ax.text(x_b + dx, y_b + dy, text, fontsize=font_size, fontweight=font_weight, color=color,
            ha="center", va="center", zorder=zorder,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=edge_color,
                      linewidth=line_width, alpha=0.9))


def plot_kinemogram(manipulator, phase, harmonics, time_step=0.5, title="", ax=None):
    """Кінемограма руху маніпулятора на одній фазі: положення ланок через кожні time_step секунд."""
    if time_step <= 0:
        raise ValueError("Крок часу time_step має бути додатним.")

    if ax is None:
        fig, ax = plt.subplots(figsize=(7.5, 6.2))
    else:
        fig = ax.figure

    # 1. Плавна траєкторія захоплювача B
    t_dense = np.linspace(0.0, phase.duration, 300)
    kin_dense = compute_phase_kinematics(t_dense, phase, harmonics)
    xs_dense, ys_dense = compute_link_positions(kin_dense.alpha_1, kin_dense.alpha_2, manipulator)
    ax.plot(xs_dense[2], ys_dense[2], linestyle=":", color="gray", linewidth=1.3,
            label="Траєкторія захоплювача B", zorder=1)

    # 2. Моменти часу кадрів: початок, проміжні з кроком time_step, кінець
    t_middle = np.arange(time_step, phase.duration - 1e-9, time_step)
    t_frames = np.concatenate([[0.0], t_middle, [phase.duration]])
    kin_frames = compute_phase_kinematics(t_frames, phase, harmonics)
    xs, ys = compute_link_positions(kin_frames.alpha_1, kin_frames.alpha_2, manipulator)

    reach = manipulator.link_1_length + manipulator.link_2_length
    label_offset = 0.085 * reach

    # 3. Проміжні положення (тонкий темно-сірий пунктир)
    for j in range(1, len(t_frames) - 1):
        legend_label = None
        if j == 1:
            legend_label = "Проміжні положення (крок " + format(time_step, "g") + " с)"
        ax.plot(xs[:, j], ys[:, j], linestyle="--", color="#444444", linewidth=0.9,
                marker="o", markersize=3.2, label=legend_label, zorder=2)
        place_time_label(ax, xs[2, j], ys[2, j], format(t_frames[j], ".1f") + " с",
                         "#444444", "gray", label_offset, zorder=4)

    # 4. Початкове положення (товстий чорний пунктир)
    ax.plot(xs[:, 0], ys[:, 0], linestyle="--", color="black", linewidth=2.2, marker="o",
            markersize=5.0, label="Початкове положення (t = " + format(t_frames[0], ".1f") + " с)", zorder=3)
    place_time_label(ax, xs[2, 0], ys[2, 0], format(t_frames[0], ".1f") + " с",
                     "black", "black", label_offset, bold=True, zorder=6)

    # 5. Кінцеве положення (товста синя лінія)
    ax.plot(xs[:, -1], ys[:, -1], linestyle="-", color="tab:blue", linewidth=2.8, marker="o",
            markersize=5.2, label="Кінцеве положення (t = " + format(t_frames[-1], ".1f") + " с)", zorder=4)
    place_time_label(ax, xs[2, -1], ys[2, -1], format(t_frames[-1], ".1f") + " с",
                     "tab:blue", "tab:blue", label_offset, bold=True, zorder=6)

    # 6. Опорний шарнір O₁
    ax.plot(0.0, 0.0, marker="s", color="black", markersize=8.0, zorder=7)
    ax.text(0.04 * reach, 0.04 * reach, "O₁", fontsize=10, fontweight="bold", zorder=7)

    # Межі осей і рівний масштаб
    pad = 0.22 * reach
    all_x = np.concatenate([xs_dense.ravel(), [0.0]])
    all_y = np.concatenate([ys_dense.ravel(), [0.0]])
    ax.set_xlim(min(all_x.min() - pad, -reach - 0.15), max(all_x.max() + pad, reach + 0.15))
    ax.set_ylim(all_y.min() - pad, max(all_y.max() + pad, 0.55 * reach))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x, м")
    ax.set_ylabel("y, м")
    if title != "":
        ax.set_title(title, fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.9)

    return fig, ax


def plot_kinemogram_comparison(manipulator, phase, opt_harmonics, time_step=0.5,
                               phase_title="Фаза 1 (з вантажем)"):
    """Дві кінемограми поруч: до оптимізації (чисто кубічний поліном) і після неї."""
    fig, (ax_before, ax_after) = plt.subplots(1, 2, figsize=(13.5, 6.0))

    plot_kinemogram(manipulator, phase, zero_harmonics(0), time_step,
                    "Кінемограма: " + phase_title + "\nДо оптимізації", ax_before)
    plot_kinemogram(manipulator, phase, opt_harmonics, time_step,
                    "Кінемограма: " + phase_title + "\nПісля оптимізації", ax_after)

    fig.tight_layout(pad=2.0)
    return fig, (ax_before, ax_after)

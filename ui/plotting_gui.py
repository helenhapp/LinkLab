"""Побудова графіків Matplotlib та кінограм у стилі CLI-версії (вертикальне компонування)."""

from dataclasses import dataclass
from typing import Optional

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.artist import Artist
from matplotlib.ticker import FuncFormatter
import numpy as np

from dynamics import ReducedCoefficients, active_torques, drive_torques
from kinematics import compute_link_kinematics
from models import ExperimentResult, ExperimentSetup, ManipulatorParams, PhaseHarmonics, PhaseSpec
from ui.tokens import TEAL
from ui.worker import (
    AngleSeriesRunPayload,
    MethodsComparePayload,
    OptimizationRunPayload,
    SeriesNRunPayload,
)
from ui.angle_units import ANGLE_DEG, ANGLE_RAD, angle_symbol, normalize_angle_unit, velocity_symbol

# Палітра графіків LinkLab
COLOR_ANGLE = "#1F77B4"
COLOR_VELOCITY = "#C96A1B"            # α̇_i(t) (спокійний теплий бурштин)
COLOR_ANGLE_MUTED = "#5A948D"         # α_i(t) для варіанту "до оптимізації"
COLOR_VELOCITY_MUTED = "#C28B5B"      # α̇_i(t) для варіанту "до оптимізації"
COLOR_TORQUE_AFTER = "#0F4C81"        # u_i(t) після оптимізації (глибокий спокійний синій)
COLOR_TORQUE_BEFORE = "#64748B"       # u_i(t) до оптимізації (графітово-сірий пунктир)
COLOR_NO_DRIVES = "#B84A62"           # u_i(t) без пасивних приводів (приглушений ягідно-бордовий)
COLOR_PRIMARY = "#1F77B4"             # кінцеве положення кінограми (синій, як у CLI)
COLOR_LIMIT = "#DC2626"               # межі обмежень


@dataclass
class TrajectorySeries:
    """Склеєні часові ряди траєкторії по всіх активних фазах (кути в рад, швидкості в рад/с)."""

    t: np.ndarray
    alpha_1: np.ndarray
    alpha_2: np.ndarray
    d_alpha_1: np.ndarray
    d_alpha_2: np.ndarray
    u_1: np.ndarray
    u_2: np.ndarray
    t_split: Optional[float]


def _sample_trajectory(
    setup: ExperimentSetup,
    result: ExperimentResult,
    use_drives: bool = True,
    points_per_phase: int = 260,
) -> TrajectorySeries:
    phases = setup.get_phases()
    g = setup.get_g()
    d1 = result.drive_1 if use_drives else None
    d2 = result.drive_2 if use_drives else None

    c1, th1, k1 = (d1.c, d1.theta, d1.k) if d1 is not None else (0.0, 0.0, 0.0)
    c2, th2, k2 = (d2.c, d2.theta, d2.k) if d2 is not None else (0.0, 0.0, 0.0)

    t_parts: list[np.ndarray] = []
    a1_parts: list[np.ndarray] = []
    a2_parts: list[np.ndarray] = []
    da1_parts: list[np.ndarray] = []
    da2_parts: list[np.ndarray] = []
    u1_parts: list[np.ndarray] = []
    u2_parts: list[np.ndarray] = []

    offset = 0.0
    t_split: Optional[float] = None

    for idx, (phase, harm) in enumerate(zip(phases, result.harmonics)):
        t_local = np.linspace(0.0, phase.duration, points_per_phase)
        ang = phase.angles
        al1, dal1, ddal1 = compute_link_kinematics(
            t_local, ang.alpha_1_start, ang.alpha_1_end, phase.duration, harm.a_1, harm.b_1
        )
        al2, dal2, ddal2 = compute_link_kinematics(
            t_local, ang.alpha_2_start, ang.alpha_2_end, phase.duration, harm.a_2, harm.b_2
        )
        coef = ReducedCoefficients(setup.manipulator, phase.payload_mass, g)
        p_1, p_2 = drive_torques(al1, dal1, al2, dal2, c1, th1, k1, c2, th2, k2)
        u_1, u_2 = active_torques(coef, al1, dal1, ddal1, al2, dal2, ddal2, p_1, p_2)

        t_global = t_local + offset
        if idx > 0:
            t_split = offset
            # nan = np.array([np.nan])
            # t_parts.append(np.array([offset]))
            # a1_parts.append(np.array([al1[0]]))
            # a2_parts.append(np.array([al2[0]]))
            # da1_parts.append(np.array([dal1[0]]))
            # da2_parts.append(np.array([dal2[0]]))
            # u1_parts.append(nan)
            # u2_parts.append(nan)

        t_parts.append(t_global)
        a1_parts.append(al1)
        a2_parts.append(al2)
        da1_parts.append(dal1)
        da2_parts.append(dal2)
        u1_parts.append(u_1)
        u2_parts.append(u_2)
        offset += phase.duration

    return TrajectorySeries(
        t=np.concatenate(t_parts),
        alpha_1=np.concatenate(a1_parts),
        alpha_2=np.concatenate(a2_parts),
        d_alpha_1=np.concatenate(da1_parts),
        d_alpha_2=np.concatenate(da2_parts),
        u_1=np.concatenate(u1_parts),
        u_2=np.concatenate(u2_parts),
        t_split=t_split,
    )


def _style_cli_axis(ax: Axes, xlabel: str, ylabel: str, title: str = "") -> None:
    """Стиль осей як у консольній версії: чітка рамка, крапкова сітка, чисті підписи."""
    ax.set_facecolor("#FFFFFF")
    ax.grid(True, linestyle=":", linewidth=0.75, color="#CBD5E1", alpha=0.85)
    ax.set_xlabel(xlabel, fontsize=9.5, color="#1E1F24", labelpad=4)
    ax.set_ylabel(ylabel, fontsize=9.5, color="#1E1F24", labelpad=5)
    if title:
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#1E1F24", pad=6)
    ax.tick_params(labelsize=8.5, colors="#333640")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#4B5563")
        spine.set_linewidth(0.85)


def _draw_phase_divider(ax: Axes, t_split: Optional[float]) -> None:
    if t_split is None:
        return
    # Додаємо запас угорі, щоб плашка T₁ не перекривала криві
    ymin, ymax = ax.get_ylim()
    span = max(ymax - ymin, 1e-6)
    ax.set_ylim(ymin, ymax + 0.12 * span)

    ax.axvline(t_split, color="#64748B", linestyle="--", linewidth=1.1, alpha=0.85, zorder=2)
    ax.text(
        t_split,
        0.965,
        "$T_1$",
        transform=ax.get_xaxis_transform(),
        fontsize=8.5,
        fontweight="bold",
        color=TEAL["links"],
        va="top",
        ha="center",
        bbox=dict(
            boxstyle="round,pad=0.22",
            facecolor="#FFFFFF",
            edgecolor=TEAL["borders3"],
            linewidth=0.9,
            alpha=0.96,
        ),
        zorder=10,
    )


def _boundary_points(setup: ExperimentSetup, link_idx: int) -> tuple[list[float], list[float], list[float]]:
    """Повертає (t_pts, alpha_pts, d_alpha_pts) для крайових умов ланки (1 або 2)."""
    t_pts: list[float] = []
    a_pts: list[float] = []
    offset = 0.0
    for idx, phase in enumerate(setup.get_phases()):
        a_start = phase.angles.alpha_1_start if link_idx == 1 else phase.angles.alpha_2_start
        a_end = phase.angles.alpha_1_end if link_idx == 1 else phase.angles.alpha_2_end
        if idx == 0:
            t_pts.append(offset)
            a_pts.append(float(a_start))
        offset += phase.duration
        t_pts.append(offset)
        a_pts.append(float(a_end))
    return t_pts, a_pts, [0.0] * len(t_pts)


def _place_top_legend(ax_leg: Axes, axes_list: list[Axes], ncol: int) -> None:
    """Виносить спільну легенду в окрему верхню смугу поза межами осей."""
    ax_leg.axis("off")
    seen: dict[str, Artist] = {}
    for ax in axes_list:
        handles, labels = ax.get_legend_handles_labels()
        for h, lbl in zip(handles, labels):
            if lbl and not lbl.startswith("_") and lbl not in seen:
                seen[lbl] = h
    if not seen:
        return
    ax_leg.legend(
        list(seen.values()),
        list(seen.keys()),
        loc="center",
        ncol=ncol,
        fontsize=8.3,
        columnspacing=1.2,
        handletextpad=0.55,
        frameon=True,
        facecolor="#F8FAFC",
        framealpha=1.0,
        edgecolor="#E2E8F0",
    )


def _build_angles_velocities_figure(
    series: TrajectorySeries,
    setup: ExperimentSetup,
    show_limits: bool = False,
    muted: bool = False,
    fig: Optional[Figure] = None,
    angle_unit: str = ANGLE_DEG,
) -> Figure:
    """Дві осі одна під одною (Ланка 1, Ланка 2) зі спільною легендою ззовні зверху."""
    unit = normalize_angle_unit(angle_unit)
    scale = 1.0 if unit == ANGLE_RAD else float(180.0 / np.pi)
    a_sym = angle_symbol(unit)
    v_sym = velocity_symbol(unit)
    if fig is None:
        fig = Figure(figsize=(5.6, 5.55), dpi=100, facecolor="#FFFFFF", layout="constrained")
    else:
        fig.clear()
    gs = fig.add_gridspec(3, 1, height_ratios=[0.22, 1.0, 1.0])
    ax_leg = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1])
    ax2 = fig.add_subplot(gs[2])

    lim = setup.limits if show_limits else None
    a_color = COLOR_ANGLE_MUTED if muted else COLOR_ANGLE
    v_color = COLOR_VELOCITY_MUTED if muted else COLOR_VELOCITY
    a_lw = 1.9 if muted else 2.3
    v_lw = 1.6 if muted else 1.85
    line_alpha = 0.90 if muted else 1.0

    for idx, (ax, a_vals, da_vals, a_rng, da_cap) in enumerate(
        (
            (
                ax1,
                series.alpha_1,
                series.d_alpha_1,
                lim.alpha_1_range if lim is not None else None,
                lim.max_d_alpha_1 if lim is not None else None,
            ),
            (
                ax2,
                series.alpha_2,
                series.d_alpha_2,
                lim.alpha_2_range if lim is not None else None,
                lim.max_d_alpha_2 if lim is not None else None,
            ),
        ),
        start=1,
    ):
        _style_cli_axis(
            ax,
            "t, с",
            rf"$\alpha_{idx}$ ({a_sym}), $\dot{{\alpha}}_{idx}$ ({v_sym})",
            f"Ланка {idx}",
        )
        ax.axhline(0.0, color="#6B7280", linewidth=0.75, zorder=1)

        ax.plot(
            series.t,
            a_vals * scale,
            color=a_color,
            linestyle="-",
            linewidth=a_lw,
            alpha=line_alpha,
            label=rf"$\alpha_i(t)$, {a_sym}",
            zorder=3,
        )
        ax.plot(
            series.t,
            da_vals * scale,
            color=v_color,
            linestyle="--",
            linewidth=v_lw,
            alpha=line_alpha,
            label=rf"$\dot{{\alpha}}_i(t)$, {v_sym}",
            zorder=4,
        )

        # Точки крайових умов (задані кути на межах фаз і нульові швидкості)
        t_b, a_b, da_b = _boundary_points(setup, idx)
        ax.scatter(
            t_b,
            [v * scale for v in a_b],
            s=46,
            marker="o",
            color=a_color,
            edgecolors="#FFFFFF",
            linewidths=1.3,
            label=r"Крайові $\alpha_i$",
            zorder=6,
        )
        ax.scatter(
            t_b,
            da_b,
            s=28,
            marker="D",
            facecolors="#FFFFFF",
            edgecolors=v_color,
            linewidths=1.5,
            label=r"$\dot{\alpha}_i = 0$",
            zorder=7,
        )

        if a_rng is not None:
            ax.axhline(a_rng[0] * scale, color=a_color, linestyle=":", linewidth=1.1, alpha=0.8, label=r"Межі $\alpha_i$")
            ax.axhline(a_rng[1] * scale, color=a_color, linestyle=":", linewidth=1.1, alpha=0.8)
        if da_cap is not None:
            ax.axhline(da_cap * scale, color=COLOR_LIMIT, linestyle=":", linewidth=1.1, alpha=0.8, label=r"Межа $|\dot{\alpha}_i|$")
            ax.axhline(-da_cap * scale, color=COLOR_LIMIT, linestyle=":", linewidth=1.1, alpha=0.8)

        _draw_phase_divider(ax, series.t_split)

    has_limits = bool(lim is not None and (lim.alpha_1_range or lim.alpha_2_range or lim.max_d_alpha_1 or lim.max_d_alpha_2))
    _place_top_legend(ax_leg, [ax1, ax2], ncol=3 if has_limits else 2)
    return fig


def _build_torques_figure(
    before: TrajectorySeries,
    after: TrajectorySeries,
    no_drives: Optional[TrajectorySeries],
    payload: OptimizationRunPayload,
    show_after: bool = True,
    show_before: bool = True,
    show_no_drives: bool = False,
    fig: Optional[Figure] = None,
) -> Figure:
    """Дві осі одна під одною: активні моменти u₁(t), u₂(t) зі спільною легендою ззовні зверху."""
    active_count = int(show_after) + int(show_before) + int(show_no_drives and no_drives is not None)
    if active_count == 0:
        show_after = True

    lim = payload.setup.limits
    leg_ratio = 0.28
    fig_h = 5.65

    if fig is None:
        fig = Figure(figsize=(5.6, fig_h), dpi=100, facecolor="#FFFFFF", layout="constrained")
    else:
        fig.clear()
    gs = fig.add_gridspec(3, 1, height_ratios=[leg_ratio, 1.0, 1.0])
    ax_leg = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1])
    ax2 = fig.add_subplot(gs[2])

    e_before = payload.baseline.optimal_energy
    e_after = payload.result.optimal_energy

    for idx, (ax, attr, u_cap) in enumerate(
        (
            (ax1, "u_1", lim.max_u_1 if lim is not None else None),
            (ax2, "u_2", lim.max_u_2 if lim is not None else None),
        ),
        start=1,
    ):
        _style_cli_axis(
            ax,
            "t, с",
            f"u{chr(0x2080 + idx)}, Н·м",
            f"Ланка {idx}: момент u{chr(0x2080 + idx)}(t)",
        )
        ax.axhline(0.0, color="#6B7280", linewidth=0.75, zorder=1)

        if show_before:
            ax.plot(
                before.t,
                getattr(before, attr),
                color=COLOR_TORQUE_BEFORE,
                linestyle="--",
                linewidth=1.7,
                alpha=0.90,
                label=f"До оптимізації ({e_before:.2f} Дж)",
                zorder=2,
            )
        if show_no_drives and no_drives is not None and payload.active_only_result is not None:
            e_act = payload.active_only_result.optimal_energy
            ax.plot(
                no_drives.t,
                getattr(no_drives, attr),
                color=COLOR_NO_DRIVES,
                linestyle="-.",
                linewidth=1.85,
                alpha=0.95,
                label=f"Без приводів ({e_act:.2f} Дж)",
                zorder=3,
            )
        if show_after:
            ax.plot(
                after.t,
                getattr(after, attr),
                color=COLOR_TORQUE_AFTER,
                linestyle="-",
                linewidth=2.3,
                label=f"Після оптимізації ({e_after:.2f} Дж)",
                zorder=4,
            )

        if u_cap is not None:
            ax.axhline(u_cap, color=COLOR_LIMIT, linestyle=":", linewidth=1.1, alpha=0.85, label="Межа |u|")
            ax.axhline(-u_cap, color=COLOR_LIMIT, linestyle=":", linewidth=1.1, alpha=0.85)

        _draw_phase_divider(ax, after.t_split)

    _place_top_legend(ax_leg, [ax1, ax2], ncol=1)
    return fig


def build_angles_card_figure(
    payload: OptimizationRunPayload,
    variant: str = "after",
    fig: Optional[Figure] = None,
    angle_unit: str = ANGLE_DEG,
) -> tuple[str, Figure]:
    """Будує графік кутів і швидкостей (у новій або вже наявній фігурі)."""
    setup = payload.setup
    if variant == "before":
        series = _sample_trajectory(setup, payload.baseline, use_drives=setup.has_drives())
        return "angles_velocities_before.png", _build_angles_velocities_figure(
            series, setup, show_limits=False, muted=True, fig=fig, angle_unit=angle_unit
        )
    if variant == "no_drives" and payload.active_only_result is not None:
        series = _sample_trajectory(setup.without_drives(), payload.active_only_result, use_drives=False)
        return "angles_velocities_no_drives.png", _build_angles_velocities_figure(
            series, setup, show_limits=True, muted=False, fig=fig, angle_unit=angle_unit
        )
    series = _sample_trajectory(setup, payload.result, use_drives=setup.has_drives())
    return "angles_velocities_after.png", _build_angles_velocities_figure(
        series, setup, show_limits=True, muted=False, fig=fig, angle_unit=angle_unit
    )

def build_torques_card_figure(
    payload: OptimizationRunPayload,
    show_after: bool = True,
    show_before: bool = True,
    show_no_drives: bool = False,
    fig: Optional[Figure] = None,
) -> tuple[str, Figure]:
    """Будує графік активних моментів (у новій або вже наявній фігурі)."""
    setup = payload.setup
    before = _sample_trajectory(setup, payload.baseline, use_drives=setup.has_drives())
    after = _sample_trajectory(setup, payload.result, use_drives=setup.has_drives())
    no_drives: Optional[TrajectorySeries] = None
    if payload.active_only_result is not None:
        no_drives = _sample_trajectory(setup.without_drives(), payload.active_only_result, use_drives=False)

    parts: list[str] = []
    if show_after:
        parts.append("after")
    if show_before:
        parts.append("before")
    if show_no_drives and no_drives is not None:
        parts.append("no_drives")
    suffix = "_".join(parts) if parts else "after"

    result_fig = _build_torques_figure(
        before,
        after,
        no_drives,
        payload,
        show_after=show_after,
        show_before=show_before,
        show_no_drives=show_no_drives,
        fig=fig,
    )
    return f"control_torques_{suffix}.png", result_fig


def build_trajectory_figures(
    payload: OptimizationRunPayload,
    angle_unit: str = ANGLE_DEG,
) -> list[tuple[str, str, Figure]]:
    """Повний набір фігур для пакетного експорту PNG."""
    cards: list[tuple[str, str, Figure]] = []

    fn_a, fig_a = build_angles_card_figure(payload, "after", angle_unit=angle_unit)
    cards.append(("Кути та швидкості — після оптимізації", fn_a, fig_a))

    fn_b, fig_b = build_angles_card_figure(payload, "before", angle_unit=angle_unit)
    cards.append(("Кути та швидкості — до оптимізації", fn_b, fig_b))

    if payload.active_only_result is not None:
        fn_nd, fig_nd = build_angles_card_figure(payload, "no_drives", angle_unit=angle_unit)
        cards.append(("Кути та швидкості — без пасивних приводів", fn_nd, fig_nd))

    fn_u, fig_u = build_torques_card_figure(payload, show_after=True, show_before=True, show_no_drives=False)
    cards.append(("Активні моменти u₁(t), u₂(t)", fn_u, fig_u))

    if payload.active_only_result is not None:
        fn_u3, fig_u3 = build_torques_card_figure(payload, show_after=True, show_before=True, show_no_drives=True)
        cards.append(("Активні моменти u₁(t), u₂(t) — порівняння з приводами та без", fn_u3, fig_u3))

    return cards


# ------------------------------------------------------------------
# Кінограми руху дволанкового маніпулятора (у стилі CLI, один під одним)
# ------------------------------------------------------------------
def _link_coords(
    alpha_1: np.ndarray,
    alpha_2: np.ndarray,
    manip: ManipulatorParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Координати шарніра O₂ (x₁, y₁) та захоплювача B (x₂, y₂) відносно опори O₁ = (0, 0)."""
    l1 = manip.link_1_length
    l2 = manip.link_2_length
    x1 = l1 * np.sin(alpha_1)
    y1 = -l1 * np.cos(alpha_1)
    x2 = x1 + l2 * np.sin(alpha_2)
    y2 = y1 - l2 * np.cos(alpha_2)
    return x1, y1, x2, y2


def _frame_times(duration: float, step_s: float) -> np.ndarray:
    if step_s <= 0:
        return np.array([0.0, duration])
    pts = list(np.arange(0.0, duration, step_s))
    if not pts or abs(duration - pts[-1]) > 1e-6:
        pts.append(duration)
    return np.asarray(pts, dtype=float)


def _fmt_time_badge(t_val: float, step_s: float) -> str:
    if abs(step_s - 0.25) < 1e-6 and abs((t_val * 2.0) - round(t_val * 2.0)) > 1e-6:
        return f"{t_val:.2f} с"
    return f"{t_val:.1f} с"


def _pick_badge_offset(
    px: float,
    py: float,
    link_from: tuple[float, float],
    avoid_pts: list[tuple[float, float]],
    scale_m: float,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    dist_pt: float = 16.0,
) -> tuple[float, float]:
    """Обирає вільний напрямок підпису з 8 варіантів строго всередині рамки графіка."""
    probe_r = 0.12 * scale_m
    lx, ly = link_from
    link_dx, link_dy = px - lx, py - ly
    link_len = float(np.hypot(link_dx, link_dy)) or 1.0

    # Внутрішні поля рамки, щоб плашки з часом не виступали за межі осей
    pad_x = 0.15 * scale_m
    pad_y = 0.11 * scale_m
    inner_x0, inner_x1 = xlim[0] + pad_x, xlim[1] - pad_x
    inner_y0, inner_y1 = ylim[0] + pad_y, ylim[1] - pad_y

    best_score = -1e9
    best_off = (0.0, dist_pt)
    for ang in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False):
        ux, uy = float(np.cos(ang)), float(np.sin(ang))
        cx, cy = px + ux * probe_r, py + uy * probe_r
        if avoid_pts:
            min_d = min(float(np.hypot(cx - ax_p, cy - ay_p)) for ax_p, ay_p in avoid_pts)
        else:
            min_d = probe_r

        along_link = (ux * link_dx + uy * link_dy) / link_len
        score = min_d + 0.025 * scale_m * along_link

        # Штрафуємо напрямки, що наближаються до краю або виходять за рамку
        out_x = max(0.0, inner_x0 - cx, cx - inner_x1)
        out_y = max(0.0, inner_y0 - cy, cy - inner_y1)
        if out_x > 0.0 or out_y > 0.0:
            score -= 4.0 * (out_x + out_y) + 0.25 * scale_m

        if score > best_score:
            best_score = score
            best_off = (ux * dist_pt, uy * dist_pt)
    return best_off


def _compute_shared_kinogram_bounds(
    setup: ExperimentSetup,
    results: list[ExperimentResult],
) -> tuple[tuple[float, float], tuple[float, float]]:
    phases = setup.get_phases()
    xs: list[float] = [0.0]
    ys: list[float] = [0.0]
    for res in results:
        for phase, harm in zip(phases, res.harmonics):
            t_dense = np.linspace(0.0, phase.duration, 140)
            ang = phase.angles
            al1, _, _ = compute_link_kinematics(
                t_dense, ang.alpha_1_start, ang.alpha_1_end, phase.duration, harm.a_1, harm.b_1
            )
            al2, _, _ = compute_link_kinematics(
                t_dense, ang.alpha_2_start, ang.alpha_2_end, phase.duration, harm.a_2, harm.b_2
            )
            x1, y1, x2, y2 = _link_coords(al1, al2, setup.manipulator)
            xs.extend([float(np.min(x1)), float(np.max(x1)), float(np.min(x2)), float(np.max(x2))])
            ys.extend([float(np.min(y1)), float(np.max(y1)), float(np.min(y2)), float(np.max(y2))])

    l_total = setup.manipulator.link_1_length + setup.manipulator.link_2_length
    x_min = min(min(xs), -0.85 * l_total)
    x_max = max(max(xs), 0.85 * l_total)
    # Достатній запас знизу під мітки секунд і компактний відступ зверху (легенда вже зовні)
    y_min = min(ys) - 0.30 * l_total
    y_max = max(ys) + 0.18 * l_total

    x_pad = 0.24 * l_total
    return (x_min - x_pad, x_max + x_pad), (y_min, y_max)


def _draw_cli_kinogram_ax(
    ax: Axes,
    manip: ManipulatorParams,
    phase: PhaseSpec,
    harm: PhaseHarmonics,
    step_s: float,
    title: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> None:
    _style_cli_axis(ax, "x, м", "y, м", title)

    ang = phase.angles
    l_total = manip.link_1_length + manip.link_2_length

    # Кадри через заданий крок часу
    t_frames = _frame_times(phase.duration, step_s)
    al1_f, _, _ = compute_link_kinematics(
        t_frames, ang.alpha_1_start, ang.alpha_1_end, phase.duration, harm.a_1, harm.b_1
    )
    al2_f, _, _ = compute_link_kinematics(
        t_frames, ang.alpha_2_start, ang.alpha_2_end, phase.duration, harm.a_2, harm.b_2
    )
    x1_f, y1_f, x2_f, y2_f = _link_coords(al1_f, al2_f, manip)

    total = len(t_frames)

    # Проміжні положення (темно-сірий пунктир із маленькими кружками)
    labeled_inter = False
    for i in range(1, total - 1):
        lbl = f"Проміжні (крок {step_s:g} с)" if not labeled_inter else None
        labeled_inter = True
        ax.plot(
            [0.0, x1_f[i], x2_f[i]],
            [0.0, y1_f[i], y2_f[i]],
            color="#4A4A4A",
            linestyle="--",
            linewidth=1.0,
            marker="o",
            markersize=3.2,
            alpha=0.85,
            label=lbl,
            zorder=3,
        )

    # Початкове положення (жирний чорний пунктир)
    ax.plot(
        [0.0, x1_f[0], x2_f[0]],
        [0.0, y1_f[0], y2_f[0]],
        color="#111111",
        linestyle="--",
        linewidth=2.5,
        marker="o",
        markersize=5.2,
        label=f"Старт (t = {t_frames[0]:.1f} с)",
        zorder=5,
    )

    # Кінцеве положення (жирна суцільна синя лінія, як у CLI)
    ax.plot(
        [0.0, x1_f[-1], x2_f[-1]],
        [0.0, y1_f[-1], y2_f[-1]],
        color=COLOR_PRIMARY,
        linestyle="-",
        linewidth=2.6,
        marker="o",
        markersize=5.2,
        label=f"Фініш (t = {t_frames[-1]:.1f} с)",
        zorder=6,
    )

    # Нерухома опора O₁
    ax.plot(0.0, 0.0, marker="s", markersize=7.5, color="#111111", zorder=8)
    ax.annotate(
        "O₁",
        (0.0, 0.0),
        xytext=(7, 5),
        textcoords="offset points",
        fontsize=9.5,
        fontweight="bold",
        color="#111111",
        zorder=9,
    )

    # Задаємо спільну область без фіксації set_xlim/set_ylim — так зникають попередження Matplotlib
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xmargin(0.0)
    ax.set_ymargin(0.0)
    ax.update_datalim(np.array([[xlim[0], ylim[0]], [xlim[1], ylim[1]]], dtype=float))
    ax.autoscale_view(tight=True)

    # Підписи часу біля точок захоплювача B без накладань і без виходу за рамку
    placed_centers: list[tuple[float, float]] = []
    probe_r = 0.12 * l_total

    def build_avoid(frame_idx: int) -> list[tuple[float, float]]:
        px, py = float(x2_f[frame_idx]), float(y2_f[frame_idx])
        pts: list[tuple[float, float]] = [(0.0, 0.0), *placed_centers]
        ox, oy = float(x1_f[frame_idx]), float(y1_f[frame_idx])
        for s in (0.35, 0.65):
            pts.append((ox + s * (px - ox), oy + s * (py - oy)))
        for j in range(total):
            if j != frame_idx:
                pts.append((float(x2_f[j]), float(y2_f[j])))
        return pts

    # Головні мітки: старт (t=0) і фініш (t=T)
    for frame_idx, edge_col, txt_col in (
        (0, "#111111", "#111111"),
        (total - 1, COLOR_PRIMARY, COLOR_PRIMARY),
    ):
        px, py = float(x2_f[frame_idx]), float(y2_f[frame_idx])
        dx, dy = _pick_badge_offset(
            px,
            py,
            (float(x1_f[frame_idx]), float(y1_f[frame_idx])),
            build_avoid(frame_idx),
            l_total,
            xlim,
            ylim,
            dist_pt=16.0,
        )
        norm = float(np.hypot(dx, dy)) or 1.0
        placed_centers.append((px + dx / norm * probe_r, py + dy / norm * probe_r))
        ax.annotate(
            _fmt_time_badge(float(t_frames[frame_idx]), step_s),
            (px, py),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color=txt_col,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=edge_col, linewidth=1.1),
            zorder=9,
        )

    # Проміжні мітки часу (пропускаємо лише ті, що накладаються)
    placed_dots: list[tuple[float, float]] = [(float(x2_f[0]), float(y2_f[0])), (float(x2_f[-1]), float(y2_f[-1]))]
    min_gap = 0.075 * l_total
    for i in range(1, total - 1):
        px, py = float(x2_f[i]), float(y2_f[i])
        if any(np.hypot(px - ox, py - oy) < min_gap for ox, oy in placed_dots):
            continue
        dx, dy = _pick_badge_offset(
            px,
            py,
            (float(x1_f[i]), float(y1_f[i])),
            build_avoid(i),
            l_total,
            xlim,
            ylim,
            dist_pt=15.0,
        )
        norm = float(np.hypot(dx, dy)) or 1.0
        cx, cy = px + dx / norm * probe_r, py + dy / norm * probe_r
        if any(np.hypot(cx - bx_c, cy - by_c) < 0.09 * l_total for bx_c, by_c in placed_centers):
            continue
        placed_dots.append((px, py))
        placed_centers.append((cx, cy))
        ax.annotate(
            _fmt_time_badge(float(t_frames[i]), step_s),
            (px, py),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=7.5,
            color="#4B5563",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFFFFF", edgecolor="#9CA3AF", linewidth=0.7, alpha=0.9),
            zorder=7,
        )


def _build_phase_kinogram_figure(
    setup: ExperimentSetup,
    phase: PhaseSpec,
    harm_before: PhaseHarmonics,
    harm_after: PhaseHarmonics,
    e_before: float,
    e_after: float,
    step_s: float,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    harm_no_drives: Optional[PhaseHarmonics] = None,
    e_no_drives: Optional[float] = None,
) -> Figure:
    """Вертикальна стопка кінограм для однієї фази зі спільною легендою ззовні зверху."""
    n_plots = 3 if harm_no_drives is not None else 2
    is_horiz = setup.get_g() == 0
    extra_h = 0.24 if is_horiz else 0.0
    fig = Figure(figsize=(5.6, 0.72 + extra_h + 3.25 * n_plots), dpi=100, facecolor="#FFFFFF", layout="constrained")
    if is_horiz:
        fig.suptitle(
            "Горизонтальна площина (вид зверху, g = 0)",
            fontsize=9.5,
            fontweight="semibold",
            color=TEAL["links"],
        )
    gs = fig.add_gridspec(n_plots + 1, 1, height_ratios=[0.20, *([1.0] * n_plots)])
    ax_leg = fig.add_subplot(gs[0])
    axes_list: list[Axes] = []

    ax_before = fig.add_subplot(gs[1])
    _draw_cli_kinogram_ax(
        ax_before,
        setup.manipulator,
        phase,
        harm_before,
        step_s,
        f"До оптимізації (E = {e_before:.2f} Дж)",
        xlim,
        ylim,
    )
    axes_list.append(ax_before)

    ax_after = fig.add_subplot(gs[2])
    _draw_cli_kinogram_ax(
        ax_after,
        setup.manipulator,
        phase,
        harm_after,
        step_s,
        f"Після оптимізації (E = {e_after:.2f} Дж)",
        xlim,
        ylim,
    )
    axes_list.append(ax_after)

    if harm_no_drives is not None and e_no_drives is not None:
        ax_nd = fig.add_subplot(gs[3])
        _draw_cli_kinogram_ax(
            ax_nd,
            setup.manipulator,
            phase,
            harm_no_drives,
            step_s,
            f"Без пасивних приводів (E = {e_no_drives:.2f} Дж)",
            xlim,
            ylim,
        )
        axes_list.append(ax_nd)

    _place_top_legend(ax_leg, axes_list, ncol=2)
    return fig


def build_kinogram_figures(
    payload: OptimizationRunPayload,
    step_s: float = 0.5,
) -> list[tuple[str, str, Figure]]:
    """Повертає картки кінограм по фазах (у кожній картці До / Після розташовані вертикально)."""
    setup = payload.setup
    phases = setup.get_phases()
    results_for_bounds = [payload.baseline, payload.result]
    if payload.active_only_result is not None:
        results_for_bounds.append(payload.active_only_result)
    xlim, ylim = _compute_shared_kinogram_bounds(setup, results_for_bounds)

    if setup.mode == "phase1":
        phase_meta = [("Фаза 1 (з вантажем)", "kinemogram_phase1.png")]
    elif setup.mode == "phase2":
        phase_meta = [("Фаза 2 (без вантажу)", "kinemogram_phase2.png")]
    else:
        phase_meta = [
            ("Фаза 1 (з вантажем)", "kinemogram_phase1.png"),
            ("Фаза 2 (без вантажу)", "kinemogram_phase2.png"),
        ]

    cards: list[tuple[str, str, Figure]] = []
    for idx, (phase, (p_label, fname)) in enumerate(zip(phases, phase_meta)):
        harm_nd = payload.active_only_result.harmonics[idx] if payload.active_only_result is not None else None
        e_nd = payload.active_only_result.phase_energies[idx] if payload.active_only_result is not None else None
        fig = _build_phase_kinogram_figure(
            setup=setup,
            phase=phase,
            harm_before=payload.baseline.harmonics[idx],
            harm_after=payload.result.harmonics[idx],
            e_before=payload.baseline.phase_energies[idx],
            e_after=payload.result.phase_energies[idx],
            step_s=step_s,
            xlim=xlim,
            ylim=ylim,
            harm_no_drives=harm_nd,
            e_no_drives=e_nd,
        )
        plane_suffix = " · вид зверху (g = 0)" if setup.get_g() == 0 else ""
        cards.append((f"Кінограма: {p_label}{plane_suffix}", fname, fig))

    return cards

def find_series_n_best_index(
    series: SeriesNRunPayload,
    decimals: int = 2,
) -> int:
    """Повертає індекс найкращого n: при рівній енергії до `decimals` знаків
    після коми обирає найменше n (менша розмірність за тієї ж точності)."""
    return min(
        range(len(series.runs)),
        key=lambda i: (
            round(float(series.runs[i].result.optimal_energy), decimals),
            series.runs[i].n_harmonics,
        ),
    )


def series_n_effective_costs(
    series: SeriesNRunPayload,
) -> tuple[list[int], list[int], list[float]]:
    """Повертає списки (ітерації, обчислення, час) для серії за n.
    При Warm Start значення накопичуються (сума поточного і всіх попередніх кроків)."""
    iters: list[int] = []
    evals: list[int] = []
    times: list[float] = []
    acc_it = 0
    acc_ev = 0
    acc_tm = 0.0
    for run in series.runs:
        res = run.result
        if series.warm_start:
            acc_it += int(res.iterations)
            acc_ev += int(res.func_evals)
            acc_tm += float(res.elapsed_time)
            iters.append(acc_it)
            evals.append(acc_ev)
            times.append(acc_tm)
        else:
            iters.append(int(res.iterations))
            evals.append(int(res.func_evals))
            times.append(float(res.elapsed_time))
    return iters, evals, times


def find_series_n_plateau_index(
    series: SeriesNRunPayload,
    frac_gain: float = 0.985,
    max_rel_gap: float = 0.03,
    max_tail_rel_drop: float = 0.01,
) -> Optional[int]:
    """Повертає індекс найменшого n < n_best, на якому вже досягнуто >= 98.5% загального зниження
    енергії і різниця з найкращим E_min не перевищує 3% (точка насичення / плато).

    Якщо останній крок серії все ще знижує рекордну енергію більш ніж на max_tail_rel_drop (1%),
    вважаємо, що крива ще не вийшла на плато, і повертаємо None.
    """
    if len(series.runs) < 3:
        return None
    energies = [float(r.result.optimal_energy) for r in series.runs]
    best_idx = find_series_n_best_index(series)
    best_e = energies[best_idx]
    e_base = float(series.baseline.optimal_energy)
    total_gain = e_base - best_e
    if total_gain <= 1e-9 or best_idx == 0:
        return None
    if best_idx == len(energies) - 1:
        prev_best = min(energies[:-1])
        tail_drop = (prev_best - best_e) / max(abs(best_e), 1e-9)
        if tail_drop > max_tail_rel_drop:
            return None
    for i in range(best_idx):
        achieved = (e_base - energies[i]) / total_gain
        rel_gap = (energies[i] - best_e) / max(abs(best_e), 1e-9)
        if achieved >= frac_gain and rel_gap <= max_rel_gap:
            return i
    return None


def _fmt_k_ticks(val: float, _pos: int) -> str:
    if abs(val) >= 1000.0:
        return f"{val / 1000.0:g}k"
    return f"{val:g}"


def _fmt_int_space(value: float) -> str:
    return f"{int(round(value)):,}".replace(",", "\u00a0")


def _fmt_time_short(seconds: float) -> str:
    if seconds < 60.0:
        return f"{seconds:.1f} с" if seconds < 10.0 else f"{int(round(seconds))} с"
    mins, secs = divmod(int(round(seconds)), 60)
    return f"{mins} хв {secs} с"


def build_series_n_figure(
    series: SeriesNRunPayload,
    fig: Optional[Figure] = None,
) -> tuple[str, Figure]:
    """Будує графік залежності оптимальної енергії E*(n) від кількості гармонік n."""
    if fig is None:
        fig = Figure(figsize=(5.6, 3.65), dpi=100, facecolor="#FFFFFF", layout="constrained")
    else:
        fig.clear()

    gs = fig.add_gridspec(2, 1, height_ratios=[0.24, 1.0])
    ax_leg = fig.add_subplot(gs[0])
    ax = fig.add_subplot(gs[1])

    n_vals = [r.n_harmonics for r in series.runs]
    e_after = [float(r.result.optimal_energy) for r in series.runs]
    e_base = float(series.baseline.optimal_energy)
    has_no_drives = all(r.active_only_result is not None for r in series.runs)
    plateau_idx = find_series_n_plateau_index(series)

    _style_cli_axis(ax, "Кількість гармонік n", "Витрати енергії E, Дж", "Залежність витрат енергії від n")

    ax.axhline(
        e_base,
        color=COLOR_TORQUE_BEFORE,
        linestyle="--",
        linewidth=1.5,
        label=f"До оптимізації ({e_base:.2f} Дж)",
        zorder=2,
    )

    all_y = [e_base, *e_after]
    if has_no_drives:
        e_nd = [float(r.active_only_result.optimal_energy) for r in series.runs if r.active_only_result is not None]
        all_y.extend(e_nd)
        ax.plot(
            n_vals,
            e_nd,
            color=COLOR_NO_DRIVES,
            linestyle="-.",
            linewidth=1.8,
            marker="s",
            markersize=5.5,
            label="Без пасивних приводів",
            zorder=3,
        )

    ax.plot(
        n_vals,
        e_after,
        color=TEAL["links"],
        linestyle="-",
        linewidth=2.2,
        marker="o",
        markersize=6.2,
        markerfacecolor="#FFFFFF",
        markeredgewidth=2.0,
        label="Після оптимізації E*(n)",
        zorder=4,
    )

    if plateau_idx is not None:
        n_plat = n_vals[plateau_idx]
        e_plat = e_after[plateau_idx]
        ax.axvline(n_plat, color=COLOR_VELOCITY, linestyle=":", linewidth=1.4, zorder=2)
        ax.plot(
            [n_plat],
            [e_plat],
            linestyle="None",
            marker="D",
            markersize=7.0,
            color=COLOR_VELOCITY,
            markeredgecolor="#FFFFFF",
            markeredgewidth=1.0,
            label=f"Насичення (n = {n_plat})",
            zorder=5,
        )

    y_min = min(all_y)
    y_max = max(all_y)
    min_span = max(0.05 * e_base, 1.0)
    span = max(y_max - y_min, min_span)
    if (y_max - y_min) < min_span:
        mid = 0.5 * (y_min + y_max)
        ax.set_ylim(max(0.0, mid - 0.5 * span), mid + 0.5 * span)
    else:
        ax.set_ylim(max(0.0, y_min - 0.16 * span), y_max + 0.14 * span)

    x_span = max(1, n_vals[-1] - n_vals[0])
    x_pad = max(0.45, 0.09 * x_span)
    ax.set_xlim(n_vals[0] - x_pad, n_vals[-1] + x_pad)
    ax.set_xticks(n_vals)

    best_i = find_series_n_best_index(series)
    if len(n_vals) <= 8:
        labeled_idx = set(range(len(n_vals)))
    else:
        step = 2 if len(n_vals) <= 14 else 3
        priority = {0, len(n_vals) - 1, best_i}
        if plateau_idx is not None:
            priority.add(plateau_idx)
        labeled_idx = set(priority)
        for idx in range(0, len(n_vals), step):
            if all(abs(idx - p) >= step for p in priority):
                labeled_idx.add(idx)

    for idx, (xv, yv) in enumerate(zip(n_vals, e_after)):
        if idx not in labeled_idx:
            continue
        if len(n_vals) <= 8:
            dy = -14 if yv <= e_base else 9
        else:
            dy = 11 if (idx % 2 == 1 and yv < e_base - 0.12 * span) else -14
        is_plat = idx == plateau_idx
        ax.annotate(
            f"{yv:.2f}",
            (xv, yv),
            xytext=(0, dy),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=7.6 if len(n_vals) > 8 else 8.0,
            fontweight="bold",
            color=COLOR_VELOCITY if is_plat else TEAL["links"],
            zorder=6,
        )

    _place_top_legend(ax_leg, [ax], ncol=2)
    return "energy_vs_n.png", fig


def build_series_n_cost_figure(
    series: SeriesNRunPayload,
    fig: Optional[Figure] = None,
) -> tuple[str, Figure]:
    """Будує парний графік обчислювальних витрат (обчислення функції та час) залежно від n."""
    if fig is None:
        fig = Figure(figsize=(5.6, 3.15), dpi=100, facecolor="#FFFFFF", layout="constrained")
    else:
        fig.clear()

    axes = fig.subplots(1, 2)
    
    n_vals = [r.n_harmonics for r in series.runs]
    _iters, evals, times = series_n_effective_costs(series)
    plateau_idx = find_series_n_plateau_index(series)
    n_plat = n_vals[plateau_idx] if plateau_idx is not None else None
    xticks = n_vals if len(n_vals) <= 8 else n_vals[::2]
    ws = series.warm_start

    for idx_p, (ax, vals, ylabel, title) in enumerate(
        (
            (
                axes[0],
                evals,
                "Обчислень (Σ)" if ws else "Обчислень функції",
                "Обчислення від n (Σ)" if ws else "Обчислення від n",
            ),
            (
                axes[1],
                times,
                "Час (Σ), с" if ws else "Час, с",
                "Час виконання від n (Σ)" if ws else "Час виконання від n",
            ),
        )
    ):
        _style_cli_axis(ax, "Кількість гармонік n", ylabel, title)
        if idx_p == 0:
            ax.yaxis.set_major_formatter(FuncFormatter(_fmt_k_ticks))
        if n_plat is not None:
            ax.axvline(n_plat, color=COLOR_VELOCITY, linestyle=":", linewidth=1.3, zorder=2)
        ax.plot(
            n_vals,
            vals,
            color=TEAL["links"],
            linewidth=2.0,
            marker="o",
            markersize=5.0,
            markerfacecolor="#FFFFFF",
            markeredgewidth=1.8,
            zorder=4,
        )
        vmax = max(vals) if vals else 1.0
        ax.set_ylim(0.0, vmax * 1.18 if vmax > 0 else 1.0)
        ax.set_xticks(xticks)

    return "cost_vs_n.png", fig


def build_methods_compare_figure(
    cmp_payload: MethodsComparePayload,
    fig: Optional[Figure] = None,
) -> tuple[str, Figure]:
    """Будує порівняльну стовпчикову діаграму енергії E* для обраних методів оптимізації."""
    if fig is None:
        fig = Figure(figsize=(5.6, 3.55), dpi=100, facecolor="#FFFFFF", layout="constrained")
    else:
        fig.clear()

    gs = fig.add_gridspec(2, 1, height_ratios=[0.20, 1.0])
    ax_leg = fig.add_subplot(gs[0])
    ax = fig.add_subplot(gs[1])

    genitive_names = {
        "rosenbrock": "Розенброка",
        "hooke_jeeves": "Хука-Дживса",
        "powell": "Пауелла",
    }
    labels = [genitive_names.get(r.options.method, r.method_name) for r in cmp_payload.runs]
    energies = [float(r.result.optimal_energy) for r in cmp_payload.runs]
    e_base = float(cmp_payload.baseline.optimal_energy)

    best_i = min(range(len(energies)), key=lambda i: energies[i])
    x_pos = np.arange(len(labels))
    bar_colors = [TEAL["links"] if i == best_i else "#86CDC3" for i in range(len(labels))]

    _style_cli_axis(
        ax,
        "Метод",
        "Витрати енергії E*, Дж",
        f"Порівняння методів (n = {cmp_payload.n_harmonics})",
    )

    has_drives = cmp_payload.setup.drive_1 is not None or cmp_payload.setup.drive_2 is not None
    base_label = (
        f"Без приводів, z = 0 ({e_base:.2f} Дж)"
        if has_drives
        else f"До оптимізації, z = 0 ({e_base:.2f} Дж)"
    )
    ax.axhline(
        e_base,
        color=COLOR_TORQUE_BEFORE,
        linestyle="--",
        linewidth=1.5,
        label=base_label,
        zorder=2,
    )

    bars = ax.bar(
        x_pos,
        energies,
        width=0.48,
        color=bar_colors,
        edgecolor="#006A60",
        linewidth=0.9,
        zorder=3,
        label="Після оптимізації E*",
    )

    y_max = max(max(energies), e_base)
    ax.set_ylim(0.0, y_max * 1.18 if y_max > 0 else 1.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=9.0, fontweight="semibold")

    for i, (bar, val) in enumerate(zip(bars, energies)):
        pct = ((val - e_base) / e_base * 100.0) if e_base > 1e-12 else 0.0
        sign = "\u2212" if pct < 0 else ("+" if pct > 0 else "")
        lbl_txt = f"{val:.2f} Дж\n({sign}{abs(pct):.0f}%)"
        ax.annotate(
            lbl_txt,
            (bar.get_x() + bar.get_width() / 2.0, val),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold" if i == best_i else "normal",
            color=TEAL["links"] if i == best_i else "#333640",
            zorder=5,
        )

    _place_top_legend(ax_leg, [ax], ncol=2)
    return "methods_compare.png", fig


def build_methods_cost_figure(
    cmp_payload: MethodsComparePayload,
    fig: Optional[Figure] = None,
) -> tuple[str, Figure]:
    """Будує парну діаграму обчислювальних витрат (обчислення функції та час) для обраних методів."""
    if fig is None:
        fig = Figure(figsize=(5.6, 3.25), dpi=100, facecolor="#FFFFFF", layout="constrained")
    else:
        fig.clear()

    axes = fig.subplots(1, 2)
    compact_names = {
        "rosenbrock": "Розенброка",
        "hooke_jeeves": "Хука-\nДживса",
        "powell": "Пауелла",
    }
    labels = [compact_names.get(r.options.method, r.method_name) for r in cmp_payload.runs]
    evals = [int(r.result.func_evals) for r in cmp_payload.runs]
    times = [float(r.result.elapsed_time) for r in cmp_payload.runs]
    x_pos = np.arange(len(labels))

    for idx_p, (ax, vals, ylabel, title, fmt_fn) in enumerate(
        (
            (axes[0], evals, "Обчислень функції", "Обчислення функції", _fmt_int_space),
            (axes[1], times, "Час виконання, с", "Час оптимізації", _fmt_time_short),
        )
    ):
        best_i = min(range(len(vals)), key=lambda i: vals[i])
        colors = [TEAL["links"] if i == best_i else "#9CD8D0" for i in range(len(vals))]
        _style_cli_axis(ax, "Метод", ylabel, title)
        if idx_p == 0:
            ax.yaxis.set_major_formatter(FuncFormatter(_fmt_k_ticks))
        bars = ax.bar(x_pos, vals, width=0.50, color=colors, edgecolor="#006A60", linewidth=0.85, zorder=3)
        vmax = max(vals) if vals else 1.0
        ax.set_ylim(0.0, vmax * 1.22 if vmax > 0 else 1.0)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, fontsize=8.0, fontweight="semibold")
        for i, (bar, v) in enumerate(zip(bars, vals)):
            ax.annotate(
                fmt_fn(v),
                (bar.get_x() + bar.get_width() / 2.0, v),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold" if i == best_i else "normal",
                color=TEAL["links"] if i == best_i else "#333640",
                zorder=5,
            )

    return "methods_cost.png", fig

def build_methods_convergence_figure(
    cmp_payload: MethodsComparePayload,
    fig: Optional[Figure] = None,
) -> tuple[str, Figure]:
    """Будує криві збіжності E(обчислення) для обраних методів оптимізації."""
    if fig is None:
        fig = Figure(figsize=(5.6, 3.65), dpi=100, facecolor="#FFFFFF", layout="constrained")
    else:
        fig.clear()

    gs = fig.add_gridspec(2, 1, height_ratios=[0.24, 1.0])
    ax_leg = fig.add_subplot(gs[0])
    ax = fig.add_subplot(gs[1])

    genitive_names = {
        "rosenbrock": "Розенброка",
        "hooke_jeeves": "Хука-Дживса",
        "powell": "Пауелла",
    }
    method_colors = {
        "rosenbrock": TEAL["links"],
        "hooke_jeeves": COLOR_TORQUE_AFTER,
        "powell": COLOR_VELOCITY,
    }

    e_base = float(cmp_payload.baseline.optimal_energy)
    ws_tag = ", Warm Start" if cmp_payload.warm_start else ""
    _style_cli_axis(
        ax,
        "Кількість обчислень функції",
        "Найкраща енергія E, Дж",
        f"Збіжність методів (n = {cmp_payload.n_harmonics}{ws_tag})",
    )
    ax.xaxis.set_major_formatter(FuncFormatter(_fmt_k_ticks))

    has_drives = cmp_payload.setup.drive_1 is not None or cmp_payload.setup.drive_2 is not None
    base_label = (
        f"Без приводів, z = 0 ({e_base:.2f} Дж)"
        if has_drives
        else f"До оптимізації, z = 0 ({e_base:.2f} Дж)"
    )
    ax.axhline(
        e_base,
        color=COLOR_TORQUE_BEFORE,
        linestyle="--",
        linewidth=1.4,
        label=base_label,
        zorder=2,
    )

    all_y: list[float] = [e_base]
    max_x = 1

    for run in cmp_payload.runs:
        hist = run.result.convergence_history
        if not hist:
            continue
        xs = [int(pt[0]) for pt in hist]
        ys = [float(pt[1]) for pt in hist]
        all_y.extend(ys)
        max_x = max(max_x, xs[-1])

        m_key = run.options.method
        label = genitive_names.get(m_key, run.method_name)
        color = method_colors.get(m_key, COLOR_NO_DRIVES)

        ax.plot(
            xs,
            ys,
            drawstyle="steps-post",
            color=color,
            linewidth=2.0,
            label=f"{label} ({run.result.optimal_energy:.2f} Дж)",
            zorder=4,
        )
        ax.scatter(
            [xs[-1]],
            [ys[-1]],
            color=color,
            edgecolor="#FFFFFF",
            linewidth=1.0,
            s=30,
            zorder=5,
        )

    ax.set_xlim(0, max_x * 1.04)
    y_min = min(all_y)
    y_max = max(all_y)
    span = y_max - y_min
    pad = max(span * 0.12, y_max * 0.05, 0.5)
    ax.set_ylim(max(0.0, y_min - pad), y_max + pad)

    _place_top_legend(ax_leg, [ax], ncol=2)
    return "methods_convergence.png", fig


def build_angle_series_figure(
    angle_series: AngleSeriesRunPayload,
    fig: Optional[Figure] = None,
) -> tuple[str, Figure]:
    """Будує групову діаграму витрат енергії E₀, E* та нижньої межі |ΔV| за наборами кутів."""
    if fig is None:
        fig = Figure(figsize=(5.6, 3.85), dpi=100, facecolor="#FFFFFF", layout="constrained")
    else:
        fig.clear()

    entries = angle_series.entries
    has_no_drives = bool(entries) and all(e.run.active_only_result is not None for e in entries)
    is_vertical = angle_series.base_setup.get_g() > 0.0
    show_delta_v = is_vertical and any(e.delta_v_bound > 1e-9 for e in entries)

    n_leg_items = 2 + int(has_no_drives) + int(show_delta_v)
    leg_ratio = 0.25 if n_leg_items > 2 else 0.20

    gs = fig.add_gridspec(2, 1, height_ratios=[leg_ratio, 1.0])
    ax_leg = fig.add_subplot(gs[0])
    ax = fig.add_subplot(gs[1])

    labels = [e.label for e in entries]
    e_before = [float(e.run.baseline.optimal_energy) for e in entries]
    e_after = [float(e.run.result.optimal_energy) for e in entries]
    e_nd = (
        [float(e.run.active_only_result.optimal_energy) for e in entries if e.run.active_only_result is not None]
        if has_no_drives
        else []
    )
    delta_vs = [float(e.delta_v_bound) for e in entries]

    n_sets = len(entries)
    x_pos = np.arange(n_sets, dtype=float)
    has_drives = angle_series.base_setup.has_drives()
    base_label = "Без приводів, z = 0" if has_drives else "До оптимізації, z = 0"

    title_sfx = " (g = 0, |ΔV| = 0)" if not is_vertical else ""
    _style_cli_axis(
        ax,
        "Набір крайових кутів",
        "Витрати енергії E, Дж",
        f"Енерговитрати за наборами кутів (n = {angle_series.n_harmonics}){title_sfx}",
    )

    if has_no_drives:
        bar_w = 0.25
        offset_before = -bar_w
        offset_nd = 0.0
        offset_after = bar_w
        group_half = 1.65 * bar_w
    else:
        bar_w = 0.34
        offset_before = -bar_w / 2.0
        offset_nd = 0.0
        offset_after = bar_w / 2.0
        group_half = 1.15 * bar_w

    bars_before = ax.bar(
        x_pos + offset_before,
        e_before,
        width=bar_w,
        color="#CBD5E1",
        edgecolor="#64748B",
        linewidth=0.85,
        label=base_label,
        zorder=3,
    )

    if has_no_drives:
        ax.bar(
            x_pos + offset_nd,
            e_nd,
            width=bar_w,
            color="#E2A8B5",
            edgecolor=COLOR_NO_DRIVES,
            linewidth=0.85,
            label="Без приводів E*",
            zorder=3,
        )

    after_x = x_pos + offset_after

    bars_after = ax.bar(
        after_x,
        e_after,
        width=bar_w,
        color=TEAL["links"],
        edgecolor="#005F57",
        linewidth=0.9,
        label="Після оптимізації E*",
        zorder=4,
    )

    if show_delta_v:
        labeled_dv = False
        for i, dv in enumerate(delta_vs):
            if dv <= 1e-9:
                continue
            x0 = x_pos[i] - group_half
            x1 = x_pos[i] + group_half
            lbl = "Нижня межа |ΔV| (без приводів)" if not labeled_dv else None
            labeled_dv = True
            ax.plot(
                [x0, x1],
                [dv, dv],
                color=COLOR_VELOCITY,
                linestyle="--",
                linewidth=2.0,
                marker="|",
                markersize=7.0,
                markeredgewidth=1.8,
                label=lbl,
                zorder=6,
            )

    all_vals = [*e_before, *e_after, *e_nd, *(delta_vs if show_delta_v else [])]
    y_max = max(all_vals) if all_vals else 1.0
    ax.set_ylim(0.0, y_max * 1.22 if y_max > 0 else 1.0)
    ax.set_xticks(x_pos)

    use_rot = n_sets > 4 or any(len(lbl) > 12 for lbl in labels)
    ax.set_xticklabels(
        labels,
        fontsize=8.0 if use_rot else 8.8,
        fontweight="semibold",
        rotation=18 if use_rot else 0,
        ha="right" if use_rot else "center",
    )

    val_fs = 7.4 if n_sets > 4 or has_no_drives else 8.0
    for bar, val in zip(bars_after, e_after):
        ax.annotate(
            f"{val:.1f}" if n_sets > 5 else f"{val:.2f}",
            (bar.get_x() + bar.get_width() / 2.0, val),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=val_fs,
            fontweight="bold",
            color=TEAL["links"],
            zorder=7,
        )

    if n_sets <= 5 and not has_no_drives:
        for bar, val in zip(bars_before, e_before):
            ax.annotate(
                f"{val:.1f}" if n_sets > 4 else f"{val:.2f}",
                (bar.get_x() + bar.get_width() / 2.0, val),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=val_fs - 0.3,
                color="#475569",
                zorder=7,
            )

    _place_top_legend(ax_leg, [ax], ncol=2)
    return "angles_compare_energy.png", fig


def build_angle_series_efficiency_figure(
    angle_series: AngleSeriesRunPayload,
    fig: Optional[Figure] = None,
) -> tuple[str, Figure]:
    """Парний графік: зниження енергії (%) і відношення E*/|ΔV| (або час при |ΔV| = 0)."""
    if fig is None:
        fig = Figure(figsize=(5.6, 3.35), dpi=100, facecolor="#FFFFFF", layout="constrained")
    else:
        fig.clear()

    axes = fig.subplots(1, 2)
    entries = angle_series.entries
    labels = [e.label for e in entries]
    n_sets = len(entries)
    x_pos = np.arange(n_sets, dtype=float)
    use_rot = n_sets > 3 or any(len(lbl) > 10 for lbl in labels)

    # Ліва панель: економія енергії, %
    savings: list[float] = []
    for e in entries:
        e0 = float(e.run.baseline.optimal_energy)
        e1 = float(e.run.result.optimal_energy)
        sav = ((e0 - e1) / e0 * 100.0) if e0 > 1e-12 else 0.0
        savings.append(sav)

    best_sav_i = max(range(n_sets), key=lambda i: savings[i]) if n_sets else 0
    sav_colors = [TEAL["links"] if i == best_sav_i else "#9CD8D0" for i in range(n_sets)]

    ax_left = axes[0]
    _style_cli_axis(ax_left, "Набір кутів", "Зниження енергії, %", "Економія відносно z = 0")
    bars_l = ax_left.bar(
        x_pos,
        savings,
        width=0.52,
        color=sav_colors,
        edgecolor="#006A60",
        linewidth=0.85,
        zorder=3,
    )
    sav_min = min(0.0, *(savings or [0.0]))
    sav_max = max(10.0, *(savings or [10.0]))
    ax_left.set_ylim(sav_min * 1.15, sav_max * 1.24)
    ax_left.axhline(0.0, color="#6B7280", linewidth=0.75, zorder=2)
    ax_left.set_xticks(x_pos)
    ax_left.set_xticklabels(
        labels,
        fontsize=7.6 if use_rot else 8.2,
        fontweight="semibold",
        rotation=20 if use_rot else 0,
        ha="right" if use_rot else "center",
    )
    for i, (bar, v) in enumerate(zip(bars_l, savings)):
        y_off = 4 if v >= 0 else -11
        ax_left.annotate(
            f"{v:.0f}%",
            (bar.get_x() + bar.get_width() / 2.0, v),
            xytext=(0, y_off),
            textcoords="offset points",
            ha="center",
            va="bottom" if v >= 0 else "top",
            fontsize=7.6,
            fontweight="bold" if i == best_sav_i else "normal",
            color=TEAL["links"] if i == best_sav_i else "#333640",
            zorder=5,
        )

    # Права панель: E* / |ΔV| (якщо є |ΔV| > 0) або час виконання (якщо g = 0 / всі ΔV = 0)
    ax_right = axes[1]
    is_vertical = angle_series.base_setup.get_g() > 0.0
    valid_ratios = [
        (i, float(e.run.result.optimal_energy) / float(e.delta_v_bound))
        for i, e in enumerate(entries)
        if e.delta_v_bound > 1e-6
    ]

    if is_vertical and valid_ratios:
        _style_cli_axis(ax_right, "Набір кутів", "Відношення E* / |ΔV|", "Наближення до межі |ΔV|")
        ax_right.axhline(1.0, color=COLOR_VELOCITY, linestyle="--", linewidth=1.4, zorder=2)

        ratio_map = dict(valid_ratios)
        max_r = max(1.15, *(r for _, r in valid_ratios))
        ax_right.set_ylim(0.0, max_r * 1.24)

        for i in range(n_sets):
            if i not in ratio_map:
                ax_right.annotate(
                    "ΔV = 0",
                    (x_pos[i], 0.0),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.4,
                    color="#64748B",
                    zorder=5,
                )
                continue
            r_val = ratio_map[i]
            below_bound = r_val < 1.0 - 1e-6
            bar_col = COLOR_TORQUE_AFTER if below_bound else "#86CDC3"
            edge_col = "#0A365C" if below_bound else "#006A60"
            bar_r = ax_right.bar(
                [x_pos[i]],
                [r_val],
                width=0.52,
                color=bar_col,
                edgecolor=edge_col,
                linewidth=0.85,
                zorder=3,
            )[0]
            ax_right.annotate(
                f"{r_val:.2f}×",
                (bar_r.get_x() + bar_r.get_width() / 2.0, r_val),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold" if below_bound else "normal",
                color=COLOR_TORQUE_AFTER if below_bound else "#333640",
                zorder=5,
            )

        ax_right.set_xlim(-0.55, n_sets - 0.45)
        ax_right.set_xticks(x_pos)
        ax_right.set_xticklabels(
            labels,
            fontsize=7.6 if use_rot else 8.2,
            fontweight="semibold",
            rotation=20 if use_rot else 0,
            ha="right" if use_rot else "center",
        )
    else:
        times = [float(e.run.result.elapsed_time) for e in entries]
        best_t_i = min(range(n_sets), key=lambda i: times[i]) if n_sets else 0
        t_colors = [TEAL["links"] if i == best_t_i else "#9CD8D0" for i in range(n_sets)]
        _style_cli_axis(ax_right, "Набір кутів", "Час виконання, с", "Час оптимізації")
        bars_r = ax_right.bar(
            x_pos,
            times,
            width=0.52,
            color=t_colors,
            edgecolor="#006A60",
            linewidth=0.85,
            zorder=3,
        )
        t_max = max(times) if times else 1.0
        ax_right.set_ylim(0.0, t_max * 1.24 if t_max > 0 else 1.0)
        ax_right.set_xticks(x_pos)
        ax_right.set_xticklabels(
            labels,
            fontsize=7.6 if use_rot else 8.2,
            fontweight="semibold",
            rotation=20 if use_rot else 0,
            ha="right" if use_rot else "center",
        )
        for i, (bar, v) in enumerate(zip(bars_r, times)):
            ax_right.annotate(
                _fmt_time_short(v),
                (bar.get_x() + bar.get_width() / 2.0, v),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold" if i == best_t_i else "normal",
                color=TEAL["links"] if i == best_t_i else "#333640",
                zorder=5,
            )

    return "angles_compare_efficiency.png", fig

"""Кінематика дволанкового маніпулятора.

Кут кожної ланки на фазі тривалістю T задається сумою кубічного полінома
та скінченного тригонометричного ряду (Δ — час від початку фази):

    α(Δ) = c0 + c1·Δ + c2·Δ² + c3·Δ³ + Σ_k [ a_k·cos(k·ω·Δ) + b_k·sin(k·ω·Δ) ],   ω = 2π/T.

Коефіцієнти c0..c3 не є вільними: вони обчислюються з a_k, b_k так, щоб виконувались
крайові умови α(0) = α_start, α(T) = α_end та нульові швидкості на обох кінцях фази.
Вільні змінні оптимізації — лише a_k і b_k.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class PhaseKinematics:
    """Кути, кутові швидкості та прискорення обох ланок на сітці часу t."""

    t: np.ndarray  # локальний час фази, Δ від 0 до T
    alpha_1: np.ndarray  # α₁(Δ), рад
    d_alpha_1: np.ndarray  # α̇₁(Δ), рад/с
    dd_alpha_1: np.ndarray  # α̈₁(Δ), рад/с²
    alpha_2: np.ndarray  # α₂(Δ), рад
    d_alpha_2: np.ndarray  # α̇₂(Δ), рад/с
    dd_alpha_2: np.ndarray  # α̈₂(Δ), рад/с²


def compute_poly_coeffs(alpha_start, alpha_end, duration, a_k, b_k):
    """Обчислює залежні коефіцієнти кубічного полінома c0, c1, c2, c3.

    Формули випливають із умов α(0) = α_start, α(T) = α_end, α̇(0) = α̇(T) = 0.
    """
    if duration <= 0:
        raise ValueError("Тривалість фази має бути додатною.")
    if len(a_k) != len(b_k):
        raise ValueError("Масиви a_k і b_k мають бути однакової довжини.")

    k = np.arange(1, len(a_k) + 1)  # номери гармонік 1, 2, ..., n
    omega = 2.0 * np.pi / duration
    mu = alpha_end - alpha_start

    c_0 = alpha_start - np.sum(a_k)
    c_1 = -omega * np.sum(k * b_k)
    c_2 = (3.0 / duration**2) * (mu - duration * c_1)
    c_3 = -(2.0 / (3.0 * duration)) * c_2
    return float(c_0), float(c_1), float(c_2), float(c_3)


def compute_link_kinematics(t, alpha_start, alpha_end, duration, a_k, b_k):
    """Обчислює α(Δ), α̇(Δ), α̈(Δ) однієї ланки в усіх моментах часу з масиву t."""
    t = np.asarray(t, dtype=float)
    c_0, c_1, c_2, c_3 = compute_poly_coeffs(alpha_start, alpha_end, duration, a_k, b_k)

    # Кубічний поліном і його похідні
    alpha = c_0 + c_1 * t + c_2 * t**2 + c_3 * t**3
    d_alpha = c_1 + 2.0 * c_2 * t + 3.0 * c_3 * t**2
    dd_alpha = 2.0 * c_2 + 6.0 * c_3 * t

    # Додаємо гармоніки по одній
    omega = 2.0 * np.pi / duration
    for k in range(1, len(a_k) + 1):
        w = k * omega
        a = a_k[k - 1]
        b = b_k[k - 1]
        alpha = alpha + a * np.cos(w * t) + b * np.sin(w * t)
        d_alpha = d_alpha + w * (-a * np.sin(w * t) + b * np.cos(w * t))
        dd_alpha = dd_alpha - w**2 * (a * np.cos(w * t) + b * np.sin(w * t))

    return alpha, d_alpha, dd_alpha


def compute_phase_kinematics(t, phase, harmonics):
    """Кінематика обох ланок для заданої фази (phase — PhaseSpec, harmonics — PhaseHarmonics)."""
    t = np.asarray(t, dtype=float)
    ang = phase.angles
    alpha_1, d_alpha_1, dd_alpha_1 = compute_link_kinematics(
        t, ang.alpha_1_start, ang.alpha_1_end, phase.duration, harmonics.a_1, harmonics.b_1
    )
    alpha_2, d_alpha_2, dd_alpha_2 = compute_link_kinematics(
        t, ang.alpha_2_start, ang.alpha_2_end, phase.duration, harmonics.a_2, harmonics.b_2
    )
    return PhaseKinematics(t, alpha_1, d_alpha_1, dd_alpha_1, alpha_2, d_alpha_2, dd_alpha_2)


def compute_link_positions(alpha_1, alpha_2, manipulator):
    """Декартові координати шарнірів O₁, O₂ та захоплювача B.

    Вісь Y спрямована вгору, кути α₁, α₂ відлічуються від напряму вертикально вниз.
    Повертає два масиви xs, ys форми (3, M): рядки — точки O₁, O₂, B; стовпці — моменти часу.
    """
    x_0 = np.zeros_like(alpha_1)
    y_0 = np.zeros_like(alpha_1)

    x_1 = x_0 + manipulator.link_1_length * np.sin(alpha_1)
    y_1 = y_0 - manipulator.link_1_length * np.cos(alpha_1)

    x_2 = x_1 + manipulator.link_2_length * np.sin(alpha_2)
    y_2 = y_1 - manipulator.link_2_length * np.cos(alpha_2)

    return np.vstack([x_0, x_1, x_2]), np.vstack([y_0, y_1, y_2])

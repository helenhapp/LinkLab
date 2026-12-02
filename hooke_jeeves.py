"""Метод Хука-Дживса (пошук за зразком) для безумовної мінімізації."""

import numpy as np

from rosenbrock import OptimizationCancelled


def method_hooke_jeeves(
    func,
    x0,
    delta_init=None,
    epsilon=1e-4,
    max_iter=200,
    step_factor=0.5,
    verbose=False,
    should_stop=None,
    info=None,
):
    """Мінімізує функцію func(x) методом Хука-Дживса.

    Повертає кортеж (x_opt, f_opt, iterations) — у тому ж форматі, що й method_rosenbrock.
    """
    x_curr = np.array(x0, dtype=float)
    n = len(x_curr)
    if info is not None:
        info["converged"] = False
    if n == 0:
        if info is not None:
            info["converged"] = True
        return x_curr, float(func(x_curr)), 0

    if delta_init is None:
        delta = np.full(n, 0.1, dtype=float)
    elif np.ndim(delta_init) == 0:
        delta = np.full(n, float(delta_init), dtype=float)
    else:
        delta = np.array(delta_init, dtype=float)
        if len(delta) != n:
            raise ValueError("Довжина delta_init має збігатися з розмірністю x0.")

    if np.any(delta <= 0):
        raise ValueError("Початкові кроки delta_init мають бути додатними.")

    def check_stop() -> None:
        if should_stop is not None and should_stop():
            raise OptimizationCancelled()

    def exploratory_search(x_base: np.ndarray, f_base: float, d: np.ndarray) -> tuple[np.ndarray, float]:
        """Досліджуючий пошук по кожній координаті (+d_i / -d_i) з відсіканням машинного шуму."""
        x = x_base.copy()
        f_val = f_base
        eps_coord = 1e-12 * max(1.0, abs(f_base))
        for i in range(n):
            check_stop()

            # Крок вперед по осі i
            x_plus = x.copy()
            x_plus[i] += d[i]
            f_plus = float(func(x_plus))
            if f_plus < f_val - eps_coord:
                x = x_plus
                f_val = f_plus
                continue

            # Крок назад по осі i
            x_minus = x.copy()
            x_minus[i] -= d[i]
            f_minus = float(func(x_minus))
            if f_minus < f_val - eps_coord:
                x = x_minus
                f_val = f_minus
        return x, f_val

    check_stop()
    f_curr = float(func(x_curr))
    x_prev = x_curr.copy()

    if verbose:
        print(f"Хук-Дживс старт: f(x0) = {f_curr:.6f}, max(delta) = {float(np.max(delta)):.2e}")

    iteration = 0
    while iteration < max_iter and float(np.max(delta)) >= epsilon:
        check_stop()
        iteration += 1
        f_tol = max(1e-12, 0.1 * epsilon * max(1.0, abs(f_curr)))

        # Пошук за зразком, лише якщо попередній крок змінив базисну точку
        pattern_accepted = False
        if not np.array_equal(x_curr, x_prev):
            x_p = 2.0 * x_curr - x_prev
            f_p = float(func(x_p))
            x_next, f_next = exploratory_search(x_p, f_p, delta)
            if f_curr - f_next > f_tol:
                x_prev = x_curr.copy()
                x_curr = x_next
                f_curr = f_next
                pattern_accepted = True

        # Якщо пошук за зразком не дав значущого покращення — досліджуючий пошук навколо базисної
        if not pattern_accepted:
            x_next, f_next = exploratory_search(x_curr, f_curr, delta)
            if f_curr - f_next > f_tol:
                x_prev = x_curr.copy()
                x_curr = x_next
                f_curr = f_next
            else:
                delta = delta * step_factor
                x_prev = x_curr.copy()
                
        if verbose:
            print(f"  ітерація {iteration}: f = {f_curr:.6f}, max(delta) = {float(np.max(delta)):.2e}")

    if info is not None:
        info["converged"] = bool(float(np.max(delta)) < epsilon)  # крок зменшився до точності
    return x_curr, f_curr, iteration

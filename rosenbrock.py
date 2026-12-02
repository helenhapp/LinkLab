"""Метод Розенброка (метод обертання координат) для безумовної мінімізації без похідних.

Ідея методу. Є система n ортонормованих напрямків p_1..p_n (спершу — координатні осі).
На кожній ітерації:
  1. по черзі вздовж кожного напрямку p_j шукається мінімум функції (одномірний пошук),
     і ми переходимо в знайдену точку, якщо вона покращує значення функції;
     λ_j — пройдена відстань уздовж p_j;
  2. нові напрямки будуються так, щоб перший був спрямований уздовж сумарного зсуву
     за ітерацію: A_i = λ_i·p_i + λ_{i+1}·p_{i+1} + ... + λ_n·p_n;
  3. A_1..A_n ортогоналізуються (тут — через QR-розклад, він же — стійка форма
     процедури Грама–Шмідта) і стають новою системою p_1..p_n.
Так напрямки "повертаються" вздовж яру цільової функції.
"""

from typing import Any

import time
import numpy as np
from scipy.optimize import minimize_scalar


class OptimizationCancelled(Exception):
    """Сигнал коректної зупинки оптимізації користувачем."""


def value_along_line(alpha, func, y, direction):
    """Значення функції в точці y + alpha * direction (функція від одного числа alpha)."""
    return func(y + alpha * direction)


def line_search(func, y, direction, window, xatol, max_line_iter):
    """Одномірна мінімізація func вздовж direction на відрізку alpha ∈ [−window, window].

    Використовується метод Брента з обмеженням відрізком (scipy, method="bounded"):
    він робить не більше max_line_iter ітерацій, тож кількість обчислень функції
    в одному пошуку обмежена. Повертає (alpha, значення функції в y + alpha*direction).
    """
    res: Any = minimize_scalar(
        value_along_line,
        args=(func, y, direction),
        bounds=(-window, window),
        method="bounded",
        options={"xatol": xatol, "maxiter": max_line_iter},
    )
    return float(res.x), float(res.fun)


def method_rosenbrock(func, x0, epsilon=1e-4, f_tol=None, max_iter=200, line_search_tol=1e-3,
                      max_line_iter=15, initial_step=0.1, window_factor=10.0, verbose=False, should_stop=None,
                      info=None):
    """Мінімізує функцію func(x) (x — numpy-вектор, результат — число) з початкової точки x0.

    Параметри:
      epsilon          — зупинка, коли зсув за ітерацію ||Δx|| менший за epsilon;
      f_tol            — відносна зупинка за зміною функції двічі поспіль;
                         якщо None, автоматично задається як max(1e-12, 0.01 · epsilon);
      max_iter         — максимальна кількість ітерацій;
      line_search_tol  — точність одномірного пошуку відносно його вікна;
      max_line_iter    — ліміт ітерацій одного одномірного пошуку;
      initial_step     — максимальний масштаб кроку; вікно пошуку = window_factor · step.

    info             — необов'язковий словник; method_rosenbrock записує в info["converged"] = True,
                       якщо зупинка настала за критерієм точності (а не за ліміту max_iter).

    Повертає (x_opt, f_opt, кількість ітерацій).
    """
    if info is not None:
        info["converged"] = False
    if f_tol is None:
        f_tol = max(1e-12, 0.01 * float(epsilon))
    x_curr = np.array(x0, dtype=float)
    
    n = len(x_curr)
    f_curr = float(func(x_curr))

    if n == 0:  # нема змінних — нема що оптимізувати
        if info is not None:
            info["converged"] = True
        return x_curr, f_curr, 0

    p = np.eye(n)  # рядок p[j] — j-й напрямок; спершу координатні осі
    step = initial_step  # поточний масштаб кроку
    small_f_streak = 0  # скільки ітерацій поспіль функція майже не змінювалась
    iterations = 0

    if verbose:
        print("Старт: f(x) = " + format(f_curr, ".5f"))

    last_yield = time.perf_counter()

    for k in range(max_iter):
        if should_stop is not None and should_stop():
            raise OptimizationCancelled()
        iterations = k + 1
        y = x_curr.copy()  # поточна точка всередині ітерації
        f_y = f_curr
        lambdas = np.zeros(n)  # λ_j — пройдена відстань уздовж p[j]

        window = window_factor * step
        xatol = max(line_search_tol * window, 1e-12)

        # 1. Одномірний пошук послідовно вздовж кожного напрямку
        for j in range(n):
            if should_stop is not None:
                if should_stop():
                    raise OptimizationCancelled()
                now = time.perf_counter()
                if now - last_yield >= 0.025:
                    time.sleep(0.001)  # віддає GIL головному потоку Qt для плавного спінера й таймера
                    last_yield = time.perf_counter()

            alpha, f_alpha = line_search(func, y, p[j], window, xatol, max_line_iter)
            min_drop = f_tol * max(1.0, abs(f_y))
            if f_alpha < f_y - min_drop:
                lambdas[j] = alpha
                y = y + alpha * p[j]
                f_y = f_alpha

        x_next = y
        norm_diff = float(np.linalg.norm(x_next - x_curr))
        f_diff = abs(f_curr - f_y)

        if verbose:
            print("Ітерація " + format(iterations, "3d") + " | f(x) = " + format(f_y, ".5f")
                  + " | df = " + format(f_diff, ".2e") + " | ||dx|| = " + format(norm_diff, ".2e")
                  + " | step = " + format(step, ".2e"))

        # Жоден напрямок не дав покращення, а вікно пошуку ще велике — звужуємо вікно
        if norm_diff == 0.0 and step > epsilon:
            step = max(step * 0.25, epsilon)
            continue

        x_curr = x_next
        f_curr = f_y

        # 2. Умови зупинки
        if f_diff < f_tol * max(1.0, abs(f_curr)):
            small_f_streak += 1
        else:
            small_f_streak = 0
        if norm_diff < epsilon or small_f_streak >= 2:
            if info is not None:
                info["converged"] = True
            break

        # Підлаштовуємо вікно пошуку під масштаб останнього зсуву
        step = float(np.clip(norm_diff, epsilon, initial_step))

        # 3. Нові напрямки: A_i = λ_i·p_i + ... + λ_n·p_n.
        #    Якщо λ_i практично нуль, залишаємо старий напрямок p_i.
        max_lambda = float(np.max(np.abs(lambdas)))
        tiny = max(1e-12, 1e-8 * max_lambda)

        A = np.zeros((n, n))
        for i in range(n):
            if abs(lambdas[i]) <= tiny:
                A[i] = p[i]
            else:
                # Сума λ_j·p_j за j від i до n−1: кожен рядок p[j] множиться на число λ_j,
                # потім рядки додаються (axis=0 — додавання "вздовж рядків").
                A[i] = np.sum(lambdas[i:, None] * p[i:], axis=0)

        # Ортогоналізація: стовпці Q — ортонормований базис, що відповідає стовпцям A.T
        q_matrix, _ = np.linalg.qr(A.T)
        p = q_matrix.T

    return x_curr, f_curr, iterations

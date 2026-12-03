"""Параметрична оптимізація руху та пасивних приводів.

Загальна схема. Змінні оптимізації зібрані в один вектор x:

    x = [ гармоніки фази 1 (4n чисел), гармоніки фази 2 (4n чисел), параметри приводу 1 (c, θ, k),
          параметри приводу 2 (c, θ, k) ]

(фази й приводи, яких немає в експерименті, у векторі відсутні).

Мінімізується сумарна енергія E(x). Обмеження на параметри приводів (область Ω)
враховуються точним синусоїдальним відображенням:

    x_j(u_j) = lo_j + 0.5 · (hi_j − lo_j) · (1 + sin(u_j)),

що гарантує x_j ∈ [lo_j, hi_j] для будь-якого u_j ∈ ℝ без штрафів.
Необов'язкові обмеження на рух враховуються методом зовнішніх штрафних функцій:

    min  E(x(u)) + r · V(x(u)),     r = r_0, r_0·β, r_0·β², ...

де V — штраф за порушення обмежень на рух (якщо обмежень на рух немає, задача
розв'язується за один прохід обраним методом безумовної мінімізації).

Порядок у файлі:
  1. FastPhaseEnergy — швидкий розрахунок енергії однієї фази;
  2. допоміжні функції для вектора x, меж і штрафів;
  3. класи EnergyProblem, BoxTransform і PenaltyFunction — цільова функція для оптимізатора;
  4. optimize_operation — головна функція.
"""

import time

import numpy as np

from dynamics import (ReducedCoefficients, active_torques, actuator_power,
                      compute_phase_energies, compute_total_energy, drive_torques)
from models import (ExperimentResult, PassiveDrive, PhaseHarmonics, disabled_drive,
                    drive_from_array, harmonics_from_array, zero_harmonics)

from scipy.optimize import minimize

from hooke_jeeves import method_hooke_jeeves
from rosenbrock import OptimizationCancelled, method_rosenbrock

VALID_METHODS = ("rosenbrock", "hooke_jeeves", "powell")
VALID_HARMONIC_SCALINGS = ("none", "inv_k", "inv_k2")
HARMONIC_SCALING_POWERS = {"none": 0.0, "inv_k": 1.0, "inv_k2": 2.0}
HARMONIC_SCALING_LABELS = {
    "none": "Вимкнено (1)",
    "inv_k": "Помірне (1/k)",
    "inv_k2": "Прискорення (1/k²)",
}

NO_DRIVES = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # [c1, θ1, k1, c2, θ2, k2] для вимкнених приводів


# ---------------------------------------------------------------------------
# 1. Швидкий розрахунок енергії однієї фази
# ---------------------------------------------------------------------------
def range_excess(values, bounds):
    """Квадрат відносного виходу значень за діапазон (lo, hi); 0, якщо обмеження немає."""
    if bounds is None:
        return 0.0
    lo, hi = bounds
    excess = max(lo - float(values.min()), float(values.max()) - hi, 0.0)
    return (excess / (hi - lo)) ** 2


def cap_excess(values, cap):
    """Квадрат відносного перевищення ліміту cap за модулем; 0, якщо обмеження немає."""
    if cap is None:
        return 0.0
    excess = max(float(np.max(np.abs(values))) - cap, 0.0)
    return (excess / cap) ** 2


def limit_violation(limits, al1, al2, dal1, dal2, u1, u2):
    """Безрозмірна міра порушення обмежень на рух на одній фазі V (0 — усе виконано)."""
    return (range_excess(al1, limits.alpha_1_range)
            + range_excess(al2, limits.alpha_2_range)
            + cap_excess(dal1, limits.max_d_alpha_1)
            + cap_excess(dal2, limits.max_d_alpha_2)
            + cap_excess(u1, limits.max_u_1)
            + cap_excess(u2, limits.max_u_2))


class FastPhaseEnergy:
    """Швидкий розрахунок енергії однієї фази для багатьох значень змінних.

    Оптимізатор викликає розрахунок енергії сотні тисяч разів. Щоб не рахувати щоразу
    cos(kωt) і sin(kωt), їх таблиці для всієї сітки часу обчислюються один раз у __init__.
    Розмір таблиць: (кількість точок часу) × (кількість гармонік n).
    Сума по гармоніках Σ_k a_k·cos(kωt_i) для всіх моментів часу одразу — це добуток
    матриці на вектор: cos_m @ a. Результат — масив значень у кожній точці сітки.
    Формули моментів ті самі, що в dynamics.py (використовуються ті самі функції).
    """

    def __init__(self, manipulator, phase, n_harmonics, num_points=200, g=9.81):
        if num_points < 2:
            raise ValueError("Кількість точок сітки num_points має бути не меншою за 2.")

        # Для складеної формули Сімпсона потрібна непарна кількість точок (парна к-ть інтервалів)
        n_pts = num_points if num_points % 2 == 1 else num_points + 1
        T = phase.duration
        self.T = T
        self.dt = T / (n_pts - 1)
        self.t = np.linspace(0.0, T, n_pts)
        
        self.t2 = self.t**2
        self.t3 = self.t**3

        angles = phase.angles
        self.a1_start = angles.alpha_1_start
        self.a2_start = angles.alpha_2_start
        self.mu_1 = angles.alpha_1_end - angles.alpha_1_start
        self.mu_2 = angles.alpha_2_end - angles.alpha_2_start

        # Таблиці базисних функцій: рядок — момент часу, стовпець — номер гармоніки k = 1..n
        k = np.arange(1, n_harmonics + 1)
        self.k_omega = k * (2.0 * np.pi / T)  # частоти k·ω
        arg = np.outer(self.t, self.k_omega)  # arg[i, k] = t_i · k·ω
        cos_m = np.cos(arg)
        sin_m = np.sin(arg)

        self.cos_m = cos_m  # cos(kωt)
        self.sin_m = sin_m  # sin(kωt)
        self.d_cos_a = -sin_m * self.k_omega  # похідна від cos(kωt) за t
        self.d_sin_b = cos_m * self.k_omega  # похідна від sin(kωt) за t
        self.dd_cos_a = -cos_m * self.k_omega**2  # друга похідна від cos(kωt)
        self.dd_sin_b = -sin_m * self.k_omega**2  # друга похідна від sin(kωt)

        self.coef = ReducedCoefficients(manipulator, phase.payload_mass, g)

    def link_motion(self, a_start, mu, a, b):
        """α(t), α̇(t), α̈(t) однієї ланки на сітці; a, b — гармоніки цієї ланки."""
        T = self.T
        # Залежні коефіцієнти полінома (див. kinematics.compute_poly_coeffs)
        c_0 = a_start - a.sum()
        c_1 = -np.dot(self.k_omega, b)
        c_2 = (3.0 / T**2) * (mu - T * c_1)
        c_3 = -(2.0 / (3.0 * T)) * c_2

        alpha = c_0 + c_1 * self.t + c_2 * self.t2 + c_3 * self.t3 + self.cos_m @ a + self.sin_m @ b
        d_alpha = (c_1 + 2.0 * c_2 * self.t + 3.0 * c_3 * self.t2
                   + self.d_cos_a @ a + self.d_sin_b @ b)
        dd_alpha = 2.0 * c_2 + 6.0 * c_3 * self.t + self.dd_cos_a @ a + self.dd_sin_b @ b
        return alpha, d_alpha, dd_alpha

    def evaluate(self, a1, b1, a2, b2, drives, limits):
        """Повертає (енергія фази E, порушення обмежень на рух V).

        a1, b1, a2, b2 — гармоніки ланок 1 і 2; drives — список [c1, θ1, k1, c2, θ2, k2];
        limits — TrajectoryLimits або None (тоді V = 0).
        """
        al1, dal1, ddal1 = self.link_motion(self.a1_start, self.mu_1, a1, b1)
        al2, dal2, ddal2 = self.link_motion(self.a2_start, self.mu_2, a2, b2)

        c1, th1, k1, c2, th2, k2 = drives
        p1, p2 = drive_torques(al1, dal1, al2, dal2, c1, th1, k1, c2, th2, k2)
        u1, u2 = active_torques(self.coef, al1, dal1, ddal1, al2, dal2, ddal2, p1, p2)

        # Інтеграл потужності за складеною формулою Сімпсона на рівномірній сітці
        power = actuator_power(u1, u2, dal1, dal2)
        energy = float(
            (self.dt / 3.0)
            * (power[0] + power[-1] + 4.0 * power[1:-1:2].sum() + 2.0 * power[2:-2:2].sum())
        )

        violation = 0.0
        if limits is not None:
            violation = limit_violation(limits, al1, al2, dal1, dal2, u1, u2)
        return energy, violation


# ---------------------------------------------------------------------------
# 2. Вектор змінних x, межі, масштаби, штраф
# ---------------------------------------------------------------------------
def pack_params(harmonics_list, drive_1=None, drive_2=None):
    """Збирає гармоніки всіх фаз і (за наявності) параметри приводів в один вектор x."""
    parts = []
    for harmonics in harmonics_list:
        parts.append(harmonics.to_array())
    if drive_1 is not None:
        parts.append(drive_1.to_array())
    if drive_2 is not None:
        parts.append(drive_2.to_array())

    if len(parts) == 0:
        return np.array([])
    return np.concatenate(parts)


def unpack_params(x, num_phases, n_harmonics, use_drive_1, use_drive_2):
    """Розпаковує вектор x у (список PhaseHarmonics, привід 1, привід 2). Обернена до pack_params."""
    phase_size = 4 * n_harmonics
    idx = 0

    harmonics_list = []
    for i in range(num_phases):
        harmonics_list.append(harmonics_from_array(x[idx:idx + phase_size], n_harmonics))
        idx += phase_size

    drive_1 = disabled_drive()
    if use_drive_1:
        drive_1 = drive_from_array(x[idx:idx + 3])
        idx += 3

    drive_2 = disabled_drive()
    if use_drive_2:
        drive_2 = drive_from_array(x[idx:idx + 3])

    return harmonics_list, drive_1, drive_2


def build_bounds_map(num_phases, n_harmonics, drive_1_setup, drive_2_setup):
    """Список (індекс у x, нижня межа, верхня межа) для параметрів увімкнених приводів."""
    bounds_map = []
    idx = num_phases * 4 * n_harmonics  # параметри приводів лежать у x після гармонік

    for drive_setup in (drive_1_setup, drive_2_setup):
        if drive_setup is not None:
            for lo, hi in drive_setup.bounds_list():
                bounds_map.append((idx, lo, hi))
                idx += 1
    return bounds_map


def build_scales(vector_len, bounds_map, num_phases=0, n_harmonics=0, harmonic_scaling="none"):
    """Масштаби змінних: 1 / k^p для гармонік (залежно від harmonic_scaling) і hi − lo для приводів."""
    scales = np.ones(vector_len)
    power = HARMONIC_SCALING_POWERS.get(harmonic_scaling, 0.0)
    if power > 0.0 and num_phases > 0 and n_harmonics > 0:
        k_vals = np.arange(1, n_harmonics + 1, dtype=float)
        phase_scale = np.tile(1.0 / (k_vals ** power), 4)  # [a_1, b_1, a_2, b_2]
        phase_size = 4 * n_harmonics
        for p_i in range(num_phases):
            start = p_i * phase_size
            scales[start:start + phase_size] = phase_scale
    for idx, lo, hi in bounds_map:
        if hi > lo:
            scales[idx] = hi - lo
    return scales


def compute_penalty(x, bounds_map):
    """Квадратичний штраф P(x) за вихід параметрів приводів за межі Ω.

    Вихід за межі міряється у частках ширини діапазону (hi − lo), тож c, θ і k
    мають однакову вагу незалежно від одиниць виміру.
    """
    penalty = 0.0
    for idx, lo, hi in bounds_map:
        width = hi - lo
        if width <= 0:
            width = 1.0
        value = x[idx]
        if value < lo:
            penalty += ((lo - value) / width) ** 2
        elif value > hi:
            penalty += ((value - hi) / width) ** 2
    return penalty


# ---------------------------------------------------------------------------
# 3. Цільова функція для оптимізатора
# ---------------------------------------------------------------------------
class EnergyProblem:
    """Енергія та порушення обмежень на рух для повного вектора змінних x."""

    def __init__(self, setup, n_harmonics):
        phases = setup.get_phases()
        self.n = n_harmonics
        self.num_phases = len(phases)
        self.phase_size = 4 * n_harmonics  # кількість гармонік-змінних однієї фази
        self.d_offset = self.num_phases * self.phase_size  # з цього індексу в x починаються приводи
        self.use_drive_1 = setup.drive_1 is not None
        self.use_drive_2 = setup.drive_2 is not None
        self.limits = setup.limits
        self.eval_count = 0  # скільки разів обчислювалась цільова функція
        self.convergence_history = []  # пари (eval_count, найкраща допустима енергія E)
        self._best_feasible_energy = None
        self._last_recorded_energy = None
        
        # Таблиці базисних функцій обчислюються один раз для кожної фази
        self.evaluators = []
        for phase in phases:
            evaluator = FastPhaseEnergy(setup.manipulator, phase, n_harmonics,
                                        setup.num_points, setup.get_g())
            self.evaluators.append(evaluator)

    def read_drives(self, x):
        """Витягує з x параметри приводів як список [c1, θ1, k1, c2, θ2, k2] (нулі для вимкнених)."""
        drives = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        idx = self.d_offset
        if self.use_drive_1:
            drives[0:3] = x[idx:idx + 3]
            idx += 3
        if self.use_drive_2:
            drives[3:6] = x[idx:idx + 3]
        return drives

    def evaluate(self, x):
        """Повертає (сумарна енергія E, сумарне порушення обмежень V) для вектора x."""
        self.eval_count += 1
        n = self.n
        drives = self.read_drives(x)

        total_energy = 0.0
        total_violation = 0.0
        for i in range(self.num_phases):
            s = i * self.phase_size  # початок гармонік i-ї фази в x
            a1 = x[s:s + n]
            b1 = x[s + n:s + 2 * n]
            a2 = x[s + 2 * n:s + 3 * n]
            b2 = x[s + 3 * n:s + 4 * n]
            energy, violation = self.evaluators[i].evaluate(a1, b1, a2, b2, drives, self.limits)
            total_energy += energy
            total_violation += violation

        if total_violation <= 1e-12:
            e_val = float(total_energy)
            if self._best_feasible_energy is None or e_val < self._best_feasible_energy:
                self._best_feasible_energy = e_val
                if (
                    self._last_recorded_energy is None
                    or (self._last_recorded_energy - e_val)
                    >= 1e-4 * max(1.0, abs(self._last_recorded_energy))
                ):
                    self.convergence_history.append((self.eval_count, e_val))
                    self._last_recorded_energy = e_val

        return total_energy, total_violation


def build_free_mask(num_phases, n_harmonics, drive_1_setup, drive_2_setup, include_harmonics=True):
    """Булева маска вільних (оптимізованих) індексів повного вектора x."""
    mask = [include_harmonics] * (num_phases * 4 * n_harmonics)
    for drive_setup in (drive_1_setup, drive_2_setup):
        if drive_setup is not None:
            mask.extend(drive_setup.optimize_flags())
    return np.array(mask, dtype=bool)


class BoxTransform:
    """Перетворення між фізичним вектором x і необмеженими координатами u.

    - Необмежені змінні (гармоніки): лінійне масштабування x_j = u_j · scale_j.
    - Обмежені змінні (параметри приводів у [lo, hi]): синусоїдальне відображення
          x_j(u_j) = lo + 0.5 · (hi − lo) · (1 + sin(u_j)),
      яке гарантує x_j ∈ [lo, hi] для будь-якого u_j ∈ ℝ і точно досягає меж
      при u_j = ±π/2.
    """

    def __init__(self, x_base, free_idx, bounds_map, scales):
        self.x_base = x_base.copy()
        self.free_idx = np.asarray(free_idx, dtype=int)

        bounds_dict = {}
        for idx, lo, hi in bounds_map:
            bounds_dict[idx] = (float(lo), float(hi))

        unb_local = []
        unb_global = []
        unb_scales = []
        bnd_local = []
        bnd_global = []
        bnd_lo = []
        bnd_hi = []

        for local_i, global_i in enumerate(self.free_idx):
            g_i = int(global_i)
            if g_i in bounds_dict:
                lo, hi = bounds_dict[g_i]
                bnd_local.append(local_i)
                bnd_global.append(g_i)
                bnd_lo.append(lo)
                bnd_hi.append(hi)
            else:
                unb_local.append(local_i)
                unb_global.append(g_i)
                unb_scales.append(float(scales[g_i]))

        self.unb_local = np.array(unb_local, dtype=int)
        self.unb_global = np.array(unb_global, dtype=int)
        self.unb_scales = np.array(unb_scales, dtype=float)

        self.bnd_local = np.array(bnd_local, dtype=int)
        self.bnd_global = np.array(bnd_global, dtype=int)
        self.bnd_lo = np.array(bnd_lo, dtype=float)
        self.bnd_hi = np.array(bnd_hi, dtype=float)
        self.bnd_half = 0.5 * (self.bnd_hi - self.bnd_lo)

    def encode(self, x):
        """Перетворює стартовий фізичний вектор x у координати оптимізатора u."""
        u = np.zeros(len(self.free_idx), dtype=float)
        if len(self.unb_local) > 0:
            u[self.unb_local] = x[self.unb_global] / self.unb_scales
        if len(self.bnd_local) > 0:
            width = self.bnd_hi - self.bnd_lo
            safe_width = np.where(width > 0.0, width, 1.0)
            s = 2.0 * (x[self.bnd_global] - self.bnd_lo) / safe_width - 1.0
            s = np.where(width > 0.0, np.clip(s, -1.0, 1.0), 0.0)
            u[self.bnd_local] = np.arcsin(s)
        return u

    def decode(self, u):
        """Відновлює повний вектор x із координат u (гарантує x ∈ Ω для приводів)."""
        x = self.x_base.copy()
        if len(self.unb_local) > 0:
            x[self.unb_global] = u[self.unb_local] * self.unb_scales
        if len(self.bnd_local) > 0:
            mapped = self.bnd_lo + self.bnd_half * (1.0 + np.sin(u[self.bnd_local]))
            x[self.bnd_global] = np.clip(mapped, self.bnd_lo, self.bnd_hi)
        return x


class PenaltyFunction:
    """Функція f(u) = E(x(u)) + r·V(x(u)) у координатах оптимізатора u.

    Оптимізатор змінює лише вільні координати через BoxTransform
    (межі приводів Ω виконуються автоматично, зафіксовані змінні беруться з x_base).
    """

    def __init__(self, problem, transform, r):
        self.problem = problem
        self.transform = transform
        self.r = r

    def evaluate(self, u):
        """Повертає (E, r·V)."""
        x = self.transform.decode(u)
        energy, violation = self.problem.evaluate(x)
        penalty = self.r * violation
        return energy, penalty

    def value(self, u):
        """Значення f(u) — саме його мінімізує обраний метод пошуку."""
        energy, penalty = self.evaluate(u)
        return energy + penalty
    

def _method_powell(func, x0, epsilon=1e-4, max_iter=200, verbose=False, should_stop=None):
    """Безумовна мінімізація методом Пауелла із підтримкою зупинки."""
    u0 = np.asarray(x0, dtype=float).copy()
    f0 = float(func(u0))
    if u0.size == 0:
        return u0, f0, 0, True

    def wrapped(u_vec):
        if should_stop is not None and should_stop():
            raise OptimizationCancelled()
        return float(func(np.asarray(u_vec, dtype=float)))

    res = minimize(
        wrapped,
        u0,
        method="Powell",
        options={
            "xtol": float(epsilon),
            "ftol": float(epsilon),
            "maxiter": int(max_iter),
            "disp": bool(verbose),
        },
    )
    if should_stop is not None and should_stop():
        raise OptimizationCancelled()

    u_opt = np.atleast_1d(np.asarray(res.x, dtype=float))
    f_opt = float(res.fun)
    iterations = int(getattr(res, "nit", 0) or 0)
    converged = bool(res.success and np.isfinite(f_opt))

    f_tol = max(1e-12, 0.01 * float(epsilon))
    if not np.isfinite(f_opt) or f_opt >= f0 - f_tol * max(1.0, abs(f0)):
        return u0, f0, iterations, converged
    return u_opt, f_opt, iterations, converged


def _solve_subproblem(func, u, epsilon, max_iter, options):
    """Запускає обраний метод мінімізації в масштабованих координатах u.
    Повертає (u_opt, f_opt, iterations, converged).
    """
    method = options.method
    if method == "rosenbrock":
        info = {}
        u_opt, f_opt, iterations = method_rosenbrock(
            func, u, epsilon=epsilon, max_iter=max_iter,
            line_search_tol=options.line_search_tol, verbose=options.verbose,
            should_stop=options.should_stop, info=info,
        )
        converged = bool(np.isfinite(f_opt) and info["converged"])
        return u_opt, f_opt, iterations, converged

    if method == "hooke_jeeves":
        info = {}
        u_opt, f_opt, iterations = method_hooke_jeeves(
            func, u, delta_init=options.hj_delta, epsilon=epsilon, max_iter=max_iter,
            verbose=options.verbose, should_stop=options.should_stop, info=info,
        )
        converged = bool(np.isfinite(f_opt) and info["converged"])
        return u_opt, f_opt, iterations, converged

    if method == "powell":
        return _method_powell(
            func, u, epsilon=epsilon, max_iter=max_iter,
            verbose=options.verbose, should_stop=options.should_stop,
        )

    raise ValueError(f"Невідомий метод оптимізації: {method!r}. Доступні: {VALID_METHODS}.")


def minimize_with_penalty(problem, x_base, free_mask, bounds_map, scales, constrained,
                          epsilon, max_iter, options):
    """Мінімізує енергію з синусоїдальним відображенням меж приводів Ω
    та (за наявності обмежень на рух) методом зовнішніх штрафних функцій.
    Повертає (повний вектор x, кількість ітерацій, converged).
    """
    free_idx = np.flatnonzero(free_mask)
    if len(free_idx) == 0:
        return x_base.copy(), 0, True

    transform = BoxTransform(x_base, free_idx, bounds_map, scales)
    u = transform.encode(x_base)

    if not constrained:
        function = PenaltyFunction(problem, transform, 0.0)
        u, f_opt, iterations, converged = _solve_subproblem(
            function.value, u, epsilon, max_iter, options,
        )
        return transform.decode(u), iterations, converged

    total_iterations = 0
    r = options.r_0
    converged = False
    for penalty_step in range(options.max_penalty_iter):
        if options.should_stop is not None and options.should_stop():
            raise OptimizationCancelled()

        if options.verbose:
            print("--- Штрафна ітерація " + str(penalty_step + 1) + " (r = " + format(r, "g") + ") ---")

        function = PenaltyFunction(problem, transform, r)
        u, f_opt, iterations, step_converged = _solve_subproblem(
            function.value, u, epsilon, max_iter, options,
        )
        total_iterations += iterations

        # Зупиняємось, коли відносне порушення √V не перевищує constraint_tol (за замовч. 0.1%).
        # Величина r·V не є мірою допустимості (вона росте разом із r), тому її не використовуємо.
        x_curr = transform.decode(u)
        energy, violation = problem.evaluate(x_curr)
        penalty = r * violation
        if options.verbose:
            print("Штраф r·V = " + format(penalty, ".2e") + ", V = " + format(violation, ".2e"))
        feasible = violation <= options.constraint_tol ** 2
        if np.isfinite(energy) and feasible:
            converged = step_converged
            break
        # Повертаємо u у головний період [-π/2, π/2] перед наступним штрафним кроком
        u = transform.encode(x_curr)
        r = r * options.beta

    return transform.decode(u), total_iterations, converged


# ---------------------------------------------------------------------------
# 4. Налаштування й головні функції
# ---------------------------------------------------------------------------
class OptimizerOptions:
    """Налаштування оптимізатора."""

    def __init__(self, epsilon=1e-4, line_search_tol=1e-3, r_0=10.0, beta=10.0, max_iter=200,
                 max_penalty_iter=6, constraint_tol=1e-3, warm_start_drives=True, warm_start_max_iter=60,
                 restarts=0, seed=None, start_scale=0.1, verbose=False, should_stop=None,
                 on_progress=None, method="rosenbrock", hj_delta=0.1, harmonic_scaling="none"):
        if method not in VALID_METHODS:
            raise ValueError(f"Невідомий метод оптимізації: {method!r}. Доступні: {VALID_METHODS}.")
        if harmonic_scaling not in VALID_HARMONIC_SCALINGS:
            raise ValueError(
                f"Невідомий режим масштабування гармонік: {harmonic_scaling!r}. "
                f"Доступні: {VALID_HARMONIC_SCALINGS}."
            )
        self.epsilon = epsilon  # точність у масштабованих координатах
        self.line_search_tol = line_search_tol  # точність одномірного пошуку (Розенброк)
        self.r_0 = r_0  # початковий коефіцієнт штрафу
        self.beta = beta  # множник зростання штрафу
        self.max_iter = max_iter  # максимум ітерацій на один штрафний крок
        self.max_penalty_iter = max_penalty_iter  # кількість зовнішніх штрафних ітерацій
        self.constraint_tol = constraint_tol  # допустиме відносне порушення обмежень на рух (√V)
        self.warm_start_drives = warm_start_drives  # попередньо налаштувати приводи при нульових гармоніках
        self.warm_start_max_iter = warm_start_max_iter  # ітерацій на етапі warm start приводів
        self.restarts = restarts  # додаткові випадкові старти (0 — лише детермінований)
        self.seed = seed  # зерно випадкових стартів (None — щоразу нове)
        self.start_scale = start_scale  # σ випадкових гармонік, рад (для k-ї гармоніки ділиться на k)
        self.verbose = verbose  # друкувати хід оптимізації
        self.should_stop = should_stop  # функція () -> bool для зупинки з інтерфейсу
        self.on_progress = on_progress
        self.method = method  # "rosenbrock", "hooke_jeeves" або "powell"
        self.hj_delta = hj_delta  # початковий крок Хука-Дживса в масштабованих координатах
        self.harmonic_scaling = harmonic_scaling  # "none" (1), "inv_k" (1/k) або "inv_k2" (1/k²)


def build_baseline_result(setup):
    """Базовий результат до оптимізації: кубічний поліном (n = 0) без пасивних приводів."""
    phases = setup.get_phases()
    harmonics_list = []
    for phase in phases:
        harmonics_list.append(zero_harmonics(0))
    phase_energies = compute_phase_energies(setup.manipulator, phases, harmonics_list,
                                            setup.num_points, None, None, setup.get_g())
    total = sum(phase_energies)
    return ExperimentResult(total, total, phase_energies, harmonics_list,
                            disabled_drive(), disabled_drive())


def evaluate_fixed_operation(setup, n_harmonics=0, harmonics_override=None):
    """Прямий розрахунок енергії для заданих гармонік z і поточних приводів (без оптимізації)."""
    time_start = time.perf_counter()
    manipulator = setup.manipulator
    phases = setup.get_phases()
    num_phases = len(phases)
    num_points = setup.num_points
    g = setup.get_g()

    zero_list = [zero_harmonics(n_harmonics) for _ in phases]
    if harmonics_override is not None:
        if len(harmonics_override) != num_phases:
            raise ValueError("harmonics_override має іншу кількість фаз.")
        harmonics_list = [h.padded(n_harmonics) for h in harmonics_override]
    else:
        harmonics_list = zero_list

    initial_energy = compute_total_energy(
        manipulator, phases, zero_list, num_points, None, None, g
    )

    drive_1_arg = setup.drive_1.initial if setup.drive_1 is not None else None
    drive_2_arg = setup.drive_2.initial if setup.drive_2 is not None else None
    phase_energies = compute_phase_energies(
        manipulator, phases, harmonics_list, num_points, drive_1_arg, drive_2_arg, g
    )

    drive_1_res = setup.drive_1.initial if setup.drive_1 is not None else disabled_drive()
    drive_2_res = setup.drive_2.initial if setup.drive_2 is not None else disabled_drive()

    return ExperimentResult(
        initial_energy=initial_energy,
        optimal_energy=sum(phase_energies),
        phase_energies=phase_energies,
        harmonics=harmonics_list,
        drive_1=drive_1_res,
        drive_2=drive_2_res,
        iterations=0,
        func_evals=1,
        elapsed_time=time.perf_counter() - time_start,
        starts=1,
        best_start=0,
        converged=True,
        start_energies=[],
        convergence_history=[],
        warm_iterations=0,
    )


def random_drive(rng, drive_setup):
    """Випадкові параметри приводу в межах Ω (зафіксовані параметри лишаються початковими)."""
    if drive_setup is None:
        return None
    c = (rng.uniform(drive_setup.c_bounds[0], drive_setup.c_bounds[1])
         if drive_setup.optimize_c else drive_setup.initial.c)
    theta = (rng.uniform(drive_setup.theta_bounds[0], drive_setup.theta_bounds[1])
             if drive_setup.optimize_theta else drive_setup.initial.theta)
    k = (rng.uniform(drive_setup.k_bounds[0], drive_setup.k_bounds[1])
         if drive_setup.optimize_k else drive_setup.initial.k)
    return PassiveDrive(float(c), float(theta), float(k))


def random_start(rng, setup, n_harmonics, scale):
    """Випадкова стартова точка (вектор x).

    Гармоніки a_k, b_k ~ нормальний розподіл із σ = scale/k (вищі гармоніки менші),
    параметри приводів — рівномірно в межах Ω.
    """
    harmonics_list = []
    if n_harmonics == 0:
        for phase in setup.get_phases():
            harmonics_list.append(zero_harmonics(0))
    else:
        decay = 1.0 / np.arange(1, n_harmonics + 1)
        for phase in setup.get_phases():
            a_1 = rng.normal(0.0, scale, n_harmonics) * decay
            b_1 = rng.normal(0.0, scale, n_harmonics) * decay
            a_2 = rng.normal(0.0, scale, n_harmonics) * decay
            b_2 = rng.normal(0.0, scale, n_harmonics) * decay
            harmonics_list.append(PhaseHarmonics(a_1, b_1, a_2, b_2))

    drive_1 = random_drive(rng, setup.drive_1)
    drive_2 = random_drive(rng, setup.drive_2)
    return pack_params(harmonics_list, drive_1, drive_2)


def run_one_start(problem, x_start, use_warm_start, free_mask, warm_mask, bounds_map, scales, options):
    """Одна повна оптимізація з даної стартової точки. Повертає (x, ітерації, converged, warm_iters)."""
    x = x_start.copy()
    warm_iters = 0

    # Етап 1 (warm start): при нульових гармоніках швидко підбираємо лише вільні параметри приводів.
    has_free_drives = bool(np.any(warm_mask))
    if use_warm_start and options.warm_start_drives and has_free_drives and problem.n > 0:
        if options.verbose:
            print("=== Етап 1: попереднє налаштування приводів (гармоніки = 0) ===")
        x_warm_base = x.copy()
        x_warm_base[:problem.d_offset] = 0.0
        warm_bounds = [b for b in bounds_map if warm_mask[b[0]]]
        has_motion_limits = problem.limits is not None
        x_warm, warm_iterations, _ = minimize_with_penalty(
            problem, x_warm_base, warm_mask, warm_bounds, scales, has_motion_limits,
            max(options.epsilon, 1e-3), options.warm_start_max_iter, options,
        )
        x[problem.d_offset:] = x_warm[problem.d_offset:]
        warm_iters += warm_iterations

    # Етап 2: спільна оптимізація всіх вільних змінних (гармоніки + незафіксовані приводи)
    if options.verbose:
        print("=== Етап 2: спільна оптимізація ===")
    active_bounds = [b for b in bounds_map if free_mask[b[0]]]
    # Межі приводів Ω враховано у BoxTransform; зовнішні штрафи потрібні лише для обмежень на рух
    constrained = problem.limits is not None
    x, main_iterations, converged = minimize_with_penalty(
        problem, x, free_mask, active_bounds, scales, constrained,
        options.epsilon, options.max_iter, options,
    )
    return x, warm_iters + main_iterations, converged, warm_iters


def validate_boundary_angle_limits(setup):
    """Перевіряє, що крайові кути не суперечать обмеженням alpha_1_range / alpha_2_range."""
    limits = setup.limits
    if limits is None:
        return
    ang = setup.operation.angles
    checks = (
        ("α₁", ang.alpha_1_start, ang.alpha_1_end, limits.alpha_1_range),
        ("α₂", ang.alpha_2_start, ang.alpha_2_end, limits.alpha_2_range),
    )
    for name, a_start, a_end, bounds in checks:
        if bounds is None:
            continue
        lo, hi = bounds
        if not (lo - 1e-9 <= a_start <= hi + 1e-9) or not (lo - 1e-9 <= a_end <= hi + 1e-9):
            raise ValueError(
                f"Крайові кути {name} ({np.degrees(a_start):.1f}° → {np.degrees(a_end):.1f}°) "
                f"виходять за межі обмеження [{np.degrees(lo):.1f}°; {np.degrees(hi):.1f}°]."
            )


def optimize_operation(setup, n_harmonics=1, initial_guess=None, options=None,
                       start_harmonics_override=None):
    """Параметрична оптимізація для заданого експерименту. Повертає ExperimentResult.

    Параметри:
      setup                    — ExperimentSetup: маніпулятор, операція, режим фаз, приводи, сітка, ліміти;
      n_harmonics              — кількість гармонік n (при n = 0 траєкторія — чистий поліном);
      initial_guess            — ExperimentResult з оптимізації з меншим n;
      options                  — OptimizerOptions;
      start_harmonics_override — необов'язковий список PhaseHarmonics (ручний старт з UI).
    """
    if options is None:
        options = OptimizerOptions()
    validate_boundary_angle_limits(setup)
    time_start = time.perf_counter()

    manipulator = setup.manipulator
    phases = setup.get_phases()
    num_phases = len(phases)
    num_points = setup.num_points
    g = setup.get_g()
    use_drive_1 = setup.drive_1 is not None
    use_drive_2 = setup.drive_2 is not None

    # Основна стартова точка: нульові гармоніки, ручні гармоніки або розв'язок для меншого n
    zero_list = []
    for phase in phases:
        zero_list.append(zero_harmonics(n_harmonics))

    if start_harmonics_override is not None:
        if len(start_harmonics_override) != num_phases:
            raise ValueError("start_harmonics_override має іншу кількість фаз.")
        start_harmonics = [h.padded(n_harmonics) for h in start_harmonics_override]
        start_drive_1 = setup.drive_1.initial if use_drive_1 else None
        start_drive_2 = setup.drive_2.initial if use_drive_2 else None
        use_warm_on_first = False
    elif initial_guess is None:
        start_harmonics = zero_list
        start_drive_1 = setup.drive_1.initial if use_drive_1 else None
        start_drive_2 = setup.drive_2.initial if use_drive_2 else None
        use_warm_on_first = True
    else:
        if len(initial_guess.harmonics) != num_phases:
            raise ValueError("initial_guess має іншу кількість фаз.")
        start_harmonics = []
        for harmonics in initial_guess.harmonics:
            start_harmonics.append(harmonics.padded(n_harmonics))
        start_drive_1 = initial_guess.drive_1 if use_drive_1 else None
        start_drive_2 = initial_guess.drive_2 if use_drive_2 else None
        use_warm_on_first = False

    x_start = pack_params(start_harmonics, start_drive_1, start_drive_2)
    bounds_map = build_bounds_map(num_phases, n_harmonics, setup.drive_1, setup.drive_2)
    scales = build_scales(
        len(x_start),
        bounds_map,
        num_phases=num_phases,
        n_harmonics=n_harmonics,
        harmonic_scaling=options.harmonic_scaling,
    )
    free_mask = build_free_mask(num_phases, n_harmonics, setup.drive_1, setup.drive_2,
                                include_harmonics=True)
    warm_mask = build_free_mask(num_phases, n_harmonics, setup.drive_1, setup.drive_2,
                                include_harmonics=False)

    # Енергія E_0 початкового руху: кубічний поліном без пасивних приводів
    initial_energy = compute_total_energy(manipulator, phases, zero_list, num_points, None, None, g)

    # Немає жодної змінної (n = 0 і без приводів) — оптимізувати нічого
    if len(x_start) == 0:
        phase_energies = compute_phase_energies(manipulator, phases, zero_list, num_points, None, None, g)
        return ExperimentResult(initial_energy, sum(phase_energies), phase_energies, zero_list,
                                disabled_drive(), disabled_drive(),
                                elapsed_time=time.perf_counter() - time_start,
                                converged=True)

    problem = EnergyProblem(setup, n_harmonics)

    # Список стартових точок: перша — детермінована, далі — випадкові.
    rng = np.random.default_rng(options.seed)
    starts = [(x_start, use_warm_on_first)]
    for i in range(options.restarts):
        starts.append((random_start(rng, setup, n_harmonics, options.start_scale), False))

    # Найкращий старт обираємо за енергією плюс велика вага порушення обмежень на рух
    violation_weight = options.r_0 * options.beta ** (options.max_penalty_iter - 1)
    
    total_iterations = 0
    total_warm_iterations = 0
    best_score = None
    best_x = None
    best_index = 0
    best_converged = False

    start_energies = []
    for index in range(len(starts)):
        if options.should_stop is not None and options.should_stop():
            raise OptimizationCancelled()
        if options.on_progress is not None:
            options.on_progress(index + 1, len(starts), None)

        x_try, iterations, converged, warm_iters = run_one_start(
            problem, starts[index][0], starts[index][1],
            free_mask, warm_mask, bounds_map, scales, options,
        )
        total_iterations += iterations
        total_warm_iterations += warm_iters
        
        energy, violation = problem.evaluate(x_try)
        start_energies.append(float(energy))
        score = energy + violation_weight * violation

        if options.on_progress is not None:
            options.on_progress(index + 1, len(starts), float(energy))
        elif len(starts) > 1:
            label = " (детермінований)" if index == 0 else ""
            print("  старт " + str(index + 1) + "/" + str(len(starts)) + label
                  + ": E = " + format(energy, ".3f") + " Дж")

        if best_score is None or score < best_score:
            best_score = score
            best_x = x_try
            best_index = index
            best_converged = converged

    # Остаточний розрахунок енергії за "еталонними" формулами з dynamics.py
    harmonics_list, drive_1, drive_2 = unpack_params(best_x, num_phases, n_harmonics, use_drive_1, use_drive_2)
    phase_energies = compute_phase_energies(manipulator, phases, harmonics_list, num_points,
                                            drive_1, drive_2, g)
    optimal_energy = sum(phase_energies)

    history = list(problem.convergence_history)
    if problem.eval_count > 0:
        if not history:
            history.append((problem.eval_count, float(optimal_energy)))
        else:
            last_eval, last_e = history[-1]
            final_e = min(last_e, float(optimal_energy))
            if last_eval < problem.eval_count or abs(final_e - last_e) > 1e-9:
                history.append((problem.eval_count, final_e))

    return ExperimentResult(
        initial_energy=initial_energy,
        optimal_energy=optimal_energy,
        phase_energies=phase_energies,
        harmonics=harmonics_list,
        drive_1=drive_1,
        drive_2=drive_2,
        iterations=total_iterations,
        func_evals=problem.eval_count,
        elapsed_time=time.perf_counter() - time_start,
        starts=len(starts),
        best_start=best_index,
        converged=best_converged,
        start_energies=start_energies,
        convergence_history=history,
        warm_iterations=total_warm_iterations,
    )
    
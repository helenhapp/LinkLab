"""Бенчмарк векторизації обчислення енергії фази E (LinkLab).

Порівнює три реалізації одного й того ж E (результати мають збігатися):
  1) «цикли Python» — еталон без NumPy: цикли за вузлами часу і гармоніками (написаний лише для порівняння);
  2) dynamics.compute_phase_energy — NumPy за вузлами, цикл за гармоніками;
  3) FastPhaseEnergy — таблиці cos/sin один раз + матрично-векторні добутки.

Запуск з кореня проєкту (поряд із optimization.py):
    python3 scripts/bench_vectorization.py
    python3 scripts/bench_vectorization.py configs/set1_compare_n5.json
"""
from __future__ import annotations

import math
import sys
import timeit
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import build_setup, load_config  # noqa: E402
from dynamics import ReducedCoefficients, compute_phase_energy  # noqa: E402
from models import PhaseHarmonics  # noqa: E402
from optimization import FastPhaseEnergy  # noqa: E402

cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT_ROOT / "configs" / "set1_compare_n5.json"
overrides = dict(scenario="single", mode="phase1", payload_mass=5.0, T_1=4.0, T_2=3.0,
                 use_drive_1=False, use_drive_2=False)
setup = build_setup(load_config(str(cfg_path), overrides))
phase = setup.get_phases()[0]
man = setup.manipulator
M, G = 201, 9.81  # вузлів (непарне число для Сімпсона), прискорення вільного падіння
rng = np.random.default_rng(1)


def python_loops_energy(a1, b1, a2, b2):
    """Скалярна версія без NumPy: цикли за точками часу і гармоніками (лише еталон для порівняння)."""
    T = phase.duration
    n = len(a1)
    w = 2 * math.pi / T
    dt = T / (M - 1)
    coef = ReducedCoefficients(man, phase.payload_mass, G)
    ang = phase.angles

    def poly(a_s, mu, a, b):
        c0 = a_s - sum(a)
        c1 = -w * sum((k + 1) * b[k] for k in range(n))
        c2 = 3 / T**2 * (mu - T * c1)
        c3 = -2 / (3 * T) * c2
        return c0, c1, c2, c3

    P1 = poly(ang.alpha_1_start, ang.alpha_1_end - ang.alpha_1_start, a1, b1)
    P2 = poly(ang.alpha_2_start, ang.alpha_2_end - ang.alpha_2_start, a2, b2)

    def motion(t, P, a, b):
        c0, c1, c2, c3 = P
        al = c0 + c1 * t + c2 * t**2 + c3 * t**3
        da = c1 + 2 * c2 * t + 3 * c3 * t**2
        dd = 2 * c2 + 6 * c3 * t
        for k in range(n):
            q = (k + 1) * w
            al += a[k] * math.cos(q * t) + b[k] * math.sin(q * t)
            da += q * (-a[k] * math.sin(q * t) + b[k] * math.cos(q * t))
            dd -= q * q * (a[k] * math.cos(q * t) + b[k] * math.sin(q * t))
        return al, da, dd

    pw = []
    for i in range(M):
        t = i * dt
        al1, da1, dd1 = motion(t, P1, a1, b1)
        al2, da2, dd2 = motion(t, P2, a2, b2)
        phi = al1 - al2
        u2 = (coef.I_2 * dd2 + coef.l1_K * (dd1 * math.cos(phi) - da1**2 * math.sin(phi))
              + coef.g_K * math.sin(al2))
        u1 = (coef.I_1 * dd1 + coef.l1_K * (dd2 * math.cos(phi) + da2**2 * math.sin(phi))
              + coef.g_F * math.sin(al1) + u2)
        pw.append(abs(u1 * da1) + abs(u2 * (da2 - da1)))
    return dt / 3 * (pw[0] + pw[-1] + 4 * sum(pw[1:-1:2]) + 2 * sum(pw[2:-2:2]))


print(f"Конфіг: {cfg_path.name}; вузлів: {M}")
print(f"{'n':>3} | {'цикли Python, мс':>16} | {'dynamics.py, мс':>15} | {'FastPhaseEnergy, мс':>19} | "
      f"{'побудова таблиць, мс':>19} | {'vs цикли':>8} | {'vs dynamics':>11} | макс. розбіжність E")
for n in (3, 5, 10, 15):
    a1, b1, a2, b2 = [rng.normal(0, 0.05, n) / np.arange(1, n + 1) for _ in range(4)]
    fast = FastPhaseEnergy(man, phase, n, M, G)
    h = PhaseHarmonics(a1, b1, a2, b2)
    e_fast = fast.evaluate(a1, b1, a2, b2, [0.0] * 6, None)[0]
    e_ref = compute_phase_energy(man, phase, h, M, None, None, G)
    e_py = python_loops_energy(a1, b1, a2, b2)
    t_fast = min(timeit.repeat(lambda: fast.evaluate(a1, b1, a2, b2, [0.0] * 6, None), number=200, repeat=5)) / 200
    t_ref = min(timeit.repeat(lambda: compute_phase_energy(man, phase, h, M, None, None, G), number=100, repeat=5)) / 100
    t_py = min(timeit.repeat(lambda: python_loops_energy(a1, b1, a2, b2), number=3, repeat=3)) / 3
    t_init = min(timeit.repeat(lambda: FastPhaseEnergy(man, phase, n, M, G), number=50, repeat=3)) / 50
    spread = max(abs(e_py - e_fast), abs(e_ref - e_fast))
    print(f"{n:>3} | {t_py*1e3:>16.2f} | {t_ref*1e3:>15.3f} | {t_fast*1e3:>19.3f} | {t_init*1e3:>19.3f} | "
          f"{t_py/t_fast:>7.0f}x | {t_ref/t_fast:>10.1f}x | {spread:.1e}")

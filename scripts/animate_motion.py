"""Анімація руху дволанкового маніпулятора з CSV траєкторій LinkLab -> GIF.

Використання:
    python animate_motion.py траєкторії.csv                       # порівняння «до» і «після»
    python animate_motion.py траєкторії.csv --only after -o рух.gif
    python animate_motion.py траєкторії.csv --l1 0.8 --l2 0.5 --fps 25 --speed 1.0

Кути α₁, α₂ відлічуються від вертикалі вниз, обидва абсолютні (як у h = −(a·cosα₁ + b·cosα₂)).
Потрібні: numpy, matplotlib, Pillow.
"""
import argparse
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

COL = {"before": "#9aa0a6", "after": "#00897b"}
TITLE = {"before": "До оптимізації (поліном)", "after": "Після оптимізації"}


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    g = lambda k: np.array([float(r[k]) for r in rows])
    out = {"t": g("t_s")}
    for tag in ("before", "after"):
        out[tag] = dict(a1=g(f"alpha1_{tag}_deg"), a2=g(f"alpha2_{tag}_deg"),
                        w1=g(f"d_alpha1_{tag}_deg_s"), w2=g(f"d_alpha2_{tag}_deg_s"),
                        u1=g(f"u1_{tag}_Nm"), u2=g(f"u2_{tag}_Nm"))
    return out


def joints(a1, a2, l1, l2):
    a1, a2 = np.radians(a1), np.radians(a2)
    x1, y1 = l1 * np.sin(a1), -l1 * np.cos(a1)
    return x1, y1, x1 + l2 * np.sin(a2), y1 - l2 * np.cos(a2)


def main():
    print("Creating your GIF... Please wait.")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--only", choices=["before", "after"], default=None,
                    help="показати лише один варіант (за замовч.: обидва поруч)")
    ap.add_argument("--l1", type=float, default=0.8)
    ap.add_argument("--l2", type=float, default=0.5)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--speed", type=float, default=1.0, help="швидкість відтворення (1 = реальний час)")
    ap.add_argument("--dpi", type=int, default=90)
    a = ap.parse_args()

    d = load_csv(a.csv)
    tags = [a.only] if a.only else ["before", "after"]
    t = d["t"]
    # рівномірна сітка кадрів у реальному часі (лінійна інтерполяція між вузлами CSV)
    nfr = max(2, int((t[-1] - t[0]) / a.speed * a.fps))
    tf = np.linspace(t[0], t[-1], nfr)
    itp = {tag: {k: np.interp(tf, t, v) for k, v in d[tag].items()} for tag in tags}

    R = a.l1 + a.l2
    fig, axes = plt.subplots(1, len(tags), figsize=(5.2 * len(tags), 5.4), squeeze=False)
    axes = axes[0]
    arts = {}
    for ax, tag in zip(axes, tags):
        ax.set_xlim(-R * 1.05, R * 1.05); ax.set_ylim(-R * 1.05, 0.55 * R)
        ax.set_aspect("equal"); ax.grid(alpha=0.25)
        ax.set_title(TITLE[tag], fontsize=11)
        ax.set_xlabel("x, м"); ax.set_ylabel("y, м")
        ax.plot(0, 0, "ks", ms=8)
        x1, y1, x2, y2 = joints(d[tag]["a1"], d[tag]["a2"], a.l1, a.l2)
        ax.plot(x2, y2, ":", color=COL[tag], alpha=0.5, lw=1)           # повний слід кінчика
        line, = ax.plot([], [], "-o", color=COL[tag], lw=5, ms=9, mfc="white", mew=2)
        trail, = ax.plot([], [], "-", color="#e65100", lw=1.6)
        txt = ax.text(0.02, 0.98, "", transform=ax.transAxes, fontsize=9, va="top",
                      family="monospace", bbox=dict(fc="white", ec="0.8", alpha=0.85))
        arts[tag] = (line, trail, txt)
    ttl = fig.suptitle("", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    def update(i):
        out = []
        for tag in tags:
            p = itp[tag]
            x1, y1, x2, y2 = joints(p["a1"][i], p["a2"][i], a.l1, a.l2)
            line, trail, txt = arts[tag]
            line.set_data([0, x1, x2], [0, y1, y2])
            X, Y = joints(p["a1"][:i + 1], p["a2"][:i + 1], a.l1, a.l2)[2:]
            trail.set_data(X, Y)
            txt.set_text(f"α₁={p['a1'][i]:7.2f}°  ω₁={p['w1'][i]:7.1f}°/с\n"
                         f"α₂={p['a2'][i]:7.2f}°  ω₂={p['w2'][i]:7.1f}°/с\n"
                         f"u₁={p['u1'][i]:7.1f} Н·м  u₂={p['u2'][i]:6.1f} Н·м")
            out += [line, trail, txt]
        ttl.set_text(f"t = {tf[i]:.2f} с")
        return out

    out = a.out or a.csv.rsplit(".", 1)[0] + ".gif"
    FuncAnimation(fig, update, frames=nfr, blit=False).save(out, writer=PillowWriter(fps=a.fps), dpi=a.dpi)
    print("Збережено:", out, f"({nfr} кадрів)")


if __name__ == "__main__":
    main()

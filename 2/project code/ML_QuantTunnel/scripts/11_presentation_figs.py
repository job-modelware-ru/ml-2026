"""
Материалы для презентации: чётность волновых функций в яме (критерий
Теста 4 из плана валидации) + итоговые сводные фигуры.

Чётность: на резонансе 2k2*a = pi*n решение внутри ямы имеет определённую
чётность: чётные ~ cos(k2 x) (n нечётное... см. план: чётные ~cos, нечётные
~sin). Строим |Psi(x,t)|^2 внутри ямы в момент, когда пакет внутри, и
сравниваем форму с cos^2(k2 x) / sin^2(k2 x) (нормированными).

Запуск:
    python scripts/11_presentation_figs.py
Выход: checkpoints/figures/pres_*.png
"""
import os

os.environ.setdefault("DDE_BACKEND", "pytorch")

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from physics.reference_solver import simulate_tdse
from physics.analytics import resonance_energies
from physics.potentials import V_well, V_barrier
from physics.constants import h_planck, m

try:
    _trapz = np.trapezoid
except AttributeError:
    _trapz = np.trapz

FIG = PROJECT_ROOT / "checkpoints" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def k2_well(eps, U0):
    return np.sqrt(2.0 * m * (eps + U0)) / h_planck


def parity_figure():
    """
    Чётность состояния внутри ямы (критерий Теста 4 из плана валидации).

    На резонансе 2k2*a = pi*n решение внутри ямы имеет определённую чётность
    (чётные ~ cos(k2 x), нечётные ~ sin(k2 x)). Поле внутри ямы в произвольный
    момент — суперпозиция резонансной моды и проходящих волн, поэтому берём
    момент наилучшей корреляции формы |Psi|^2 внутри ямы с cos^2/sin^2 и
    показываем её значение для эталона и PINN.
    """
    from webapp.model_service import ModelService
    svc = ModelService()
    U0, a = 1.0, 1.5
    res = resonance_energies(U0, a, n_max=5)
    cases = [(float(res[0]), 2, "cos"), (float(res[1]), 3, "sin")]
    x0, b, T = -5.0, 1.0, 10.0
    L = 50.0
    xg = np.linspace(-a, a, 400)
    xf = np.linspace(-L, L, 2000)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (eps, n, parity) in zip(axes, cases):
        k2 = k2_well(eps, U0)
        shape = (np.cos(k2 * xg) ** 2) if parity == "cos" else (np.sin(k2 * xg) ** 2)
        shape = shape / np.max(shape)
        ts = np.arange(1.0, 8.01, 0.25)
        ref = simulate_tdse(lambda x: V_well(x, U0, a), x0, b, eps, T,
                            L_box=2.5 * L, nx=4096, dt=0.002,
                            snapshot_times=ts)
        best_corr, best_t = -1.0, None
        for t in ts:
            psi = ref["snapshots"][float(t)]
            pr = np.interp(xg, ref["x"], np.abs(psi) ** 2)
            if pr.max() < 1e-6:
                continue
            pr = pr / pr.max()
            corr = _trapz(pr * shape, xg) / np.sqrt(
                _trapz(pr ** 2, xg) * _trapz(shape ** 2, xg))
            if corr > best_corr:
                best_corr, best_t = corr, float(t)

        psi = ref["snapshots"][best_t]
        pr = np.interp(xg, ref["x"], np.abs(psi) ** 2)
        pr = pr / np.max(pr)
        ax.plot(xg, pr, "k-", lw=2,
                label=f"|Ψ|² эталон (t={best_t:.2f}), corr={best_corr:.2f}")
        ax.plot(xg, shape, "r--", lw=1.5,
                label=f"{parity}²(k₂x), n={n}")

        pinn_corr = None
        if abs(eps - float(res[0])) < 1e-6:
            u, v = svc.model("well").predict_field(xf, best_t)
            pinn_full = u ** 2 + v ** 2
            pp = np.interp(xg, xf, pinn_full)
            pp = pp / np.max(pp)
            pinn_corr = _trapz(pp * shape, xg) / np.sqrt(
                _trapz(pp ** 2, xg) * _trapz(shape ** 2, xg))
            ax.plot(xg, pp, "b-", lw=1.2, alpha=0.85,
                    label=f"|Ψ|² PINN, corr={pinn_corr:.2f}")

        ax.axvline(-a, color="tab:blue", ls=":", lw=1)
        ax.axvline(a, color="tab:blue", ls=":", lw=1)
        ax.set_title(f"Резонанс n={n} (ε={eps:.3f}): чётность {parity}")
        ax.set_xlabel("x")
        print(f"  n={n} ({parity}): эталон corr={best_corr:.3f} при t={best_t}"
              + (f", PINN corr={pinn_corr:.3f}" if pinn_corr else ""))
    axes[0].set_ylabel("нормированная плотность в яме")
    axes[0].legend(fontsize=8)
    fig.suptitle("Тест 4: чётность состояний внутри ямы (2k₂a = πn)",
                 fontsize=12)
    fig.tight_layout()
    out = FIG / "pres_parity_well.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("saved", out)


def d_curves_figure():
    """D(t) для всех per-config тестов: PINN против эталона."""
    from webapp.model_service import ModelService
    svc = ModelService()
    keys = ["free", "barrier_below", "barrier_above", "well"]
    titles = ["Тест 1: свободное", "Тест 2: туннелирование",
              "Тест 3: надбарьерное", "Тест 4: резонанс в яме"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, key, title in zip(axes.ravel(), keys, titles):
        p = svc.evolution(key, 300, 60)
        r = svc.reference(key, 300, 60)
        ax.plot(p["times"], r["D"], "k-", lw=1.5, label="эталон (FFT)")
        ax.plot(p["times"], p["D"], "r--", lw=1.5, label="PINN")
        ax.set_title(title)
        ax.set_xlabel("t")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("D(t) = ∫|Ψ|²dx за потенциалом: PINN против эталона",
                 fontsize=12)
    fig.tight_layout()
    out = FIG / "pres_D_curves.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("saved", out)


def resonance_figure():
    """D(eps) для ямы: резонансные пики + рабочие энергии тестов."""
    from physics.analytics import D_well
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    # Панель 1: конфигурация Теста 4 (U0=1, a=1.5) — рабочая eps на пике.
    U0, a = 1.0, 1.5
    eps = np.linspace(0.05, 3.5, 600)
    D = D_well(eps, U0, a)
    res = resonance_energies(U0, a, n_max=5)
    ax = axes[0]
    ax.plot(eps, D, "seagreen", lw=2, label="D(ε) аналитика")
    ax.axvline(float(res[0]), color="crimson", lw=1.5,
               label=f"рабочая ε Теста 4 = {res[0]:.3f} (n=2)")
    ax.set_title("Конфигурация Теста 4 (U₀=1, a=1.5)")
    ax.set_xlabel("ε"); ax.set_ylabel("D")
    ax.set_ylim(0, 1.08); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # Панель 2: параметры с отчётливой гребёнкой резонансов.
    U0, a = 2.0, 3.0
    eps = np.linspace(0.05, 3.5, 800)
    D = D_well(eps, U0, a)
    res = resonance_energies(U0, a, n_max=8)
    ax = axes[1]
    ax.plot(eps, D, "seagreen", lw=2)
    for e in res:
        if e < 3.5:
            n = int(round(np.sqrt(8 * m * a ** 2 * (e + U0)) / np.pi))
            ax.axvline(e, color="gray", ls=":", lw=1)
            ax.annotate(f"n={n}", (e, 1.0), fontsize=9, ha="center",
                        va="bottom")
    ax.set_title("Широкая яма (U₀=2, a=3): гребёнка резонансов 2k₂a=πn")
    ax.set_xlabel("ε"); ax.set_ylim(0, 1.12); ax.grid(alpha=0.3)

    fig.suptitle("Резонансное прохождение над ямой", fontsize=12)
    fig.tight_layout()
    out = FIG / "pres_resonance_well.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    parity_figure()
    d_curves_figure()
    resonance_figure()
    print("DONE")
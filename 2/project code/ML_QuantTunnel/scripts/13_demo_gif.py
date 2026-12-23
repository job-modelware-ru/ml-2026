"""
Резервные GIF-анимации для презентации/демо.

Рендерит |Ψ(x,t)|² во времени: PINN против эталона (FFT). Два ролика:
  1. Готовый сценарий: барьер, туннелирование (barrier_below).
  2. Параметрический режим: яма, произвольные параметры (резонанс).

Запуск:
    python scripts/13_demo_gif.py
Выход: checkpoints/figures/demo_*.gif
"""
import os

os.environ.setdefault("DDE_BACKEND", "pytorch")

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from webapp.model_service import ModelService

FIG = PROJECT_ROOT / "checkpoints" / "figures"


def make_gif(get_evo, title, out, xmax=None, fps=12):
    svc = ModelService()
    evo = get_evo(svc)
    p = evo.get("pinn", evo)          # ParamService заворачивает в "pinn"
    ref = evo.get("reference")        # ModelService — нет
    if ref is None:
        ref = evo.get("ref")
    x = np.array(p["x"]); times = np.array(p["times"])
    prob = np.array(p["prob"])
    refp = np.array(ref["prob"]) if ref else None
    if xmax is None:
        xmax = float(np.abs(x).max())
    ymax = 1.05 * max(prob.max(), refp.max() if refp is not None else 0)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    line_ref, = ax.plot([], [], "k-", lw=1.4, label="эталон (FFT)")
    line_pinn, = ax.plot([], [], "r--", lw=1.6, label="PINN")
    txt = ax.text(0.02, 0.92, "", transform=ax.transAxes, fontsize=10)
    ax.set_xlim(-xmax, xmax)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("x")
    ax.set_ylabel("|Ψ|²")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()

    def init():
        line_pinn.set_data([], [])
        line_ref.set_data([], [])
        return line_pinn, line_ref, txt

    def update(i):
        line_pinn.set_data(x, prob[i])
        if refp is not None:
            line_ref.set_data(x, refp[i])
        txt.set_text(f"t = {times[i]:.2f}")
        return line_pinn, line_ref, txt

    ani = FuncAnimation(fig, update, frames=len(times), init_func=init,
                        blit=True)
    ani.save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print("saved", out)


def main():
    from webapp.model_service import ParamService

    # 1. Готовый сценарий: барьер, туннелирование (PINN + эталон).
    def barrier_evo(svc):
        return {"pinn": svc.evolution("barrier_below", 400, 60),
                "reference": svc.reference("barrier_below", 400, 60)}
    make_gif(barrier_evo,
             "Туннелирование через барьер (W=1, d=1, ε=0.5)",
             FIG / "demo_barrier_tunnel.gif", xmax=20)

    # 2. Параметрический режим: яма на резонансе.
    ps = ParamService()
    make_gif(lambda svc: ps.evolution(1.0, 1.5, 1.193245, 1.0, kind="well",
                                      nx=400, nt=60, reference=True),
             "Параметрический PINN: яма U₀=1.0, a=1.5, ε=1.19 (резонанс)",
             FIG / "demo_param_well_resonance.gif", xmax=25)


if __name__ == "__main__":
    main()
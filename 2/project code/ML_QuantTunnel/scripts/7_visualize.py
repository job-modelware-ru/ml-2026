# scripts/7_visualize.py
"""
Визуализация решения PINN против эталона (Отчёт 9, раздел «Дополнительно»).

Рисует:
  1. Профили |Ψ(x,t)|² при t = 0, T/2, T: PINN против эталонного решателя
     (physics/reference_solver.py). Область потенциала подсвечена.
  2. D(t) = ∫_{x_start}^{L}|Ψ|²dx: PINN против эталона; горизонтальные
     линии D_packet (асимптотика) и D точечный. Отдельно — норма(t).

Диагностика по профилям (из Отчёта 9):
  - пакет не покинул x0=-5          -> недообучение;
  - пакет размазан по всей области  -> недостаточная ёмкость сети;
  - форма верная, амплитуда мала    -> недостаточный λ_IC.

Запуск:
    python scripts/7_visualize.py --test 2                 # последний чекпоинт
    python scripts/7_visualize.py --test 2 --ckpt checkpoints/pinn_barrier-6004.pt
    python scripts/7_visualize.py --test 3 --width 100 --depth 6

Архитектура сети берётся из JSON-сайдкара рядом с чекпоинтом (его пишет
train_utils при сохранении) либо из --width/--depth.
"""
import os

os.environ["DDE_BACKEND"] = "pytorch"

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import deepxde as dde
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from physics.reference_solver import simulate_tdse, transmission_from_psi
from physics.analytics import (
    D_barrier_below_W, D_barrier_above_W, D_well,
    D_packet_barrier, D_packet_well,
)
from physics.potentials import V_barrier, V_well

try:
    _trapz = np.trapezoid
except AttributeError:
    _trapz = np.trapz


TESTS = {
    "1": ("model.pinn_free", "pinn_free"),
    "2": ("model.pinn_barrier", "pinn_barrier"),
    "3": ("model.pinn_barrier_above", "pinn_barrier_above"),
    "4": ("model.pinn_well", "pinn_well"),
}


def latest_ckpt(prefix):
    files = glob.glob(str(PROJECT_ROOT / "checkpoints" / f"{prefix}-*.pt"))
    if not files:
        raise FileNotFoundError(f"Нет чекпоинтов {prefix}-*.pt")
    return max(files, key=os.path.getmtime)


def load_model(test, ckpt, width, depth):
    import importlib

    mod_name, _ = TESTS[test]
    mod = importlib.import_module(mod_name)

    # Сайдкар с архитектурой (пишет train_utils._save_sidecar).
    sidecar = Path(ckpt).with_suffix(".json")
    fourier_m, fourier_sigma = None, 2.0
    if sidecar.exists():
        with open(sidecar, encoding="utf-8") as f:
            meta = json.load(f)
        width = meta.get("width", width)
        depth = meta.get("depth", depth)
        fourier_m = meta.get("fourier_m")
        fourier_sigma = meta.get("fourier_sigma", 2.0)
        if meta.get("float64") or meta.get("lbfgs_float64"):
            dde.config.set_default_float("float64")
        print(f"Архитектура из сайдкара: [{width}]*{depth}, "
              f"fourier_m={fourier_m}, "
              f"float64={meta.get('float64') or meta.get('lbfgs_float64')}")

    model = mod.build_model(norm_penalty=False,
                            net_width=width, net_depth=depth,
                            fourier_m=fourier_m, fourier_sigma=fourier_sigma)
    mod.compile_model(model, "adam")
    mod.load_net_weights(model, ckpt)
    print(f"Веса загружены: {ckpt}")
    return mod, model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test", choices=["1", "2", "3", "4"], required=True)
    p.add_argument("--ckpt", type=str, default=None)
    p.add_argument("--width", type=int, default=50)
    p.add_argument("--depth", type=int, default=5)
    p.add_argument("--nx", type=int, default=1200,
                   help="точек по x для профилей")
    p.add_argument("--nt", type=int, default=41,
                   help="точек по t для кривой D(t)")
    args = p.parse_args()

    mod_name, prefix = TESTS[args.test]
    ckpt = args.ckpt or latest_ckpt(prefix)
    mod, model = load_model(args.test, ckpt, args.width, args.depth)

    L, T = mod.L, mod.T
    if args.test in ("2", "3"):
        x_start = mod.BARRIER_WIDTH
        v_func = lambda x: V_barrier(x, mod.W_BARRIER, mod.BARRIER_WIDTH)
        D_point = (D_barrier_below_W if args.test == "2" else D_barrier_above_W)(
            mod.EPS, mod.W_BARRIER, mod.BARRIER_WIDTH)
        D_packet = D_packet_barrier(mod.EPS, mod.B, mod.W_BARRIER,
                                    mod.BARRIER_WIDTH)
        pot_label = f"барьер W={mod.W_BARRIER}, d={mod.BARRIER_WIDTH}"
    elif args.test == "4":
        x_start = mod.WELL_HALFWIDTH
        v_func = lambda x: V_well(x, mod.U0_WELL, mod.WELL_HALFWIDTH)
        D_point = D_well(mod.EPS, mod.U0_WELL, mod.WELL_HALFWIDTH)
        D_packet = D_packet_well(mod.EPS, mod.B, mod.U0_WELL, mod.WELL_HALFWIDTH)
        pot_label = f"яма U0={mod.U0_WELL}, a={mod.WELL_HALFWIDTH}"
    else:
        x_start = 0.0
        v_func = lambda x: np.zeros_like(x)
        D_point = D_packet = float("nan")
        pot_label = "V=0"

    # --- Эталон ---
    ts_curve = np.linspace(0.0, T, args.nt)
    snap_times = sorted(set([0.0, T / 2.0, T]) | set(ts_curve.tolist()))
    print("Считаю эталон (split-operator FFT)...")
    ref = simulate_tdse(v_func, mod.X0, mod.B, mod.EPS, T,
                        L_box=2.5 * L, nx=8192, dt=0.002,
                        snapshot_times=snap_times)
    x_ref = ref["x"]
    D_ref_curve = np.array([
        transmission_from_psi(x_ref, ref["snapshots"][float(t)], x_start, L)
        for t in ts_curve
    ])

    # --- PINN ---
    x = np.linspace(-L, L, args.nx)
    D_pinn_curve = np.array([
        mod.transmission_pinn(model, t=float(t), x_start=x_start, x_end=L,
                              nx=2000)
        for t in ts_curve
    ])
    norm_curve = []
    for t in ts_curve:
        X = np.column_stack([x, np.full_like(x, t)])
        y = model.predict(X)
        norm_curve.append(_trapz(y[:, 0] ** 2 + y[:, 1] ** 2, x))
    norm_curve = np.array(norm_curve)

    out_dir = PROJECT_ROOT / "checkpoints" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"test{args.test}_{Path(ckpt).stem}"

    # --- Рис. 1: профили |Ψ|² ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, t in zip(axes, [0.0, T / 2.0, T]):
        X = np.column_stack([x, np.full_like(x, t)])
        y = model.predict(X)
        prob_pinn = y[:, 0] ** 2 + y[:, 1] ** 2

        mask = (x_ref >= -L) & (x_ref <= L)
        prob_ref = np.abs(ref["snapshots"][float(t)]) ** 2

        ax.plot(x_ref[mask], prob_ref[mask], "k-", lw=1.5,
                label="эталон (FFT)")
        ax.plot(x, prob_pinn, "r--", lw=1.5, label="PINN")
        if args.test in ("2", "3"):
            ax.axvspan(0, mod.BARRIER_WIDTH, color="tab:blue", alpha=0.15)
        elif args.test == "4":
            ax.axvspan(-mod.WELL_HALFWIDTH, mod.WELL_HALFWIDTH,
                       color="tab:blue", alpha=0.15)
        ax.set_title(f"t = {t:.1f}")
        ax.set_xlabel("x")
        ax.set_xlim(-L, L)
    axes[0].set_ylabel("|Ψ(x,t)|²")
    axes[0].legend()
    fig.suptitle(f"Тест {args.test}: {pot_label}; чекпоинт {Path(ckpt).name}")
    fig.tight_layout()
    f1 = out_dir / f"{stem}_profiles.png"
    fig.savefig(f1, dpi=130)
    plt.close(fig)
    print(f"Сохранено: {f1}")

    # --- Рис. 2: D(t) и норма ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    ax1.plot(ts_curve, D_ref_curve, "k-", lw=1.5, label="D_ref(t), эталон")
    ax1.plot(ts_curve, D_pinn_curve, "r--", lw=1.5, label="D_PINN(t)")
    if not np.isnan(D_packet):
        ax1.axhline(D_packet, color="gray", ls=":",
                    label=f"D_packet={D_packet:.3f} (t→∞)")
        ax1.axhline(D_point, color="tab:blue", ls=":",
                    label=f"D точечный={D_point:.3f}")
    ax1.set_ylabel("D(t) = ∫|Ψ|²dx за потенциалом")
    ax1.set_title(f"Тест {args.test}: прохождение и норма; "
                  f"чекпоинт {Path(ckpt).name}")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(ts_curve, norm_curve, "r--", lw=1.5, label="норма PINN")
    ax2.axhline(1.0, color="k", lw=1)
    ax2.axhspan(1 - 1e-3, 1 + 1e-3, color="green", alpha=0.15,
                label="коридор ±1e-3")
    ax2.set_xlabel("t")
    ax2.set_ylabel("∫|Ψ|²dx")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    f2 = out_dir / f"{stem}_D_norm.png"
    fig.savefig(f2, dpi=130)
    plt.close(fig)
    print(f"Сохранено: {f2}")

    # --- Числовая сводка ---
    D_T_pinn = D_pinn_curve[-1]
    D_T_ref = D_ref_curve[-1]
    print(f"\nD_PINN(T)={D_T_pinn:.4f}, D_ref(T)={D_T_ref:.4f}, "
          f"|ΔD|={abs(D_T_pinn - D_T_ref):.4f}")
    print(f"max|norm-1| = {np.max(np.abs(norm_curve - 1.0)):.4e}")


if __name__ == "__main__":
    main()
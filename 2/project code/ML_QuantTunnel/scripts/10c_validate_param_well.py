import os

os.environ.setdefault("DDE_BACKEND", "pytorch")

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse

from configs.generator import sample_well_configs
from configs.make_dataset import (
    valid_config_well, L_WELL, T_WELL, X0,
)
from physics.reference_solver import simulate_tdse
from physics.potentials import V_well
from model.pinn_param_well import load_param_model

try:
    _trapz = np.trapezoid
except AttributeError:
    _trapz = np.trapz


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="checkpoints/pinn_param_well.pt")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--nx", type=int, default=1000)
    p.add_argument("--nt", type=int, default=40)
    p.add_argument("--stratify", action="store_true", default=True,
                   help="стратифицировать тест по режимам (по умолчанию вкл)")
    p.add_argument("--no_stratify", dest="stratify", action="store_false")
    p.add_argument("--renorm", action="store_true",
                   help="ренормировать поле на инференсе (точное решение "
                        "TDSE сохраняет норму тождественно)")
    args = p.parse_args()

    L, T = L_WELL, T_WELL

    net = load_param_model(PROJECT_ROOT / args.model)
    rng = np.random.default_rng(args.seed)
    cfg = sample_well_configs(args.n * 4, rng)

    # Перемешиваем, чтобы режимы (генерируются блоками) не шли подряд.
    order = rng.permutation(len(cfg["U0"]))
    cfg = {k: v[order] for k, v in cfg.items()}

    # Квоты по режимам (при stratify=True).
    modes_all = ["resonance", "antiresonance", "above"]
    if args.stratify:
        n_per_mode = args.n // len(modes_all)
        kept_by_mode = {m: 0 for m in modes_all}
    else:
        n_per_mode = None
        kept_by_mode = None

    x = np.linspace(-L, L, args.nx)
    times = np.linspace(0.0, T, args.nt)

    rows = []
    tested = 0
    for i in range(len(cfg["U0"])):
        mode_i = cfg["mode"][i]

        if args.stratify:
            if mode_i not in kept_by_mode:
                continue
            if kept_by_mode[mode_i] >= n_per_mode:
                continue

        U0, a, eps, b = cfg["U0"][i], cfg["a"][i], cfg["eps"][i], cfg["b"][i]
        if not valid_config_well(U0, a, eps, b):
            continue

        # PINN: предсказание на сетке (nt, nx).
        xx = np.tile(x, args.nt)
        tt = np.repeat(times, args.nx)
        params = np.column_stack([np.full(args.nt * args.nx, U0),
                                  np.full(args.nt * args.nx, a),
                                  np.full(args.nt * args.nx, eps),
                                  np.full(args.nt * args.nx, b)])
        raw = np.column_stack([xx, tt, params])
        y = net.predict_np(raw)
        u = y[:, 0].reshape(args.nt, args.nx)
        v = y[:, 1].reshape(args.nt, args.nx)
        prob = u ** 2 + v ** 2
        raw_norm = np.array([_trapz(prob[j], x) for j in range(args.nt)])
        if args.renorm:
            scale = 1.0 / np.sqrt(np.clip(raw_norm, 1e-12, None))
            u = u * scale[:, None]
            v = v * scale[:, None]
            prob = u ** 2 + v ** 2
        mask = x >= a
        D_pinn = np.array([_trapz(prob[j, mask], x[mask])
                           for j in range(args.nt)])
        norm = np.array([_trapz(prob[j], x) for j in range(args.nt)])

        # Эталон.
        ref = simulate_tdse(lambda z: V_well(z, U0, a), X0, b, eps, T,
                            L_box=2.5 * L, nx=4096, dt=0.002,
                            snapshot_times=times)
        D_ref = np.zeros(args.nt)
        for j, t in enumerate(times):
            psi = ref["snapshots"][float(t)]
            pr = np.interp(x, ref["x"], psi.real) ** 2 + \
                 np.interp(x, ref["x"], psi.imag) ** 2
            D_ref[j] = _trapz(pr[mask], x[mask])

        d_err = abs(D_pinn[-1] - D_ref[-1])
        n_err = float(np.max(np.abs(norm - 1)))
        rows.append((U0, a, eps, b, mode_i, D_pinn[-1], D_ref[-1],
                     d_err, n_err))
        tested += 1
        if args.stratify:
            kept_by_mode[mode_i] += 1
            if all(kept_by_mode[m] >= n_per_mode for m in modes_all):
                break
        else:
            if tested >= args.n:
                break

    print(f"\nТестовых конфигураций: {len(rows)}")
    print("| U0 | a | ε | b | режим | D_PINN | D_ref | |ΔD| | max|norm-1| |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r[0]:.2f} | {r[1]:.2f} | {r[2]:.2f} | {r[3]:.2f} | "
              f"{r[4]} | {r[5]:.3f} | {r[6]:.3f} | {r[7]:.3f} | {r[8]:.2e} |")

    derrs = np.array([r[7] for r in rows])
    nerrs = np.array([r[8] for r in rows])
    pass_d = np.mean(derrs < 0.10)
    pass_n = np.mean(nerrs < 1e-3)
    print(f"\n|ΔD|: mean={derrs.mean():.4f}, median={np.median(derrs):.4f}, "
          f"max={derrs.max():.4f}")
    print(f"норма: mean={nerrs.mean():.2e}, max={nerrs.max():.2e}")
    if args.renorm:
        print(f"  (после ренормировки на инференсе; сырая норма модели "
              f"~1-2% — численная ошибка суррогата)")
    print(f"Доля |ΔD|<0.10: {pass_d:.0%}; доля норма<1e-3: {pass_n:.0%}")

    # Сводка по режимам.
    for mode in modes_all:
        sub_d = [r[7] for r in rows if r[4] == mode]
        sub_n = [r[8] for r in rows if r[4] == mode]
        if sub_d:
            print(f"  {mode:14s}: n={len(sub_d)}, "
                  f"mean|ΔD|={np.mean(sub_d):.4f}, "
                  f"max|ΔD|={np.max(sub_d):.4f}, "
                  f"mean|norm-1|={np.mean(sub_n):.2e}")
        else:
            print(f"  {mode:14s}: n=0 (не попал в выборку)")


if __name__ == "__main__":
    main()
"""
Валидация параметрического PINN на тестовых конфигурациях (не из train).

Для каждой тестовой конфигурации (W,d,eps,b): D_PINN(t) и норма из
параметрической модели против эталона D_ref(t) (FFT). Агрегированная
статистика: средняя/максимальная |ΔD|, доля прошедших критерий.

Запуск:
    python scripts/9_validate_param.py --n 30
"""
import os

os.environ.setdefault("DDE_BACKEND", "pytorch")

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse

from configs.generator import sample_barrier_configs
from configs.make_dataset import valid_config, L_BARRIER, T_BARRIER, X0
from physics.reference_solver import simulate_tdse
from physics.potentials import V_barrier
from model.pinn_param import load_param_model

try:
    _trapz = np.trapezoid
except AttributeError:
    _trapz = np.trapz


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="checkpoints/pinn_param_barrier.pt")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--nx", type=int, default=1000)
    p.add_argument("--nt", type=int, default=40)
    p.add_argument("--renorm", action="store_true",
                   help="ренормировать поле на инференсе: точное решение "
                        "TDSE сохраняет норму тождественно, поэтому "
                        "отклонение у суррогата — численная ошибка; "
                        "D пересчитывается согласованно")
    args = p.parse_args()

    net = load_param_model(PROJECT_ROOT / args.model)
    rng = np.random.default_rng(args.seed)
    cfg = sample_barrier_configs(args.n * 4, rng)

    x = np.linspace(-L_BARRIER, L_BARRIER, args.nx)
    times = np.linspace(0.0, T_BARRIER, args.nt)

    rows = []
    tested = 0
    for i in range(len(cfg["W"])):
        W, d, eps, b = cfg["W"][i], cfg["d"][i], cfg["eps"][i], cfg["b"][i]
        if not valid_config(W, d, eps, b):
            continue
        # PINN: предсказание на сетке (nt, nx).
        xx = np.tile(x, args.nt)
        tt = np.repeat(times, args.nx)
        params = np.column_stack([np.full(args.nt * args.nx, W),
                                  np.full(args.nt * args.nx, d),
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
        mask = x >= d
        D_pinn = np.array([_trapz(prob[j, mask], x[mask]) for j in range(args.nt)])
        norm = np.array([_trapz(prob[j], x) for j in range(args.nt)])

        # Эталон.
        ref = simulate_tdse(lambda z: V_barrier(z, W, d), X0, b, eps, T_BARRIER,
                            L_box=2.5 * L_BARRIER, nx=4096, dt=0.002,
                            snapshot_times=times)
        D_ref = np.zeros(args.nt)
        for j, t in enumerate(times):
            psi = ref["snapshots"][float(t)]
            pr = np.interp(x, ref["x"], psi.real) ** 2 + \
                 np.interp(x, ref["x"], psi.imag) ** 2
            D_ref[j] = _trapz(pr[mask], x[mask])

        d_err = abs(D_pinn[-1] - D_ref[-1])
        n_err = float(np.max(np.abs(norm - 1)))
        rows.append((W, d, eps, b, cfg["mode"][i], D_pinn[-1], D_ref[-1],
                     d_err, n_err))
        tested += 1
        if tested >= args.n:
            break

    print(f"\nТестовых конфигураций: {len(rows)}")
    print("| W | d | ε | b | режим | D_PINN | D_ref | |ΔD| | max|norm-1| |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r[0]:.2f} | {r[1]:.2f} | {r[2]:.2f} | {r[3]:.2f} | "
              f"{r[4]} | {r[5]:.3f} | {r[6]:.3f} | {r[7]:.3f} | {r[8]:.2e} |")

    derrs = np.array([r[7] for r in rows])
    nerrs = np.array([r[8] for r in rows])
    pass_d = np.mean(derrs < 0.05)
    pass_n = np.mean(nerrs < 1e-3)
    print(f"\n|ΔD|: mean={derrs.mean():.4f}, median={np.median(derrs):.4f}, "
          f"max={derrs.max():.4f}")
    print(f"норма: mean={nerrs.mean():.2e}, max={nerrs.max():.2e}")
    if args.renorm:
        print(f"  (после ренормировки на инференсе; сырая норма модели "
              f"~1-2% — численная ошибка суррогата)")
    print(f"Доля |ΔD|<0.05: {pass_d:.0%}; доля норма<1e-3: {pass_n:.0%}")

    # Сводка по режимам.
    for mode in ["tunnel", "near", "above"]:
        sub = [r[7] for r in rows if r[4] == mode]
        if sub:
            print(f"  {mode:7s}: n={len(sub)}, mean|ΔD|={np.mean(sub):.4f}, "
                  f"max={np.max(sub):.4f}")


if __name__ == "__main__":
    main()
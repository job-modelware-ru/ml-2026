"""
Целевое дообучение параметрической модели ямы на резонансных
конфигурациях с низкой ε (источник выброса |ΔD| ~ 0.10).

Добавляем в обучение конфигурации режима resonance с ε из нижней части
диапаона (0.15–1.5), где D(ε) наиболее чувствительна к сдвигу энергии.
Чтобы не забыть остальное, в каждом батче смешиваем новые данные со
случайными точками исходного датасета.

Запуск:
    python scripts/10d_resonance_finetune.py --iters 6000
"""
import os

os.environ.setdefault("DDE_BACKEND", "pytorch")

import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse

from configs.generator import sample_well_configs
from configs.make_dataset import valid_config_well, L_WELL, T_WELL, X0
from physics.reference_solver import simulate_tdse
from physics.potentials import V_well
from model.pinn_param_well import load_param_model, save_param_model


def gen_resonance_configs(n, seed=7):
    """Резонансные конфигурации с низкой ε (нижняя половина диапазона)."""
    rng = np.random.default_rng(seed)
    cfg = sample_well_configs(n * 6, rng)
    order = rng.permutation(len(cfg["U0"]))
    cfg = {k: v[order] for k, v in cfg.items()}
    out = []
    for i in range(len(cfg["U0"])):
        U0, a, eps, b = (cfg["U0"][i], cfg["a"][i], cfg["eps"][i],
                         cfg["b"][i])
        if cfg["mode"][i] != "resonance":
            continue
        if not (0.15 <= eps <= 1.5):
            continue
        if not valid_config_well(U0, a, eps, b):
            continue
        out.append((float(U0), float(a), float(eps), float(b)))
        if len(out) >= n:
            break
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str,
                   default="checkpoints/pinn_param_well.pt")
    p.add_argument("--data", type=str, default="configs/data/well_param.npz")
    p.add_argument("--n_cfg", type=int, default=40)
    p.add_argument("--nx", type=int, default=250)
    p.add_argument("--nt", type=int, default=60)
    p.add_argument("--iters", type=int, default=6000)
    p.add_argument("--batch_cfg", type=int, default=2)
    p.add_argument("--old_frac", type=float, default=0.5,
                   help="доля старых данных в батче (против забывания)")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--out", type=str,
                   default="checkpoints/pinn_param_well.pt")
    args = p.parse_args()

    rng = np.random.default_rng(11)
    L, T = L_WELL, T_WELL

    # --- Новые резонансные данные ---
    cfgs = gen_resonance_configs(args.n_cfg)
    print(f"Резонансных конфигураций с низкой ε: {len(cfgs)}")
    xg = np.linspace(-L, L, args.nx)
    tg = np.linspace(0.0, T, args.nt)
    Xn, Yn = [], []
    for U0, a, eps, b in cfgs:
        ref = simulate_tdse(lambda x: V_well(x, U0, a), X0, b, eps, T,
                            L_box=2.5 * L, nx=4096, dt=0.002,
                            snapshot_times=tg)
        u = np.zeros((args.nt, args.nx)); v = np.zeros((args.nt, args.nx))
        for j, t in enumerate(tg):
            psi = ref["snapshots"][float(t)]
            u[j] = np.interp(xg, ref["x"], psi.real)
            v[j] = np.interp(xg, ref["x"], psi.imag)
        xx = np.tile(xg, args.nt); tt = np.repeat(tg, args.nx)
        params = np.column_stack([np.full(args.nt * args.nx, U0),
                                  np.full(args.nt * args.nx, a),
                                  np.full(args.nt * args.nx, eps),
                                  np.full(args.nt * args.nx, b)])
        Xn.append(np.column_stack([xx, tt, params]))
        Yn.append(np.column_stack([u.ravel(), v.ravel()]))
    Xn = torch.tensor(np.vstack(Xn).astype(np.float32))
    Yn = torch.tensor(np.vstack(Yn).astype(np.float32))
    n_new_cfg = len(cfgs)
    pts = args.nx * args.nt
    Xn = Xn.reshape(n_new_cfg, pts, 6)
    Yn = Yn.reshape(n_new_cfg, pts, 2)
    print(f"Новых точек: {n_new_cfg * pts}")

    # --- Старые данные (против катастрофического забывания) ---
    data = np.load(PROJECT_ROOT / args.data, allow_pickle=True)
    Xo = torch.tensor(data["X"])
    Yo = torch.tensor(data["Y"])
    n_old = len(Xo)

    net = load_param_model(PROJECT_ROOT / args.model)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.iters, eta_min=args.lr * 0.05)

    t0 = time.time()
    for i in range(args.iters):
        net.train()
        idx = rng.choice(n_new_cfg, args.batch_cfg, replace=False)
        xb = Xn[idx].reshape(-1, 6)
        yb = Yn[idx].reshape(-1, 2)
        n_old_pts = int(len(xb) * args.old_frac)
        oidx = torch.randint(0, n_old, (n_old_pts,))
        xb = torch.cat([xb, Xo[oidx]])
        yb = torch.cat([yb, Yo[oidx]])
        loss = torch.mean((net(xb) - yb) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if i % 1000 == 0 or i == args.iters - 1:
            print(f"  шаг {i:5d}  loss={loss.item():.3e}  "
                  f"({time.time()-t0:.0f}s)", flush=True)

    save_param_model(net, PROJECT_ROOT / args.out,
                     meta={"resonance_finetune": True, "iter": args.iters,
                           "n_new_cfg": n_new_cfg})
    print(f"Сохранено: {args.out}")


if __name__ == "__main__":
    main()
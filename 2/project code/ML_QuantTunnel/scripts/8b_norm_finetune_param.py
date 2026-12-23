"""
Доводка нормы параметрического PINN (на мелкой сетке против aliasing).

Норма считается на МЕЛКОЙ сетке по x (nx_norm), иначе высокие гармоники
|Ψ|² дают aliasing и штраф не ограничивает истинную норму (та же проблема,
что в per-config моделях). MSE — на обучающих точках, норма — на мелкой
сетке x при нескольких t-срезах. Мягкий вес нормы сохраняет точность D.

Запуск:
    python scripts/8b_norm_finetune_param.py --iters 4000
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

from model.pinn_param import load_param_model, save_param_model, L, T


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, default="configs/data/barrier_param.npz")
    p.add_argument("--model", type=str, default="checkpoints/pinn_param_barrier.pt")
    p.add_argument("--iters", type=int, default=4000)
    p.add_argument("--batch_cfg", type=int, default=2)
    p.add_argument("--norm_weight", type=float, default=3.0)
    p.add_argument("--nx_norm", type=int, default=600)
    p.add_argument("--nt_norm", type=int, default=24)
    p.add_argument("--mse_pts", type=int, default=4096)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", type=str, default="checkpoints/pinn_param_barrier.pt")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    data = np.load(PROJECT_ROOT / args.data, allow_pickle=True)
    X = data["X"]; Y = data["Y"]
    n_cfg = len(data["W"])
    pts = len(X) // n_cfg
    W_a, d_a = data["W"], data["d"]
    eps_a, b_a = data["eps"], data["b"]
    Xc = torch.tensor(X.reshape(n_cfg, pts, 6))
    Yc = torch.tensor(Y.reshape(n_cfg, pts, 2))

    # Мелкая сетка для нормы.
    xn = np.linspace(-L, L, args.nx_norm)
    tn = np.linspace(0.0, T, args.nt_norm)
    dxn = xn[1] - xn[0]
    xx = np.tile(xn, args.nt_norm)
    tt = np.repeat(tn, args.nx_norm)
    grid_base = np.column_stack([xx, tt])   # (nt_norm*nx_norm, 2)

    net = load_param_model(PROJECT_ROOT / args.model)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.iters, eta_min=args.lr * 0.05)

    ngrid = args.nt_norm * args.nx_norm
    t0 = time.time()
    for i in range(args.iters):
        net.train()
        idx = rng.choice(n_cfg, args.batch_cfg, replace=False)
        B = args.batch_cfg
        # MSE на случайных обучающих точках каждой конфигурации.
        pidx = torch.randint(0, pts, (args.mse_pts,))
        xb = Xc[idx][:, pidx].reshape(B * args.mse_pts, 6)
        yb = Yc[idx][:, pidx].reshape(B * args.mse_pts, 2)
        mse = torch.mean((net(xb) - yb) ** 2)

        # Норма на мелкой сетке для каждой конфигурации.
        raws = []
        for c in idx:
            params = np.column_stack([np.full(ngrid, W_a[c]),
                                      np.full(ngrid, d_a[c]),
                                      np.full(ngrid, eps_a[c]),
                                      np.full(ngrid, b_a[c])])
            raws.append(np.column_stack([grid_base, params]))
        raw = torch.tensor(np.vstack(raws), dtype=torch.float32)
        pred = net(raw).reshape(B, args.nt_norm, args.nx_norm, 2)
        prob = pred[..., 0] ** 2 + pred[..., 1] ** 2
        integral = dxn * (prob.sum(-1) - 0.5 * (prob[..., 0] + prob[..., -1]))
        norm_loss = torch.mean((integral - 1.0) ** 2)

        loss = mse + args.norm_weight * norm_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if i % 500 == 0 or i == args.iters - 1:
            print(f"  шаг {i:5d}  MSE={mse.item():.3e}  "
                  f"norm_dev={norm_loss.item():.3e}  ({time.time()-t0:.0f}s)",
                  flush=True)

    save_param_model(net, PROJECT_ROOT / args.out,
                     meta={"norm_finetune": True, "iter": args.iters,
                           "nx_norm": args.nx_norm})
    print(f"Сохранено: {args.out}")


if __name__ == "__main__":
    main()
"""
Обучение параметрического PINN-суррогата (барьер) на эталонном датасете.

Супервизорное обучение (x,t,W,d,eps,b)->(u,v) mini-batch Adam с cosine
decay. Разбиение train/val по конфигурациям (не по точкам) — без утечки.

Запуск:
    python scripts/8_train_param.py --iters 40000 --batch 4096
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

from model.pinn_param import ParamNet, save_param_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, default="configs/data/barrier_param.npz")
    p.add_argument("--iters", type=int, default=40000)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--fourier_m", type=int, default=128)
    p.add_argument("--fourier_sigma", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val_frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="checkpoints/pinn_param_barrier.pt")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    data = np.load(PROJECT_ROOT / args.data, allow_pickle=True)
    X = data["X"]; Y = data["Y"]
    n_cfg = len(data["W"])
    pts = len(X) // n_cfg
    print(f"Датасет: {n_cfg} конфигураций, {pts} точек/конф, всего {len(X)}")

    # Разбиение по конфигурациям.
    perm = rng.permutation(n_cfg)
    n_val = max(1, int(n_cfg * args.val_frac))
    val_cfg = perm[:n_val]
    train_cfg = perm[n_val:]
    Xc = X.reshape(n_cfg, pts, 6)
    Yc = Y.reshape(n_cfg, pts, 2)
    Xtr = torch.tensor(Xc[train_cfg].reshape(-1, 6))
    Ytr = torch.tensor(Yc[train_cfg].reshape(-1, 2))
    Xva = torch.tensor(Xc[val_cfg].reshape(-1, 6))
    Yva = torch.tensor(Yc[val_cfg].reshape(-1, 2))
    print(f"train: {len(train_cfg)} конф ({len(Xtr)} точек), "
          f"val: {len(val_cfg)} конф ({len(Xva)} точек)")

    net = ParamNet(args.width, args.depth, args.fourier_m,
                   args.fourier_sigma, seed=args.seed)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"Сеть: [{args.width}]*{args.depth}, Fourier m={args.fourier_m} "
          f"σ={args.fourier_sigma}, параметров {n_params}")

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.iters, eta_min=args.lr * 0.02)

    N = len(Xtr)
    t0 = time.time()
    best_val = float("inf")
    out_path = PROJECT_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for i in range(args.iters):
        net.train()
        idx = torch.randint(0, N, (args.batch,))
        pred = net(Xtr[idx])
        loss = torch.mean((pred - Ytr[idx]) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        if i % 2000 == 0 or i == args.iters - 1:
            net.eval()
            with torch.no_grad():
                vpred = net(Xva)
                vloss = torch.mean((vpred - Yva) ** 2).item()
            elapsed = time.time() - t0
            print(f"  шаг {i:6d}  train MSE={loss.item():.3e}  "
                  f"val MSE={vloss:.3e}  ({elapsed:.0f}s)", flush=True)
            if vloss < best_val:
                best_val = vloss
                save_param_model(net, out_path,
                                 meta={"val_mse": vloss, "iter": i,
                                       "n_cfg": n_cfg, "args": vars(args)})

    print(f"\nЛучший val MSE = {best_val:.3e}")
    print(f"Модель сохранена: {out_path}")


if __name__ == "__main__":
    main()
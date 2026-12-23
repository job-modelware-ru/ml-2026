"""
Генерация датасетов для параметрического PINN (барьер и яма).

Для множества конфигураций (W, d, ε, b) или (U0, a, ε, b) считается
эталонное решение Ψ_ref(x,t) (split-operator FFT) на сетке (x,t). Из него
формируется обучающая выборка (x, t, params) -> (u, v) для супервизорного
обучения параметрической модели (проверенный подход: чистый PDE-лосс
застревает в яме отражения, эталон даёт правильную структуру).

Домены:
  барьер: x ∈ [-40, 40], t ∈ [0, 8]
  яма:    x ∈ [-50, 50], t ∈ [0, 10]   (как в Тесте 4, pinn_well.py)

Конфигурации фильтруются:
  - check_L_sufficient: пакет не достигает границ за T;
  - центр пакета успевает пройти потенциал за T (есть прошедшая волна).

Запуск:
    python configs/make_dataset.py --potential barrier --n 200 --nx 200 --nt 50
    python configs/make_dataset.py --potential well    --n 150 --nx 250 --nt 60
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

from configs.generator import sample_barrier_configs, sample_well_configs
from physics.reference_solver import simulate_tdse
from physics.boundary_conditions import check_L_sufficient
from physics.potentials import V_barrier, V_well

# Домены: барьер и яма имеют разные L, T (яма — как в Тесте 4).
L_BARRIER, T_BARRIER = 40.0, 8.0
L_WELL,    T_WELL    = 50.0, 10.0
X0 = -5.0


# ---------------------------------------------------------------------------
# Барьер
# ---------------------------------------------------------------------------

def valid_config(W, d, eps, b):
    # Ограничение энергии: пакет должен оставаться в области и успевать
    # пройти барьер за T (иначе D(T) неинформативна).
    if not (0.35 <= eps <= 2.0):
        return False
    ok, info = check_L_sufficient(L=L_BARRIER, x0=X0, b=b, eps=eps, T=T_BARRIER)
    if not ok:
        return False
    if X0 - info["v_max"] * T_BARRIER <= -L_BARRIER:
        return False
    v_center = info["v_center"]
    if X0 + v_center * T_BARRIER < d + 1.0:
        return False
    return True


def build_dataset(n, nx, nt, seed=42):
    rng = np.random.default_rng(seed)
    cfg = sample_barrier_configs(int(n * 4.0), rng)
    n_gen = len(cfg["W"])
    order = rng.permutation(n_gen)
    cfg = {k: v[order] for k, v in cfg.items()}
    xg = np.linspace(-L_BARRIER, L_BARRIER, nx)
    tg = np.linspace(0.0, T_BARRIER, nt)

    X_list, Y_list = [], []
    metas = []
    kept = 0
    for i in range(len(cfg["W"])):
        W, d, eps, b = cfg["W"][i], cfg["d"][i], cfg["eps"][i], cfg["b"][i]
        if not valid_config(W, d, eps, b):
            continue
        ref = simulate_tdse(lambda x: V_barrier(x, W, d), X0, b, eps, T_BARRIER,
                            L_box=2.5 * L_BARRIER, nx=4096, dt=0.002,
                            snapshot_times=tg)
        u = np.zeros((nt, nx)); v = np.zeros((nt, nx))
        for j, t in enumerate(tg):
            psi = ref["snapshots"][float(t)]
            u[j] = np.interp(xg, ref["x"], psi.real)
            v[j] = np.interp(xg, ref["x"], psi.imag)
        xx = np.tile(xg, nt)
        tt = np.repeat(tg, nx)
        params = np.column_stack([np.full(nt * nx, W), np.full(nt * nx, d),
                                  np.full(nt * nx, eps), np.full(nt * nx, b)])
        X_list.append(np.column_stack([xx, tt, params]))
        Y_list.append(np.column_stack([u.ravel(), v.ravel()]))
        metas.append((W, d, eps, b, cfg["mode"][i]))
        kept += 1
        if kept >= n:
            break

    X = np.vstack(X_list).astype(np.float32)
    Y = np.vstack(Y_list).astype(np.float32)
    meta = np.array(metas, dtype=object)
    return X, Y, meta, xg, tg


# ---------------------------------------------------------------------------
# Яма
# ---------------------------------------------------------------------------

def valid_config_well(U0, a, eps, b):
    if not (0.15 <= eps <= 3.5):
        return False
    ok, info = check_L_sufficient(L=L_WELL, x0=X0, b=b, eps=eps, T=T_WELL)
    if not ok:
        return False
    # Отражённая волна не должна достичь левой границы.
    if X0 - info["v_max"] * T_WELL <= -L_WELL:
        return False
    # Центр пакета должен уйти за яму: иначе D(T) информативно мало.
    if X0 + info["v_center"] * T_WELL < a + 1.0:
        return False
    return True


def build_well_dataset(n, nx, nt, seed=42):
    rng = np.random.default_rng(seed)
    cfg = sample_well_configs(int(n * 4.0), rng)
    order = rng.permutation(len(cfg["U0"]))
    cfg = {k: v[order] for k, v in cfg.items()}
    xg = np.linspace(-L_WELL, L_WELL, nx)
    tg = np.linspace(0.0, T_WELL, nt)

    X_list, Y_list = [], []
    metas = []
    kept = 0
    for i in range(len(cfg["U0"])):
        U0, a, eps, b = cfg["U0"][i], cfg["a"][i], cfg["eps"][i], cfg["b"][i]
        if not valid_config_well(U0, a, eps, b):
            continue
        ref = simulate_tdse(lambda x: V_well(x, U0, a), X0, b, eps, T_WELL,
                            L_box=2.5 * L_WELL, nx=4096, dt=0.002,
                            snapshot_times=tg)
        u = np.zeros((nt, nx)); v = np.zeros((nt, nx))
        for j, t in enumerate(tg):
            psi = ref["snapshots"][float(t)]
            u[j] = np.interp(xg, ref["x"], psi.real)
            v[j] = np.interp(xg, ref["x"], psi.imag)
        xx = np.tile(xg, nt)
        tt = np.repeat(tg, nx)
        params = np.column_stack([np.full(nt * nx, U0), np.full(nt * nx, a),
                                  np.full(nt * nx, eps), np.full(nt * nx, b)])
        X_list.append(np.column_stack([xx, tt, params]))
        Y_list.append(np.column_stack([u.ravel(), v.ravel()]))
        metas.append((U0, a, eps, b, cfg["mode"][i]))
        kept += 1
        if kept >= n:
            break

    X = np.vstack(X_list).astype(np.float32)
    Y = np.vstack(Y_list).astype(np.float32)
    meta = np.array(metas, dtype=object)
    return X, Y, meta, xg, tg


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--potential", choices=["barrier", "well"], required=True,
                   help="тип потенциала: barrier или well")
    p.add_argument("--n", type=int, default=None,
                   help="число конфигураций (по умолчанию 200 барьер / 150 яма)")
    p.add_argument("--nx", type=int, default=None,
                   help="точек по x (по умолчанию 200 барьер / 250 яма)")
    p.add_argument("--nt", type=int, default=None,
                   help="точек по t (по умолчанию 50 барьер / 60 яма)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default=None,
                   help="путь .npz (по умолчанию configs/data/{barrier,well}_param.npz)")
    args = p.parse_args()

    if args.potential == "barrier":
        n   = args.n  if args.n  is not None else 200
        nx  = args.nx if args.nx is not None else 200
        nt  = args.nt if args.nt is not None else 50
        out = args.out or "configs/data/barrier_param.npz"
        L, T = L_BARRIER, T_BARRIER
        print(f"Генерация датасета (барьер): n={n}, nx={nx}, nt={nt}, "
              f"L={L}, T={T}")
        X, Y, meta, xg, tg = build_dataset(n, nx, nt, args.seed)
    else:
        n   = args.n  if args.n  is not None else 150
        nx  = args.nx if args.nx is not None else 250
        nt  = args.nt if args.nt is not None else 60
        out = args.out or "configs/data/well_param.npz"
        L, T = L_WELL, T_WELL
        print(f"Генерация датасета (яма): n={n}, nx={nx}, nt={nt}, "
              f"L={L}, T={T}")
        X, Y, meta, xg, tg = build_well_dataset(n, nx, nt, args.seed)

    print(f"Конфигураций kept: {len(meta)}, точек: {len(X)}")
    modes = {}
    for m in meta:
        modes[m[4]] = modes.get(m[4], 0) + 1
    print(f"Режимы: {modes}")
    print(f"X shape {X.shape}, Y shape {Y.shape}")

    out_path = PROJECT_ROOT / out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.potential == "barrier":
        np.savez_compressed(
            out_path, X=X, Y=Y, xg=xg, tg=tg, L=L, T=T,
            W=np.array([m[0] for m in meta]),
            d=np.array([m[1] for m in meta]),
            eps=np.array([m[2] for m in meta]),
            b=np.array([m[3] for m in meta]),
            mode=np.array([m[4] for m in meta]),
        )
    else:
        np.savez_compressed(
            out_path, X=X, Y=Y, xg=xg, tg=tg, L=L, T=T,
            U0=np.array([m[0] for m in meta]),
            a=np.array([m[1] for m in meta]),
            eps=np.array([m[2] for m in meta]),
            b=np.array([m[3] for m in meta]),
            mode=np.array([m[4] for m in meta]),
        )

    print(f"Сохранено: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
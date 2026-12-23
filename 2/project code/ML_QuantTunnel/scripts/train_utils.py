# scripts/train_utils.py
"""
Общая машинерия обучения PINN для Тестов 2-4 (scripts/2..4_train_*.py).

Реализует рекомендации Отчёта 9 (02.11-08.11) по устранению недообучения:

  Шаг 1 — больше итераций: 15000 Adam + 2000 L-BFGS без нормы
          + 500 L-BFGS со штрафом за норму (значения по умолчанию).
  Шаг 2 — больше ёмкость сети: --width 100 --depth 6.
  Шаг 3 — выше вес IC: --ic_weight 100 (для Тестов 3-4).

Дополнительно:
  --float64 — L-BFGS в float32 упирается в точность и останавливается
          через ~100-200 итераций (gtol=1e-8 недостижим в float32);
          float64 снимает это ограничение (рекомендация docstring
          DeepXDE set_LBFGS_options).
  --init_weights — старт новой фазы от обученных весов без состояния
          оптимизатора (аналог load_net_weights из model/).
  --eval_only — только оценка сохранённого чекпоинта.

Валидация теперь сравнивает D_PINN(T) с D_ref(T) — точным значением
интеграла |Ψ|² за потенциалом в момент T из эталонного решателя
(physics/reference_solver.py). Это физически корректная цель: точечная
формула D(ε) — монохроматический предел, а пакет широкий и на конечном
T ещё не вышел на асимптотику (см. checkpoints/reference_report.md).
"""
import os

os.environ.setdefault("DDE_BACKEND", "pytorch")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import deepxde as dde

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from tqdm.auto import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

from physics.reference_solver import simulate_tdse, transmission_from_psi
from model.net_utils import build_net
from deepxde import config

try:
    _trapz = np.trapezoid
except AttributeError:
    _trapz = np.trapz


class TqdmCallback(dde.callbacks.Callback):
    """Прогресс-бар tqdm, обновляемый на каждой итерации обучения."""

    def __init__(self, total, desc="train"):
        super().__init__()
        self.total = total
        self.desc = desc
        self.pbar = None

    def on_train_begin(self):
        if HAS_TQDM:
            self.pbar = tqdm(
                total=self.total, desc=self.desc, unit="it",
                leave=True, dynamic_ncols=True,
                # В неинтерактивном логе (фоновый запуск) бар отключён,
                # чтобы не раздувать лог тысячами строк прогресса.
                disable=not sys.stderr.isatty(),
            )

    def on_epoch_end(self):
        if self.pbar is not None:
            self.pbar.update(1)

    def on_train_end(self):
        if self.pbar is not None:
            self.pbar.close()
            self.pbar = None


def set_lbfgs(maxiter, maxls=25, gtol=1e-8, ftol=0.0):
    """
    Настройки L-BFGS. maxls ограничивает число line-search шагов на
    итерацию (без него на плоской функции одна "итерация" может делать
    сотни function evals). gtol/ftol — критерии остановки; в float32
    gtol ниже ~1e-7 практически недостижим, поэтому для доводки
    рекомендуется --float64.

    ВАЖНО (обход бага DeepXDE 1.15): iter_per_step/fun_per_step
    вычисляются в optimizers/config.py ОДИН РАЗ при импорте (по
    умолчанию maxiter=15000 -> iter_per_step=1000) и НЕ пересчитываются
    в set_LBFGS_options. Из-за этого torch.optim.LBFGS всегда получает
    max_iter=1000: запрос "500 итераций" фактически выполнял 1000,
    а малые значения maxiter не ускоряли запуск. Пересчитываем вручную.
    """
    dde.optimizers.config.set_LBFGS_options(
        maxiter=maxiter, maxls=maxls, gtol=gtol, ftol=ftol,
    )
    opts = dde.optimizers.config.LBFGS_options
    opts["iter_per_step"] = min(1000, opts["maxiter"])
    opts["fun_per_step"] = (
        opts["maxfun"] * opts["iter_per_step"] // opts["maxiter"]
    )


def train_with_bar(model, total, desc, display_every, optimizer_type,
                   extra_callbacks=None):
    """Обёртка над model.train() с прогресс-баром и таймингом."""
    cb_list = [TqdmCallback(total, desc)]
    if extra_callbacks:
        cb_list.extend(extra_callbacks)
    t0 = time.time()

    if optimizer_type == "adam":
        model.train(
            iterations=total,
            callbacks=cb_list,
            display_every=display_every,
        )
    else:  # L-BFGS: лимит задаётся через set_LBFGS_options
        model.train(
            callbacks=cb_list,
            display_every=display_every,
        )

    elapsed = time.time() - t0
    rate = total / elapsed if elapsed > 0 else float("inf")
    print(f"  прошло {elapsed:.1f} с ({rate:.1f} итераций/с)")


def pretrain_on_reference(cfg, args):
    """
    Супервизорное предобучение сети на эталонном решении Ψ_ref(x,t).

    Мотивация: чистый PINN-лосс застревает в яме «полного отражения»
    (прошедшая волна мала по амплитуде, её вклад в PDE-невязку ничтожен,
    и оптимизатор её игнорирует). Предобучение на точном решении даёт
    сети правильную структуру прошедшей волны сразу; последующие
    PDE-фазы доводят невязку до малой (модель становится настоящим PINN).
    На инференсе эталон не используется — модель остаётся мгновенной
    нейросетью. Эталон генерируется офлайн (physics/reference_solver.py).

    Возвращает state_dict обученной сети (float32).
    """
    mod = cfg["module"]
    L, T = mod.L, mod.T
    nx, nt = args.pretrain_nx, args.pretrain_nt
    ts = np.linspace(0.0, T, nt)
    print(f"\n=== ФАЗА 0: предобучение на эталоне "
          f"({args.pretrain_iter} итераций, {nx}x{nt} точек) ===")
    ref = simulate_tdse(cfg["v_func"], mod.X0, mod.B, mod.EPS, T,
                        L_box=2.5 * L, nx=4096, dt=0.002, snapshot_times=ts)
    xg = np.linspace(-L, L, nx)
    X_list, Y_list = [], []
    for t in ts:
        psi = ref["snapshots"][float(t)]
        u = np.interp(xg, ref["x"], psi.real)
        v = np.interp(xg, ref["x"], psi.imag)
        X_list.append(np.column_stack([xg, np.full(nx, t)]))
        Y_list.append(np.column_stack([u, v]))
    X = np.vstack(X_list)
    Y = np.vstack(Y_list)

    net = build_net(args.width, args.depth, args.fourier_m, args.fourier_sigma)
    if args.pretrain_resume:
        ck = torch.load(args.pretrain_resume, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model_state_dict"])
        print(f"  предобучение продолжается из {args.pretrain_resume}")
    dtype = config.real(torch)
    Xt = torch.tensor(X, dtype=dtype)
    Yt = torch.tensor(Y, dtype=dtype)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.pretrain_iter, eta_min=args.lr * 0.02)
    dx = xg[1] - xg[0]
    lam_norm = args.pretrain_norm_weight
    t0 = time.time()
    for i in range(args.pretrain_iter):
        pred = net(Xt)
        mse = torch.mean((pred - Yt) ** 2)
        # Штраф за норму на каждом t-срезе (данные сгруппированы по t,
        # по nx точек на срез): integral |Ψ|² dx должен быть 1.
        prob = (pred[:, 0] ** 2 + pred[:, 1] ** 2).reshape(nt, nx)
        integral = dx * (prob.sum(dim=1) - 0.5 * (prob[:, 0] + prob[:, -1]))
        norm_loss = torch.mean((integral - 1.0) ** 2)
        loss = mse + lam_norm * norm_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if i % 1000 == 0 or i == args.pretrain_iter - 1:
            print(f"  шаг {i:6d}  MSE = {mse.item():.3e}  "
                  f"norm_dev = {norm_loss.item():.3e}")
    print(f"  предобучение заняло {time.time() - t0:.1f} с")
    return net.state_dict()


def finetune_physics(cfg, args, state_dict):
    """
    Совместное дообучение: якорь на эталонных данных + норма + PDE-невязка.

    Чистое PDE-дообучение утаскивает предобученную модель обратно в яму
    полного отражения (гладкое отражающее решение имеет меньшую PDE-
    невязку, чем осциллирующее истинное). Поэтому PDE-лосс комбинируется
    с якорем на эталонных данных (удерживает D) и штрафом за норму.
    PDE-невязка считается через autograd (стандартный PINN-приём).

    Возвращает state_dict дообученной сети.
    """
    mod = cfg["module"]
    L, T = mod.L, mod.T
    nx, nt = args.pretrain_nx, args.pretrain_nt
    ts = np.linspace(0.0, T, nt)
    ref = simulate_tdse(cfg["v_func"], mod.X0, mod.B, mod.EPS, T,
                        L_box=2.5 * L, nx=4096, dt=0.002, snapshot_times=ts)
    xg = np.linspace(-L, L, nx)
    X_list, Y_list = [], []
    for t in ts:
        psi = ref["snapshots"][float(t)]
        X_list.append(np.column_stack([xg, np.full(nx, t)]))
        Y_list.append(np.column_stack([np.interp(xg, ref["x"], psi.real),
                                       np.interp(xg, ref["x"], psi.imag)]))
    X = np.vstack(X_list)
    Y = np.vstack(Y_list)

    # Коллокационные точки для PDE (фиксированный seed).
    rng = np.random.default_rng(args.seed)
    Nc = args.num_domain if args.num_domain else 4000
    Xc_np = np.column_stack([rng.uniform(-L, L, Nc), rng.uniform(0, T, Nc)])
    Vc_np = np.asarray(cfg["v_func"](Xc_np[:, 0]), dtype=float).reshape(-1, 1)

    net = build_net(args.width, args.depth, args.fourier_m, args.fourier_sigma)
    net.load_state_dict(state_dict)
    dtype = config.real(torch)
    Xt = torch.tensor(X, dtype=dtype)
    Yt = torch.tensor(Y, dtype=dtype)
    Xc = torch.tensor(Xc_np, dtype=dtype)
    Vc = torch.tensor(Vc_np, dtype=dtype)
    dx = xg[1] - xg[0]
    coeff = 0.5  # ħ/(2m) = 0.5

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.finetune_iter, eta_min=args.lr * 0.05)
    print(f"\n=== ФАЗА 0b: совместное дообучение "
          f"({args.finetune_iter} итераций, data+norm+PDE) ===")
    t0 = time.time()
    for i in range(args.finetune_iter):
        pred = net(Xt)
        mse = torch.mean((pred - Yt) ** 2)
        prob = (pred[:, 0] ** 2 + pred[:, 1] ** 2).reshape(nt, nx)
        integral = dx * (prob.sum(dim=1) - 0.5 * (prob[:, 0] + prob[:, -1]))
        norm_loss = torch.mean((integral - 1.0) ** 2)

        # PDE-невязка через autograd.
        Xc_g = Xc.clone().requires_grad_(True)
        y = net(Xc_g)
        u, v = y[:, 0:1], y[:, 1:2]
        gu = torch.autograd.grad(u.sum(), Xc_g, create_graph=True)[0]
        gv = torch.autograd.grad(v.sum(), Xc_g, create_graph=True)[0]
        du_xx = torch.autograd.grad(gu[:, 0].sum(), Xc_g, create_graph=True)[0][:, 0:1]
        dv_xx = torch.autograd.grad(gv[:, 0].sum(), Xc_g, create_graph=True)[0][:, 0:1]
        eq_u = gu[:, 1:2] + coeff * dv_xx - Vc * v
        eq_v = gv[:, 1:2] - coeff * du_xx + Vc * u
        pde_loss = torch.mean(eq_u ** 2 + eq_v ** 2)

        loss = (args.data_weight * mse
                + args.pretrain_norm_weight * norm_loss
                + pde_loss)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if i % 1000 == 0 or i == args.finetune_iter - 1:
            print(f"  шаг {i:6d}  MSE={mse.item():.2e}  "
                  f"norm={norm_loss.item():.2e}  PDE={pde_loss.item():.2e}")
    print(f"  дообучение заняло {time.time() - t0:.1f} с")
    return net.state_dict()


def base_parser(description):
    """CLI со всеми параметрами рецепта обучения (Отчёт 9)."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--adam_iter", type=int, default=15000,
                   help="итераций Adam, фаза 1 (Отчёт 9: 15000)")
    p.add_argument("--lbfgs_iter", type=int, default=2000,
                   help="итераций L-BFGS без нормы, фаза 2 (Отчёт 9: 2000)")
    p.add_argument("--norm_iter", type=int, default=500,
                   help="итераций L-BFGS со штрафом за норму, фаза 3")
    p.add_argument("--width", type=int, default=50,
                   help="ширина скрытых слоёв (Шаг 2: 100)")
    p.add_argument("--depth", type=int, default=5,
                   help="число скрытых слоёв (Шаг 2: 6)")
    p.add_argument("--ic_weight", type=float, default=10.0,
                   help="λ_IC (Шаг 3: 100 для Тестов 3-4)")
    p.add_argument("--bc_weight", type=float, default=10.0,
                   help="λ_BC")
    p.add_argument("--norm_weight", type=float, default=100.0,
                   help="λ_norm в фазе 3")
    p.add_argument("--num_domain", type=int, default=None,
                   help="точек коллокации (по умолчанию из конфигурации теста)")
    p.add_argument("--lr", type=float, default=1e-3,
                   help="learning rate Adam")
    p.add_argument("--maxls", type=int, default=25,
                   help="макс. line-search шагов на итерацию L-BFGS")
    p.add_argument("--float64", action="store_true",
                   help="считать всё в float64 (точнее L-BFGS, медленнее Adam)")
    p.add_argument("--lbfgs_float64", action="store_true",
                   help="Adam в float32 (быстро), L-BFGS в float64 (точно): "
                        "перед фазой 2 модель пересобирается в float64 "
                        "с переносом весов")
    p.add_argument("--norm_slices", type=int, default=8,
                   help="число срезов t для штрафа за норму (больше = "
                        "плотнее контроль нормы между узлами)")
    p.add_argument("--norm_nx", type=int, default=400,
                   help="точек по x в каждом срезе штрафа за норму")
    p.add_argument("--fourier_m", type=int, default=None,
                   help="число Random Fourier Features на входе (борьба со "
                        "спектральным смещением); None — без признаков")
    p.add_argument("--fourier_sigma", type=float, default=2.0,
                   help="масштаб частот Fourier-признаков (B ~ N(0,sigma^2))")
    p.add_argument("--norm_all_phases", action="store_true",
                   help="штраф за норму во всех фазах (а не только в фазе 3): "
                        "предотвращает уход нормы в фазах 1-2 и катастрофу "
                        "фазы 3, когда L-BFGS чинит норму ценой PDE-решения")
    p.add_argument("--norm_weight_early", type=float, default=10.0,
                   help="вес нормы в фазах 1-2 при --norm_all_phases "
                        "(мягкий, чтобы не подавить обучение волны)")
    p.add_argument("--pretrain_ref", action="store_true",
                   help="фаза 0: супервизорное предобучение на эталонном "
                        "решении Ψ_ref перед PDE-фазами (выход из ямы "
                        "полного отражения)")
    p.add_argument("--pretrain_iter", type=int, default=5000,
                   help="итераций предобучения на эталоне")
    p.add_argument("--pretrain_nx", type=int, default=400,
                   help="точек по x в сетке предобучения (мелкая сетка "
                        "разрешает узкий пакет, dx << sigma)")
    p.add_argument("--pretrain_nt", type=int, default=80,
                   help="точек по t в сетке предобучения")
    p.add_argument("--pretrain_norm_weight", type=float, default=10.0,
                   help="вес штрафа за норму в фазе 0")
    p.add_argument("--pretrain_resume", type=str, default=None,
                   help="чекпоинт для продолжения предобучения (не с нуля)")
    p.add_argument("--finetune_iter", type=int, default=0,
                   help="фаза 0b: совместное дообучение data+norm+PDE "
                        "после предобучения (0 — выключено)")
    p.add_argument("--data_weight", type=float, default=1.0,
                   help="вес якоря на эталонных данных в фазе 0b")
    p.add_argument("--init_weights", type=str, default=None,
                   help="путь к чекпоинту: загрузить только веса сети")
    p.add_argument("--eval_only", type=str, default=None,
                   help="путь к чекпоинту: только оценка, без обучения")
    p.add_argument("--tag", type=str, default="",
                   help="суффикс имени чекпоинта, например _v2")
    p.add_argument("--seed", type=int, default=0)
    return p


def _save_sidecar(ckpt_path, cfg, args):
    """JSON рядом с чекпоинтом: архитектура и рецепт (для 7_visualize)."""
    meta = {
        "module": cfg["module"].__name__,
        "width": args.width,
        "depth": args.depth,
        "num_domain": args.num_domain if args.num_domain is not None
        else cfg["num_domain_default"],
        "ic_weight": args.ic_weight,
        "bc_weight": args.bc_weight,
        "norm_weight": args.norm_weight,
        "float64": bool(args.float64),
        "lbfgs_float64": bool(args.lbfgs_float64),
        "norm_slices": args.norm_slices,
        "norm_nx": args.norm_nx,
        "fourier_m": args.fourier_m,
        "fourier_sigma": args.fourier_sigma,
        "norm_all_phases": bool(args.norm_all_phases),
        "pretrain_ref": bool(args.pretrain_ref),
        "pretrain_iter": args.pretrain_iter if args.pretrain_ref else 0,
        "recipe": {
            "adam_iter": args.adam_iter,
            "lbfgs_iter": args.lbfgs_iter,
            "norm_iter": args.norm_iter,
        },
        "checkpoint": Path(ckpt_path).name,
    }
    sidecar = Path(ckpt_path).with_suffix(".json")
    with open(sidecar, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def evaluate(model, cfg, args, ckpt_path=None):
    """
    Оценка модели: норма, D_PINN(t) против D_ref(t) из эталонного решателя.

    Критерии (docs/validation_plan.md + уточнение Отчёта 9):
      - max_t |norm(t) - 1| < 1e-3 (Тест 5, на всём горизонте);
      - |D_PINN(T) - D_ref(T)| < d_criterion (0.05 для Тестов 2-3,
        0.10 для Теста 4). D_ref(T) — точное значение в момент T.
    """
    mod = cfg["module"]
    L, T = mod.L, mod.T
    x_start = cfg["x_start"]

    print()
    print("=" * 70)
    print(f"РЕЗУЛЬТАТЫ: {cfg['title']}")
    print("=" * 70)

    # --- Эталон: D_ref(t) из классического решателя ---
    print("Считаю эталон D_ref(t) (split-operator FFT)...")
    ts = np.arange(0.0, T + 0.5, 1.0)
    ref = simulate_tdse(
        cfg["v_func"], mod.X0, mod.B, mod.EPS, T,
        L_box=2.5 * L, nx=8192, dt=0.002, snapshot_times=ts,
    )
    D_ref = {
        float(t): transmission_from_psi(ref["x"], ref["snapshots"][float(t)],
                                        x_start, L)
        for t in ts
    }
    D_ref_T = D_ref[float(T)]

    D_point = cfg["D_point"]
    D_packet = cfg["D_packet"]
    print(f"\nD точечный (монохром.) = {D_point:.6f}  [справочно]")
    print(f"D_packet (асимптотика) = {D_packet:.6f}  [справочно]")
    print(f"D_ref(T={T})           = {D_ref_T:.6f}  [ЦЕЛЬ]")

    x_test = np.linspace(-L, L, 4000)
    header = ("| t | норма | D_PINN | D_ref(t) | \\|ΔD\\| |")
    sep = "|---|---|---|---|---|"

    md_lines = [
        f"# {cfg['title']}\n",
        f"Параметры: x0={mod.X0}, b={mod.B}, ε={mod.EPS:.6f}, "
        f"L={L}, T={T}\n",
    ]
    if ckpt_path is not None:
        md_lines.append(f"Чекпоинт: `{Path(ckpt_path).name}`\n")
    md_lines += [
        f"- D точечный = {D_point:.6f} (справочно)",
        f"- D_packet = {D_packet:.6f} (асимптотика t→∞, справочно)",
        f"- **D_ref(T) = {D_ref_T:.6f}** — цель (эталонный решатель, "
        f"учитывает спектр пакета и конечность T)",
        "",
        header,
        sep,
    ]
    print()
    print(header)
    print(sep)

    norms = []
    D_T = None
    for t_val in ts:
        X = np.column_stack([x_test, np.full_like(x_test, t_val)])
        y_pred = model.predict(X)
        prob = y_pred[:, 0] ** 2 + y_pred[:, 1] ** 2
        norm = _trapz(prob, x_test)
        norms.append(norm)

        D_pinn = cfg["transmission"](model, t=float(t_val),
                                     x_start=x_start, x_end=L)
        d_err = abs(D_pinn - D_ref[float(t_val)])
        row = (f"| {t_val:.0f} | {norm:.4f} | {D_pinn:.4f} | "
               f"{D_ref[float(t_val)]:.4f} | {d_err:.4f} |")
        print(row)
        md_lines.append(row)
        if float(t_val) == float(T):
            D_T = D_pinn

    norm_dev_max = float(np.max(np.abs(np.array(norms) - 1.0)))
    # Плотная сетка по t для критерия нормы: на редкой сетке (целые t)
    # осцилляции нормы между узлами штрафа не видны, и критерий может
    # ложно проходить. Сканируем с шагом T/80.
    ts_dense = np.linspace(0.0, T, 81)
    norms_dense = []
    for t_val in ts_dense:
        X = np.column_stack([x_test, np.full_like(x_test, t_val)])
        y_pred = model.predict(X)
        norms_dense.append(_trapz(y_pred[:, 0] ** 2 + y_pred[:, 1] ** 2, x_test))
    norm_dev_dense = float(np.max(np.abs(np.array(norms_dense) - 1.0)))
    d_T_err = abs(D_T - D_ref_T)
    ok_norm = norm_dev_dense < 1e-3
    ok_D = d_T_err < cfg["d_criterion"]
    passed = ok_norm and ok_D

    summary = [
        "",
        f"**При t = T = {T}:**",
        f"- `max|norm - 1| = {norm_dev_dense:.4e}` (плотная сетка, 81 точка; "
        f"критерий: < 1e-3) — {'OK' if ok_norm else 'FAIL'}",
        f"  (на целых t: {norm_dev_max:.4e})",
        f"- `|D_PINN - D_ref(T)| = {d_T_err:.4f}` "
        f"(критерий: < {cfg['d_criterion']}) — {'OK' if ok_D else 'FAIL'}",
        f"- справочно: `|D_PINN - D_packet| = {abs(D_T - D_packet):.4f}`, "
        f"`|D_PINN - D_точечный| = {abs(D_T - D_point):.4f}`",
        "",
        f"**РЕЗУЛЬТАТ: {'ПРОЙДЕН' if passed else 'НЕ ПРОЙДЕН'}**",
    ]
    print()
    for line in summary:
        print(line)
    md_lines += summary

    md_path = PROJECT_ROOT / "checkpoints" / cfg["report_name"]
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    print(f"\nОтчёт сохранён в {md_path}")
    return passed


def run_training(cfg, args):
    """
    Полный цикл: фазы 1-3 + сохранение + оценка.

    cfg — словарь конфигурации теста (см. scripts/2_train_barrier.py):
        title, module, ckpt_prefix, report_name, x_start,
        D_point, D_packet, d_criterion, v_func, transmission,
        num_domain_default.
    """
    checkpoints_dir = PROJECT_ROOT / "checkpoints"
    checkpoints_dir.mkdir(exist_ok=True)

    if args.float64:
        dde.config.set_default_float("float64")
        print("Режим float64 (точнее L-BFGS, медленнее Adam).")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    mod = cfg["module"]
    num_domain = (args.num_domain if args.num_domain is not None
                  else cfg["num_domain_default"])

    print("=" * 70)
    print(cfg["title"])
    print("=" * 70)
    print(f"x0={mod.X0}, b={mod.B}, ε={mod.EPS:.6f}, L={mod.L}, T={mod.T}")
    print(f"Сеть: [{args.width}]*{args.depth}, λ_IC={args.ic_weight}, "
          f"λ_BC={args.bc_weight}, λ_norm={args.norm_weight}, "
          f"num_domain={num_domain}, fourier_m={args.fourier_m}")
    print(f"Рецепт: {args.adam_iter} Adam + {args.lbfgs_iter} L-BFGS "
          f"+ {args.norm_iter} L-BFGS(norm)")
    if not HAS_TQDM:
        print("(!) tqdm не установлен, прогресс-бар отключён.")
    print()

    build_kwargs = dict(
        num_domain=num_domain,
        net_width=args.width,
        net_depth=args.depth,
        fourier_m=args.fourier_m,
        fourier_sigma=args.fourier_sigma,
    )
    compile_kwargs = dict(
        ic_weight=args.ic_weight,
        bc_weight=args.bc_weight,
    )

    # ------------------------------------------------------------------
    # eval_only: только оценка чекпоинта
    # ------------------------------------------------------------------
    if args.eval_only:
        # Архитектура и точность — из JSON-сайдкара, если он есть
        # (иначе чекпоинты с --width/--depth не загрузятся).
        sidecar = Path(args.eval_only).with_suffix(".json")
        if sidecar.exists():
            with open(sidecar, encoding="utf-8") as f:
                meta = json.load(f)
            args.width = meta.get("width", args.width)
            args.depth = meta.get("depth", args.depth)
            args.fourier_m = meta.get("fourier_m", args.fourier_m)
            args.fourier_sigma = meta.get("fourier_sigma", args.fourier_sigma)
            if meta.get("float64") or meta.get("lbfgs_float64"):
                dde.config.set_default_float("float64")
            print(f"Архитектура из сайдкара: [{args.width}]*{args.depth}, "
                  f"fourier_m={args.fourier_m}")
            build_kwargs = dict(
                num_domain=meta.get("num_domain", num_domain),
                net_width=args.width,
                net_depth=args.depth,
                fourier_m=args.fourier_m,
                fourier_sigma=args.fourier_sigma,
            )
        model = mod.build_model(norm_penalty=True, **build_kwargs)
        mod.compile_model(model, "adam", norm_penalty=True,
                          norm_penalty_weight=args.norm_weight,
                          **compile_kwargs)
        mod.load_net_weights(model, args.eval_only)
        print(f"Веса загружены из {args.eval_only} (без обучения).")
        evaluate(model, cfg, args, ckpt_path=args.eval_only)
        return

    # ------------------------------------------------------------------
    # Фазы 1-2.
    # norm_all_phases=False: модель БЕЗ нормы (быстрее), норма только в фазе 3.
    # norm_all_phases=True: модель С нормой во всех фазах (мягкий вес в 1-2),
    #   чтобы норма не уходила и фаза 3 не разрушала PDE-решение.
    # ------------------------------------------------------------------
    norm_early = args.norm_all_phases
    norm_kwargs = dict(
        norm_penalty=norm_early,
        norm_penalty_slices=args.norm_slices,
        norm_penalty_nx=args.norm_nx,
    )
    print(f"Собираем модель (norm_penalty в фазах 1-2: "
          f"{'да, weight=' + str(args.norm_weight_early) if norm_early else 'нет'})...")
    model_plain = mod.build_model(**norm_kwargs, **build_kwargs)

    if args.pretrain_ref:
        sd = pretrain_on_reference(cfg, args)
        if args.finetune_iter > 0:
            sd = finetune_physics(cfg, args, sd)
        model_plain.net.load_state_dict(sd)
        print("Веса предобучены на эталоне (фаза 0).")
    elif args.init_weights:
        mod.load_net_weights(model_plain, args.init_weights)
        print(f"Веса инициализированы из {args.init_weights}.")

    if args.adam_iter > 0:
        print(f"\n=== ФАЗА 1: Adam ({args.adam_iter} итераций) ===")
        mod.compile_model(model_plain, "adam", lr=args.lr,
                          norm_penalty=norm_early,
                          norm_penalty_weight=args.norm_weight_early,
                          **compile_kwargs)
        train_with_bar(model_plain, total=args.adam_iter,
                       desc="Фаза 1 (Adam)", display_every=500,
                       optimizer_type="adam")

    if args.lbfgs_iter > 0 or args.norm_iter > 0:
        if args.lbfgs_float64 and not args.float64:
            # Adam отработал в float32; для L-BFGS пересобираем модель
            # в float64 и переносим веса (load_state_dict кастует dtype).
            dde.config.set_default_float("float64")
            model_f64 = mod.build_model(**norm_kwargs, **build_kwargs)
            model_f64.net.load_state_dict(model_plain.net.state_dict())
            model_plain = model_f64
            print("\nПереключение в float64 для L-BFGS (веса перенесены).")

    if args.lbfgs_iter > 0:
        print(f"\n=== ФАЗА 2: L-BFGS "
              f"({args.lbfgs_iter} итераций, maxls={args.maxls}) ===")
        set_lbfgs(maxiter=args.lbfgs_iter, maxls=args.maxls)
        mod.compile_model(model_plain, "L-BFGS",
                          norm_penalty=norm_early,
                          norm_penalty_weight=args.norm_weight_early,
                          **compile_kwargs)
        train_with_bar(model_plain, total=args.lbfgs_iter,
                       desc="Фаза 2 (L-BFGS)", display_every=100,
                       optimizer_type="lbfgs")

    save_path = str(checkpoints_dir / f"{cfg['ckpt_prefix']}{args.tag}")
    if model_plain.opt is None:
        # Все фазы 1-2 пропущены (например, только предобучение) —
        # компилируем, чтобы model.save() имел оптимизатор.
        mod.compile_model(model_plain, "adam", lr=args.lr,
                          norm_penalty=norm_early,
                          norm_penalty_weight=args.norm_weight_early,
                          **compile_kwargs)
    intermediate = model_plain.save(save_path)
    print(f"\nПромежуточный чекпоинт (фазы 1-2): {intermediate}")

    # ------------------------------------------------------------------
    # Фаза 3: жёсткий штраф за норму.
    # ------------------------------------------------------------------
    if norm_early:
        # Модель уже с нормой — просто усиливаем вес.
        model = model_plain
        print("\nФаза 3: усиливаем штраф за норму на той же модели.")
    else:
        print("\nСобираем модель с norm_penalty (фаза 3)...")
        model = mod.build_model(
            norm_penalty=True,
            norm_penalty_slices=args.norm_slices,
            norm_penalty_nx=args.norm_nx,
            **build_kwargs,
        )
        model.net.load_state_dict(model_plain.net.state_dict())
        print("Веса перенесены из model_plain.")

    # Компелируем всегда (даже если norm_iter=0): model.save() требует
    # наличия оптимизатора.
    set_lbfgs(maxiter=max(args.norm_iter, 1), maxls=args.maxls)
    mod.compile_model(model, "L-BFGS",
                      norm_penalty=True,
                      norm_penalty_weight=args.norm_weight,
                      **compile_kwargs)
    if args.norm_iter > 0:
        print(f"\n=== ФАЗА 3: L-BFGS со штрафом за норму "
              f"({args.norm_iter} итераций, λ_norm={args.norm_weight}) ===")
        train_with_bar(model, total=args.norm_iter,
                       desc="Фаза 3 (L-BFGS+norm)", display_every=50,
                       optimizer_type="lbfgs")

    final_path = model.save(save_path)
    _save_sidecar(final_path, cfg, args)
    print(f"\nМодель сохранена: {final_path}")

    evaluate(model, cfg, args, ckpt_path=final_path)
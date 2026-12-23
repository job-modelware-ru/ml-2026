# scripts/6_check_reference.py
"""
Эталонные значения D_ref(t) для Тестов 1-4 из классического решателя
(physics/reference_solver.py, split-operator FFT).

Зачем: точечная формула D(ε) — монохроматический предел, а начальное
условие — широкий гауссов пакет. Кроме того, на конечном t=T прошедший
пакет ещё не полностью ушёл за потенциал, и D(T) ниже асимптотики.
Эталонный решатель даёт физически корректную цель D_ref(T) для сравнения
с D_PINN(T), а также профили |Ψ|² для визуализации (scripts/7_visualize.py).

Запуск:
    python scripts/6_check_reference.py

Результат: таблица в консоли и checkpoints/reference_report.md.
"""
import os

os.environ["DDE_BACKEND"] = "pytorch"

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from physics.reference_solver import (
    simulate_tdse,
    transmission_from_psi,
    free_transmission_analytic,
)
from physics.analytics import (
    D_barrier_below_W,
    D_barrier_above_W,
    D_well,
    D_packet_barrier,
    D_packet_well,
)
from physics.potentials import V_barrier, V_well

from model import pinn_free, pinn_barrier, pinn_barrier_above, pinn_well


def check_one(name, mod, v_func, x_start, D_point, D_packet,
              L_box=None, nx=8192, dt=0.002):
    """Прогон эталона для одной конфигурации; возвращает строки отчёта."""
    L, T = mod.L, mod.T
    if L_box is None:
        L_box = 2.5 * L
    ts = np.arange(0.0, T + 0.5, 1.0)

    res = simulate_tdse(
        v_func, mod.X0, mod.B, mod.EPS, T,
        L_box=L_box, nx=nx, dt=dt, snapshot_times=ts,
    )
    x = res["x"]

    lines = [
        f"## {name}",
        "",
        f"Параметры: x0={mod.X0}, b={mod.B}, ε={mod.EPS:.6f}, "
        f"L={L}, T={T}. Ящик: L_box={L_box}, nx={nx}, dt={dt}.",
        "",
        f"- D (точечный, монохроматический) = {D_point:.6f}",
        f"- D_packet (асимптотика t→∞)    = {D_packet:.6f}",
        "",
        "| t | norm_ref | D_ref(t) |",
        "|---|---|---|",
    ]
    print(f"\n=== {name} ===")
    print(f"D_point={D_point:.6f}, D_packet={D_packet:.6f}")
    print("| t | norm_ref | D_ref(t) |")
    print("|---|---|---|")

    D_T = None
    for t in ts:
        psi = res["snapshots"][float(t)]
        norm = res["norms"][float(t)]
        D_t = transmission_from_psi(x, psi, x_start, L)
        row = f"| {t:.0f} | {norm:.6f} | {D_t:.6f} |"
        print(row)
        lines.append(row)
        if float(t) == float(T):
            D_T = D_t

    lines += [
        "",
        f"**D_ref(T={T}) = {D_T:.6f}** — корректная цель для D_PINN(T); "
        f"отличие от асимптотики D_packet: {abs(D_T - D_packet):.4f}.",
        "",
    ]
    return lines, res


def main():
    md = [
        "# Эталонные значения D_ref(t) (split-operator FFT)",
        "",
        "Решатель: physics/reference_solver.py. Метод: схема Странга, "
        "периодический ящик, контроль сходимости по dt ниже.",
        "",
        "D_ref(T) — физически корректная цель для сравнения с D_PINN(T): "
        "учитывает и спектр пакета, и конечность горизонта T.",
        "",
    ]

    # --- Тест 1: свободное движение, сверка с точным гауссианом ---
    mod = pinn_free
    ts = np.arange(0.0, mod.T + 0.5, 1.0)
    res = simulate_tdse(
        lambda x: np.zeros_like(x), mod.X0, mod.B, mod.EPS, mod.T,
        L_box=2.5 * mod.L, nx=8192, dt=0.002, snapshot_times=ts,
    )
    x = res["x"]
    print("=== Тест 1: свободное движение (сверка с точным гауссианом) ===")
    print("| t | D_ref | D_exact | |ΔD| |")
    print("|---|---|---|---|")
    md += ["## Тест 1: свободное движение", "",
           "| t | D_ref | D_exact (гауссиан) | \\|ΔD\\| |",
           "|---|---|---|---|"]
    max_d_err = 0.0
    for t in ts:
        D_num = transmission_from_psi(x, res["snapshots"][float(t)], 0.0, mod.L)
        D_ex = free_transmission_analytic(mod.X0, mod.B, mod.EPS, t, 0.0, mod.L)
        err = abs(D_num - D_ex)
        max_d_err = max(max_d_err, err)
        row = f"| {t:.0f} | {D_num:.6f} | {D_ex:.6f} | {err:.2e} |"
        print(row)
        md.append(row)
    md += ["", f"max|ΔD| = {max_d_err:.2e} — решатель верифицирован.", ""]
    print(f"max|ΔD| = {max_d_err:.2e}")
    assert max_d_err < 1e-6

    # --- Тест 2: туннелирование ---
    lines, res2 = check_one(
        "Тест 2: туннелирование (ε < W)", pinn_barrier,
        lambda x: V_barrier(x, pinn_barrier.W_BARRIER, pinn_barrier.BARRIER_WIDTH),
        pinn_barrier.BARRIER_WIDTH,
        D_barrier_below_W(pinn_barrier.EPS, pinn_barrier.W_BARRIER,
                          pinn_barrier.BARRIER_WIDTH),
        D_packet_barrier(pinn_barrier.EPS, pinn_barrier.B,
                         pinn_barrier.W_BARRIER, pinn_barrier.BARRIER_WIDTH),
    )
    md += lines

    # --- Сходимость по dt для Теста 2 ---
    res_fine = simulate_tdse(
        lambda x: V_barrier(x, pinn_barrier.W_BARRIER, pinn_barrier.BARRIER_WIDTH),
        pinn_barrier.X0, pinn_barrier.B, pinn_barrier.EPS, pinn_barrier.T,
        L_box=2.5 * pinn_barrier.L, nx=8192, dt=0.001,
        snapshot_times=[pinn_barrier.T],
    )
    D_coarse = transmission_from_psi(
        res2["x"], res2["snapshots"][float(pinn_barrier.T)],
        pinn_barrier.BARRIER_WIDTH, pinn_barrier.L)
    D_fine = transmission_from_psi(
        res_fine["x"], res_fine["snapshots"][float(pinn_barrier.T)],
        pinn_barrier.BARRIER_WIDTH, pinn_barrier.L)
    conv = abs(D_coarse - D_fine)
    print(f"\nСходимость по dt (Тест 2): |D(dt=0.002) - D(dt=0.001)| = {conv:.2e}")
    md += [f"Сходимость по dt (Тест 2, t=T): "
           f"|D(dt=0.002) − D(dt=0.001)| = {conv:.2e}.", ""]
    assert conv < 1e-4

    # --- Тест 3: надбарьерное ---
    lines, _ = check_one(
        "Тест 3: надбарьерное (ε > W)", pinn_barrier_above,
        lambda x: V_barrier(x, pinn_barrier_above.W_BARRIER,
                            pinn_barrier_above.BARRIER_WIDTH),
        pinn_barrier_above.BARRIER_WIDTH,
        D_barrier_above_W(pinn_barrier_above.EPS, pinn_barrier_above.W_BARRIER,
                          pinn_barrier_above.BARRIER_WIDTH),
        D_packet_barrier(pinn_barrier_above.EPS, pinn_barrier_above.B,
                         pinn_barrier_above.W_BARRIER,
                         pinn_barrier_above.BARRIER_WIDTH),
    )
    md += lines

    # --- Тест 4: яма ---
    lines, _ = check_one(
        "Тест 4: резонанс в яме", pinn_well,
        lambda x: V_well(x, pinn_well.U0_WELL, pinn_well.WELL_HALFWIDTH),
        pinn_well.WELL_HALFWIDTH,
        D_well(pinn_well.EPS, pinn_well.U0_WELL, pinn_well.WELL_HALFWIDTH),
        D_packet_well(pinn_well.EPS, pinn_well.B,
                      pinn_well.U0_WELL, pinn_well.WELL_HALFWIDTH),
    )
    md += lines

    out = PROJECT_ROOT / "checkpoints" / "reference_report.md"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"\nОтчёт сохранён в {out}")


if __name__ == "__main__":
    main()
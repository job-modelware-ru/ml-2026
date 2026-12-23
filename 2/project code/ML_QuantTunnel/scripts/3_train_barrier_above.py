# scripts/3_train_barrier_above.py
"""
Тест 3: надбарьерное прохождение (ε > W).

Рецепт по умолчанию — Шаг 1 из Отчёта 9 (02.11-08.11):
15000 Adam + 2000 L-BFGS + 500 L-BFGS со штрафом за норму.
Если норма проваливается при t≈1 — Шаг 3: --ic_weight 100.

Запуск:
    python scripts/3_train_barrier_above.py
    python scripts/3_train_barrier_above.py --float64 --ic_weight 100
    python scripts/3_train_barrier_above.py --width 100 --depth 6

Цель валидации: D_ref(T) из эталонного решателя. ВАЖНО: для этого теста
точечная формула D(ε)=0.809 заметно выше реалистичной цели (спектр пакета
содержит низкоэнергетические компоненты с сильным отражением):
D_packet=0.723, D_ref(T=8)=0.706. См. checkpoints/reference_report.md.
"""
import os

os.environ["DDE_BACKEND"] = "pytorch"

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_utils import base_parser, run_training
from model import pinn_barrier_above
from physics.analytics import D_barrier_above_W, D_packet_barrier
from physics.potentials import V_barrier


def make_cfg():
    return dict(
        title="ТЕСТ 3: НАДБАРЬЕРНОЕ ПРОХОЖДЕНИЕ (ε > W)",
        module=pinn_barrier_above,
        ckpt_prefix="pinn_barrier_above",
        report_name="barrier_above_report.md",
        x_start=pinn_barrier_above.BARRIER_WIDTH,
        D_point=D_barrier_above_W(
            pinn_barrier_above.EPS, pinn_barrier_above.W_BARRIER,
            pinn_barrier_above.BARRIER_WIDTH),
        D_packet=D_packet_barrier(
            pinn_barrier_above.EPS, pinn_barrier_above.B,
            pinn_barrier_above.W_BARRIER, pinn_barrier_above.BARRIER_WIDTH),
        d_criterion=0.05,
        v_func=lambda x: V_barrier(
            x, pinn_barrier_above.W_BARRIER, pinn_barrier_above.BARRIER_WIDTH),
        transmission=pinn_barrier_above.transmission_pinn,
        num_domain_default=2000,
    )


def main():
    parser = base_parser(__doc__)
    args = parser.parse_args()
    run_training(make_cfg(), args)


if __name__ == "__main__":
    main()
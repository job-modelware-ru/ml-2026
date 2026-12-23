# scripts/2_train_barrier.py
"""
Тест 2: туннелирование через барьер (ε < W).

Рецепт по умолчанию — Шаг 1 из Отчёта 9 (02.11-08.11):
15000 Adam + 2000 L-BFGS + 500 L-BFGS со штрафом за норму.

Запуск:
    python scripts/2_train_barrier.py                     # Шаг 1
    python scripts/2_train_barrier.py --float64           # + точный L-BFGS
    python scripts/2_train_barrier.py --width 100 --depth 6   # Шаг 2
    python scripts/2_train_barrier.py --eval_only checkpoints/pinn_barrier-6004.pt

Цель валидации: D_ref(T) из эталонного решателя (см. train_utils.evaluate
и checkpoints/reference_report.md), а не точечная формула D(ε).
"""
import os

os.environ["DDE_BACKEND"] = "pytorch"

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_utils import base_parser, run_training
from model import pinn_barrier
from physics.analytics import D_barrier_below_W, D_packet_barrier
from physics.potentials import V_barrier


def make_cfg():
    return dict(
        title="ТЕСТ 2: ТУННЕЛИРОВАНИЕ ЧЕРЕЗ БАРЬЕР (ε < W)",
        module=pinn_barrier,
        ckpt_prefix="pinn_barrier",
        report_name="barrier_report.md",
        x_start=pinn_barrier.BARRIER_WIDTH,
        D_point=D_barrier_below_W(
            pinn_barrier.EPS, pinn_barrier.W_BARRIER,
            pinn_barrier.BARRIER_WIDTH),
        D_packet=D_packet_barrier(
            pinn_barrier.EPS, pinn_barrier.B,
            pinn_barrier.W_BARRIER, pinn_barrier.BARRIER_WIDTH),
        d_criterion=0.05,
        v_func=lambda x: V_barrier(
            x, pinn_barrier.W_BARRIER, pinn_barrier.BARRIER_WIDTH),
        transmission=pinn_barrier.transmission_pinn,
        num_domain_default=4000,
    )


def main():
    parser = base_parser(__doc__)
    args = parser.parse_args()
    run_training(make_cfg(), args)


if __name__ == "__main__":
    main()
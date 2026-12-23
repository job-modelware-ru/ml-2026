# scripts/4_train_well.py
"""
Тест 4: резонансное прохождение через яму (2k₂a = πn, n=2).

Рецепт по умолчанию — Шаг 1 из Отчёта 9 (02.11-08.11):
15000 Adam + 2000 L-BFGS + 500 L-BFGS со штрафом за норму.
Если норма проваливается при t≈1 — Шаг 3: --ic_weight 100.

Запуск:
    python scripts/4_train_well.py
    python scripts/4_train_well.py --float64 --ic_weight 100
    python scripts/4_train_well.py --width 100 --depth 6

Цель валидации: D_ref(T) из эталонного решателя. Для ямы она практически
совпадает с D_packet (пакет успевает выйти на плато к T=10), но чуть ниже
из-за захвата частицы в связанные состояния ямы — точечный предел D=1
недостижим для широкого пакета. См. checkpoints/reference_report.md.
"""
import os

os.environ["DDE_BACKEND"] = "pytorch"

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_utils import base_parser, run_training
from model import pinn_well
from physics.analytics import D_well, D_packet_well
from physics.potentials import V_well


def make_cfg():
    return dict(
        title="ТЕСТ 4: РЕЗОНАНСНОЕ ПРОХОЖДЕНИЕ ЧЕРЕЗ ЯМУ",
        module=pinn_well,
        ckpt_prefix="pinn_well",
        report_name="well_report.md",
        x_start=pinn_well.WELL_HALFWIDTH,
        D_point=D_well(
            pinn_well.EPS, pinn_well.U0_WELL, pinn_well.WELL_HALFWIDTH),
        D_packet=D_packet_well(
            pinn_well.EPS, pinn_well.B,
            pinn_well.U0_WELL, pinn_well.WELL_HALFWIDTH),
        d_criterion=0.10,
        v_func=lambda x: V_well(
            x, pinn_well.U0_WELL, pinn_well.WELL_HALFWIDTH),
        transmission=pinn_well.transmission_pinn,
        num_domain_default=2000,
    )


def main():
    parser = base_parser(__doc__)
    args = parser.parse_args()
    run_training(make_cfg(), args)


if __name__ == "__main__":
    main()
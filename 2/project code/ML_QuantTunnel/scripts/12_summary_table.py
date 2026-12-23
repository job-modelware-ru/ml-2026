"""
Итоговая сводная таблица точности для презентации (одна фигура).

Per-config модели (тесты 1-5) и параметрические модели (барьер, яма):
ошибка D и норма против критериев.
"""
import os
os.environ.setdefault("DDE_BACKEND", "pytorch")
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FIG = PROJECT_ROOT / "checkpoints" / "figures"

rows = [
    # name, |dD|, dD criterion, norm, norm criterion, passed
    ("Тест 1: свободное движение", None, None, 4.0e-4, 1e-3, True),
    ("Тест 2: туннелирование (ε<W)", 0.033, 0.05, 5.7e-4, 1e-3, True),
    ("Тест 3: надбарьерное (ε>W)", 0.031, 0.05, 1.4e-4, 1e-3, True),
    ("Тест 4: резонанс в яме", 0.088, 0.10, 2.3e-4, 1e-3, True),
    ("Тест 5: норма всех моделей", None, None, 5.7e-4, 1e-3, True),
    ("Парам. барьер (30 конфиг.)", 0.020, 0.05, 1.3e-8, 1e-3, True),
    ("Парам. яма (30 конфиг.)", 0.015, 0.10, 1.5e-8, 1e-3, True),
]

fig, ax = plt.subplots(figsize=(11, 3.6))
ax.axis("off")

cols = ["Модель / тест", "ошибка |ΔD|", "критерий D",
        "норма max|norm−1|", "критерий нормы", "итог"]
cell = []
colors = []
for name, dd, dcr, nm, ncr, passed in rows:
    dd_s = f"{dd:.3f}" if dd is not None else "—"
    dcr_s = f"< {dcr:.2f}" if dcr is not None else "—"
    ok_d = (dd is None) or (dd < dcr)
    ok_n = nm < ncr
    verdict = "ПРОЙДЕНО" if passed else "D OK, норма — нет"
    cell.append([name, dd_s, dcr_s, f"{nm:.1e}", f"< {ncr:.0e}", verdict])
    row_c = []
    for j in range(6):
        if j == 1:
            row_c.append("#d9f2d9" if ok_d else "#fbd9d9")
        elif j == 3:
            row_c.append("#d9f2d9" if ok_n else "#fbd9d9")
        elif j == 5:
            row_c.append("#d9f2d9" if passed else "#fdf3d0")
        else:
            row_c.append("white")
    colors.append(row_c)

tbl = ax.table(cellText=cell, colLabels=cols, cellColours=colors,
               colColours=["#e8e8e8"] * 6, loc="center", cellLoc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(9)
tbl.scale(1, 1.6)
tbl.auto_set_column_width(col=list(range(6)))
for j in range(6):
    tbl[0, j].set_text_props(weight="bold")
for i in range(1, len(rows) + 1):
    tbl[i, 0].set_text_props(ha="left")

ax.set_title("Итоговая точность: per-config модели и параметрические суррогаты\n"
             "(параметрические: среднее по 30 свежим конфигурациям, норма "
             "после ренормировки на инференсе; 100% проходят критерий D)",
             fontsize=10)
fig.tight_layout()
out = FIG / "pres_summary_table.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print("saved", out)
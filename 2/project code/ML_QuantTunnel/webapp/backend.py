"""
FastAPI-бэкенд веб-приложения QuantTunnel.

Загружает обученные PINN-модели и выполняет мгновенный инференс Ψ(x,t),
возвращая результат в JSON. Эталонное решение (FFT) отдаётся для режима
верификации. Запуск:

    uvicorn webapp.backend:app --host 127.0.0.1 --port 8000

(из директории ML_QuantTunnel). Фронтенд (Streamlit) обращается к этому
серверу по HTTP.
"""
import os

os.environ.setdefault("DDE_BACKEND", "pytorch")

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from webapp.model_service import (
    ModelService, resonance_curve, SCENARIOS, ParamService, PARAM_SPECS,
    param_spec,
)
from physics.analytics import resonance_energies

app = FastAPI(title="QuantTunnel PINN API")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
    allow_headers=["*"],
)

service = ModelService()
param_service = ParamService()


def _pack(evo):
    """numpy -> списки для JSON."""
    return {
        "x": evo["x"].tolist(),
        "times": evo["times"].tolist(),
        "prob": evo["prob"].tolist(),
        "u": evo["u"].tolist(),
        "v": evo["v"].tolist(),
        "D": evo["D"].tolist(),
        "norm": evo["norm"].tolist(),
    }


@app.get("/api/scenarios")
def scenarios():
    return service.scenarios()


@app.get("/api/evolution/{key}")
def evolution(key: str, nx: int = 400, nt: int = 80, reference: bool = False):
    if key not in SCENARIOS:
        raise HTTPException(404, f"Неизвестный сценарий: {key}")
    nx = int(np.clip(nx, 50, 1000))
    nt = int(np.clip(nt, 10, 200))
    out = {"params": service.model(key).params(),
           "pinn": _pack(service.evolution(key, nx, nt))}
    if reference:
        out["reference"] = _pack(service.reference(key, nx, nt))
    return out


@app.get("/api/field/{key}")
def field(key: str, t: float = 0.0, nx: int = 600):
    if key not in SCENARIOS:
        raise HTTPException(404, f"Неизвестный сценарий: {key}")
    m = service.model(key)
    t = float(np.clip(t, 0.0, m.T))
    x = np.linspace(-m.L, m.L, int(np.clip(nx, 50, 2000)))
    u, v = m.predict_field(x, t)
    prob = u ** 2 + v ** 2
    mask = x >= m.x_start
    return {
        "x": x.tolist(), "t": t,
        "u": u.tolist(), "v": v.tolist(), "prob": prob.tolist(),
        "norm": float(_trapz(prob, x)),
        "D": float(_trapz(prob[mask], x[mask])),
    }


@app.get("/api/resonance")
def resonance(U0: float = 1.0, a: float = 1.5, eps_max: float = 3.0):
    eps, D = resonance_curve(U0, a, eps_max)
    return {"eps": eps.tolist(), "D": D.tolist(),
            "resonances": resonance_energies(U0, a, n_max=6).tolist()}


try:
    _trapz = np.trapezoid
except AttributeError:
    _trapz = np.trapz


@app.get("/api/health")
def health():
    return {"status": "ok", "scenarios": list(SCENARIOS)}


@app.get("/api/param/specs")
def param_specs():
    return {k: param_spec(k) for k in ("barrier", "well")}


# Совместимость со старым названием.
@app.get("/api/param/ranges")
def param_ranges():
    return PARAM_SPECS["barrier"]["ranges"]


@app.get("/api/param/evolution")
def param_evolution(p1: float = 1.0, p2: float = 1.0, eps: float = 0.5,
                    b: float = 1.0, kind: str = "barrier",
                    nx: int = 400, nt: int = 80, reference: bool = False):
    if kind not in PARAM_SPECS:
        raise HTTPException(404, f"Неизвестный тип потенциала: {kind}")
    nx = int(np.clip(nx, 50, 800))
    nt = int(np.clip(nt, 10, 160))
    return param_service.evolution(p1, p2, eps, b, kind=kind, nx=nx, nt=nt,
                                   reference=reference)
"""
Сервис моделей для веб-приложения.

Загружает обученные PINN-модели (Тесты 1-4), выполняет мгновенный
инференс Ψ(x,t) на сетке, считает плотность вероятности, норму и
коэффициент прохождения D(t). Эталонное решение (split-operator FFT)
используется для режима верификации. Результаты кэшируются.

Каждая модель обучена под свою фиксированную конфигурацию (сценарий).
Сценарии соответствуют пройденным тестам валидации.
"""
import os

os.environ.setdefault("DDE_BACKEND", "pytorch")

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import torch
import deepxde as dde

from physics.reference_solver import simulate_tdse, transmission_from_psi
from physics.analytics import (
    D_barrier_below_W, D_barrier_above_W, D_well, D_barrier,
    D_packet_barrier, D_packet_well, resonance_energies,
)
from physics.potentials import V_barrier, V_well

try:
    _trapz = np.trapezoid
except AttributeError:
    _trapz = np.trapz


# Сценарии: ключ -> (модуль, чекпоинт, тип потенциала, описание)
SCENARIOS = {
    "free": {
        "module": "model.pinn_free",
        "ckpt": "pinn_free-51.pt",
        "kind": "free",
        "title": "Свободное движение (V=0)",
    },
    "barrier_below": {
        "module": "model.pinn_barrier",
        "ckpt": "pinn_barrier_sup2-0.pt",
        "kind": "barrier",
        "title": "Барьер: туннелирование (ε < W)",
    },
    "barrier_above": {
        "module": "model.pinn_barrier_above",
        "ckpt": "pinn_barrier_above-0.pt",
        "kind": "barrier",
        "title": "Барьер: надбарьерное (ε > W)",
    },
    "well": {
        "module": "model.pinn_well",
        "ckpt": "pinn_well-0.pt",
        "kind": "well",
        "title": "Яма: резонанс (n=2)",
    },
}


class ScenarioModel:
    """Загруженная PINN-модель одного сценария + её конфигурация."""

    def __init__(self, key):
        import importlib

        cfg = SCENARIOS[key]
        self.key = key
        self.kind = cfg["kind"]
        self.title = cfg["title"]
        self.mod = importlib.import_module(cfg["module"])

        ckpt_path = PROJECT_ROOT / "checkpoints" / cfg["ckpt"]
        sidecar = ckpt_path.with_suffix(".json")
        width, depth, fourier_m, fourier_sigma = 50, 5, None, 2.0
        if sidecar.exists():
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            width = meta.get("width", 50)
            depth = meta.get("depth", 5)
            fourier_m = meta.get("fourier_m")
            fourier_sigma = meta.get("fourier_sigma", 2.0)
            if meta.get("float64") or meta.get("lbfgs_float64"):
                dde.config.set_default_float("float64")

        self.model = self.mod.build_model(
            norm_penalty=False, net_width=width, net_depth=depth,
            fourier_m=fourier_m, fourier_sigma=fourier_sigma)
        self.mod.compile_model(self.model, "adam")
        self.mod.load_net_weights(self.model, str(ckpt_path))

        # Параметры конфигурации.
        self.X0, self.B, self.EPS = self.mod.X0, self.mod.B, self.mod.EPS
        self.L, self.T = self.mod.L, self.mod.T
        if self.kind == "barrier":
            self.W = self.mod.W_BARRIER
            self.d = self.mod.BARRIER_WIDTH
            self.x_start = self.d
            self.v_func = lambda x: V_barrier(x, self.W, self.d)
            self.D_point = (D_barrier_below_W if key == "barrier_below"
                            else D_barrier_above_W)(self.EPS, self.W, self.d)
            self.D_packet = D_packet_barrier(self.EPS, self.B, self.W, self.d)
        elif self.kind == "well":
            self.U0 = self.mod.U0_WELL
            self.a = self.mod.WELL_HALFWIDTH
            self.x_start = self.a
            self.v_func = lambda x: V_well(x, self.U0, self.a)
            self.D_point = D_well(self.EPS, self.U0, self.a)
            self.D_packet = D_packet_well(self.EPS, self.B, self.U0, self.a)
        else:
            self.W = self.d = 0.0
            self.x_start = 0.0
            self.v_func = lambda x: np.zeros_like(x)
            self.D_point = self.D_packet = None

    def params(self):
        p = dict(key=self.key, kind=self.kind, title=self.title,
                 x0=self.X0, b=self.B, eps=self.EPS, L=self.L, T=self.T,
                 x_start=self.x_start,
                 D_point=self.D_point, D_packet=self.D_packet)
        if self.kind == "barrier":
            p.update(W=self.W, d=self.d)
        elif self.kind == "well":
            p.update(U0=self.U0, a=self.a)
        return p

    def predict_field(self, x, t):
        """Ψ(x,t) на сетке x в момент t -> (u, v)."""
        X = np.column_stack([x, np.full_like(x, t)])
        y = self.model.predict(X)
        return y[:, 0], y[:, 1]

    def evolution(self, nx=400, nt=80):
        """PINN-эволюция: x, times, prob[nt,nx], u, v, D[nt], norm[nt]."""
        x = np.linspace(-self.L, self.L, nx)
        times = np.linspace(0.0, self.T, nt)
        X = np.column_stack([
            np.tile(x, nt), np.repeat(times, nx)])
        y = self.model.predict(X)
        u = y[:, 0].reshape(nt, nx)
        v = y[:, 1].reshape(nt, nx)
        prob = u ** 2 + v ** 2
        D = np.array([_trapz(prob[i, x >= self.x_start], x[x >= self.x_start])
                      for i in range(nt)])
        norm = np.array([_trapz(prob[i], x) for i in range(nt)])
        return dict(x=x, times=times, u=u, v=v, prob=prob, D=D, norm=norm)

    def reference_evolution(self, nx=400, nt=80):
        """Эталонная эволюция (FFT) на той же сетке."""
        x = np.linspace(-self.L, self.L, nx)
        times = np.linspace(0.0, self.T, nt)
        ref = simulate_tdse(self.v_func, self.X0, self.B, self.EPS, self.T,
                            L_box=2.5 * self.L, nx=4096, dt=0.002,
                            snapshot_times=times)
        u = np.zeros((nt, nx))
        v = np.zeros((nt, nx))
        D = np.zeros(nt)
        norm = np.zeros(nt)
        for i, t in enumerate(times):
            psi = ref["snapshots"][float(t)]
            u[i] = np.interp(x, ref["x"], psi.real)
            v[i] = np.interp(x, ref["x"], psi.imag)
            prob = u[i] ** 2 + v[i] ** 2
            D[i] = _trapz(prob[x >= self.x_start], x[x >= self.x_start])
            norm[i] = _trapz(prob, x)
        return dict(x=x, times=times, u=u, v=v, prob=u ** 2 + v ** 2,
                    D=D, norm=norm)


class ModelService:
    """Кэширует загруженные модели и эволюции."""

    def __init__(self):
        self._models = {}
        self._evo = {}
        self._ref = {}

    def model(self, key):
        if key not in self._models:
            self._models[key] = ScenarioModel(key)
        return self._models[key]

    def evolution(self, key, nx=400, nt=80):
        ck = (key, nx, nt)
        if ck not in self._evo:
            self._evo[ck] = self.model(key).evolution(nx, nt)
        return self._evo[ck]

    def reference(self, key, nx=400, nt=80):
        ck = (key, nx, nt)
        if ck not in self._ref:
            self._ref[ck] = self.model(key).reference_evolution(nx, nt)
        return self._ref[ck]

    def scenarios(self):
        return [self.model(k).params() for k in SCENARIOS]


def resonance_curve(U0, a, eps_max=3.0, n=400):
    """D(ε) для ямы — резонансные пики (аналитическая формула)."""
    eps = np.linspace(0.02, eps_max, n)
    D = D_well(eps, U0, a)
    return eps, D


# ---------------------------------------------------------------------------
# Параметрический PINN (произвольные W, d, ε, b в обучающем диапазоне).
# ---------------------------------------------------------------------------

PARAM_X0 = -5.0

# Спецификации параметрических моделей. Порядок четырёх параметров одинаков:
# (сила потенциала, ширина, eps, b) — W/d для барьера, U0/a для ямы.
PARAM_SPECS = {
    "barrier": dict(
        module="model.pinn_param", ckpt="pinn_param_barrier.pt",
        L=40.0, T=8.0, label="Барьер",
        names=("W", "d"), eps_range=(0.35, 2.0),
        ranges=dict(W=(0.5, 2.0), d=(0.5, 2.0), b=(0.5, 1.5)),
        defaults=dict(W=1.0, d=1.0, eps=0.5, b=1.0),
        step=dict(W=0.05, d=0.05, eps=0.05, b=0.05),
        v_func=lambda p1, p2: (lambda x: V_barrier(x, p1, p2)),
        D_point=lambda e, p1, p2: D_barrier(e, p1, p2),
        D_packet=lambda e, b, p1, p2: D_packet_barrier(e, b, p1, p2),
        valid=lambda p1, p2, e, b: _valid_barrier(p1, p2, e, b),
    ),
    "well": dict(
        module="model.pinn_param_well", ckpt="pinn_param_well.pt",
        L=50.0, T=10.0, label="Яма",
        names=("U0", "a"), eps_range=(0.15, 3.5),
        ranges=dict(U0=(0.5, 2.0), a=(1.0, 2.0), b=(0.5, 1.5)),
        defaults=dict(U0=1.0, a=1.5, eps=1.5, b=1.0),
        step=dict(U0=0.05, a=0.05, eps=0.05, b=0.05),
        v_func=lambda p1, p2: (lambda x: V_well(x, p1, p2)),
        D_point=lambda e, p1, p2: D_well(e, p1, p2),
        D_packet=lambda e, b, p1, p2: D_packet_well(e, b, p1, p2),
        valid=lambda p1, p2, e, b: _valid_well(p1, p2, e, b),
    ),
}


def _valid_barrier(W, d, eps, b):
    from configs.make_dataset import valid_config
    return bool(valid_config(W, d, eps, b))


def _valid_well(U0, a, eps, b):
    from configs.make_dataset import valid_config_well
    return bool(valid_config_well(U0, a, eps, b))


def param_spec(kind):
    """Описание параметрического режима для фронтенда."""
    s = PARAM_SPECS[kind]
    return dict(
        kind=kind, label=s["label"], names=list(s["names"]),
        sliders=[
            dict(name=s["names"][0], min=s["ranges"][s["names"][0]][0],
                 max=s["ranges"][s["names"][0]][1],
                 default=s["defaults"][s["names"][0]], step=s["step"][s["names"][0]]),
            dict(name=s["names"][1], min=s["ranges"][s["names"][1]][0],
                 max=s["ranges"][s["names"][1]][1],
                 default=s["defaults"][s["names"][1]], step=s["step"][s["names"][1]]),
            dict(name="eps", min=s["eps_range"][0], max=s["eps_range"][1],
                 default=s["defaults"]["eps"], step=s["step"]["eps"]),
            dict(name="b", min=s["ranges"]["b"][0], max=s["ranges"]["b"][1],
                 default=s["defaults"]["b"], step=s["step"]["b"]),
        ],
        L=s["L"], T=s["T"],
    )


class ParamService:
    """Параметрические модели барьера и ямы: (p1,p2,eps,b) -> эволюция Ψ(x,t)."""

    def __init__(self):
        self._nets = {}
        self._cache = {}

    def net(self, kind):
        if kind not in self._nets:
            spec = PARAM_SPECS[kind]
            mod = __import__(spec["module"], fromlist=["load_param_model"])
            self._nets[kind] = mod.load_param_model(
                str(PROJECT_ROOT / "checkpoints" / spec["ckpt"]))
        return self._nets[kind]

    def evolution(self, p1, p2, eps, b, kind="barrier", nx=400, nt=80,
                  reference=False):
        spec = PARAM_SPECS[kind]
        L, T = spec["L"], spec["T"]
        p1, p2, eps, b = float(p1), float(p2), float(eps), float(b)
        n1, n2 = spec["names"]
        ck = (kind, round(p1, 4), round(p2, 4), round(eps, 4), round(b, 4),
              nx, nt)
        if ck not in self._cache:
            self._cache[ck] = self._compute(kind, p1, p2, eps, b, nx, nt)
        out = {"pinn": dict(self._cache[ck])}
        if reference:
            rck = ck + ("ref",)
            if rck not in self._cache:
                self._cache[rck] = self._reference(kind, p1, p2, eps, b, nx, nt)
            out["reference"] = self._cache[rck]
        out["params"] = dict(
            kind=kind, title=f"{spec['label']} (параметрический): "
            f"{n1}={p1:.2f}, {n2}={p2:.2f}, ε={eps:.2f}, b={b:.2f}",
            x0=PARAM_X0, b=b, eps=eps, L=L, T=T, x_start=p2,
            n1_name=n1, n2_name=n2, n1=p1, n2=p2,
            valid=spec["valid"](p1, p2, eps, b),
            D_point=float(spec["D_point"](eps, p1, p2)),
            D_packet=float(spec["D_packet"](eps, b, p1, p2)))
        if kind == "barrier":
            out["params"].update(W=p1, d=p2)
        else:
            out["params"].update(U0=p1, a=p2)
        return out

    def _grid(self, kind, p1, p2, eps, b, nx, nt):
        L, T = PARAM_SPECS[kind]["L"], PARAM_SPECS[kind]["T"]
        x = np.linspace(-L, L, nx)
        times = np.linspace(0.0, T, nt)
        xx = np.tile(x, nt)
        tt = np.repeat(times, nx)
        params = np.column_stack([np.full(nt * nx, p1), np.full(nt * nx, p2),
                                  np.full(nt * nx, eps), np.full(nt * nx, b)])
        return x, times, np.column_stack([xx, tt, params])

    def _compute(self, kind, p1, p2, eps, b, nx, nt):
        spec = PARAM_SPECS[kind]
        x, times, raw = self._grid(kind, p1, p2, eps, b, nx, nt)
        y = self.net(kind).predict_np(raw)
        u = y[:, 0].reshape(nt, nx)
        v = y[:, 1].reshape(nt, nx)
        prob = u ** 2 + v ** 2
        raw_norm = np.array([_trapz(prob[i], x) for i in range(nt)])
        # Ренормировка на инференсе: точное решение TDSE сохраняет норму
        # тождественно, поэтому отклонение ∫|Ψ|² от 1 у суррогата —
        # численная ошибка, которую стандартно снимать нормировкой поля
        # (как в спектральных методах). D пересчитывается согласованно.
        scale = 1.0 / np.sqrt(np.clip(raw_norm, 1e-12, None))
        u = u * scale[:, None]
        v = v * scale[:, None]
        prob = u ** 2 + v ** 2
        mask = x >= p2
        D = np.array([_trapz(prob[i, mask], x[mask]) for i in range(nt)])
        norm = np.array([_trapz(prob[i], x) for i in range(nt)])
        return dict(x=x.tolist(), times=times.tolist(), u=u.tolist(),
                    v=v.tolist(), prob=prob.tolist(), D=D.tolist(),
                    norm=norm.tolist(), raw_norm=raw_norm.tolist())

    def _reference(self, kind, p1, p2, eps, b, nx, nt):
        spec = PARAM_SPECS[kind]
        L, T = spec["L"], spec["T"]
        x, times, _ = self._grid(kind, p1, p2, eps, b, nx, nt)
        ref = simulate_tdse(spec["v_func"](p1, p2), PARAM_X0, b, eps,
                            T, L_box=2.5 * L, nx=4096, dt=0.002,
                            snapshot_times=times)
        u = np.zeros((nt, nx)); v = np.zeros((nt, nx))
        D = np.zeros(nt); norm = np.zeros(nt)
        mask = x >= p2
        for i, t in enumerate(times):
            psi = ref["snapshots"][float(t)]
            u[i] = np.interp(x, ref["x"], psi.real)
            v[i] = np.interp(x, ref["x"], psi.imag)
            pr = u[i] ** 2 + v[i] ** 2
            D[i] = _trapz(pr[mask], x[mask])
            norm[i] = _trapz(pr, x)
        return dict(x=x.tolist(), times=times.tolist(), u=u.tolist(),
                    v=v.tolist(), prob=(u ** 2 + v ** 2).tolist(),
                    D=D.tolist(), norm=norm.tolist())
"""
Параметрический PINN-суррогат для барьера.

Модель вида (x, t, W, d, ε, b) -> (u, v): решает TDSE для произвольных
параметров из обучающего диапазона без переобучения. Обучается
супервизорно на эталонных решениях Ψ_ref множества конфигураций
(проверенный подход: чистый PDE-лосс застревает в яме отражения).

Архитектура:
  - Fourier-признаки на (x, t) (фиксированная случайная матрица B) —
    дают сети высокие частоты (интерференция, осцилляции пакета);
  - нормализованные параметры (W, d, ε, b) конкатенируются как условие;
  - FNN tanh отображает [признаки, параметры] -> (u, v).

Чистый PyTorch (без DeepXDE): обучение и инференс — обычный torch,
т.к. PDE-невязка не используется. Домен фиксирован: x∈[-40,40], t∈[0,10].
"""
import numpy as np
import torch

# Домен и диапазоны параметров (должны совпадать с configs/make_dataset.py).
L = 40.0
T = 8.0
X0 = -5.0

# Нормализация параметров: (center, scale) -> (p - center)/scale ~ [-1, 1].
PARAM_NORM = {
    "W": (1.25, 0.75),    # W ∈ [0.5, 2.0]
    "d": (1.25, 0.75),    # d ∈ [0.5, 2.0]
    "eps": (1.20, 0.80),  # ε ∈ [0.4, 2.0]
    "b": (1.00, 0.20),    # b ∈ [0.8, 1.2]
}


def normalize_inputs(raw):
    """raw (N,6): x,t,W,d,eps,b -> нормализованные (N,6)."""
    out = raw.clone() if isinstance(raw, torch.Tensor) else raw.copy()
    out[:, 0] = out[:, 0] / L
    out[:, 1] = out[:, 1] / T
    for j, key in enumerate(["W", "d", "eps", "b"], start=2):
        c, s = PARAM_NORM[key]
        out[:, j] = (out[:, j] - c) / s
    return out


class ParamNet(torch.nn.Module):
    """Параметрическая сеть (x,t,W,d,eps,b) -> (u,v)."""

    def __init__(self, width=128, depth=6, fourier_m=128, fourier_sigma=2.0,
                 seed=0):
        super().__init__()
        self.width = width
        self.depth = depth
        self.fourier_m = fourier_m
        self.fourier_sigma = fourier_sigma

        g = torch.Generator().manual_seed(seed)
        B = torch.randn(2, fourier_m, generator=g, dtype=torch.float64)
        self.register_buffer("B", (B * fourier_sigma).float())

        import deepxde as dde
        in_dim = 2 * fourier_m + 4
        self.fnn = dde.nn.FNN([in_dim] + [width] * depth + [2],
                              "tanh", "Glorot uniform")

    def forward(self, raw):
        # raw (N,6): x,t,W,d,eps,b (сырые).
        x = raw[:, 0:1]
        t = raw[:, 1:2]
        params = raw[:, 2:6]
        pn = normalize_inputs(torch.cat([x, t, params], dim=1))[:, 2:6]
        proj = torch.cat([x, t], dim=1) @ self.B
        feat = torch.cat([torch.sin(proj), torch.cos(proj)], dim=1)
        inp = torch.cat([feat, pn], dim=1)
        return self.fnn(inp)

    @torch.no_grad()
    def predict_np(self, raw_np):
        """raw_np (N,6) numpy -> (u,v) numpy."""
        self.eval()
        xt = torch.tensor(np.asarray(raw_np), dtype=torch.float32)
        return self(xt).cpu().numpy()


def save_param_model(net, path, meta=None):
    torch.save({"state_dict": net.state_dict(),
                "width": net.width, "depth": net.depth,
                "fourier_m": net.fourier_m,
                "fourier_sigma": net.fourier_sigma,
                "L": L, "T": T, "meta": meta or {}}, path)


def load_param_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = ParamNet(ck["width"], ck["depth"], ck["fourier_m"],
                   ck["fourier_sigma"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net
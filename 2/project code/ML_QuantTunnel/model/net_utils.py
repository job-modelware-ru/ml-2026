"""
Построение сети PINN с опциональными Fourier-признаками на входе.

Зачем Fourier-признаки
----------------------
Обычная tanh-сеть страдает спектральным смещением (spectral bias): низкие
частоты выучиваются быстро, высокие — крайне медленно. Для TDSE это
критично: решение содержит интерференционные осцилляции (волновое число
~2k0) и малую по амплитуде прошедшую волну. Без признаков сеть застревает
в «гладкой отражающей» яме (D_PINN ~ 0.07-0.10 вместо ~0.38), и увеличение
ёмкости/итераций даёт лишь убывающую отдачу (подтверждено Шагами 1-2).

Random Fourier Features (RFF) на входе отображают (x,t) в
[sin(B·[x,t]), cos(B·[x,t])], B ~ N(0, sigma²) — фиксированная случайная
матрица. Это даёт сети доступ к высоким частотам с самого начала обучения
(см. Wang et al., "When and why PINNs fail to train: A neural tangent
kernel perspective", 2021; Tancik et al., "Fourier Features Let Networks
Learn High Frequency Functions in Low Dimensional Domains", NeurIPS 2020).

Реализация использует штатный хук DeepXDE net.apply_feature_transform —
без сабклассинга. Матрица B регистрируется как buffer, поэтому сохраняется
в чекпоинте и переносится при load_state_dict (в т.ч. при гибридной
смене float32->float64 и при пересборке модели для фазы нормы).
"""

import torch
import deepxde as dde
from deepxde import config


def build_net(net_width=50, net_depth=5,
              fourier_m=None, fourier_sigma=2.0, fourier_seed=0):
    """
    Собирает dde.nn.FNN (tanh, Glorot uniform).

    Параметры
    ---------
    net_width, net_depth : int
        Ширина и число скрытых слоёв.
    fourier_m : int или None
        Число случайных частот (размерность признака = 2·fourier_m).
        None — обычные признаки (x,t), обратная совместимость.
    fourier_sigma : float
        Масштаб частот: B ~ N(0, sigma²) в ИСХОДНЫХ координатах (x,t).
        sigma ~ 2 покрывает волновые числа k ~ 2 (интерференция) и
        энергии ε ~ 2; гауссов хвост даёт и более высокие частоты.
    fourier_seed : int
        Seed для B (детерминированная генерация в float64 с последующим
        кастом — одинаковые значения в float32 и float64).

    Возвращает
    ----------
    net : dde.nn.FNN
    """
    if not fourier_m:
        return dde.nn.FNN([2] + [net_width] * net_depth + [2],
                          "tanh", "Glorot uniform")

    in_dim = 2 * fourier_m
    net = dde.nn.FNN([in_dim] + [net_width] * net_depth + [2],
                     "tanh", "Glorot uniform")

    # Детерминированная B: генерируем в float64 локальным генератором,
    # затем кастуем к рабочей точности. Значения совпадают между фазами.
    g = torch.Generator().manual_seed(fourier_seed)
    B = torch.randn(2, fourier_m, generator=g, dtype=torch.float64)
    B = (B * fourier_sigma).to(config.real(torch))
    net.register_buffer("fourier_B", B)

    def transform(x):
        proj = x @ net.fourier_B
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)

    net.apply_feature_transform(transform)
    return net
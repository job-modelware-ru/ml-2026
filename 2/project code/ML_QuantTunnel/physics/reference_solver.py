"""
Эталонный численный решатель TDSE: split-operator FFT (схема Странга).

Зачем он нужен
--------------
План валидации (docs/validation_plan.md) сравнивает D_PINN с аналитической
формулой D(ε) для монохроматической волны. Но начальное условие — гауссов
пакет с широким импульсным спектром (σ_p = ħ/(√2·b)), поэтому у сравнения
с точечной формулой есть две физические неточности:

1. Правильная асимптотическая цель — D, усреднённый по спектру пакета
   (см. D_packet_barrier / D_packet_well в physics/analytics.py).
2. На конечном горизонте t = T прошедший пакет ещё не успел полностью
   уйти за правую границу потенциала, поэтому D(T) = ∫_{x_start}^{L}|Ψ|²dx
   ещё НЕ равен асимптотическому значению. Сравнивать D_PINN(T) с
   асимптотикой — значит требовать от сети того, чего нет даже в точном
   решении.

Этот модуль даёт эталонное решение Ψ_ref(x,t) классическим численным
методом, из которого можно получить:

    - D_ref(t) = ∫_{x_start}^{L} |Ψ_ref(x,t)|² dx в любой момент t;
    - norm(t) = ∫ |Ψ_ref|² dx (контроль сохранение нормы);
    - профили |Ψ_ref(x,t)|² для визуализации и поточечного сравнения
      с PINN.

Эталон используется ТОЛЬКО для валидации и визуализации. «Рабочая»
модель проекта — PINN (см. model/), классический решатель нужен как
независимая точка отсчёта, аналогично аналитическим формулам.

Метод
-----
Вторая по порядку схема Странга (расщепление по dt):

    Ψ(t+dt) = e^{-iV·dt/(2ħ)} · F⁻¹[ e^{-iħk²·dt/(2m)} · F[ e^{-iV·dt/(2ħ)} · Ψ(t) ] ]

где F — дискретное преобразование Фурье. Кинетический оператор диагонален
в k-пространстве, потенциальный — в x-пространстве, поэтому каждый шаг
стоит два FFT.

Расчёт идёт в большом ящике [-L_box, L_box] с периодическими граничными
условиями (естественными для FFT). L_box выбирается так, чтобы пакет за
время T не достигал краёв ящика — тогда внутри [-L, L] решение совпадает
с решением на всей оси, и нулевые условия Дирихле ψ(±L)=0 из PINN
применимы (см. physics/boundary_conditions.py).

Точность контролируется двумя способами (см. scripts/6_check_reference.py):
    - сходимость по dt (уменьшение шага вдвое);
    - свободный случай V=0 против точного гауссова решения
      (⟨x⟩(t), σ(t), норма — формулы Теста 1).

Единицы: ħ = m = 1 (physics/constants.py).

Ссылки
------
[1] Лыков С.Н. Квантовая механика: учеб. пособие. — СПб., 2008.
[2] Лыков С.Н., Гасумянц В.Э., Рыков С.А. Квантовая механика. Задачи
    с решениями. — СПб., 2008.
[3] M. D. Feit, J. A. Fleck, A. Steiger. "Solution of the Schrödinger
    equation by a spectral method", J. Comput. Phys. 47 (1982) 412–433.
    (split-operator FFT для TDSE).
"""

import numpy as np

from physics.constants import h_planck, m
from physics.initial_condition import psi_initial, k0_from_energy

try:
    _trapz = np.trapezoid
except AttributeError:
    _trapz = np.trapz


def simulate_tdse(
    v_func,
    x0,
    b,
    eps,
    T,
    L_box=160.0,
    nx=8192,
    dt=0.002,
    snapshot_times=None,
):
    """
    Эволюция гауссова пакета в потенциале v_func(x) до момента T.

    Параметры
    ---------
    v_func : callable
        Потенциал V(x): ndarray -> ndarray (numpy-версии из
        physics/potentials.py подходят). Для свободного движения
        передать lambda x: np.zeros_like(x).
    x0, b, eps : float
        Параметры начального гауссова пакета (physics/initial_condition.py).
    T : float
        Горизонт моделирования.
    L_box : float
        Полуширина вычислительного ящика. Должна быть заведомо больше
        досягаемости пакета: |x0| + v_max·T + несколько σ(t).
    nx : int
        Число узлов сетки (степень двойки удобнее для FFT).
    dt : float
        Шаг по времени. Ошибка схемы O(dt²); для контроля сходимости
        запустить с dt/2 и сравнить.
    snapshot_times : iterable of float или None
        Моменты, в которые нужно сохранить Ψ. Если None — только t=0 и t=T.
        Значения вне [0, T] отбрасываются.

    Возвращает
    ----------
    dict с полями:
        x : ndarray (nx,) — сетка;
        snapshots : dict {t: psi (complex ndarray)} — срезы решения;
        norms : dict {t: float} — норма на каждом срезе;
        dx, dt : параметры сетки.
    """
    x = np.linspace(-L_box, L_box, nx, endpoint=False)
    dx = x[1] - x[0]
    k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)

    V = np.asarray(v_func(x), dtype=float)
    psi = psi_initial(x, x0, b, eps).astype(np.complex128)

    if snapshot_times is None:
        snapshot_times = []
    times = sorted({0.0, float(T)} | {
        float(t) for t in snapshot_times if 0.0 <= float(t) <= T
    })

    snapshots = {}
    norms = {}

    def record(t):
        snapshots[float(t)] = psi.copy()
        # На периодической сетке трапеции = dx·sum (спектральная точность).
        norms[float(t)] = float(dx * np.sum(np.abs(psi) ** 2))

    record(0.0)
    t_cur = 0.0
    for t_next in times[1:]:
        interval = t_next - t_cur
        n_steps = max(1, int(np.ceil(interval / dt - 1e-9)))
        h = interval / n_steps  # точное попадание в t_next

        half_v = np.exp(-0.5j * V * h / h_planck)
        kin = np.exp(-0.5j * h_planck * k ** 2 * h / m)
        for _ in range(n_steps):
            psi = half_v * np.fft.ifft(kin * np.fft.fft(half_v * psi))

        t_cur = t_next
        record(t_cur)

    return dict(x=x, snapshots=snapshots, norms=norms, dx=dx, dt=dt)


def transmission_from_psi(x, psi, x_start, x_end):
    """
    D(t) = ∫_{x_start}^{x_end} |Ψ(x,t)|² dx по срезу эталонного решения.

    x_start — правая граница потенциала (d для барьера, a для ямы),
    x_end — правая граница области PINN (L).
    """
    mask = (x >= x_start) & (x <= x_end)
    return float(_trapz(np.abs(psi[mask]) ** 2, x[mask]))


def norm_from_psi(x, psi):
    """Норма ∫|Ψ|²dx по срезу (трапеции на сетке ящика)."""
    return float(_trapz(np.abs(psi) ** 2, x))


# ---------------------------------------------------------------------------
# Точное свободное решение (V=0) — для самопроверки решателя.
#
# Гауссов пакет остаётся гауссовым:
#   ⟨x⟩(t) = x0 + v·t,          v = ħ·k0/m
#   σ_x²(t) = b²/2 + ħ²t²/(2m²b²)
# (σ_x — стандартное отклонение плотности |Ψ|²; см. Тест 1 плана валидации).
# ---------------------------------------------------------------------------

def free_gaussian_moments(x0, b, eps, t):
    """⟨x⟩ и σ_x гауссова пакета без потенциала в момент t."""
    k0 = k0_from_energy(eps)
    v = h_planck * k0 / m
    mean = x0 + v * t
    sigma = np.sqrt(b ** 2 / 2.0 + (h_planck * t / (m * b)) ** 2 / 2.0)
    return float(mean), float(sigma)


def free_gaussian_psi(x, x0, b, eps, t):
    """
    Точная Ψ(x,t) свободного гауссова пакета (V=0).

    Ψ(x,t) = C·(1+iτ)^(-1/2)·exp( -(x-x0-vt)²/(2b²(1+iτ)) + ik0·x - ik0²t/2 ),
    τ = ħt/(mb²), C = (πb²)^(-1/4).
    """
    from physics.initial_condition import norm_constant

    k0 = k0_from_energy(eps)
    v = h_planck * k0 / m
    tau = h_planck * t / (m * b ** 2)
    C = norm_constant(b)
    z = 1.0 + 1j * tau
    xi = x - x0 - v * t
    return (C / np.sqrt(z)) * np.exp(
        -xi ** 2 / (2.0 * b ** 2 * z) + 1j * k0 * x - 0.5j * k0 ** 2 * t
    )


def free_transmission_analytic(x0, b, eps, t, x_start, x_end):
    """
    Точный D(t) для свободного пакета: интеграл гауссовой плотности.

    D(t) = 0.5·[erf((x_end-⟨x⟩)/(√2σ)) - erf((x_start-⟨x⟩)/(√2σ))].
    """
    from scipy.special import erf

    mean, sigma = free_gaussian_moments(x0, b, eps, t)
    return float(0.5 * (
        erf((x_end - mean) / (np.sqrt(2.0) * sigma))
        - erf((x_start - mean) / (np.sqrt(2.0) * sigma))
    ))


# ---------------------------------------------------------------------------
# Самопроверка: свободное движение против точного гауссова решения.
#     python physics/reference_solver.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from physics.initial_condition import check_norm

    x0, b, eps = -5.0, 1.0, 0.5
    T = 5.0
    ts = np.arange(0.0, T + 0.5, 1.0)

    res = simulate_tdse(
        lambda x: np.zeros_like(x), x0, b, eps, T,
        L_box=80.0, nx=4096, dt=0.002, snapshot_times=ts,
    )
    x = res["x"]

    print("Самопроверка: V=0, эталонный решатель против точного гауссиана")
    print(f"x0={x0}, b={b}, ε={eps}, T={T}, L_box=80, nx=4096, dt=0.002")
    print()
    print("| t | max|Ψ_num-Ψ_exact| | norm | ⟨x⟩ num | ⟨x⟩ exact | σ num | σ exact |")
    print("|---|---|---|---|---|---|---|")

    max_err = 0.0
    for t in ts:
        psi = res["snapshots"][float(t)]
        psi_ex = free_gaussian_psi(x, x0, b, eps, t)
        err = float(np.max(np.abs(psi - psi_ex)))
        max_err = max(max_err, err)

        prob = np.abs(psi) ** 2
        mean_num = _trapz(x * prob, x)
        sigma_num = np.sqrt(_trapz((x - mean_num) ** 2 * prob, x))
        mean_ex, sigma_ex = free_gaussian_moments(x0, b, eps, t)

        print(f"| {t:.0f} | {err:.2e} | {res['norms'][float(t)]:.6f} | "
              f"{mean_num:.3f} | {mean_ex:.3f} | "
              f"{sigma_num:.3f} | {sigma_ex:.3f} |")

    print()
    print(f"max|Ψ_num - Ψ_exact| = {max_err:.2e}")
    assert max_err < 1e-3, "Решатель не воспроизводит свободный гауссиан!"
    print("Самопроверка пройдена.")
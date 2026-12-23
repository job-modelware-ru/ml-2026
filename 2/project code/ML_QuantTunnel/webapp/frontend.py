"""
Streamlit-фронтенд веб-приложения QuantTunnel.

Панель управления (тип потенциала, сценарий, режим отображения,
верификация), анимация волнового пакета, график D(t), резонансы D(ε),
информационная панель. Обращается к FastAPI-бэкенду по HTTP.

Запуск (бэкенд должен быть запущен отдельно):
    streamlit run webapp/frontend.py
"""
import os

import numpy as np
import requests
import streamlit as st
import plotly.graph_objects as go

BACKEND = os.environ.get("QUANTTUNNEL_API", "http://127.0.0.1:8000")

st.set_page_config(page_title="QuantTunnel — PINN симулятор",
                   page_icon="⚛️", layout="wide")

SLIDER_LABELS = {
    "W": "W — высота барьера",
    "d": "d — ширина барьера",
    "U0": "U₀ — глубина ямы",
    "a": "a — полуширина ямы",
    "eps": "ε — энергия частицы",
    "b": "b — ширина пакета",
}

MODES = {
    "|Ψ|² — плотность вероятности": "prob",
    "Re(Ψ) — действительная часть": "u",
    "Im(Ψ) — мнимая часть": "v",
    "|Ψ| — модуль": "abs",
    "arg(Ψ) — фаза": "phase",
}


@st.cache_data(ttl=3600, show_spinner="Загрузка модели и расчёт эволюции...")
def fetch_evolution(key, reference):
    r = requests.get(f"{BACKEND}/api/evolution/{key}",
                     params={"nx": 400, "nt": 80, "reference": reference},
                     timeout=120)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_scenarios():
    r = requests.get(f"{BACKEND}/api/scenarios", timeout=30)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_resonance(U0, a):
    r = requests.get(f"{BACKEND}/api/resonance",
                     params={"U0": U0, "a": a, "eps_max": 3.0}, timeout=30)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_param_specs():
    r = requests.get(f"{BACKEND}/api/param/specs", timeout=30)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=3600, show_spinner="Параметрический PINN: расчёт...")
def fetch_param_evolution(kind, p1, p2, eps, b, reference):
    r = requests.get(f"{BACKEND}/api/param/evolution",
                     params={"kind": kind, "p1": p1, "p2": p2, "eps": eps,
                             "b": b, "nx": 400, "nt": 80,
                             "reference": reference},
                     timeout=120)
    r.raise_for_status()
    return r.json()


def field_values(u, v, mode):
    if mode == "prob":
        return u ** 2 + v ** 2
    if mode == "u":
        return u
    if mode == "v":
        return v
    if mode == "abs":
        return np.sqrt(u ** 2 + v ** 2)
    if mode == "phase":
        return np.arctan2(v, u)
    return u ** 2 + v ** 2


def potential_shapes(params):
    shapes = []
    if params["kind"] == "barrier":
        shapes.append(dict(type="rect", x0=0, x1=params["d"],
                           y0=0, y1=1, yref="paper",
                           fillcolor="rgba(100,149,237,0.15)",
                           line_width=0))
    elif params["kind"] == "well":
        shapes.append(dict(type="rect", x0=-params["a"], x1=params["a"],
                           y0=0, y1=1, yref="paper",
                           fillcolor="rgba(100,149,237,0.15)",
                           line_width=0))
    return shapes


def build_animation(data, mode, show_ref):
    pinn = data["pinn"]
    params = data["params"]
    x = np.array(pinn["x"])
    times = np.array(pinn["times"])
    u = np.array(pinn["u"])
    v = np.array(pinn["v"])
    nt = len(times)

    ref = data.get("reference")
    if ref is not None:
        ru = np.array(ref["u"])
        rv = np.array(ref["v"])

    label = [k for k, val in MODES.items() if val == mode][0]

    def frame_vals(i):
        return field_values(u[i], v[i], mode)

    fig = go.Figure()
    # Начальный кадр.
    fig.add_trace(go.Scatter(x=x, y=frame_vals(0), mode="lines",
                             name="PINN", line=dict(color="crimson", width=2)))
    if show_ref and ref is not None:
        fig.add_trace(go.Scatter(x=x, y=field_values(ru[0], rv[0], mode),
                                 mode="lines", name="Эталон (FFT)",
                                 line=dict(color="black", width=1.5, dash="dash")))

    frames = []
    for i in range(nt):
        fdata = [go.Scatter(x=x, y=frame_vals(i))]
        if show_ref and ref is not None:
            fdata.append(go.Scatter(x=x, y=field_values(ru[i], rv[i], mode)))
        frames.append(go.Frame(data=fdata, name=f"{times[i]:.2f}"))
    fig.frames = frames

    ymax = float(np.max([np.max(np.abs(field_values(u[i], v[i], mode)))
                         for i in range(nt)])) * 1.1
    if mode == "phase":
        yrange = [-3.3, 3.3]
    elif mode in ("u", "v"):
        yrange = [-ymax, ymax]
    else:
        yrange = [0, ymax]

    fig.update_layout(
        xaxis=dict(range=[-params["L"], params["L"]], title="x"),
        yaxis=dict(range=yrange, title=label),
        shapes=potential_shapes(params),
        height=420, margin=dict(t=40, b=40),
        title=f"{params['title']} — t = <span id='tval'></span>",
        updatemenus=[dict(
            type="buttons", showactive=False, x=0.02, y=1.12,
            buttons=[
                dict(label="▶ Пуск", method="animate",
                     args=[None, dict(frame=dict(duration=80, redraw=True),
                                      fromcurrent=True,
                                      transition=dict(duration=0))]),
                dict(label="⏸ Пауза", method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False),
                                        mode="immediate")]),
            ])],
        sliders=[dict(
            active=0, x=0.1, len=0.85, y=0,
            currentvalue=dict(prefix="t = ", visible=True),
            steps=[dict(label=f"{times[i]:.1f}", method="animate",
                        args=[[f"{times[i]:.2f}"],
                              dict(mode="immediate",
                                   frame=dict(duration=0, redraw=True))])
                   for i in range(nt)])],
    )
    return fig


def build_D_curve(data, show_ref):
    pinn = data["pinn"]
    params = data["params"]
    times = np.array(pinn["times"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=times, y=pinn["D"], mode="lines",
                             name="D_PINN(t)", line=dict(color="crimson", width=2)))
    if show_ref and "reference" in data:
        fig.add_trace(go.Scatter(x=times, y=data["reference"]["D"],
                                 mode="lines", name="D_ref(t) эталон",
                                 line=dict(color="black", width=1.5, dash="dash")))
    if params.get("D_packet") is not None:
        fig.add_hline(y=params["D_packet"], line_dash="dot",
                      line_color="gray",
                      annotation_text=f"D_packet={params['D_packet']:.3f}")
        fig.add_hline(y=params["D_point"], line_dash="dot",
                      line_color="royalblue",
                      annotation_text=f"D точечный={params['D_point']:.3f}")
    fig.update_layout(xaxis_title="t", yaxis_title="D(t) = ∫|Ψ|²dx за потенциалом",
                      yaxis=dict(range=[0, 1.05]), height=350,
                      margin=dict(t=30, b=40))
    return fig


def main():
    st.title("⚛️ QuantTunnel — симулятор квантового туннелирования на PINN")
    st.caption("Physics-Informed Neural Network решает уравнение Шрёдингера "
               "и выдаёт решение мгновенно. Режим верификации сравнивает "
               "результат с эталонным решением.")

    try:
        scenarios = fetch_scenarios()
    except Exception as e:
        st.error(f"Бэкенд недоступен ({BACKEND}). Запустите: "
                 f"uvicorn webapp.backend:app --port 8000. Ошибка: {e}")
        st.stop()

    by_key = {s["key"]: s for s in scenarios}

    # ---------------- Панель управления ----------------
    with st.sidebar:
        st.header("Панель управления")
        work_mode = st.radio("Режим работы",
                             ["Готовые сценарии", "Параметрический PINN"])
        if work_mode == "Готовые сценарии":
            kind = st.selectbox("Тип потенциала",
                                ["Барьер", "Яма", "Свободное движение"])
            if kind == "Барьер":
                scen = st.selectbox("Режим", ["туннелирование (ε < W)",
                                              "надбарьерное (ε > W)"])
                key = "barrier_below" if scen.startswith("туннелирование") else "barrier_above"
            elif kind == "Яма":
                key = "well"
                st.caption("Резонанс n=2 (чётное состояние)")
            else:
                key = "free"
        else:
            specs = fetch_param_specs()
            pkind_label = st.selectbox("Тип потенциала",
                                       ["Барьер", "Яма"], key="param_kind")
            pkind = "barrier" if pkind_label == "Барьер" else "well"
            spec = specs[pkind]
            st.caption("Произвольные параметры. Модель обучена на 150 "
                       "конфигурациях; вне диапазона результат ненадёжен.")
            vals = {}
            for sl in spec["sliders"]:
                nice = SLIDER_LABELS.get(sl["name"], sl["name"])
                vals[sl["name"]] = st.slider(nice, float(sl["min"]),
                                             float(sl["max"]),
                                             float(sl["default"]),
                                             float(sl["step"]), key=f"p_{sl['name']}")
            p1, p2 = vals[spec["names"][0]], vals[spec["names"][1]]
            peps, pb = vals["eps"], vals["b"]

        mode_label = st.radio("Режим отображения", list(MODES.keys()))
        mode = MODES[mode_label]
        show_ref = st.checkbox("Показать эталон (верификация)", value=True)
        st.divider()
        st.caption("Бэкенд: " + BACKEND)

    if work_mode == "Готовые сценарии":
        data = fetch_evolution(key, show_ref)
    else:
        data = fetch_param_evolution(pkind, p1, p2, peps, pb, show_ref)
    params = data["params"]

    if work_mode != "Готовые сценарии" and not params.get("valid", True):
        st.warning("Эта комбинация параметров вне области, где модель "
                    "обучена и проверена (пакет достигает границы за время "
                    "моделирования). Значения ниже — ориентировочные.")

    # ---------------- Параметры сценария ----------------
    st.subheader(params["title"])
    c = st.columns(6)
    c[0].metric("ε (энергия)", f"{params['eps']:.3f}")
    c[1].metric("b (ширина пакета)", f"{params['b']:.2f}")
    c[2].metric("x₀", f"{params['x0']:.1f}")
    if params["kind"] == "barrier":
        c[3].metric("W (высота)", f"{params['W']:.2f}")
        c[4].metric("d (ширина)", f"{params['d']:.2f}")
    elif params["kind"] == "well":
        c[3].metric("U₀ (глубина)", f"{params['U0']:.2f}")
        c[4].metric("a (полуширина)", f"{params['a']:.2f}")
    c[5].metric("L / T", f"{params['L']:.0f} / {params['T']:.0f}")

    # ---------------- Анимация ----------------
    st.plotly_chart(build_animation(data, mode, show_ref),
                    width="stretch")

    # ---------------- D(t) и инфопанель ----------------
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Вероятность прохождения D(t)")
        st.plotly_chart(build_D_curve(data, show_ref), width="stretch")
    with right:
        st.subheader("Информационная панель")
        pinn = data["pinn"]
        D_T = pinn["D"][-1]
        norm_max = float(np.max(np.abs(np.array(pinn["norm"]) - 1)))
        st.metric("D_PINN (t=T)", f"{D_T:.4f}")
        if show_ref and "reference" in data:
            D_ref_T = data["reference"]["D"][-1]
            delta = abs(D_T - D_ref_T)
            st.metric("D_ref (эталон, t=T)", f"{D_ref_T:.4f}")
            thr = 0.1 if params["kind"] == "well" else 0.05
            verdict = "OK" if delta < thr else "FAIL"
            st.metric("Ошибка |ΔD|", f"{delta:.4f}",
                      delta=verdict, delta_color="normal")
        if params.get("D_point") is not None:
            st.metric("D аналитический (точечный)", f"{params['D_point']:.4f}")
        st.metric("max|norm − 1|", f"{norm_max:.2e}",
                  delta="OK" if norm_max < 1e-3 else "FAIL",
                  delta_color="normal")
        if "raw_norm" in pinn:
            raw_max = float(np.max(np.abs(np.array(pinn["raw_norm"]) - 1)))
            st.caption(f"Сырая норма модели до ренормировки: {raw_max:.2e} "
                       f"(численная ошибка суррогата; поле нормируется на "
                       f"инференсе, как в спектральных методах)")

    # ---------------- Резонансы для ямы ----------------
    if params["kind"] == "well":
        st.subheader("Резонансы прохождения D(ε)")
        res = fetch_resonance(params["U0"], params["a"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=res["eps"], y=res["D"], mode="lines",
                                 line=dict(color="seagreen", width=2)))
        for e_res in res["resonances"]:
            if 0 < e_res < 3.0:
                fig.add_vline(x=e_res, line_dash="dot", line_color="gray",
                              annotation_text=f"ε={e_res:.2f}")
        fig.add_vline(x=params["eps"], line_color="crimson",
                      annotation_text="рабочая ε")
        fig.update_layout(xaxis_title="ε", yaxis_title="D(ε)",
                          yaxis=dict(range=[0, 1.05]), height=320,
                          margin=dict(t=30, b=40))
        st.plotly_chart(fig, width="stretch")
        st.caption("Пики D=1 — резонансное прохождение (2k₂a = πn). "
                   "Красная линия — энергия текущего сценария.")


if __name__ == "__main__":
    main()
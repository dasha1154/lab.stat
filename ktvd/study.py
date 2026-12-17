"""Общие расчёты для ноутбука и приложения Marimo."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
LABELS = {"CO": "CO, мг/м³", "NO2": "NO₂, мкг/м³", "pH": "pH, ед. pH", "NO3": "NO₃⁻, мг/л"}
METHODS = {"Эмпирические квантили": "empirical", "Метод Марсальи": "polar",
           "Метод Бокса — Мюллера": "box_muller", "Обратная функция Φ": "inv_cdf"}
BLUE, ORANGE = "#146E71", "#C4552E"


def load_air():
    raw = pd.read_csv(ROOT / "air_quality.csv")
    time = pd.to_datetime(raw.Date + " " + raw.Time, format="%d/%m/%Y %H.%M.%S")
    data = raw.set_index(time)[["CO(GT)", "NO2(GT)"]].rename(
        columns={"CO(GT)": "CO", "NO2(GT)": "NO2"})
    if not data.index.is_unique:
        raise ValueError("Повторные временные метки")
    return data.replace(-200, np.nan).sort_index()


def load_water():
    return pd.read_csv(ROOT / "telangana_groundwater_2018_2020.csv")


def paired_samples():
    return {**dict(load_air().dropna().items()), **dict(load_water()[["pH", "NO3"]].dropna().items())}


def standard_normal(n, method, rng):
    if method == "polar":
        out = []
        while len(out) < n:
            x, y = rng.uniform(-1, 1, 2)
            s = x*x + y*y
            if 0 < s < 1:
                out.extend(np.array([x, y]) * np.sqrt(-2*np.log(s)/s))
        return np.array(out[:n])
    if method == "box_muller":
        m = (n+1)//2
        r = np.sqrt(-2*np.log(1-rng.random(m)))
        angle = rng.uniform(0, 2*np.pi, m)
        return np.column_stack((r*np.cos(angle), r*np.sin(angle))).ravel()[:n]
    if method == "inv_cdf":
        return stats.norm.ppf(np.maximum(rng.random(n), np.finfo(float).tiny))
    raise ValueError(method)


def simulate(values, key, method, n, seed):
    x = np.asarray(values, dtype=float)
    if n < 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Проверьте размер и конечность выборки")
    rng = np.random.default_rng(seed)
    if method == "empirical":
        return rng.choice(x, size=n, replace=True)
    if key != "pH" and np.any(x <= 0):
        raise ValueError("Для логарифма нужны строго положительные значения")
    y = x if key == "pH" else np.log(x)
    z = standard_normal(n, method, rng)
    result = y.mean() + y.std(ddof=1)*z
    return result if key == "pH" else np.exp(result)


def summary(x):
    x = np.asarray(x)
    return {"N": len(x), "Среднее": x.mean(), "SD": x.std(ddof=1),
            "Мин.": x.min(), "Q1": np.quantile(x,.25), "Медиана": np.median(x),
            "Q3": np.quantile(x,.75), "P95": np.quantile(x,.95), "Макс.": x.max(),
            "Асимметрия": stats.skew(x, bias=False)}


def style():
    return {"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
            "axes.axisbelow": True, "grid.color": "#DCE7E5", "grid.alpha": .85, "axes.edgecolor": "#B9CFCE", "font.size": 10,
            "axes.titleweight": "bold", "axes.titlepad": 11, "axes.labelpad": 6,
            "figure.dpi": 105, "figure.facecolor": "white", "text.color": "#103744"}


def comparison(x, y, key, bins=32):
    label = LABELS[key]
    with plt.rc_context(style()):
        fig, ax = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
        edges = np.histogram_bin_edges(np.r_[x, y], bins=bins)
        for v, name, color in [(x, "Наблюдения", BLUE), (y, "Генератор", ORANGE)]:
            ax[0].hist(v, bins=edges, density=True, alpha=.56, label=name, color=color)
        ax[0].set(xlabel=label, ylabel="Плотность", title="Распределения на общей шкале")
        ax[0].legend(frameon=False)
        q = np.arange(1,100)/100
        xs, ys = np.quantile(x,q), np.quantile(y,q)
        endpoints = [min(xs.min(), ys.min()), max(xs.max(), ys.max())]
        ax[1].plot(endpoints, endpoints, "--", color=ORANGE, label="Совпадение")
        ax[1].scatter(xs, ys, color=BLUE, s=14)
        ax[1].set(xlabel="Наблюдения · "+label, ylabel="Генератор · "+label,
                  title="Квантили от 1 до 99 %")
        ax[1].legend(frameon=False)
        return fig

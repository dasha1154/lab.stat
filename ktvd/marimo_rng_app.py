import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="КТвД · Генератор и наблюдения")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import numpy as np
    from scipy import stats
    import study as lab
    return lab, mo, np, pd, stats


@app.cell
def _(lab, mo):
    samples = lab.paired_samples()
    variable = mo.ui.dropdown(options={v: k for k, v in lab.LABELS.items()},
                              value=lab.LABELS["CO"], label="Показатель")
    method = mo.ui.dropdown(options=lab.METHODS, value="Эмпирические квантили", label="Метод")
    size = mo.ui.slider(start=100, stop=10000, step=100, value=2000, show_value=True, label="Размер")
    seed = mo.ui.number(start=0, stop=99999, step=1, value=42, label="Зерно")
    bins = mo.ui.slider(start=10, stop=80, step=5, value=35, show_value=True, label="Интервалы")
    mo.vstack([
        mo.md("# Как хорошо генератор воспроизводит наблюдения?"),
        mo.md("Выберите концентрацию в воздухе (CO, NO₂) или показатель воды (pH, NO₃⁻). "
              "Смените метод при одинаковом размере выборки и зерне. Сравните медиану и правый хвост."),
        mo.hstack([variable, method], justify="start", wrap=True),
        mo.hstack([size, seed, bins], justify="start", wrap=True),
    ])
    return bins, method, samples, seed, size, variable


@app.cell
def _(lab, method, samples, seed, size, variable):
    key = variable.value
    real = samples[key].to_numpy()
    generated = lab.simulate(real, key, method.value, int(size.value), int(seed.value))
    model = ("Повторный отбор наблюдений с возвращением" if method.value == "empirical"
             else ("Нормальная модель" if key == "pH" else "Логнормальная модель"))
    return generated, key, model, real


@app.cell
def _(bins, generated, key, lab, mo, model, np, pd, real, stats):
    _d = stats.ks_2samp(real, generated).statistic
    _gap = 100 * (np.mean(generated)/np.mean(real)-1)
    _table = pd.DataFrame({"Наблюдения": lab.summary(real), "Генератор": lab.summary(generated)})
    _table.index.name = "Метрика"
    _figure = lab.comparison(real, generated, key, int(bins.value))
    mo.vstack([
        mo.md(f"## {lab.LABELS[key]} · {model}"),
        mo.md(f"**Среднее отличается на {_gap:+.2f} %** · Максимальный разрыв эмпирических функций распределения **D = {_d:.3f}**."),
        _figure,
        mo.ui.table(_table.round(3).reset_index(), selection=None, pagination=False),
        mo.md("Чем ближе точки к диагонали, тем ближе соответствующие квантили. "
              "D — описательная мера расхождения. Модель настроена на этих же данных. "
              "Генератор воспроизводит один показатель, без временной последовательности и парной зависимости."),
        mo.md("[Воздух · UCI Air Quality](https://doi.org/10.24432/C59K5F) · Вода · Телангана, 2018–2020"),
    ])
    return


if __name__ == "__main__":
    app.run()

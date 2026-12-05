"""Функции для анализа ряда в ДЗ 1: пропуски, выбросы, статистики, сезонность, стационарность."""
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import periodogram
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller, kpss


# Пропуски

def missing_report(frame):
    """Сколько дней с продажами, рабочих дней без продаж и дней, когда магазин закрыт."""
    status = np.select(
        [~frame["is_open"], frame["raw"] == 0],
        ["нерабочий день (NaN)", "рабочий день, продаж нет (0)"],
        default="рабочий день, есть продажи",
    )
    rep = pd.Series(status, index=frame.index).value_counts().rename("дней").to_frame()
    rep["доля"] = (rep["дней"] / len(frame)).round(3)
    return rep


def missing_runs(mask):
    """Отрезки подряд идущих дней, где mask == True."""
    m = mask.astype(int)
    grp = (m.diff().fillna(m.iloc[0]) != 0).cumsum()
    runs = []
    for _, chunk in mask.groupby(grp):
        if chunk.iloc[0]:
            runs.append({"начало": chunk.index[0].date(), "конец": chunk.index[-1].date(), "длина": len(chunk)})
    return pd.DataFrame(runs)


# Выбросы

@dataclass
class OutlierResult:
    method: str
    flags: pd.Series
    scores: pd.Series
    lower: object
    upper: object

    @property
    def outliers(self):
        return self.flags[self.flags].index


def outliers_iqr(y, k=1.5):
    q1, q3 = y.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - k * iqr, q3 + k * iqr
    flags = (y < lo) | (y > hi)
    return OutlierResult(f"IQR (k={k})", flags, (y - y.median()) / iqr, lo, hi)


def outliers_stl_robust(y, period, z=3.5, mask=None, trend=None):
    """Выбросы по остаткам робастной STL: |остаток - медиана| / MAD > z.

    mask - по каким дням считать MAD и искать выбросы (закрытые дни дают нулевые остатки
    и занижают MAD). trend - окно тренда, со стандартным коротким окном тренд повторяет всплески.
    """
    res = STL(y, period=period, robust=True, trend=trend).fit()
    r = res.resid
    m = np.ones(len(y), bool) if mask is None else mask.reindex(y.index).fillna(False).values.astype(bool)
    center = np.median(r[m])
    mad = stats.median_abs_deviation(r[m], scale="normal")
    score = (r - center) / mad
    flags = (score.abs() > z) & m
    base = res.trend + res.seasonal
    return OutlierResult(f"STL + robust z (|z|>{z})", flags, score, base + center - z * mad, base + center + z * mad)


def outliers_hampel(y, window=7, z=3.5):
    """Фильтр Хампеля: отклонение от скользящей медианы больше z * MAD."""
    med = y.rolling(2 * window + 1, center=True, min_periods=window).median()
    mad = (y - med).abs().rolling(2 * window + 1, center=True, min_periods=window).median() * 1.4826
    score = (y - med) / mad.replace(0, np.nan)
    flags = score.abs() > z
    return OutlierResult(f"Hampel (окно {2 * window + 1}, |z|>{z})", flags.fillna(False), score,
                         med - z * mad, med + z * mad)


# Описательные статистики

def describe_series(y):
    """Основные статистики плюс ADI и CV2 для классификации спроса по Syntetos-Boylan."""
    y = y.dropna()
    nz = y[y > 0]
    adi = len(y) / max(len(nz), 1)  # средний интервал между ненулевыми продажами
    cv2 = (nz.std() / nz.mean()) ** 2 if len(nz) > 1 else np.nan
    if adi < 1.32 and cv2 < 0.49:
        demand = "smooth (регулярный)"
    elif adi < 1.32:
        demand = "erratic (неравномерный)"
    elif cv2 < 0.49:
        demand = "intermittent (прерывистый)"
    else:
        demand = "lumpy (комковатый)"
    return pd.Series({
        "наблюдений": len(y),
        "сумма": y.sum(),
        "среднее": y.mean(),
        "медиана": y.median(),
        "ст. отклонение": y.std(),
        "CV (std/mean)": y.std() / y.mean(),
        "min": y.min(),
        "Q1": y.quantile(0.25),
        "Q3": y.quantile(0.75),
        "max": y.max(),
        "асимметрия": stats.skew(y),
        "эксцесс": stats.kurtosis(y),
        "доля нулей": (y == 0).mean(),
        "ADI": adi,
        "CV2": cv2,
        "тип спроса": demand,
        "ACF lag 1": acf(y, nlags=1)[1],
    })


def profile(y, by):
    """Среднее, медиана и разброс по дням недели или месяцам."""
    key = {"dayofweek": y.index.dayofweek, "month": y.index.month}[by]
    g = y.groupby(key)
    return pd.DataFrame({"mean": g.mean(), "median": g.median(), "std": g.std(), "n": g.size()})


def level_spread_test(y, n_parts=4):
    """Делит ряд на части и сравнивает их уровень (Краскел-Уоллис) и разброс (Левене)."""
    y = y.dropna()
    parts = [y.iloc[b] for b in np.array_split(np.arange(len(y)), n_parts)]
    tab = pd.DataFrame({
        "начало": [p.index[0].date() for p in parts],
        "конец": [p.index[-1].date() for p in parts],
        "среднее": [p.mean() for p in parts],
        "ст. откл.": [p.std() for p in parts],
    })
    tab.attrs["kruskal_p"] = stats.kruskal(*parts).pvalue
    tab.attrs["levene_p"] = stats.levene(*parts).pvalue
    return tab


# Декомпозиция и сезонность

@dataclass
class Decomposition:
    period: int
    observed: pd.Series
    trend: pd.Series
    seasonal: pd.Series
    resid: pd.Series

    @property
    def trend_strength(self):
        return max(0.0, 1 - np.var(self.resid) / np.var(self.trend + self.resid))

    @property
    def seasonal_strength(self):
        return max(0.0, 1 - np.var(self.resid) / np.var(self.seasonal + self.resid))

    def seasonal_profile(self):
        pos = np.arange(len(self.seasonal)) % self.period
        return self.seasonal.groupby(pos).mean()


def decompose_stl(y, period, robust=True, seasonal=7):
    res = STL(y, period=period, robust=robust, seasonal=seasonal).fit()
    return Decomposition(period, y, res.trend, res.seasonal, res.resid)


def seasonality_significance(y, period, n_perm=999, seed=0, stl_seasonal=7):
    """Проверка сезонности с заданным периодом.

    Из ряда вычитается скользящее среднее, затем по фазам цикла считаются тест
    Краскела-Уоллиса и перестановочный тест (доля дисперсии, которую объясняют средние
    по фазам). Для справки добавлены ACF на лаге периода и сила сезонности по STL
    (stl_seasonal - окно сезонной компоненты, как в decompose_stl).
    """
    y = y.dropna()
    trend = y.rolling(period, center=True, min_periods=1).mean()
    detr = (y - trend).values
    phase = np.arange(len(y)) % period

    def eta2(x):
        means = pd.Series(x).groupby(phase).transform("mean").values
        return np.var(means) / np.var(x)

    kw_p = stats.kruskal(*[detr[phase == k] for k in range(period)]).pvalue
    nlags = min(len(y) - 1, 2 * period)
    acf_vals = acf(y, nlags=nlags)
    acf_at = acf_vals[period] if period <= nlags else np.nan
    obs = eta2(detr)
    rng = np.random.default_rng(seed)
    perm = np.array([eta2(rng.permutation(detr)) for _ in range(n_perm)])
    return {
        "период": period,
        "наблюдений": len(y),
        "полных циклов": len(y) // period,
        "доля дисперсии фаз": obs,
        "перестановочный p": (np.sum(perm >= obs) + 1) / (n_perm + 1),
        "Kruskal-Wallis p": kw_p,
        f"ACF(lag={period})": acf_at,
        "граница ACF 95%": 1.96 / np.sqrt(len(y)),
        "F_S (STL)": decompose_stl(y, period, seasonal=stl_seasonal).seasonal_strength,
    }


def periodogram_peaks(y, top=5):
    """Самые сильные периоды на периодограмме (тренд предварительно убирается)."""
    x = y.dropna().values
    x = x - pd.Series(x).rolling(len(x) // 10 or 1, center=True, min_periods=1).mean().values
    f, p = periodogram(x, detrend="constant")
    f, p = f[1:], p[1:]
    idx = np.argsort(p)[::-1][:top]
    return pd.DataFrame({"частота": f[idx], "период": 1 / f[idx], "мощность": p[idx]}).round(3)


# Стационарность

def adf_test(y, regression="c", alpha=0.05, maxlag=None):
    """ADF, H0: есть единичный корень. Для коротких рядов стоит ограничить maxlag."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, p, lags, nobs, crit, _ = adfuller(y.dropna(), regression=regression, autolag="AIC", maxlag=maxlag)
    return {
        "тест": f"ADF ({regression})",
        "H0": "единичный корень (нестационарен)",
        "статистика": stat,
        "p-value": p,
        "крит. 5%": crit["5%"],
        "лагов": lags,
        "вывод": "стационарен" if p < alpha else "нестационарен",
    }


def kpss_test(y, regression="c", alpha=0.05):
    """KPSS, H0: ряд стационарен."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # nlags="auto" на продифференцированных рядах выбирает слишком много лагов
        stat, p, lags, crit = kpss(y.dropna(), regression=regression, nlags="legacy")
    return {
        "тест": f"KPSS ({regression})",
        "H0": "стационарен",
        "статистика": stat,
        "p-value": p,
        "крит. 5%": crit["5%"],
        "лагов": lags,
        "вывод": "нестационарен" if p < alpha else "стационарен",
    }


def stationarity_report(y, name="", alpha=0.05, regression="c", maxlag=None):
    """ADF и KPSS вместе и общий вывод по ним."""
    a = adf_test(y, regression, alpha, maxlag)
    k = kpss_test(y, regression, alpha)
    adf_st = a["p-value"] < alpha
    kpss_st = k["p-value"] >= alpha
    if adf_st and kpss_st:
        verdict = "стационарен"
    elif not adf_st and not kpss_st:
        verdict = "нестационарен"
    elif adf_st:
        verdict = "тесты расходятся (ADF: стационарен, KPSS: нет)"
    else:
        verdict = "тесты неинформативны"
    df = pd.DataFrame([a, k])
    df.insert(0, "ряд", name)
    df["итог"] = verdict
    return df


def difference(y, lag=1):
    return y.diff(lag).dropna()


def detrend_linear(y):
    t = np.arange(len(y))
    b = np.polyfit(t, y.values, 1)
    return pd.Series(y.values - np.polyval(b, t), index=y.index)


def log1p_transform(y):
    return np.log1p(y)


def find_stationary_transform(y, candidates, alpha=0.05, maxlag=None):
    """Применяет каждое преобразование из candidates и проверяет результат тестами ADF и KPSS."""
    rows = []
    for name, fn in candidates.items():
        z = fn(y)
        rep = stationarity_report(z, name, alpha, maxlag=maxlag)
        rows.append({
            "преобразование": name,
            "n": len(z.dropna()),
            "ADF p": rep.loc[0, "p-value"],
            "KPSS p": rep.loc[1, "p-value"],
            "итог": rep.loc[0, "итог"],
        })
    return pd.DataFrame(rows)

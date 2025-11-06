#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ets_forecast.py
Doel: ETS-tijdreeksvoorspelling met minimale configuratie.
- Gebruiker kiest frequentie (maandelijks/wekelijks/dagelijks/…).
- Als er geen data is, wordt realistische dummydata gegenereerd (in .xlsx).
- Schoonmaken (datums, missings, outliers), resampling en ETS modelselectie (kleine grid).
- Output: grafieken (PNG), voorspellingen (CSV), metrics (TXT) en modelinstellingen.

Install:
    pip install pandas openpyxl matplotlib statsmodels
"""

# ==========================
# === CONFIGURATIE HIER ===
# ==========================
CONFIG = {
    # 1) Gebruik je eigen data of wil je een demo?
    "GENERATE_DUMMY_IF_NO_INPUT": True,   # Als INPUT_XLSX niet bestaat -> dummy maken
    "INPUT_XLSX": "mijn_tijdreeks.xlsx",  # Excel met minstens [date_col, value_col]
    "INPUT_SHEET": 0,                     # 0 of naam in Excel
    "DATE_COLUMN": "datum",
    "VALUE_COLUMN": "waarde",

    # 2) Frequentie van de data (gebruik één van: "monthly","weekly","daily","quarterly","yearly","business_daily")
    #    Tip: kies wat de *ritme* van je reeks is; script zet juiste seasonal_periods.
    "FREQUENCY": "monthly",

    # 3) Als er dummydata nodig is:
    "DUMMY_START": "2018-01-01",
    "DUMMY_PERIODS": 84,  # aantal periodes (bv 84 maanden ~ 7 jaar)
    "DUMMY_TREND_PER_STEP": 0.2,  # lineaire trend per stap
    "DUMMY_SEASONAL_AMPLITUDE": 10.0,  # amplitude van seizoenseffect
    "DUMMY_RANDOM_STD": 3.0,  # ruis

    # 4) Preprocessing
    "AGG_FUNC": "sum",     # hoe te aggregeren na resample: "sum" of "mean"
    "FILL_SMALL_GAPS": True,  # kleine gaten (tot 2 periodes) lineair interpoleren
    "CLIP_OUTLIERS": True,    # eenvoudige outlier-clipping via IQR

    # 5) Modellering & forecast-horizon
    "FORECAST_STEPS": 12,     # aantal toekomstige stappen om te voorspellen
    "TRAIN_TEST_SPLIT_RATIO": 0.8,  # deel voor training
    # Als None -> mappen op frequentie. Anders, zet handmatig (bv 12 voor maandelijks).
    "SEASONAL_PERIODS": None,

    # 6) Output prefix
    "OUTPUT_BASENAME": "ets_resultaten",
}

# ==========================
# ======= CODE BELOW =======
# ==========================
import os
import warnings
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore", category=UserWarning)

# ---------- Helpers ----------
def info(msg: str): print(f"[INFO] {msg}")
def warn(msg: str): print(f"[WAARSCHUWING] {msg}")
def err(msg: str): print(f"[FOUT] {msg}")

FREQ_MAP = {
    "monthly": ("MS", 12),
    "weekly": ("W-MON", 52),         # week-einde maandag
    "daily": ("D", 7),               # vaak 7 of 30; 7 is veilig als “weekpatroon”
    "business_daily": ("B", 5),      # werkdagen
    "quarterly": ("QS", 4),
    "yearly": ("YS", 1),
}

def seasonal_periods_from_config(cfg: dict) -> int:
    if cfg["SEASONAL_PERIODS"] is not None:
        return int(cfg["SEASONAL_PERIODS"])
    key = cfg["FREQUENCY"].lower()
    if key not in FREQ_MAP:
        raise ValueError(f"Onbekende FREQUENCY '{cfg['FREQUENCY']}'. Gebruik: {list(FREQ_MAP.keys())}")
    return FREQ_MAP[key][1]

def pandas_freq_from_config(cfg: dict) -> str:
    key = cfg["FREQUENCY"].lower()
    if key not in FREQ_MAP:
        raise ValueError(f"Onbekende FREQUENCY '{cfg['FREQUENCY']}'. Gebruik: {list(FREQ_MAP.keys())}")
    return FREQ_MAP[key][0]

def generate_dummy_series(cfg: dict) -> pd.DataFrame:
    """Genereer een realistische, seizoensgebonden dummyreeks en schrijf naar Excel."""
    freq = pandas_freq_from_config(cfg)
    sp = seasonal_periods_from_config(cfg)
    idx = pd.date_range(cfg["DUMMY_START"], periods=cfg["DUMMY_PERIODS"], freq=freq)
    t = np.arange(len(idx))
    trend = cfg["DUMMY_TREND_PER_STEP"] * t
    seasonal = cfg["DUMMY_SEASONAL_AMPLITUDE"] * np.sin(2 * np.pi * t / sp)
    noise = np.random.normal(0, cfg["DUMMY_RANDOM_STD"], size=len(idx))
    # Zorg dat waarden positief blijven (handig voor multiplicative)
    base = 50
    y = base + trend + seasonal + noise
    y = np.clip(y, a_min=0.1, a_max=None)

    df = pd.DataFrame({"datum": idx, "waarde": y})
    out = "dummy_tijdreeks.xlsx"
    df.to_excel(out, index=False)
    info(f"Dummydata aangemaakt: {out} (kolommen: datum, waarde)")
    return df

def load_or_make_data(cfg: dict) -> pd.DataFrame:
    path = cfg["INPUT_XLSX"]
    if os.path.exists(path):
        df = pd.read_excel(path, sheet_name=cfg["INPUT_SHEET"], engine="openpyxl")
        info(f"Data geladen uit '{path}' (sheet: {cfg['INPUT_SHEET']}). Rijen: {len(df)}")
        return df
    if cfg["GENERATE_DUMMY_IF_NO_INPUT"]:
        warn(f"Invoerbestand '{path}' niet gevonden. Dummydata wordt gemaakt.")
        return generate_dummy_series(cfg)
    err(f"Invoerbestand '{path}' niet gevonden en dummy-generatie staat uit.")
    raise FileNotFoundError(path)

def prepare_series(df: pd.DataFrame, date_col: str, value_col: str, cfg: dict) -> pd.Series:
    # Datums & sorteren
    df = df[[date_col, value_col]].copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col)
    # Numeriek
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=[value_col])

    # Resample naar gewenste frequentie
    freq = pandas_freq_from_config(cfg)
    s = df.set_index(date_col)[value_col].asfreq(None)
    agg = "sum" if cfg["AGG_FUNC"].lower() == "sum" else "mean"
    s = s.resample(freq).agg(agg)

    # Kleine gaten opvullen?
    if cfg["FILL_SMALL_GAPS"]:
        s = s.interpolate(limit=2)  # tot 2 gaten lineair

    # Outliers clippen (ruw, maar veilig)
    if cfg["CLIP_OUTLIERS"]:
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 3*iqr, q3 + 3*iqr
        s = s.clip(lower=lo, upper=hi)

    # Verwijder resterende NAs
    s = s.dropna()

    # Zorg dat de index exacte freq heeft (belangrijk voor ETS)
    s = s.asfreq(freq)

    if len(s) < 10:
        warn("Weinig observaties na schoonmaak; modelkwaliteit kan beperkt zijn.")
    return s

@dataclass
class ETSResult:
    model: Any
    fitted: pd.Series
    forecast: pd.Series
    params: Dict[str, Any]
    metrics: Dict[str, float]

def split_train_test(s: pd.Series, ratio: float) -> Tuple[pd.Series, pd.Series]:
    n = len(s)
    cut = max(1, int(n * ratio))
    return s.iloc[:cut], s.iloc[cut:]

def evaluate_forecast(y_true: pd.Series, y_pred: pd.Series) -> Dict[str, float]:
    # Align op index
    y_true, y_pred = y_true.align(y_pred, join="inner")
    if len(y_true) == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan}
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    # MAPE: pas op voor nullen
    denom = np.where(y_true == 0, np.nan, y_true)
    mape = float(np.nanmean(np.abs(err / denom) * 100.0))
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}

def try_fit_ets(train: pd.Series, seasonal_periods: int) -> ETSResult:
    """
    Kleine grid search over ETS-varianten; kiest laagste MAE op validatieset (laatste 'seasonal_periods' of 20%).
    """
    # Validatievenster: max(seasonal_periods, 1/5e)
    val_len = max(seasonal_periods, max(1, len(train)//5))
    if len(train) <= val_len + 5:
        # Als te kort: gebruik leave-last-h k-fold idee is overdreven -> simpel holdout
        val_len = max(1, min(seasonal_periods, len(train)//3))
    train_sub, val_sub = train.iloc[:-val_len], train.iloc[-val_len:]

    candidates = []
    trend_opts = [None, "add", "mul"]
    seasonal_opts = [None, "add", "mul"]
    damped_opts = [False, True]

    # Zorg dat multiplicatieve componenten alleen kunnen als alle waarden > 0
    positive = (train_sub > 0).all()

    for tr in trend_opts:
        for se in seasonal_opts:
            for damp in damped_opts:
                if se == "mul" and not positive:
                    continue
                if tr == "mul" and not positive:
                    continue
                if se is None and seasonal_periods > 1:
                    # je mag ook "geen seizoen" proberen, maar we proberen beide
                    pass
                try:
                    model = ExponentialSmoothing(
                        train_sub,
                        trend=tr,
                        damped_trend=damp,
                        seasonal=se,
                        seasonal_periods=seasonal_periods if se else None,
                        initialization_method="estimated",
                    )
                    fitted = model.fit(optimized=True, use_brute=True)
                    pred = fitted.forecast(val_len)
                    metrics = evaluate_forecast(val_sub, pred)
                    score = metrics["MAE"]
                    candidates.append((score, (tr, se, damp), fitted))
                except Exception:
                    continue

    if not candidates:
        # fallback eenvoudig model
        model = ExponentialSmoothing(train, trend=None, seasonal=None, initialization_method="estimated")
        fitted = model.fit(optimized=True)
        fc = fitted.forecast(1)
        return ETSResult(fitted, fitted.fittedvalues, fc, {"trend": None, "seasonal": None, "damped": False}, {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan})

    candidates.sort(key=lambda x: (np.inf if np.isnan(x[0]) else x[0]))
    best_score, (best_tr, best_se, best_damp), best_fit = candidates[0]

    return ETSResult(
        model=best_fit.model,
        fitted=best_fit.fittedvalues,
        forecast=pd.Series(dtype=float),
        params={"trend": best_tr, "seasonal": best_se, "damped": best_damp, "seasonal_periods": seasonal_periods},
        metrics={"VAL_MAE": float(best_score)}
    )

def full_fit_and_forecast(train: pd.Series, steps: int, seasonal_periods: int, chosen: ETSResult) -> ETSResult:
    # Refit op volledige trainset met de beste specs
    try:
        model = ExponentialSmoothing(
            train,
            trend=chosen.params["trend"],
            damped_trend=chosen.params["damped"],
            seasonal=chosen.params["seasonal"],
            seasonal_periods=seasonal_periods if chosen.params["seasonal"] else None,
            initialization_method="estimated",
        )
        fit = model.fit(optimized=True)
        fc = fit.forecast(steps)
        # In-sample metrics?
        metrics = evaluate_forecast(train, fit.fittedvalues)
        return ETSResult(model, fit.fittedvalues, fc, chosen.params, metrics)
    except Exception as e:
        err(f"Kon finale ETS niet fitten: {e}")
        raise

def plot_series(train: pd.Series, test: pd.Series, fitted: pd.Series, forecast: pd.Series, out_png: str):
    plt.figure(figsize=(10, 6))
    train.plot(label="Train")
    if len(test) > 0:
        test.plot(label="Test")
    if len(fitted) > 0:
        fitted.plot(label="Fitted", alpha=0.7)
    if len(forecast) > 0:
        forecast.plot(label="Forecast")
    plt.title("ETS – Train/Test/Fitted/Forecast")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    info(f"Opgeslagen: {out_png}")

def save_outputs(output_base: str, train: pd.Series, test: pd.Series, forecast: pd.Series, params: Dict[str, Any], metrics: Dict[str, float]):
    # CSV met forecast
    fc_df = pd.DataFrame({
        "ds": forecast.index,
        "yhat": forecast.values
    })
    fc_csv = f"{output_base}_forecast.csv"
    fc_df.to_csv(fc_csv, index=False)

    # Metrics + params
    txt = [ "=== ETS RESULTATEN ===" ]
    for k, v in metrics.items():
        txt.append(f"{k}: {v:.4f}" if isinstance(v, (int,float)) and not np.isnan(v) else f"{k}: {v}")
    txt.append("\n=== MODELPARAMETERS ===")
    for k, v in params.items():
        txt.append(f"{k}: {v}")
    # simpele train/test samenvatting
    txt.append("\n=== DATA ===")
    txt.append(f"Train punten: {len(train)}  | Test punten: {len(test)}")

    txt_path = f"{output_base}_metrics.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(txt))

    info(f"Opgeslagen: {fc_csv}")
    info(f"Opgeslagen: {txt_path}")

def main():
    cfg = CONFIG.copy()
    # 1) Data laden of dummy maken
    raw = load_or_make_data(cfg)

    # 2) Voorbereiden
    s = prepare_series(raw, cfg["DATE_COLUMN"], cfg["VALUE_COLUMN"], cfg)
    sp = seasonal_periods_from_config(cfg)

    # 3) Train/test split
    train, test = split_train_test(s, cfg["TRAIN_TEST_SPLIT_RATIO"])

    # 4) Modelselectie (kleine grid) + finale fit
    info("Zoek beste ETS-configuratie...")
    chosen = try_fit_ets(train, sp)
    info(f"Gekozen trend={chosen.params['trend']} seasonal={chosen.params['seasonal']} damped={chosen.params['damped']} (sp={sp})")

    final = full_fit_and_forecast(train, cfg["FORECAST_STEPS"], sp, chosen)

    # 5) Evaluatie ook op test (out-of-sample)
    test_fc = None
    if len(test) > 0:
        # Produceer pseudo-voorspelling voor test-venster door opnieuw op train te fitten en precies len(test) vooruit te voorspellen
        refit = ExponentialSmoothing(
            train,
            trend=final.params["trend"],
            damped_trend=final.params["damped"],
            seasonal=final.params["seasonal"],
            seasonal_periods=sp if final.params["seasonal"] else None,
            initialization_method="estimated",
        ).fit(optimized=True)
        test_fc = refit.forecast(len(test))
        test_metrics = evaluate_forecast(test, test_fc)
        final.metrics.update({f"TEST_{k}": v for k, v in test_metrics.items()})

    # 6) Plot & save
    out_png = f"{cfg['OUTPUT_BASENAME']}_plot.png"
    plot_series(train, test, final.fitted, test_fc if test_fc is not None else final.forecast, out_png)
    save_outputs(cfg["OUTPUT_BASENAME"], train, test, final.forecast if len(final.forecast)>0 else (test_fc if test_fc is not None else pd.Series(dtype=float)), final.params, final.metrics)

    info("Klaar.")

if __name__ == "__main__":
    main()

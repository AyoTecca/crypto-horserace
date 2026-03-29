"""
Statistical Baseline Module (Section 3.2) – ARIMA & GARCH(1,1).

Both models operate on the **univariate volatility series** from the merged
dataset so the comparison against the multimodal DL model is fair.
"""
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
from statsmodels.tsa.arima.model import ARIMA
from arch import arch_model

from config import LOOKBACK_WINDOW, TRAIN_RATIO

warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────
def _rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


# ──────────────────────────────────────────────────────────────
# ARIMA baseline
# ──────────────────────────────────────────────────────────────
def run_arima(vol_series: pd.Series, order=(5, 1, 0)):
    """
    Rolling one-step-ahead ARIMA forecast on the test portion.
    """
    n = len(vol_series)
    split = int(n * TRAIN_RATIO)
    train, test = vol_series.iloc[:split], vol_series.iloc[split:]

    history = list(train.values)
    predictions = []

    print(f"[ARIMA] Forecasting {len(test)} steps …")
    for t in range(len(test)):
        try:
            model = ARIMA(history, order=order)
            fitted = model.fit()
            yhat = fitted.forecast(steps=1)[0]
        except Exception:
            yhat = history[-1]  # fallback: persist last value
        predictions.append(yhat)
        history.append(test.iloc[t])

    predictions = np.array(predictions)
    rmse = _rmse(test.values, predictions)
    mae = mean_absolute_error(test.values, predictions)
    print(f"[ARIMA] RMSE={rmse:.6f}  MAE={mae:.6f}")
    return {
        "name": "ARIMA",
        "predictions": predictions,
        "actual": test.values,
        "dates": test.index,
        "rmse": rmse,
        "mae": mae,
    }


# ──────────────────────────────────────────────────────────────
# GARCH(1,1) baseline
# ──────────────────────────────────────────────────────────────
def run_garch(returns_series: pd.Series):
    """
    Rolling one-step-ahead GARCH(1,1) conditional volatility forecast.
    Input: log-return series (not the volatility itself).
    The model predicts conditional variance → we take sqrt for σ.
    """
    n = len(returns_series)
    split = int(n * TRAIN_RATIO)
    train = returns_series.iloc[:split]
    test = returns_series.iloc[split:]

    # Scale returns by 100 for numerical stability (arch convention)
    scaled = returns_series * 100

    predictions = []
    print(f"[GARCH] Forecasting {len(test)} steps …")
    for t in range(len(test)):
        train_window = scaled.iloc[: split + t]
        try:
            am = arch_model(train_window, vol="Garch", p=1, q=1,
                            mean="Constant", dist="Normal")
            res = am.fit(disp="off", show_warning=False)
            forecast = res.forecast(horizon=1)
            # conditional variance → std, then un-scale
            sigma = np.sqrt(forecast.variance.values[-1, 0]) / 100.0
        except Exception:
            sigma = train_window.iloc[-14:].std() / 100.0
        predictions.append(sigma)

    predictions = np.array(predictions)

    # Compare against realised rolling volatility on test period
    # (caller should pass vol_test separately for fair comparison)
    return {
        "name": "GARCH(1,1)",
        "predictions": predictions,
        "dates": test.index,
    }


# ──────────────────────────────────────────────────────────────
# GJR-GARCH(1,1,1) – asymmetric volatility (leverage) term
# ──────────────────────────────────────────────────────────────
def run_gjr_garch(returns_series: pd.Series):
    """
    Rolling one-step-ahead GJR-GARCH conditional volatility (arch: GARCH + o=1).
    """
    n = len(returns_series)
    split = int(n * TRAIN_RATIO)
    test = returns_series.iloc[split:]
    scaled = returns_series * 100
    predictions = []
    print(f"[GJR-GARCH] Forecasting {len(test)} steps …")
    for t in range(len(test)):
        train_window = scaled.iloc[: split + t]
        try:
            am = arch_model(
                train_window,
                vol="Garch",
                p=1,
                o=1,
                q=1,
                mean="Constant",
                dist="Normal",
            )
            res = am.fit(disp="off", show_warning=False)
            forecast = res.forecast(horizon=1)
            sigma = np.sqrt(forecast.variance.values[-1, 0]) / 100.0
        except Exception:
            sigma = train_window.iloc[-14:].std() / 100.0
        predictions.append(sigma)
    predictions = np.array(predictions)
    return {
        "name": "GJR-GARCH",
        "predictions": predictions,
        "dates": test.index,
    }


# ──────────────────────────────────────────────────────────────
# HAR-RV: OLS on daily / weekly / monthly volatility components
# ──────────────────────────────────────────────────────────────
def run_har_rv(merged_df: pd.DataFrame, forecast_horizon: int = 1):
    """
    Heterogeneous Autoregressive model of realized volatility.
    Features at target day T: RV_d = vol[T-1], RV_w = mean(vol[T-5:T]),
    RV_m = mean(vol[T-22:T]); target = vol[T]. Same window indexing as DL.
    """
    vol = merged_df["Volatility"].values.astype(float)
    n = len(vol)
    n_windows = n - LOOKBACK_WINDOW - forecast_horizon + 1
    if n_windows < 30:
        print("[HAR-RV] Not enough rows for HAR regression.")
        return None

    X_har = np.zeros((n_windows, 3))
    y_targets = np.zeros(n_windows)
    for k in range(n_windows):
        T = k + LOOKBACK_WINDOW + forecast_horizon - 1
        rv_d = vol[T - 1]
        rv_w = np.mean(vol[max(0, T - 5) : T])
        rv_m = np.mean(vol[max(0, T - 22) : T])
        X_har[k] = [rv_d, rv_w, rv_m]
        y_targets[k] = vol[T]

    split_idx = int(n_windows * TRAIN_RATIO)
    X_train, X_test = X_har[:split_idx], X_har[split_idx:]
    y_train, y_test = y_targets[:split_idx], y_targets[split_idx:]
    X_train_b = np.column_stack([np.ones(len(X_train)), X_train])
    X_test_b = np.column_stack([np.ones(len(X_test)), X_test])
    coef, _, rank, _ = np.linalg.lstsq(X_train_b, y_train, rcond=None)
    if rank < X_train_b.shape[1]:
        print("[HAR-RV] Degenerate design; skipping.")
        return None
    pred = X_test_b @ coef

    idx = merged_df.index
    test_dates = [idx[k + LOOKBACK_WINDOW + forecast_horizon - 1] for k in range(split_idx, n_windows)]

    rmse_v = _rmse(y_test, pred)
    mae_v = mean_absolute_error(y_test, pred)
    print(f"[HAR-RV] RMSE={rmse_v:.6f}  MAE={mae_v:.6f}")
    return {
        "name": "HAR-RV",
        "predictions": pred,
        "actual": y_test,
        "dates": pd.DatetimeIndex(test_dates),
        "rmse": rmse_v,
        "mae": mae_v,
    }


# ──────────────────────────────────────────────────────────────
# ARIMA forecasts for residual hybrid (aligned with pipeline windows)
# ──────────────────────────────────────────────────────────────
def get_arima_forecasts_for_residuals(vol_series: pd.Series, order=(5, 1, 0), min_history=20):
    """
    Rolling one-step-ahead ARIMA forecasts for the full series (except warmup).
    Used to compute residuals for the residual hybrid (ARIMA + DL-on-residuals).
    Returns (arima_pred, actual) arrays of length len(vol_series).
    preds[t] = forecast for vol at t, using data up to t-1.
    """
    vals = vol_series.values
    n = len(vals)
    preds = np.full(n, np.nan)
    preds[:min_history] = np.mean(vals[:min_history])  # warmup fallback

    for t in range(min_history, n):
        try:
            model = ARIMA(vals[:t], order=order)
            fitted = model.fit()
            preds[t] = fitted.forecast(steps=1)[0]
        except Exception:
            preds[t] = vals[t - 1]

    return preds, vals


# ──────────────────────────────────────────────────────────────
# Convenience runner
# ──────────────────────────────────────────────────────────────
def run_all_baselines(
    merged_df: pd.DataFrame,
    forecast_horizon: int = 1,
    include_har_gjr: bool = True,
):
    """
    Run ARIMA, GARCH(1,1), and optionally HAR-RV + GJR-GARCH on merged panel.
    """
    vol_series = merged_df["Volatility"]
    ret_series = merged_df["Log_Return"]

    arima_res = run_arima(vol_series)

    garch_res = run_garch(ret_series)
    split = int(len(vol_series) * TRAIN_RATIO)
    vol_test = vol_series.iloc[split:]
    garch_res["actual"] = vol_test.values
    garch_res["rmse"] = _rmse(vol_test.values, garch_res["predictions"])
    garch_res["mae"] = mean_absolute_error(vol_test.values, garch_res["predictions"])
    print(f"[GARCH] RMSE={garch_res['rmse']:.6f}  MAE={garch_res['mae']:.6f}")

    out = {"ARIMA": arima_res, "GARCH": garch_res}

    if include_har_gjr:
        har_res = run_har_rv(merged_df, forecast_horizon=forecast_horizon)
        if har_res is not None:
            out["HAR-RV"] = har_res

        gjr_res = run_gjr_garch(ret_series)
        gjr_res["actual"] = vol_test.values
        n_g = min(len(gjr_res["predictions"]), len(vol_test.values))
        gjr_res["rmse"] = _rmse(vol_test.values[:n_g], gjr_res["predictions"][:n_g])
        gjr_res["mae"] = mean_absolute_error(
            vol_test.values[:n_g], gjr_res["predictions"][:n_g]
        )
        print(f"[GJR-GARCH] RMSE={gjr_res['rmse']:.6f}  MAE={gjr_res['mae']:.6f}")
        out["GJR-GARCH"] = gjr_res

    return out

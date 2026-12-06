import json
import logging
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing

warnings.filterwarnings("ignore")
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = DATA_DIR / "forecast_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MONTHLY_PATH = DATA_DIR / "monthly_sales.csv"

FORECAST_HORIZON = 10
VALIDATION_HORIZON = 3
NUMBER_OF_FOLDS = 3
MODELS = ["Naive", "SES", "Holt", "Prophet"]
METRICS = ["revenue", "quantity"]


def load_data() -> pd.DataFrame:
    """Load monthly aggregated sales data."""
    if not MONTHLY_PATH.exists():
        raise FileNotFoundError(f"{MONTHLY_PATH} not found. Run `python -m src.aggregation` first.")

    monthly = pd.read_csv(MONTHLY_PATH)
    monthly["month"] = pd.to_datetime(monthly["month"])
    return monthly


def fit_and_predict(train_series: pd.Series, horizon: int, model_name: str) -> np.ndarray:
    """Fit model on training series and return non-negative point predictions."""
    train_vals = train_series.to_numpy(dtype=float)

    if model_name == "Naive":
        return np.repeat(float(train_vals[-1]), horizon)

    elif model_name == "SES":
        fitted = SimpleExpSmoothing(
            train_series,
            initialization_method="estimated",
        ).fit(optimized=True)
        preds = np.asarray(fitted.forecast(horizon), dtype=float)
        return np.maximum(preds, 0.0)

    elif model_name == "Holt":
        fitted = ExponentialSmoothing(
            train_series,
            trend="add",
            damped_trend=True,
            seasonal=None,
            initialization_method="estimated",
        ).fit(optimized=True)
        preds = np.asarray(fitted.forecast(horizon), dtype=float)
        return np.maximum(preds, 0.0)

    elif model_name == "Prophet":
        pdf = pd.DataFrame({"ds": train_series.index, "y": train_vals})
        m = Prophet(
            yearly_seasonality=2 if len(train_series) >= 24 else False,
            weekly_seasonality=False,
            daily_seasonality=False,
            changepoint_prior_scale=0.05,
        )
        m.fit(pdf)
        future = m.make_future_dataframe(periods=horizon, freq="MS")
        fcst = m.predict(future)
        preds = fcst["yhat"].iloc[-horizon:].to_numpy(dtype=float)
        return np.maximum(preds, 0.0)

    else:
        raise ValueError(f"Unsupported model: {model_name}")


def fit_and_predict_with_intervals(series: pd.Series, horizon: int, model_name: str):
    """Fit model on full series and return point predictions + 80% prediction intervals."""
    train_vals = series.to_numpy(dtype=float)

    if model_name == "Prophet":
        pdf = pd.DataFrame({"ds": series.index, "y": train_vals})
        m = Prophet(
            yearly_seasonality=2 if len(series) >= 24 else False,
            weekly_seasonality=False,
            daily_seasonality=False,
            changepoint_prior_scale=0.05,
            interval_width=0.80,
        )
        m.fit(pdf)
        future = m.make_future_dataframe(periods=horizon, freq="MS")
        fcst = m.predict(future).iloc[-horizon:]

        preds = np.maximum(fcst["yhat"].to_numpy(dtype=float), 0.0)
        lower = np.maximum(fcst["yhat_lower"].to_numpy(dtype=float), 0.0)
        upper = np.maximum(fcst["yhat_upper"].to_numpy(dtype=float), preds)
        return preds, lower, upper

    elif model_name == "Holt":
        fitted = ExponentialSmoothing(
            series,
            trend="add",
            damped_trend=True,
            seasonal=None,
            initialization_method="estimated",
        ).fit(optimized=True)
        preds = np.maximum(np.asarray(fitted.forecast(horizon), dtype=float), 0.0)
        residuals = train_vals - fitted.fittedvalues.to_numpy()
        sigma = np.std(residuals, ddof=2) if len(residuals) > 2 else np.std(residuals)

    elif model_name == "SES":
        fitted = SimpleExpSmoothing(
            series,
            initialization_method="estimated",
        ).fit(optimized=True)
        preds = np.maximum(np.asarray(fitted.forecast(horizon), dtype=float), 0.0)
        residuals = train_vals - fitted.fittedvalues.to_numpy()
        sigma = np.std(residuals, ddof=1) if len(residuals) > 1 else np.std(residuals)

    elif model_name == "Naive":
        last_val = float(train_vals[-1])
        preds = np.repeat(last_val, horizon)
        diffs = np.diff(train_vals)
        sigma = np.std(diffs) if len(diffs) > 0 else (0.1 * last_val)

    else:
        raise ValueError(f"Unsupported model: {model_name}")

    h_factors = np.sqrt(np.arange(1, horizon + 1))
    z = 1.28  # 80% prediction interval
    lower = np.maximum(preds - z * sigma * h_factors, 0.0)
    upper = np.maximum(preds + z * sigma * h_factors, preds)
    return preds, lower, upper


def backtest_series(series: pd.Series, branch: str, item_id: str, metric: str):
    """Run 3-fold rolling-origin backtesting across all candidate models."""
    n = len(series)
    init_train_size = 24 if n >= (24 + NUMBER_OF_FOLDS * VALIDATION_HORIZON) else max(12, n - NUMBER_OF_FOLDS * VALIDATION_HORIZON)
    origins = [init_train_size + i * VALIDATION_HORIZON for i in range(NUMBER_OF_FOLDS)]
    origins = [o for o in origins if o + VALIDATION_HORIZON <= n]

    comparison_rows = []
    prediction_rows = []

    for model_name in MODELS:
        actuals_all = []
        preds_all = []

        for fold_idx, origin in enumerate(origins, start=1):
            train = series.iloc[:origin]
            test = series.iloc[origin:origin + VALIDATION_HORIZON]

            preds = fit_and_predict(train, VALIDATION_HORIZON, model_name)
            actuals = test.to_numpy(dtype=float)

            actuals_all.extend(actuals)
            preds_all.extend(preds)

            for dt, act, prd in zip(test.index, actuals, preds):
                prediction_rows.append({
                    "branch": branch,
                    "item_id": item_id,
                    "metric": metric,
                    "model": model_name,
                    "fold": fold_idx,
                    "forecast_month": dt.strftime("%Y-%m"),
                    "actual": float(act),
                    "predicted": float(prd),
                    "absolute_error": float(abs(act - prd)),
                })

        actual_arr = np.asarray(actuals_all)
        pred_arr = np.asarray(preds_all)

        mae = mean_absolute_error(actual_arr, pred_arr)
        rmse = np.sqrt(mean_squared_error(actual_arr, pred_arr))
        sum_act = np.sum(np.abs(actual_arr))
        wape = (np.sum(np.abs(actual_arr - pred_arr)) / sum_act * 100.0) if sum_act > 0 else np.nan

        comparison_rows.append({
            "branch": branch,
            "item_id": item_id,
            "metric": metric,
            "model": model_name,
            "fold_count": len(origins),
            "mae": round(float(mae), 3),
            "rmse": round(float(rmse), 3),
            "wape": round(float(wape), 2),
        })

    return comparison_rows, prediction_rows


def main():
    print("=" * 60)
    print("FMCG MULTI-BRANCH DEMAND FORECASTING ENGINE")
    print("Comparing: Naive, SES, Holt (Damped), and Prophet")
    print("=" * 60)

    monthly = load_data()

    all_comparisons = []
    all_predictions = []
    selected_models = []
    forecast_rows = []
    forecast_json_catalog = {}

    unique_groups = monthly[["branch", "item_id"]].drop_duplicates().sort_values(["branch", "item_id"])

    for _, grp_row in unique_groups.iterrows():
        branch = grp_row["branch"]
        item_id = grp_row["item_id"]

        subset = (
            monthly[(monthly["branch"] == branch) & (monthly["item_id"] == item_id)]
            .sort_values("month")
            .set_index("month")
        )
        subset.index = pd.DatetimeIndex(subset.index, freq="MS")

        for metric in METRICS:
            series = subset[metric].astype(float)
            print(f"\nEvaluating: Branch={branch} | Item={item_id} | Metric={metric} ({len(series)} months)")

            comparisons, predictions = backtest_series(series, branch, item_id, metric)
            all_comparisons.extend(comparisons)
            all_predictions.extend(predictions)

            comp_df = pd.DataFrame(comparisons).sort_values(["wape", "mae", "rmse"])
            best = comp_df.iloc[0]
            chosen_model = best["model"]

            selected_models.append({
                "branch": branch,
                "item_id": item_id,
                "metric": metric,
                "selected_model": chosen_model,
                "wape": best["wape"],
                "mae": best["mae"],
                "rmse": best["rmse"],
                "training_months": len(series),
            })

            print(f" -> Best Model: {chosen_model} (WAPE: {best['wape']}%, MAE: {best['mae']})")

            preds, lower, upper = fit_and_predict_with_intervals(series, FORECAST_HORIZON, chosen_model)

            future_dates = pd.date_range(
                start=series.index.max() + pd.offsets.MonthBegin(1),
                periods=FORECAST_HORIZON,
                freq="MS",
            )

            series_forecast_list = []
            for dt, val, lo, hi in zip(future_dates, preds, lower, upper):
                period_str = dt.strftime("%Y-%m")
                if metric == "quantity":
                    f_val = int(round(float(val)))
                    f_lo = max(0, int(round(float(lo))))
                    f_hi = max(f_val, int(round(float(hi))))
                else:
                    f_val = round(float(val), 2)
                    f_lo = round(float(lo), 2)
                    f_hi = round(float(hi), 2)

                forecast_rows.append({
                    "branch": branch,
                    "item_id": item_id,
                    "metric": metric,
                    "model": chosen_model,
                    "period": period_str,
                    "value": f_val,
                    "lower": f_lo,
                    "upper": f_hi,
                })
                series_forecast_list.append({
                    "period": period_str,
                    "value": f_val,
                    "lower": f_lo,
                    "upper": f_hi,
                })

            key = f"{branch}|{item_id}|{metric}"
            forecast_json_catalog[key] = {
                "branch": branch,
                "item_id": item_id,
                "metric": metric,
                "model": chosen_model,
                "wape": float(best["wape"]),
                "forecast": series_forecast_list,
            }

    comp_df_all = pd.DataFrame(all_comparisons)
    comp_df_all.to_csv(OUTPUT_DIR / "forecast_model_comparison.csv", index=False)

    pd.DataFrame(all_predictions).to_csv(OUTPUT_DIR / "forecast_backtest_predictions.csv", index=False)

    sel_df = pd.DataFrame(selected_models)
    sel_df.to_csv(OUTPUT_DIR / "forecast_selected_models.csv", index=False)

    fcst_df = pd.DataFrame(forecast_rows)
    fcst_df.to_csv(OUTPUT_DIR / "forecast_10_months.csv", index=False)

    with open(OUTPUT_DIR / "forecast_10_months.json", "w", encoding="utf-8") as f:
        json.dump(forecast_json_catalog, f, indent=2)

    print("\n" + "=" * 60)
    print("MODEL SELECTION & FORECASTING COMPLETED")
    print("=" * 60)
    print(f"Total series forecasted: {len(sel_df)} / {len(unique_groups) * len(METRICS)}")
    print(f"Forecast horizon: {FORECAST_HORIZON} months (2025-01 to 2025-10)")
    print("\nModel Selection Breakdown:")
    print(sel_df["selected_model"].value_counts().to_string())

    print("\nOverall Performance Summary across Models:")
    summary = comp_df_all.groupby("model")[["mae", "rmse", "wape"]].mean().reset_index().sort_values("wape")
    print(summary.to_string(index=False))
    print("\nArtifacts saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

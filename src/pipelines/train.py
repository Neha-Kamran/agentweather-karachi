import json
import os
import warnings
import joblib
import numpy as np
import pandas as pd
import shap
import hopsworks
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

from src.config import (
    CITY_NAME,
    HOPSWORKS_API_KEY,
    HOPSWORKS_PROJECT,
    FG_FEATURES_NAME,
    TARGET_METRICS,
)

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
tf.random.set_seed(42)
np.random.seed(42)

FEATURE_GROUP_VERSION = 1
FORECAST_HORIZON_HOURS = 24


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
    }


def load_training_dataframe(csv_fallback: str = "data/karachi_backfill_features.csv") -> pd.DataFrame:
    """Loads features from Hopsworks Feature Store with local CSV fallback."""
    if HOPSWORKS_API_KEY:
        try:
            project = hopsworks.login(
                project=HOPSWORKS_PROJECT,
                api_key_value=HOPSWORKS_API_KEY,
            )
            fs = project.get_feature_store()
            fg = fs.get_feature_group(name=FG_FEATURES_NAME, version=FEATURE_GROUP_VERSION)
            df = fg.read()
            print(f"Loaded {len(df)} records from Hopsworks Feature Store ({FG_FEATURES_NAME} v{FEATURE_GROUP_VERSION}).")
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            return df.sort_values("timestamp").reset_index(drop=True)
        except Exception as e:
            print(f"Hopsworks read fallback triggered ({e}); using local CSV.")

    df = pd.read_csv(csv_fallback)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    print(f"Loaded {len(df)} records from {csv_fallback}.")
    return df.sort_values("timestamp").reset_index(drop=True)


def prepare_supervised_data(df: pd.DataFrame, target_col: str, horizon: int = 24):
    """Shifts target by -horizon hours so features at time t predict target at t + 24h."""
    work_df = df.copy()
    work_df["target_future"] = work_df[target_col].shift(-horizon)
    work_df = work_df.dropna(subset=["target_future"]).reset_index(drop=True)

    exclude_cols = {"timestamp", "target_future", "city"}
    feature_cols = [
        c for c in work_df.columns
        if c not in exclude_cols and pd.api.types.is_numeric_dtype(work_df[c])
    ]

    X = work_df[feature_cols].fillna(0.0)
    y = work_df["target_future"].values
    naive_pred = work_df[target_col].values  # y_t predicting y_{t+24}

    split_idx = int(len(work_df) * 0.8)
    return (
        X.iloc[:split_idx],
        X.iloc[split_idx:],
        y[:split_idx],
        y[split_idx:],
        naive_pred[split_idx:],
        feature_cols,
    )


def train_sarimax(y_train: np.ndarray, y_val: np.ndarray, horizon: int = 24) -> tuple:
    """Fits SARIMAX with 24h diurnal seasonality and generates rolling 24h-ahead forecasts."""
    train_tail = y_train[-1440:]
    model = SARIMAX(
        train_tail,
        order=(1, 0, 1),
        seasonal_order=(1, 0, 1, 24),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False)

    full_series = np.concatenate([train_tail, y_val])
    applied = fitted.apply(full_series)
    preds = []
    start = len(train_tail)
    for i in range(len(y_val)):
        idx = start + i - horizon
        if idx >= 0:
            preds.append(applied.fittedvalues[idx])
        else:
            preds.append(train_tail[-horizon + i])

    # Strip bulky state-space training arrays so saved model.pkl is ~20 KB instead of 188 MB
    fitted.remove_data()
    return fitted, np.array(preds)


def train_random_forest(X_train: pd.DataFrame, y_train: np.ndarray, X_val: pd.DataFrame) -> tuple:
    rf = RandomForestRegressor(
        n_estimators=150,
        max_depth=14,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    preds = rf.predict(X_val)
    return rf, preds


def create_sequences(X_scaled: np.ndarray, y: np.ndarray, seq_len: int = 24):
    Xs, ys = [], []
    for i in range(seq_len, len(X_scaled)):
        Xs.append(X_scaled[i - seq_len : i])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)


def train_lstm(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    seq_len: int = 24,
) -> tuple:
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_train)
    X_va_scaled = scaler.transform(X_val)

    X_va_padded = np.vstack([X_tr_scaled[-seq_len:], X_va_scaled])
    y_va_padded = np.concatenate([y_train[-seq_len:], y_val])

    X_seq_tr, y_seq_tr = create_sequences(X_tr_scaled, y_train, seq_len)
    X_seq_va, y_seq_va = create_sequences(X_va_padded, y_va_padded, seq_len)

    model = Sequential([
        Input(shape=(seq_len, X_train.shape[1])),
        LSTM(48, return_sequences=False),
        Dropout(0.2),
        Dense(24, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    early_stop = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

    model.fit(
        X_seq_tr,
        y_seq_tr,
        validation_data=(X_seq_va, y_seq_va),
        epochs=15,
        batch_size=64,
        callbacks=[early_stop],
        verbose=0,
    )
    preds = model.predict(X_seq_va, verbose=0).flatten()
    return (model, scaler), preds


def compute_shap_importance(rf_model, X_val: pd.DataFrame, feature_cols: list, metric: str, shap_dir: str) -> list:
    """Computes TreeSHAP mean absolute impact on validation sample and saves artifact."""
    sample = X_val.iloc[-200:]
    explainer = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(sample)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    shap_df = (
        pd.DataFrame({"feature": feature_cols, "mean_abs_shap": np.round(mean_abs_shap, 5)})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    shap_df.to_csv(os.path.join(shap_dir, f"{metric}_shap_importance.csv"), index=False)
    return shap_df.head(10).to_dict(orient="records")


def register_champion_in_hopsworks(mr, metric: str, model_dir: str, metrics_dict: dict):
    """Registers champion model in Hopsworks only if it beats the current registered RMSE."""
    model_name = f"karachi_{metric}_forecaster"
    try:
        existing_models = mr.get_models(name=model_name)
        if existing_models:
            best_existing = min(
                existing_models,
                key=lambda m: m.training_metrics.get("rmse", float("inf")),
            )
            old_rmse = best_existing.training_metrics.get("rmse", float("inf"))
            if metrics_dict["rmse"] >= old_rmse:
                print(
                    f"   -> Skipped registry promotion for {model_name}: "
                    f"new RMSE ({metrics_dict['rmse']}) did not beat registered RMSE ({old_rmse})."
                )
                return
    except Exception:
        pass

    try:
        hw_model = mr.python.create_model(
            name=model_name,
            metrics={
                "rmse": metrics_dict["rmse"],
                "mae": metrics_dict["mae"],
                "r2": metrics_dict["r2"],
            },
            description=f"Champion 24h {metric} forecaster ({metrics_dict['winner_family']}) for {CITY_NAME}",
        )
        hw_model.save(model_dir, keep_original_files=True)
        print(f"   -> Promoted {model_name} ({metrics_dict['winner_family']}) to Hopsworks Model Registry!")
    except Exception as e:
        print(f"   -> Warning: Hopsworks upload failed for {model_name} ({e}); local artifacts preserved.")


def run_training_pipeline():
    models_root = "artifacts/models"
    shap_root = "artifacts/shap"
    os.makedirs(models_root, exist_ok=True)
    os.makedirs(shap_root, exist_ok=True)

    df = load_training_dataframe()

    mr = None
    if HOPSWORKS_API_KEY:
        try:
            project = hopsworks.login(
                project=HOPSWORKS_PROJECT,
                api_key_value=HOPSWORKS_API_KEY,
            )
            mr = project.get_model_registry()
        except Exception as e:
            print(f"Hopsworks Model Registry connection skipped: {e}")

    benchmark_rows = []
    champions_summary = {}

    for metric in TARGET_METRICS:
        print(f"\n==================== Training & Evaluating: {metric} ====================")
        X_train, X_val, y_train, y_val, naive_pred, feature_cols = prepare_supervised_data(
            df, metric, FORECAST_HORIZON_HOURS
        )

        non_negative = metric in {"aqi", "precipitation_mm", "humidity_pct", "uv_index", "wind_speed_kmh"}

        # 1. Naive 24h Baseline
        naive_scores = evaluate_predictions(y_val, naive_pred)

        # 2. Statistical: SARIMAX
        sarimax_model, sarimax_pred = train_sarimax(y_train, y_val, FORECAST_HORIZON_HOURS)
        if non_negative:
            sarimax_pred = np.clip(sarimax_pred, 0, None)
        sarimax_scores = evaluate_predictions(y_val, sarimax_pred)

        # 3. Classical ML: Random Forest
        rf_model, rf_pred = train_random_forest(X_train, y_train, X_val)
        if non_negative:
            rf_pred = np.clip(rf_pred, 0, None)
        rf_scores = evaluate_predictions(y_val, rf_pred)

        # 4. Deep Learning: LSTM
        (lstm_model, lstm_scaler), lstm_pred = train_lstm(X_train, y_train, X_val, y_val)
        if non_negative:
            lstm_pred = np.clip(lstm_pred, 0, None)
        lstm_scores = evaluate_predictions(y_val, lstm_pred)

        candidates = {
            "Naive_24h": naive_scores,
            "SARIMAX": sarimax_scores,
            "RandomForest": rf_scores,
            "LSTM": lstm_scores,
        }

        for family, sc in candidates.items():
            print(f"   {family:<14} | RMSE: {sc['rmse']:<8} | MAE: {sc['mae']:<8} | R2: {sc['r2']}")
            benchmark_rows.append({"metric": metric, "model_family": family, **sc})

        trained_only = {k: v for k, v in candidates.items() if k != "Naive_24h"}
        winner_family = min(trained_only, key=lambda k: trained_only[k]["rmse"])
        winner_scores = trained_only[winner_family]
        beats_naive = winner_scores["rmse"] < naive_scores["rmse"]

        metric_dir = os.path.join(models_root, metric)
        os.makedirs(metric_dir, exist_ok=True)
        joblib.dump(feature_cols, os.path.join(metric_dir, "feature_cols.pkl"))

        if winner_family == "RandomForest":
            joblib.dump(rf_model, os.path.join(metric_dir, "model.pkl"))
        elif winner_family == "SARIMAX":
            joblib.dump(sarimax_model, os.path.join(metric_dir, "model.pkl"))
        elif winner_family == "LSTM":
            lstm_model.save(os.path.join(metric_dir, "lstm_model.keras"))
            joblib.dump(lstm_scaler, os.path.join(metric_dir, "scaler.pkl"))

        top_shap = compute_shap_importance(rf_model, X_val, feature_cols, metric, shap_root)

        champ_meta = {
            "metric": metric,
            "winner_family": winner_family,
            "beats_naive_baseline": beats_naive,
            "naive_rmse": naive_scores["rmse"],
            **winner_scores,
            "top_shap_features": top_shap,
        }
        with open(os.path.join(metric_dir, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(champ_meta, f, indent=2)

        champions_summary[metric] = champ_meta
        print(
            f"   => CHAMPION for {metric}: {winner_family} "
            f"(RMSE={winner_scores['rmse']} vs Naive={naive_scores['rmse']})"
        )

        if mr is not None:
            register_champion_in_hopsworks(mr, metric, metric_dir, champ_meta)

    benchmark_df = pd.DataFrame(benchmark_rows)
    benchmark_df.to_csv(os.path.join(models_root, "model_benchmark_comparison.csv"), index=False)
    with open(os.path.join(models_root, "champions_summary.json"), "w", encoding="utf-8") as f:
        json.dump(champions_summary, f, indent=2)

    print("\n=== Training, SHAP Explainability & Model Registry Promotion Complete! ===")


if __name__ == "__main__":
    run_training_pipeline()
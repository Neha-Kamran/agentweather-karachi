import numpy as np
import pandas as pd


def fuse_and_align_sources(weather_df: pd.DataFrame, air_df: pd.DataFrame) -> pd.DataFrame:
    """
    Fuses weather and air-quality hourly observations on exact UTC/local hourly timestamps.
    """
    w = weather_df.copy()
    a = air_df.copy()

    w["timestamp"] = pd.to_datetime(w["timestamp"]).dt.floor("h")
    a["timestamp"] = pd.to_datetime(a["timestamp"]).dt.floor("h")

    w = w.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    a = a.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")

    # Outer merge on hourly grid so no timestamps from either API are dropped
    merged = pd.merge(w, a, on="timestamp", how="outer").sort_values("timestamp").reset_index(drop=True)

    # Reindex to a strict continuous hourly grid
    full_range = pd.date_range(
        start=merged["timestamp"].min(),
        end=merged["timestamp"].max(),
        freq="h",
    )
    merged = merged.set_index("timestamp").reindex(full_range).rename_axis("timestamp").reset_index()
    return merged


def impute_missing_values(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Documented Imputation Strategy:
    1. Short sensor/API gaps (<= 6 hours): Linear time-based interpolation.
    2. Longer outages (> 6 hours): Diurnal (same-hour-of-day) median fallback, then forward/backward fill.
    3. Precipitation defaults to 0.0 mm if still missing after interpolation.
    Returns cleaned DataFrame and a summary dict of imputed counts for logging/EDA.
    """
    out = df.copy()
    numeric_cols = [c for c in out.columns if c != "timestamp"]
    missing_before = out[numeric_cols].isna().sum().to_dict()

    out = out.set_index("timestamp")

    # Step 1: Linear interpolation for short gaps up to 6 consecutive hours
    out[numeric_cols] = out[numeric_cols].interpolate(method="time", limit=6, limit_direction="both")

    # Step 2: Same-hour diurnal median for any remaining longer gaps
    hour_index = out.index.hour
    for col in numeric_cols:
        if out[col].isna().any():
            hourly_medians = out.groupby(hour_index)[col].transform("median")
            out[col] = out[col].fillna(hourly_medians)

    # Step 3: Edge backfill/ffill and physical zero default for precipitation/UV
    if "precipitation_mm" in out.columns:
        out["precipitation_mm"] = out["precipitation_mm"].fillna(0.0)
    if "uv_index" in out.columns:
        out["uv_index"] = out["uv_index"].fillna(0.0)

    out[numeric_cols] = out[numeric_cols].ffill().bfill()
    out = out.reset_index()

    missing_after = out[numeric_cols].isna().sum().to_dict()
    report = {
        "missing_before": {k: int(v) for k, v in missing_before.items() if v > 0},
        "missing_after": {k: int(v) for k, v in missing_after.items() if v > 0},
    }
    return out, report


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generates cyclical time features, rolling window statistics, and rate-of-change features.
    """
    feat = df.copy().sort_values("timestamp").reset_index(drop=True)
    ts = pd.to_datetime(feat["timestamp"])

    # Time-based & cyclical features
    feat["hour"] = ts.dt.hour.astype("int32")
    feat["day_of_week"] = ts.dt.dayofweek.astype("int32")
    feat["day_of_year"] = ts.dt.dayofyear.astype("int32")
    feat["month"] = ts.dt.month.astype("int32")

    feat["hour_sin"] = np.sin(2 * np.pi * feat["hour"] / 24.0)
    feat["hour_cos"] = np.cos(2 * np.pi * feat["hour"] / 24.0)
    feat["month_sin"] = np.sin(2 * np.pi * feat["month"] / 12.0)
    feat["month_cos"] = np.cos(2 * np.pi * feat["month"] / 12.0)

    # Cyclical wind direction encoding (if present)
    if "wind_direction_deg" in feat.columns:
        rad = np.deg2rad(feat["wind_direction_deg"])
        feat["wind_dir_sin"] = np.sin(rad)
        feat["wind_dir_cos"] = np.cos(rad)

    core_vars = [
        "aqi",
        "temperature_c",
        "precipitation_mm",
        "humidity_pct",
        "uv_index",
        "wind_speed_kmh",
    ]

    for col in core_vars:
        # Rate-of-change features (1h, 3h, 24h delta)
        feat[f"{col}_diff_1h"] = feat[col].diff(1).fillna(0.0)
        feat[f"{col}_diff_3h"] = feat[col].diff(3).fillna(0.0)
        feat[f"{col}_diff_24h"] = feat[col].diff(24).fillna(0.0)

        # Rolling window statistics (6h and 24h)
        feat[f"{col}_roll_mean_6h"] = feat[col].rolling(window=6, min_periods=1).mean()
        feat[f"{col}_roll_std_6h"] = feat[col].rolling(window=6, min_periods=1).std().fillna(0.0)
        feat[f"{col}_roll_mean_24h"] = feat[col].rolling(window=24, min_periods=1).mean()
        feat[f"{col}_roll_std_24h"] = feat[col].rolling(window=24, min_periods=1).std().fillna(0.0)

        # 24h-ago lag feature (also serves directly as our Naive Baseline)
        feat[f"{col}_lag_24h"] = feat[col].shift(24).bfill()

    # Cross-metric interaction features
    feat["temp_humidity_index"] = feat["temperature_c"] * (feat["humidity_pct"] / 100.0)
    if "pm2_5" in feat.columns and "pm10" in feat.columns:
        feat["pm_ratio"] = feat["pm2_5"] / (feat["pm10"] + 1.0)

    # Unix epoch timestamp (int64) for clean Hopsworks primary/event time indexing
    feat["event_timestamp"] = (ts.astype("int64") // 10**6).astype("int64")
    feat["timestamp_str"] = ts.dt.strftime("%Y-%m-%d %H:%M:%S")

    return feat
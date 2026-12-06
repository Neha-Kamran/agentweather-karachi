import time
from datetime import datetime, timedelta, timezone
import pandas as pd
import requests
import hopsworks

from src.config import (
    CITY_NAME,
    LATITUDE,
    LONGITUDE,
    TIMEZONE,
    HOPSWORKS_API_KEY,
    HOPSWORKS_PROJECT,
    FG_FEATURES_NAME,
)
from src.features.engineering import (
    fuse_and_align_sources,
    impute_missing_values,
    build_features,
)


def fetch_historical_weather(start_date: str, end_date: str) -> pd.DataFrame:
    """Fetches 1 year of hourly historical weather observations from Open-Meteo Archive API."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "precipitation",
            "wind_speed_10m",
            "wind_direction_10m",
        ],
        "timezone": TIMEZONE,
    }
    resp = requests.get(url, params=params, timeout=60)
    resp.raise_for_status()
    hourly = resp.json()["hourly"]

    return pd.DataFrame({
        "timestamp": hourly["time"],
        "temperature_c": hourly["temperature_2m"],
        "humidity_pct": hourly["relative_humidity_2m"],
        "precipitation_mm": hourly["precipitation"],
        "wind_speed_kmh": hourly["wind_speed_10m"],
        "wind_direction_deg": hourly["wind_direction_10m"],
    })


def fetch_historical_air_quality(start_date: str, end_date: str) -> pd.DataFrame:
    """Fetches 1 year of hourly historical AQI, UV Index, and pollutant data from Open-Meteo Air Quality API."""
    url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": [
            "us_aqi",
            "uv_index",
            "pm2_5",
            "pm10",
            "ozone",
            "nitrogen_dioxide",
        ],
        "timezone": TIMEZONE,
    }
    resp = requests.get(url, params=params, timeout=60)
    resp.raise_for_status()
    hourly = resp.json()["hourly"]

    return pd.DataFrame({
        "timestamp": hourly["time"],
        "aqi": hourly["us_aqi"],
        "uv_index": hourly["uv_index"],
        "pm2_5": hourly["pm2_5"],
        "pm10": hourly["pm10"],
        "ozone": hourly["ozone"],
        "nitrogen_dioxide": hourly["nitrogen_dioxide"],
    })


def run_backfill(days: int = 365):
    print(f"=== Starting {days}-Day Historical Backfill for {CITY_NAME} ===")

    # End 2 days ago for Archive API stability; ingest.py fills the most recent 48h up to now
    end_dt = datetime.now(timezone.utc).date() - timedelta(days=2)
    start_dt = end_dt - timedelta(days=days)
    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")

    print(f"1. Fetching weather archive ({start_str} to {end_str})...")
    weather_df = fetch_historical_weather(start_str, end_str)
    print(f"   Retrieved {len(weather_df)} hourly weather rows.")

    time.sleep(1)

    print(f"2. Fetching air quality & UV archive ({start_str} to {end_str})...")
    air_df = fetch_historical_air_quality(start_str, end_str)
    print(f"   Retrieved {len(air_df)} hourly air quality rows.")

    print("3. Fusing and time-aligning sources...")
    fused_df = fuse_and_align_sources(weather_df, air_df)

    print("4. Imputing missing values...")
    clean_df, impute_report = impute_missing_values(fused_df)
    print(f"   Imputation summary: {impute_report}")

    print("5. Engineering time, rolling, and rate-of-change features...")
    features_df = build_features(clean_df)
    features_df["city"] = CITY_NAME

    # Save a local backup CSV inside data/ for fast offline EDA & notebooks
    import os
    os.makedirs("data", exist_ok=True)
    features_df.to_csv("data/karachi_backfill_features.csv", index=False)
    print(f"   Saved local snapshot: data/karachi_backfill_features.csv ({features_df.shape})")

    print("6. Connecting to Hopsworks Feature Store...")
    project = hopsworks.login(api_key_value=HOPSWORKS_API_KEY, project=HOPSWORKS_PROJECT)
    fs = project.get_feature_store()

    fg = fs.get_or_create_feature_group(
        name=FG_FEATURES_NAME,
        version=1,
        primary_key=["city", "event_timestamp"],
        event_time="event_timestamp",
        time_travel_format="HUDI",
        description="Hourly fused weather, AQI, and engineered features for Karachi (24h forecasting).",
    )

    print(f"7. Inserting {len(features_df)} records into Hopsworks Feature Group '{FG_FEATURES_NAME}'...")
    fg.insert(features_df, write_options={"wait_for_job": True})
    print("=== Backfill Complete! ===")


if __name__ == "__main__":
    run_backfill(days=365)
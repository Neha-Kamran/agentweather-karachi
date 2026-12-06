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


def fetch_recent_weather(past_days: int = 3) -> pd.DataFrame:
    """Fetches recent hourly weather observations up to the current hour."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "past_days": past_days,
        "forecast_days": 1,
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "precipitation",
            "wind_speed_10m",
            "wind_direction_10m",
        ],
        "timezone": TIMEZONE,
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    hourly = resp.json()["hourly"]

    df = pd.DataFrame({
        "timestamp": pd.to_datetime(hourly["time"]),
        "temperature_c": hourly["temperature_2m"],
        "humidity_pct": hourly["relative_humidity_2m"],
        "precipitation_mm": hourly["precipitation"],
        "wind_speed_kmh": hourly["wind_speed_10m"],
        "wind_direction_deg": hourly["wind_direction_10m"],
    })

    # Keep only observed hours up to the current local hour in Karachi
    now_karachi = pd.Timestamp.now(tz=TIMEZONE).tz_localize(None).floor("h")
    return df[df["timestamp"] <= now_karachi].reset_index(drop=True)


def fetch_recent_air_quality(past_days: int = 3) -> pd.DataFrame:
    """Fetches recent hourly AQI, UV Index, and pollutant observations up to the current hour."""
    url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "past_days": past_days,
        "forecast_days": 1,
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
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    hourly = resp.json()["hourly"]

    df = pd.DataFrame({
        "timestamp": pd.to_datetime(hourly["time"]),
        "aqi": hourly["us_aqi"],
        "uv_index": hourly["uv_index"],
        "pm2_5": hourly["pm2_5"],
        "pm10": hourly["pm10"],
        "ozone": hourly["ozone"],
        "nitrogen_dioxide": hourly["nitrogen_dioxide"],
    })

    now_karachi = pd.Timestamp.now(tz=TIMEZONE).tz_localize(None).floor("h")
    return df[df["timestamp"] <= now_karachi].reset_index(drop=True)


def run_hourly_ingestion(past_days: int = 3):
    print(f"=== Running Hourly Ingestion for {CITY_NAME} ===")
    weather_df = fetch_recent_weather(past_days=past_days)
    air_df = fetch_recent_air_quality(past_days=past_days)

    fused_df = fuse_and_align_sources(weather_df, air_df)
    clean_df, impute_report = impute_missing_values(fused_df)
    features_df = build_features(clean_df)
    features_df["city"] = CITY_NAME

    # Drop the first 24 rows of the 3-day window so rolling 24h features have full context
    if len(features_df) > 24:
        features_df = features_df.iloc[24:].reset_index(drop=True)

    print(f"Prepared {len(features_df)} clean hourly feature rows up to {features_df['timestamp_str'].iloc[-1]}.")
    if impute_report["missing_before"]:
        print(f"Imputation applied: {impute_report}")

    project = hopsworks.login(api_key_value=HOPSWORKS_API_KEY, project=HOPSWORKS_PROJECT)
    fs = project.get_feature_store()
    fg = fs.get_feature_group(name=FG_FEATURES_NAME, version=1)

    fg.insert(features_df, write_options={"wait_for_job": True})
    print("=== Hourly Feature Ingestion Complete! ===")
    return features_df


if __name__ == "__main__":
    run_hourly_ingestion(past_days=3)
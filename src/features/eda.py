import json
import os
import pandas as pd
import numpy as np

from src.config import TARGET_METRICS, CITY_NAME


def run_eda(input_csv: str = "data/karachi_backfill_features.csv", output_dir: str = "artifacts/eda") -> dict:
    """
    Performs thorough Exploratory Data Analysis (EDA) across all six target metrics
    for Karachi and saves structured artifacts for the Streamlit dashboard and technical report.
    """
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(input_csv)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    print(f"=== Running Thorough EDA for {CITY_NAME} ({len(df)} hourly records) ===")
    print(f"Date Range: {df['timestamp'].min()} -> {df['timestamp'].max()}\n")

    # 1. Descriptive Statistics & Distribution Summary per Metric
    stats_rows = []
    for metric in TARGET_METRICS:
        s = df[metric].dropna()
        q25, q50, q75 = np.percentile(s, [25, 50, 75])
        stats_rows.append({
            "metric": metric,
            "count": int(s.count()),
            "missing_count": int(df[metric].isna().sum()),
            "mean": round(float(s.mean()), 3),
            "std": round(float(s.std()), 3),
            "min": round(float(s.min()), 3),
            "q25": round(float(q25), 3),
            "median": round(float(q50), 3),
            "q75": round(float(q75), 3),
            "max": round(float(s.max()), 3),
            "skewness": round(float(s.skew()), 3),
        })

    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(os.path.join(output_dir, "metric_summary_stats.csv"), index=False)
    print("1. Summary Statistics across the 6 Target Metrics:")
    print(stats_df.to_string(index=False))

    # 2. Diurnal (Hour-of-Day) Profile
    diurnal_df = df.groupby("hour")[TARGET_METRICS].mean().round(3).reset_index()
    diurnal_df.to_csv(os.path.join(output_dir, "diurnal_hourly_profile.csv"), index=False)

    # 3. Monthly / Seasonal Profile
    monthly_df = df.groupby("month")[TARGET_METRICS].mean().round(3).reset_index()
    monthly_df.to_csv(os.path.join(output_dir, "monthly_seasonal_profile.csv"), index=False)

    # 4. Cross-Metric & Pollutant Correlation Matrix
    corr_cols = TARGET_METRICS + [
        c for c in ["pm2_5", "pm10", "ozone", "nitrogen_dioxide", "temp_humidity_index"]
        if c in df.columns
    ]
    corr_matrix = df[corr_cols].corr().round(3)
    corr_matrix.to_csv(os.path.join(output_dir, "correlation_matrix.csv"))

    # 5. Autocorrelation at 24h lag (justifies 24h Naive Baseline & lag features)
    lag24_corr = {
        metric: round(float(df[metric].autocorr(lag=24)), 3)
        for metric in TARGET_METRICS
    }

    summary = {
        "city": CITY_NAME,
        "total_rows": int(len(df)),
        "total_features": int(df.shape[1]),
        "start_timestamp": str(df["timestamp"].min()),
        "end_timestamp": str(df["timestamp"].max()),
        "lag_24h_autocorrelation": lag24_corr,
        "stats": stats_rows,
    }

    with open(os.path.join(output_dir, "eda_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n2. 24-Hour Lag Autocorrelation (Baseline Signal Strength):")
    for k, v in lag24_corr.items():
        print(f"   - {k}: {v}")

    print(f"\n=== EDA Complete! Artifacts saved to '{output_dir}/' ===")
    return summary


if __name__ == "__main__":
    run_eda()
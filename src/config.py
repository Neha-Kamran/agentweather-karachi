import os
from dotenv import load_dotenv

load_dotenv()

# Location: Karachi, Pakistan
CITY_NAME = "Karachi"
LATITUDE = 24.8607
LONGITUDE = 67.0011
TIMEZONE = "Asia/Karachi"

# Hopsworks Configuration
HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY", "")
HOPSWORKS_PROJECT = os.getenv("HOPSWORKS_PROJECT", "AgentWeatherPro")

# Groq LLM Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = "llama-3.3-70b-versatile"

# Feature Store & Registry Names
FG_FEATURES_NAME = "karachi_weather_aqi_features"
FG_FORECAST_LEDGER = "agentweather_forecast_ledger"
FG_AGENT_LOGS = "agentweather_agent_call_logs"
FG_DRIFT_LOGS = "agentweather_drift_logs"

# 6 Primary Target Metrics (24h Ahead)
TARGET_METRICS = [
    "aqi",
    "temperature_c",
    "precipitation_mm",
    "humidity_pct",
    "uv_index",
    "wind_speed_kmh",
]

# Rule-based Hazard Thresholds for Alert Agent (Karachi Context)
ALERT_THRESHOLDS = {
    "aqi": {"warning": 150.0, "hazard": 200.0, "unit": "US AQI"},
    "temperature_c": {"warning": 38.0, "hazard": 42.0, "unit": "°C"},
    "precipitation_mm": {"warning": 5.0, "hazard": 15.0, "unit": "mm/h"},
    "humidity_pct": {"warning": 85.0, "hazard": 92.0, "unit": "%"},
    "uv_index": {"warning": 8.0, "hazard": 10.0, "unit": "UV"},
    "wind_speed_kmh": {"warning": 40.0, "hazard": 55.0, "unit": "km/h"},
}
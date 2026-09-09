import pandas as pd
from .models import pm25_to_aqi


def assess_aqi_series(pm25_series: pd.Series, threshold: int = 100) -> pd.DataFrame:
    df = pd.DataFrame({"pm25": pm25_series})
    df["aqi"] = df["pm25"].apply(pm25_to_aqi)
    df["breach"] = df["aqi"] > threshold
    return df


def school_activity_advice(forecast_df: pd.DataFrame, threshold: int = 100) -> str:
    # forecast_df expected to have datetime, pm25
    assessed = assess_aqi_series(forecast_df["pm25"], threshold=threshold)
    breaches = assessed[assessed["breach"]]
    if breaches.empty:
        return "All clear for outdoor activities (next 72h)."
    pct = len(breaches) / len(assessed)
    if pct > 0.5:
        return "Avoid outdoor group activities — majority of forecasted hours exceed AQI threshold."
    return "Caution recommended; limit prolonged exertion outdoors during peak hours."

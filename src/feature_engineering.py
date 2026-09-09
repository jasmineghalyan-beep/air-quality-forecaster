"""Feature engineering helpers: lagging, rolling, physics-informed metrics, and fallbacks."""
import numpy as np
import pandas as pd
from typing import List


def make_lag_features(df: pd.DataFrame, value_cols: List[str], max_lag: int = 24) -> pd.DataFrame:
    out = df.copy()
    for col in value_cols:
        for lag in range(1, max_lag + 1):
            out[f"{col}_lag_{lag}"] = out.groupby("station_id")[col].shift(lag)
    return out


def make_rolling_features(df: pd.DataFrame, value_cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for col in value_cols:
        out[f"{col}_roll6_mean"] = out.groupby("station_id")[col].rolling(window=6, min_periods=1).mean().reset_index(0, drop=True)
        out[f"{col}_roll6_std"] = out.groupby("station_id")[col].rolling(window=6, min_periods=1).std().reset_index(0, drop=True)
        out[f"{col}_roll24_mean"] = out.groupby("station_id")[col].rolling(window=24, min_periods=1).mean().reset_index(0, drop=True)
        out[f"{col}_roll24_std"] = out.groupby("station_id")[col].rolling(window=24, min_periods=1).std().reset_index(0, drop=True)
    return out


def add_physics_informed(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    # Ventilation Index = Boundary Layer Height * Wind Speed
    out["ventilation_index"] = out["boundary_layer_height"] * out["wind_speed"].fillna(0)
    # Thermal inversion proxy = temp delta (current - rolling mean 6h) / humidity
    out["temp_roll6_mean"] = out.groupby("station_id")["temp"].rolling(window=6, min_periods=1).mean().reset_index(0, drop=True)
    out["thermal_inversion_proxy"] = (out["temp"] - out["temp_roll6_mean"]) / out["humidity"].replace(0, np.nan)
    out["thermal_inversion_proxy"] = out["thermal_inversion_proxy"].fillna(0)
    # cap extreme values to reduce influence of outliers in small datasets
    out["ventilation_index"] = out["ventilation_index"].clip(lower=0)
    out["thermal_inversion_proxy"] = out["thermal_inversion_proxy"].clip(-5, 5)
    return out


def inverse_distance_weighted(df: pd.DataFrame, target_time: pd.Timestamp, station_id: str, value_col: str = "pm25") -> float:
    # Simple IDW across stations at the same timestamp
    snapshot = df[df["datetime"] == target_time]
    if snapshot.empty:
        return np.nan
    target = snapshot[snapshot["station_id"] == station_id]
    if not target.empty and not np.isnan(target.iloc[0][value_col]):
        return float(target.iloc[0][value_col])
    others = snapshot[snapshot["station_id"] != station_id]
    if others.empty:
        return np.nan
    # compute distances
    target_loc = df[df["station_id"] == station_id][["latitude", "longitude"]].drop_duplicates()
    if target_loc.empty:
        return others[value_col].mean()
    tx, ty = target_loc.iloc[0]["latitude"], target_loc.iloc[0]["longitude"]
    others = others.copy()
    others["dist"] = np.sqrt((others["latitude"] - tx) ** 2 + (others["longitude"] - ty) ** 2)
    others["weight"] = 1 / (others["dist"].replace(0, 1e-6))
    return float((others[value_col] * others["weight"]).sum() / others["weight"].sum())


def seasonal_persistence(df: pd.DataFrame, target_time: pd.Timestamp, station_id: str, value_col: str = "pm25") -> float:
    # Look back 24 hours same hour (daily persistence)
    past_time = target_time - pd.Timedelta(days=1)
    val = df[(df["station_id"] == station_id) & (df["datetime"] == past_time)][value_col]
    if not val.empty:
        return float(val.iloc[0])
    # fallback to mean
    return float(df[df["station_id"] == station_id][value_col].mean())


def apply_fallback(df: pd.DataFrame, value_col: str = "pm25") -> pd.DataFrame:
    out = df.copy()
    for idx, row in out[out[value_col].isna()].iterrows():
        t = row["datetime"]
        sid = row["station_id"]
        idw = inverse_distance_weighted(df, t, sid, value_col=value_col)
        if not np.isnan(idw):
            out.at[idx, value_col] = idw
        else:
            out.at[idx, value_col] = seasonal_persistence(df, t, sid, value_col=value_col)
    return out

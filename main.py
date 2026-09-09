import argparse
from src.data_loader import load_sample
from src.feature_engineering import (
    make_lag_features,
    make_rolling_features,
    add_physics_informed,
    apply_fallback,
)
from src.models import Forecaster
from src.alert_engine import school_activity_advice
import pandas as pd


def run_demo():
    df = load_sample("data/raw_sample.csv")
    df = apply_fallback(df, value_col="pm25")
    df = make_lag_features(df, ["pm25", "no2"], max_lag=6)
    df = make_rolling_features(df, ["pm25", "no2"])
    df = add_physics_informed(df)
    # simple last-available per-station forecast: repeat last observed pm25
    last = df.groupby("station_id").tail(1)
    forecasts = []
    for _, r in last.iterrows():
        hourly = [r["pm25"] for _ in range(72)]
        forecasts.append((r["station_id"], hourly))
    for sid, series in forecasts:
        advice = school_activity_advice(pd.DataFrame({"pm25": series}))
        print(f"Station {sid}: {advice}")


def predict_station(station_id: str):
    df = load_sample("data/raw_sample.csv")
    df = apply_fallback(df, value_col="pm25")
    df = make_lag_features(df, ["pm25", "no2"], max_lag=6)
    df = make_rolling_features(df, ["pm25", "no2"])
    df = add_physics_informed(df)
    last = df[df["station_id"] == station_id].tail(1)
    if last.empty:
        print("No data for station", station_id)
        return
    hourly = [float(last["pm25"].iloc[0]) for _ in range(72)]
    advice = school_activity_advice(pd.DataFrame({"pm25": hourly}))
    print(f"Station {station_id}: {advice}")


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--demo", action="store_true")
    p.add_argument("--predict", action="store_true")
    p.add_argument("--station_id", type=str, default=None)
    args = p.parse_args()
    if args.demo:
        run_demo()
    elif args.predict:
        if not args.station_id:
            print("Please provide --station_id <id>")
        else:
            predict_station(args.station_id)
    else:
        p.print_help()


if __name__ == "__main__":
    cli()

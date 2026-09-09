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
import numpy as np
from datetime import timedelta


def run_demo():
    df = load_sample("data/raw_sample.csv")
    # prepare features and apply fallback
    orig_na = df["pm25"].isna().sum()
    df = apply_fallback(df, value_col="pm25")
    fallback_used = df["pm25"].isna().sum() < orig_na
    # create features
    df = make_lag_features(df, ["pm25", "no2"], max_lag=6)
    df = make_rolling_features(df, ["pm25", "no2"])
    df = add_physics_informed(df)

    # train a simple LightGBM per-station on one-step ahead using available rows
    stations = df["station_id"].unique()
    for sid in stations:
        sdata = df[df["station_id"] == sid].dropna()
        if sdata.shape[0] < 3:
            print(f"Station {sid}: not enough data to train, using persistence forecast")
            last_val = sdata["pm25"].iloc[-1] if not sdata.empty else np.nan
            hourly = [last_val for _ in range(72)]
        else:
            # create simple lag-based X,y
            feature_cols = [c for c in sdata.columns if "lag" in c or c in ["ventilation_index", "thermal_inversion_proxy"]]
            sdata = sdata.dropna(subset=feature_cols + ["pm25"]).copy()
            if sdata.empty:
                print(f"Station {sid}: insufficient feature-complete rows, using persistence")
                last_val = df[df["station_id"] == sid]["pm25"].iloc[-1]
                hourly = [last_val for _ in range(72)]
            else:
                X = sdata[feature_cols]
                y = sdata["pm25"].shift(-1).dropna()
                X = X.iloc[:-1]
                model = Forecaster()
                try:
                    mae = model.fit_one_step(X, y)
                    print(f"Trained station {sid} model, val MAE: {mae:.2f}")
                    # predict using last available row repeatedly as a naive multi-step
                    last_x = X.iloc[-1:]
                    pred = model.predict_step(last_x)[0]
                    hourly = [float(pred) for _ in range(72)]
                except Exception as e:
                    print(f"Station {sid}: training failed ({e}), falling back to persistence")
                    last_val = df[df["station_id"] == sid]["pm25"].iloc[-1]
                    hourly = [last_val for _ in range(72)]

        advice = school_activity_advice(pd.DataFrame({"pm25": hourly}))
        fb = "(fallback used)" if fallback_used else "(primary sensors)"
        print(f"Station {sid}: {advice} {fb}")


def predict_station(station_id: str):
    df = load_sample("data/raw_sample.csv")
    df = apply_fallback(df, value_col="pm25")
    df = make_lag_features(df, ["pm25", "no2"], max_lag=6)
    df = make_rolling_features(df, ["pm25", "no2"])
    df = add_physics_informed(df)
    last = df[df["station_id"] == station_id]
    if last.empty:
        print("No data for station", station_id)
        return
    last = last.dropna()
    if last.empty:
        print("Station has no recent complete records; using fallback mean")
        val = df[df["station_id"] == station_id]["pm25"].mean()
        hourly = [float(val) for _ in range(72)]
    else:
        val = last["pm25"].iloc[-1]
        hourly = [float(val) for _ in range(72)]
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

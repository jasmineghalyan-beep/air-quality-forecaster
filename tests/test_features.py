import pandas as pd
from src.feature_engineering import make_lag_features, add_physics_informed


def test_lag_and_physics():
    df = pd.DataFrame({
        "station_id": ["S1"] * 3,
        "datetime": pd.to_datetime(["2026-09-01T00:00:00", "2026-09-01T01:00:00", "2026-09-01T02:00:00"]),
        "pm25": [10.0, 12.0, 11.0],
        "no2": [15.0, 16.0, 14.0],
        "temp": [290.0, 289.0, 291.0],
        "humidity": [40.0, 42.0, 41.0],
        "wind_speed": [3.0, 2.5, 3.2],
        "boundary_layer_height": [400, 380, 360],
    })
    df2 = make_lag_features(df, ["pm25", "no2"], max_lag=2)
    assert "pm25_lag_1" in df2.columns
    df3 = add_physics_informed(df2)
    assert "ventilation_index" in df3.columns
    assert "thermal_inversion_proxy" in df3.columns

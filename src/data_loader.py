import pandas as pd


def load_sample(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["datetime"])
    df = df.sort_values(["station_id", "datetime"]).reset_index(drop=True)
    return df

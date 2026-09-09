import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import lightgbm as lgb


class Forecaster:
    def __init__(self):
        self.model = None

    def fit_one_step(self, X: pd.DataFrame, y: pd.Series):
        trX, valX, trY, valY = train_test_split(X, y, test_size=0.2, random_state=42)
        lgb_train = lgb.Dataset(trX, trY)
        lgb_val = lgb.Dataset(valX, valY, reference=lgb_train)
        params = {
            "objective": "regression",
            "metric": "l2",
            "verbosity": -1,
        }
        self.model = lgb.train(params, lgb_train, num_boost_round=100, valid_sets=[lgb_val], early_stopping_rounds=10)
        preds = self.model.predict(valX)
        return mean_absolute_error(valY, preds)

    def predict_step(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not trained")
        return self.model.predict(X)


def pm25_to_aqi(pm25: float) -> int:
    # Simplified EPA-like breakpoint mapping for PM2.5
    if pm25 is None or np.isnan(pm25):
        return -1
    if pm25 <= 12.0:
        return int((50 / 12.0) * pm25)
    if pm25 <= 35.4:
        return int(51 + (49 / (35.4 - 12.1)) * (pm25 - 12.1))
    if pm25 <= 55.4:
        return int(101 + (49 / (55.4 - 35.5)) * (pm25 - 35.5))
    if pm25 <= 150.4:
        return int(151 + (99 / (150.4 - 55.5)) * (pm25 - 55.5))
    return 300

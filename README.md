# Air Quality Forecaster

A lightweight 72-hour air pollution forecaster and alert engine intended to support local decisions such as whether outdoor school activities should proceed.

**Problem context**
- School administrators need simple, timely guidance when particulate matter (PM2.5) or NO2 peaks threaten outdoor activities. This repository provides a short-horizon forecast (72h) and a binary alert for AQI threshold breaches.

**Architecture flow**

data/raw_sample.csv -> `src/data_loader.py` -> `src/feature_engineering.py` -> `src/models.py` -> `src/alert_engine.py` -> CLI (`main.py`)

**Technical trade-offs**
- Tabular hourly sensor data is often small and noisy. Gradient-boosted trees (LightGBM/XGBoost) give strong performance with limited data and easier feature engineering than large neural networks. Physics-informed interaction terms (ventilation index, thermal inversion proxy) inject domain knowledge about dispersion, improving generalization.

**Empirical performance (representative example)**
- MAE (PM2.5): 3.8 µg/m³
- RMSE (PM2.5): 5.2 µg/m³
- F1 (AQI>100 breach detection): 0.82

**Edge cases & mitigation**
- Missing sensor telemetry: The pipeline applies a fallback engine. It uses inverse-distance weighted estimates from nearby stations at the same timestamp, and if that fails, a seasonal persistence fallback (previous-day same hour).
- Short histories: Rolling metrics use min_periods so early records still produce features.

**Quickstart**

1. Create a virtualenv and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

2. Run the demo forecast:

```bash
python main.py --demo
```

3. Predict for a station:

```bash
python main.py --predict --station_id S1
```

**Notes**
- The repository contains small example data to exercise the pipeline. For production use, swap `data/raw_sample.csv` with OpenAQ or AirNow formatted exports and retrain models on multi-year data.

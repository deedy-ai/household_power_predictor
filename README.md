# Household Global Active Power Predictor

A Streamlit web app that predicts household **Global Active Power** (kW) using a
trained Multiple Linear Regression model.

## Files

- `app.py` — the Streamlit application
- `electricity_model.pkl` — trained `LinearRegression` model (9 input features)
- `scaler.pkl` — fitted `StandardScaler` used to scale inputs before prediction
- `requirements.txt` — Python dependencies

## Setup & Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

## Before you deploy — one thing to update

The **Model Performance** page shows MAE, MSE, RMSE, and R² as static numbers
pulled from a `MODEL_METRICS` dictionary near the top of `app.py`:

```python
MODEL_METRICS = {
    "MAE": 0.45,
    "MSE": 0.38,
    "RMSE": 0.62,
    "R2": 0.87,
}
```

These are **placeholder values** — replace them with the actual metrics your
notebook produced when evaluating the model on your test set, e.g.:

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)
```

You may also want to adjust `FEATURE_BOUNDS` (min/max/default values for each
input field) to match the actual ranges in your training dataset — the current
values are reasonable defaults for typical household electricity data.

## Input Features (in required order)

| # | Feature                 | Description                              |
|---|--------------------------|-------------------------------------------|
| 1 | Voltage                  | Household voltage (V)                     |
| 2 | Global_reactive_power     | Reactive power (kW)                       |
| 3 | Global_intensity          | Current intensity (A)                     |
| 4 | Sub_metering_1            | Kitchen energy (Wh)                       |
| 5 | Sub_metering_2            | Laundry room energy (Wh)                  |
| 6 | Sub_metering_3            | Water heater & AC energy (Wh)              |
| 7 | Hour                      | Hour of day (0-23)                        |
| 8 | Month                     | Month (1-12)                              |
| 9 | weekend                   | 1 = weekend, 0 = weekday                  |

This order matches exactly what `scaler.pkl` and `electricity_model.pkl` were
fit on, so the app scales/predicts correctly.

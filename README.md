## Streamlit Forecasting App

### What it does
- Upload a CSV, pick a **date/time** column and **numeric target**.
- App parses dates, sorts by time, and can keep only the **last N periods**.
- Runs **1 econometric** + **1 ML** model (no deep learning).

### Models
- **ARIMA** (econometric, `statsmodels`)
- **Random Forest Regressor** (ML, `scikit-learn`) using **lag features** + **rolling mean**

### Train/test split
- Simple holdout: first \(train\\_fraction\\%\) is **train**, the rest is **test**.

### Metrics + plots
- Plot shows **Train**, **Test**, **Test Predictions**, and **Future Forecast**.
- Metrics computed on the **test set**:
  - **RMSE** / **MAE**: lower is better
  - **MAPE (%)**: average percent error (zeros in actuals are ignored)


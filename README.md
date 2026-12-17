# Air Quality Time Series Analysis (THMOPEN)

Forecasting PM10 from the included 2024 Marmara air-quality dataset using Prophet and multivariate VAR (PM10, SO2, NO2, NOX, NO). Streamlit provides interactive charts.

## Run
```bash
python -m pip install -r requirements.txt
python main.py
python multivariate_var.py
python -m streamlit run app.py
```

## Evaluation
Observations are sorted chronologically. The first 80% train the evaluation model; the final 20% are held out. Prophet future forecasts use the full dataset separately. The app also reports a last-observation persistence baseline for Prophet. RMSE and MAPE are reported; MAPE is unstable near zero. VAR uses a positive lag selected with AIC and assumes ordered observations. Check regular sampling, duplicate timestamps, station identity and stationarity before interpreting results. No new evaluation results have been verified. The simple PM10 categories are illustrative, not official air-quality or health guidance.

Author: Salih Bağcı.

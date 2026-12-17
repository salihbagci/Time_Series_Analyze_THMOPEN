import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.api import VAR
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

# -----------------------------
# 1) VERİYİ OKU VE HAZIRLA
# -----------------------------
file_path = "Marmara_THMOPEN_Hava_Kalitesi_2024 (1).csv"

df_raw = pd.read_csv(file_path, encoding="latin1", on_bad_lines="skip")

# 3. sütun: Tarih, sonraki 5 sütun: PM10, SO2, NO2, NOX, NO
data = df_raw.iloc[:, 3:9]
data.columns = ["Tarih", "PM10", "SO2", "NO2", "NOX", "NO"]

# Tarihi datetime'a çevir ve index yap
data["Tarih"] = pd.to_datetime(data["Tarih"], errors="coerce")
data = data.dropna()
data.set_index("Tarih", inplace=True)
data.sort_index(inplace=True)

print("Veri setinin ilk 5 satırı:")
print(data.head())

# -----------------------------
# 2) TRAIN / TEST AYRIMI
# -----------------------------
train_size = int(len(data) * 0.8)
train = data.iloc[:train_size]
test = data.iloc[train_size:]

print(f"\nTrain boyutu: {len(train)}, Test boyutu: {len(test)}")

# -----------------------------
# 3) VAR MODELİNİ KUR
# -----------------------------
# Gecikme (lag) sayısını otomatik seç
model = VAR(train)

# Maksimum 15 gecikmeye kadar dene
lag_order_results = model.select_order(maxlags=15)
selected_lag = max(1, int(lag_order_results.aic))
print(f"\nSeçilen lag (AIC'ye göre): {selected_lag}")

# Modeli eğit
var_model = model.fit(selected_lag)
print(var_model.summary())

# -----------------------------
# 4) TEST DÖNEMİ İÇİN TAHMİN
# -----------------------------
# Son p gözlemi forecast girişine ver
p = selected_lag
forecast_input = train.values[-p:]

# Test seti uzunluğu kadar ileri tahmin
steps = len(test)
forecast_values = var_model.forecast(y=forecast_input, steps=steps)

forecast_df = pd.DataFrame(
    forecast_values,
    index=test.index,
    columns=data.columns
)

print("\nTahminlerin ilk 5 satırı:")
print(forecast_df.head())

# -----------------------------
# 5) SADECE PM10 ÜZERİNDEN PERFORMANS ÖLÇ
# -----------------------------
y_true = test["PM10"].values
y_pred = forecast_df["PM10"].values

rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mape = mean_absolute_percentage_error(y_true, y_pred) * 100

print("\n--------------------")
print("VAR MODEL PERFORMANCE (PM10)")
print("--------------------")
print(f"RMSE: {rmse:.2f}")
print(f"MAPE: {mape:.2f}%")
print("--------------------")

# -----------------------------
# 6) GRAFİKLER
# -----------------------------
plt.figure(figsize=(12, 5))
plt.plot(train.index, train["PM10"], label="Train PM10")
plt.plot(test.index, y_true, label="Gerçek PM10 (Test)")
plt.plot(test.index, y_pred, label="VAR Tahmini PM10", linestyle="--")
plt.xlabel("Tarih")
plt.ylabel("PM10 (µg/m³)")
plt.title("PM10 - VAR Modeli Tahmini vs Gerçek")
plt.legend()
plt.grid(True)
plt.show()
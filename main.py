import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
import numpy as np

# -----------------------------
# 1) VERİYİ OKU VE HAZIRLA
# -----------------------------
file_path = "Marmara_THMOPEN_Hava_Kalitesi_2024 (1).csv"

df_raw = pd.read_csv(file_path, encoding="latin1", on_bad_lines="skip")

print("Ham sütunlar:")
print(df_raw.columns)

# 3. sütun: Tarih, 4. sütun: PM10
df = df_raw.iloc[:, [3, 4]]
df.columns = ["Tarih", "PM10"]

# Tarihi datetime'a çevir
df["Tarih"] = pd.to_datetime(df["Tarih"], errors="coerce")

# Eksik/hatalı satırları at
df = df.dropna()

# Tarihi index yap
df.set_index("Tarih", inplace=True)
df.sort_index(inplace=True)

print("\nİlk 5 satır:")
print(df.head())

# -----------------------------
# 2) PROPHET İÇİN VERİYİ HAZIRLA
# -----------------------------
df_prophet = df.reset_index()      # index'i normale al
df_prophet.columns = ["ds", "y"]   # Prophet: ds = tarih, y = hedef değişken

print("\nProphet'e verilecek ilk 5 satır:")
print(df_prophet.head())

# -----------------------------
# 3) PROPHET MODELİNİ KUR VE EĞİT
# -----------------------------
model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False,
    interval_width=0.95
)

model.fit(df_prophet)

# -----------------------------
# 4) GELECEK 30 GÜN İÇİN TAHMİN
# -----------------------------
future = model.make_future_dataframe(periods=30)  # 30 gün ileri
forecast = model.predict(future)

print("\nTahmin tablosunun son 5 satırı:")
print(forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail())

# Tahmin grafiği
fig1 = model.plot(forecast)
plt.title("İstanbul Kandilli PM10 - Prophet Tahmini")
plt.xlabel("Tarih")
plt.ylabel("PM10 (µg/m³)")
plt.grid(True)
plt.show(block=False)

# -----------------------------
# 5) MODEL DEĞERLENDİRME (RMSE / MAPE)
# -----------------------------
cut = int(len(df_prophet) * 0.8)
train, test = df_prophet.iloc[:cut], df_prophet.iloc[cut:]
validation_model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
validation_model.fit(train)
merged = test.merge(validation_model.predict(test[["ds"]])[["ds", "yhat"]], on="ds")
print("Chronological holdout: final 20%")

y_true = merged["y"].values
y_pred = merged["yhat"].values

rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mape = mean_absolute_percentage_error(y_true, y_pred) * 100

print("\n--------------------")
print("MODEL PERFORMANCE")
print("--------------------")
print(f"RMSE: {rmse:.2f}")
print(f"MAPE: {mape:.2f}%")
print("--------------------")

# -----------------------------
# 6) TREND VE MEVSİMSELLİK BİLEŞENLERİ
# -----------------------------
fig2 = model.plot_components(forecast)
plt.show()

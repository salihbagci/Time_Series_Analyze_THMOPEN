import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from prophet import Prophet
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from statsmodels.tsa.api import VAR

# --------------------------------------------------------------------
# 1) VERİYİ YÜKLEME FONKSİYONLARI
# --------------------------------------------------------------------
@st.cache_data
def load_univariate_data():
    """
    Prophet için tek değişkenli (PM10) veri
    """
    file_path = "Marmara_THMOPEN_Hava_Kalitesi_2024 (1).csv"
    df_raw = pd.read_csv(file_path, encoding="latin1", on_bad_lines="skip")

    # 3. sütun: Tarih, 4. sütun: PM10
    df = df_raw.iloc[:, [3, 4]]
    df.columns = ["Tarih", "PM10"]
    df["Tarih"] = pd.to_datetime(df["Tarih"], errors="coerce")
    df = df.dropna()
    df.set_index("Tarih", inplace=True)
    df.sort_index(inplace=True)
    return df


@st.cache_data
def load_multivariate_data():
    """
    VAR için çok değişkenli veri: PM10, SO2, NO2, NOX, NO
    """
    file_path = "Marmara_THMOPEN_Hava_Kalitesi_2024 (1).csv"
    df_raw = pd.read_csv(file_path, encoding="latin1", on_bad_lines="skip")

    # 3. sütun: Tarih, sonraki 5 sütun: PM10, SO2, NO2, NOX, NO
    data = df_raw.iloc[:, 3:9]
    data.columns = ["Tarih", "PM10", "SO2", "NO2", "NOX", "NO"]
    data["Tarih"] = pd.to_datetime(data["Tarih"], errors="coerce")
    data = data.dropna()
    data.set_index("Tarih", inplace=True)
    data.sort_index(inplace=True)
    return data


def fit_prophet(df):
    df_prophet = df.reset_index()
    df_prophet.columns = ["ds", "y"]
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        interval_width=0.95
    )
    model.fit(df_prophet)
    return model, df_prophet


# --------------------------------------------------------------------
# 2) PM10 SINIFLANDIRMA (İYİ / ORTA / KÖTÜ)
# --------------------------------------------------------------------
def classify_pm10(value):
    """
    Basit eşikler:
    0-40   : İyi
    40-80  : Orta
    80+    : Kötü
    """
    if value <= 40:
        return "İyi", "#4CAF50"      # yeşil
    elif value <= 80:
        return "Orta", "#FFC107"     # sarı
    else:
        return "Kötü", "#F44336"     # kırmızı


# --------------------------------------------------------------------
# 3) STREAMLIT ARAYÜZ
# --------------------------------------------------------------------
st.title("İstanbul Kandilli PM10 Hava Kalitesi Tahmin Sistemi")

model_type = st.sidebar.selectbox(
    "Model Seçimi",
    ["Prophet (Tek Değişkenli)", "VAR (Çok Değişkenli)"]
)

df_uni = load_univariate_data()

st.subheader("Ham PM10 Zaman Serisi")
st.line_chart(df_uni["PM10"])

# ------------------------------------------------------ PROPHET ----
if model_type == "Prophet (Tek Değişkenli)":
    st.markdown("### Seçili Model: Prophet (Tek Değişkenli)")

    horizon = st.slider(
        "Tahmin edilecek gün sayısı",
        min_value=7,
        max_value=60,
        value=30,
        step=1
    )

    if st.button("Prophet ile Tahmini Hesapla"):
        model, df_prophet = fit_prophet(df_uni)

        # Gelecek 'horizon' gün için tahmin üret
        future = model.make_future_dataframe(periods=horizon)
        forecast = model.predict(future)

        # Chronological holdout, independent from the full-data future forecast.
        cut = int(len(df_uni) * 0.8)
        holdout_model, _ = fit_prophet(df_uni.iloc[:cut])
        test = df_prophet.iloc[cut:]
        merged = test.merge(holdout_model.predict(test[["ds"]])[["ds", "yhat"]], on="ds")
        baseline_rmse = np.sqrt(mean_squared_error(merged["y"], np.full(len(merged), df_prophet.iloc[cut-1]["y"])))
        y_true = merged["y"].values
        y_pred = merged["yhat"].values

        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mape = mean_absolute_percentage_error(y_true, y_pred) * 100

        st.subheader("Model Performansı (Son %20 Test Dönemi - Prophet)")
        st.write(f"**RMSE:** {rmse:.2f}")
        st.write(f"**Persistence baseline RMSE:** {baseline_rmse:.2f}")
        st.write(f"**MAPE:** {mape:.2f}%")

        # Tahmin grafiği
        st.subheader("Tahmin Grafiği (Prophet)")

        fig, ax = plt.subplots(figsize=(10, 4))
        forecast_plot = forecast.set_index("ds")

        # Gerçek değerler
        ax.plot(df_uni.index, df_uni["PM10"], label="Gerçek PM10")
        # Tahminler
        ax.plot(forecast_plot.index, forecast_plot["yhat"], label="Tahmin", alpha=0.8)
        ax.fill_between(
            forecast_plot.index,
            forecast_plot["yhat_lower"],
            forecast_plot["yhat_upper"],
            alpha=0.3,
            label="Güven Aralığı"
        )
        ax.set_xlabel("Tarih")
        ax.set_ylabel("PM10 (µg/m³)")
        ax.legend()
        ax.grid(True)

        st.pyplot(fig)

        # Son tahmin için sınıf
        last_row = forecast.tail(1).iloc[0]
        cls_text, cls_color = classify_pm10(last_row["yhat"])

        st.subheader("Genel Hava Kalitesi (Son Prophet Tahmini)")

        st.markdown(
            f"""
            <div style="
                padding: 1rem;
                border-radius: 10px;
                background-color: {cls_color};
                color: white;
                font-size: 20px;
                text-align: center;
                font-weight: bold;
            ">
                Tahmin Edilen PM10: {last_row['yhat']:.1f} µg/m³ → {cls_text} Hava Kalitesi
            </div>
            """,
            unsafe_allow_html=True
        )

        # Son 10 gün için tahmin tablosu
        st.subheader("Son 10 Gün İçin Prophet PM10 Tahminleri")
        last_10 = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(10).copy()
        last_10.rename(columns={
            "ds": "Tarih",
            "yhat": "Tahmin",
            "yhat_lower": "Alt Sınır",
            "yhat_upper": "Üst Sınır"
        }, inplace=True)
        last_10["Sınıf"] = last_10["Tahmin"].apply(lambda v: classify_pm10(v)[0])
        st.dataframe(last_10.set_index("Tarih"))

# --------------------------------------------------------- VAR ----
else:
    st.markdown("### Seçili Model: VAR (Çok Değişkenli)")

    if st.button("VAR Modeli ile Tahmini Hesapla"):
        data_mv = load_multivariate_data()

        # Train / Test ayrımı (%80 - %20)
        train_size = int(len(data_mv) * 0.8)
        train = data_mv.iloc[:train_size]
        test = data_mv.iloc[train_size:]

        st.write(f"**Train boyutu:** {len(train)} - **Test boyutu:** {len(test)}")

        # VAR modeli
        model = VAR(train)
        lag_order_results = model.select_order(maxlags=15)
        selected_lag = max(1, int(lag_order_results.aic))
        st.write(f"Seçilen gecikme (lag, AIC'ye göre): **{selected_lag}**")

        var_model = model.fit(selected_lag)

        # Tahmin
        p = selected_lag
        forecast_input = train.values[-p:]
        steps = len(test)
        forecast_values = var_model.forecast(y=forecast_input, steps=steps)

        forecast_df = pd.DataFrame(
            forecast_values,
            index=test.index,
            columns=data_mv.columns
        )

        # Performans sadece PM10 için
        y_true = test["PM10"].values
        y_pred = forecast_df["PM10"].values

        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mape = mean_absolute_percentage_error(y_true, y_pred) * 100

        st.subheader("Model Performansı (Test Dönemi - VAR, PM10)")
        st.write(f"**RMSE:** {rmse:.2f}")
        st.write(f"**MAPE:** {mape:.2f}%")

        # Grafik: Train + Test Gerçek + VAR Tahmini
        st.subheader("PM10 - VAR Modeli Tahmini vs Gerçek")

        fig2, ax2 = plt.subplots(figsize=(10, 4))
        ax2.plot(train.index, train["PM10"], label="Train PM10")
        ax2.plot(test.index, y_true, label="Gerçek PM10 (Test)")
        ax2.plot(test.index, y_pred, label="VAR Tahmini PM10", linestyle="--")
        ax2.set_xlabel("Tarih")
        ax2.set_ylabel("PM10 (µg/m³)")
        ax2.legend()
        ax2.grid(True)

        st.pyplot(fig2)

        # Son tahmin için sınıf (son test tahmini)
        last_pm10 = y_pred[-1]
        cls_text, cls_color = classify_pm10(last_pm10)

        st.subheader("Genel Hava Kalitesi (Son VAR Tahmini)")
        st.markdown(
            f"""
            <div style="
                padding: 1rem;
                border-radius: 10px;
                background-color: {cls_color};
                color: white;
                font-size: 20px;
                text-align: center;
                font-weight: bold;
            ">
                Tahmin Edilen PM10: {last_pm10:.1f} µg/m³ → {cls_text} Hava Kalitesi
            </div>
            """,
            unsafe_allow_html=True
        )

        # Son 10 satır için çok değişkenli tahmin tablosu
        st.subheader("Son 10 Güne Ait VAR Tahminleri (Tüm Kirleticiler)")
        last_10_var = forecast_df.tail(10).copy()
        last_10_var["Sınıf (PM10)"] = last_10_var["PM10"].apply(lambda v: classify_pm10(v)[0])
        st.dataframe(last_10_var)
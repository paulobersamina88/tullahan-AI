import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import date, timedelta
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Tullahan No-CSV AI Rainfall-Runoff App", page_icon="🌧️", layout="wide")

st.title("🌧️ Tullahan River No-CSV AI Rainfall-Runoff App")
st.caption("Fetches historical rainfall automatically and estimates runoff/flood-risk indices for Tullahan/Valenzuela. Historical water level and discharge still need PAGASA/ASTI/MMDA request-based data for calibration.")

LOCATIONS = {
    "Valenzuela City Hall / Tullahan downstream vicinity": {"lat": 14.7011, "lon": 120.9830},
    "A. Fernando / Marulas, Valenzuela approximate": {"lat": 14.6950, "lon": 120.9710},
    "Malabon / Tullahan downstream approximate": {"lat": 14.6680, "lon": 120.9560},
    "La Mesa Dam / upstream influence approximate": {"lat": 14.7270, "lon": 121.0750},
    "Custom coordinates": {"lat": 14.7011, "lon": 120.9830},
}

with st.sidebar:
    st.header("Location and period")
    loc_name = st.selectbox("Location basis", list(LOCATIONS.keys()))
    lat = LOCATIONS[loc_name]["lat"]
    lon = LOCATIONS[loc_name]["lon"]
    if loc_name == "Custom coordinates":
        lat = st.number_input("Latitude", value=14.7011, format="%.6f")
        lon = st.number_input("Longitude", value=120.9830, format="%.6f")
    else:
        st.write(f"Lat: `{lat}`")
        st.write(f"Lon: `{lon}`")

    today = date.today()
    start_date = st.date_input("Start date", value=today - timedelta(days=365))
    end_date = st.date_input("End date", value=today - timedelta(days=7))

    st.divider()
    st.header("Runoff assumptions")
    k_decay = st.slider("Catchment memory/decay factor", 0.50, 0.98, 0.85, 0.01)
    runoff_coeff = st.slider("Runoff coefficient", 0.10, 0.95, 0.55, 0.05)
    baseflow = st.number_input("Baseflow proxy, m³/s", min_value=0.0, value=5.0, step=1.0)
    scale_factor = st.number_input("Rainfall-to-discharge scale factor", min_value=0.1, value=3.5, step=0.1)

    st.divider()
    st.header("Risk thresholds")
    mod_q = st.number_input("Moderate proxy Q, m³/s", min_value=0.0, value=80.0, step=10.0)
    high_q = st.number_input("High proxy Q, m³/s", min_value=0.0, value=160.0, step=10.0)
    crit_q = st.number_input("Critical proxy Q, m³/s", min_value=0.0, value=250.0, step=10.0)


def fetch_open_meteo_archive(lat, lon, start_date, end_date):
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": str(start_date),
        "end_date": str(end_date),
        "hourly": "rain,precipitation",
        "timezone": "Asia/Manila",
        "models": "era5_land",
    }
    response = requests.get(url, params=params, timeout=60)
    response.raise_for_status()
    data = response.json()
    hourly = data.get("hourly", {})
    if "time" not in hourly:
        raise ValueError("No hourly data returned. Try another date range.")
    df = pd.DataFrame({
        "datetime": pd.to_datetime(hourly["time"]),
        "rain_mm": hourly.get("rain", hourly.get("precipitation")),
        "precipitation_mm": hourly.get("precipitation", hourly.get("rain")),
    })
    df["rain_mm"] = pd.to_numeric(df["rain_mm"], errors="coerce").fillna(0)
    df["precipitation_mm"] = pd.to_numeric(df["precipitation_mm"], errors="coerce").fillna(df["rain_mm"])
    return df


def add_rainfall_features(df, k_decay, runoff_coeff, baseflow, scale_factor):
    df = df.copy().sort_values("datetime").reset_index(drop=True)
    df["hour"] = df["datetime"].dt.hour
    df["month"] = df["datetime"].dt.month
    df["dayofyear"] = df["datetime"].dt.dayofyear

    for lag in [1, 2, 3, 6, 12, 24, 48, 72]:
        df[f"rain_lag_{lag}h"] = df["rain_mm"].shift(lag)

    for window in [1, 3, 6, 12, 24, 48, 72]:
        df[f"rain_sum_{window}h"] = df["rain_mm"].rolling(window, min_periods=1).sum()
        df[f"rain_max_{window}h"] = df["rain_mm"].rolling(window, min_periods=1).max()

    storage = np.zeros(len(df))
    for i in range(1, len(df)):
        storage[i] = k_decay * storage[i-1] + runoff_coeff * df.loc[i, "rain_mm"]

    df["runoff_index"] = storage
    df["q_proxy_cms"] = baseflow + scale_factor * storage
    return df


def classify(q, mod_q, high_q, crit_q):
    if q >= crit_q:
        return "Critical"
    if q >= high_q:
        return "High"
    if q >= mod_q:
        return "Moderate"
    return "Low"

st.subheader("1. Automatic Historical Rainfall Retrieval")
st.markdown("Click below to pull hourly historical rainfall from Open-Meteo ERA5-Land for the selected Tullahan/Valenzuela point.")

if st.button("Fetch historical rainfall and compute runoff proxy", type="primary"):
    try:
        df = fetch_open_meteo_archive(lat, lon, start_date, end_date)
        df = add_rainfall_features(df, k_decay, runoff_coeff, baseflow, scale_factor)
        df["risk"] = df["q_proxy_cms"].apply(lambda q: classify(q, mod_q, high_q, crit_q))
        st.session_state["df"] = df
        st.success(f"Fetched {len(df):,} hourly records.")
    except Exception as e:
        st.error(f"Could not fetch data: {e}")

if "df" not in st.session_state:
    st.info("No data loaded yet. Choose a date range and click the fetch button.")
    st.stop()

df = st.session_state["df"]

st.subheader("2. Data Preview")
st.dataframe(df.head(30), use_container_width=True)

csv = df.to_csv(index=False).encode("utf-8")
st.download_button("Download generated rainfall-runoff dataset", data=csv, file_name="tullahan_auto_rainfall_runoff_dataset.csv", mime="text/csv")

st.subheader("3. Historical Rainfall and Runoff Proxy")
fig1 = go.Figure()
fig1.add_trace(go.Bar(x=df["datetime"], y=df["rain_mm"], name="Rainfall, mm/hr"))
fig1.update_layout(title="Hourly Historical Rainfall", xaxis_title="Date", yaxis_title="Rainfall, mm/hr")
st.plotly_chart(fig1, use_container_width=True)

fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=df["datetime"], y=df["q_proxy_cms"], mode="lines", name="Proxy discharge Q"))
fig2.update_layout(title="Estimated Rainfall-Runoff Proxy Hydrograph", xaxis_title="Date", yaxis_title="Proxy Q, m³/s")
st.plotly_chart(fig2, use_container_width=True)

st.subheader("4. Summary Statistics")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Max hourly rain", f"{df['rain_mm'].max():.1f} mm/hr")
c2.metric("Max 24h rain", f"{df['rain_sum_24h'].max():.1f} mm")
c3.metric("Max proxy Q", f"{df['q_proxy_cms'].max():.1f} m³/s")
c4.metric("Critical hours", int((df["risk"] == "Critical").sum()))

st.subheader("5. Highest Rainfall/Runoff Events")
event_table = df.sort_values("q_proxy_cms", ascending=False)[["datetime", "rain_mm", "rain_sum_3h", "rain_sum_6h", "rain_sum_24h", "runoff_index", "q_proxy_cms", "risk"]].head(20)
st.dataframe(event_table, use_container_width=True)

st.subheader("6. AI Demonstration Without Measured Discharge")
st.markdown("Because no measured discharge/water-level CSV is uploaded, the supervised AI model below learns the proxy discharge produced by the reservoir-style rainfall-runoff equation. This is useful for demonstration and screening, not final design.")

feature_cols = [c for c in df.columns if c.startswith("rain_") or c in ["hour", "month", "dayofyear"]]
model_data = df[feature_cols + ["q_proxy_cms"]].dropna()

if len(model_data) > 200:
    split = int(len(model_data) * 0.8)
    X_train = model_data[feature_cols].iloc[:split]
    y_train = model_data["q_proxy_cms"].iloc[:split]
    X_test = model_data[feature_cols].iloc[split:]
    y_test = model_data["q_proxy_cms"].iloc[split:]

    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    pred = rf.predict(X_test)

    m1, m2, m3 = st.columns(3)
    m1.metric("MAE against proxy", f"{mean_absolute_error(y_test, pred):.2f}")
    m2.metric("RMSE against proxy", f"{np.sqrt(mean_squared_error(y_test, pred)):.2f}")
    m3.metric("R² against proxy", f"{r2_score(y_test, pred):.3f}")

    pred_df = pd.DataFrame({"datetime": df.loc[X_test.index, "datetime"].values, "proxy_q": y_test.values, "ai_predicted_proxy_q": pred})
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=pred_df["datetime"], y=pred_df["proxy_q"], mode="lines", name="Proxy Q"))
    fig3.add_trace(go.Scatter(x=pred_df["datetime"], y=pred_df["ai_predicted_proxy_q"], mode="lines", name="AI predicted proxy Q"))
    fig3.update_layout(title="AI Prediction of Proxy Q", xaxis_title="Date", yaxis_title="Q, m³/s")
    st.plotly_chart(fig3, use_container_width=True)

    imp = pd.DataFrame({"feature": feature_cols, "importance": rf.feature_importances_}).sort_values("importance", ascending=False).head(20)
    fig4 = px.bar(imp, x="importance", y="feature", orientation="h", title="Top AI Feature Importances")
    st.plotly_chart(fig4, use_container_width=True)
else:
    st.warning("Choose a longer date range for AI demonstration.")

st.subheader("7. How to make this a true calibrated Tullahan discharge model")
st.markdown("""
To convert this from a rainfall-runoff proxy app into a true AI discharge estimator, request/download:

1. Historical water level for Tullahan River stations from PAGASA/MMDA/ASTI.
2. Telemetered rainfall stations near Valenzuela, Quezon City, Caloocan, Malabon, and La Mesa.
3. Any available discharge, rating-curve, or flood event reports.
4. Cross-section survey near the selected water-level station.

Then use the same feature-engineering section of this app, but train the AI target against measured `water_level_m` or `discharge_cms` instead of `q_proxy_cms`.
""")

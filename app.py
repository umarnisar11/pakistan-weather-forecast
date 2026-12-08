"""Pakistan Weather Forecast Streamlit app.

Default data source: Open-Meteo (no API key required for non-commercial use).
Optional: OpenWeather current conditions if OPENWEATHER_API_KEY is set in
Streamlit secrets. Never hard-code an API key in this file.
"""

from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

CITY_COORDS = {
    "Abbottabad": (34.1688, 73.2215),
    "Bahawalpur": (29.3544, 71.6911),
    "Faisalabad": (31.4504, 73.1350),
    "Gilgit": (35.9208, 74.3144),
    "Gwadar": (25.1216, 62.3254),
    "Hyderabad": (25.3960, 68.3578),
    "Islamabad": (33.7294, 73.0931),
    "Karachi": (24.8608, 67.0011),
    "Lahore": (31.5497, 74.3436),
    "Multan": (30.1575, 71.5249),
    "Peshawar": (34.0151, 71.5249),
    "Quetta": (30.1798, 66.9750),
    "Rawalpindi": (33.5651, 73.0169),
    "Sialkot": (32.4945, 74.5229),
    "Skardu": (35.2971, 75.6333),
    "Sukkur": (27.7052, 68.8574),
}

BASE_COLS = ["temp_max", "temp_min", "rain", "solar_radiation"]
MODEL_PATH = Path(__file__).parent / "models" / "weather_models.joblib"


@st.cache_data(ttl=3600)
def fetch_open_meteo(city: str, forecast_days: int = 7) -> pd.DataFrame:
    lat, lon = CITY_COORDS[city]
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,snowfall_sum,shortwave_radiation_sum,weather_code",
        "past_days": 31,
        "forecast_days": forecast_days,
        "timezone": "Asia/Karachi",
    }
    response = requests.get(
        "https://api.open-meteo.com/v1/forecast", params=params, timeout=20
    )
    response.raise_for_status()
    daily = response.json()["daily"]
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(daily["time"]),
            "temp_max": daily["temperature_2m_max"],
            "temp_min": daily["temperature_2m_min"],
            "rain": daily["precipitation_sum"],
            "snowfall": daily.get("snowfall_sum", [0] * len(daily["time"])),
            "solar_radiation": daily["shortwave_radiation_sum"],
            "weather_code": daily.get("weather_code", [None] * len(daily["time"])),
        }
    )
    frame["city"] = city
    return frame


@st.cache_data(ttl=3600)
def fetch_open_meteo_hourly(city: str, selected_date: str) -> pd.DataFrame:
    """Fetch hourly weather for one selected forecast date."""
    lat, lon = CITY_COORDS[city]
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": (
            "temperature_2m,relative_humidity_2m,precipitation,snowfall,"
            "weather_code,wind_speed_10m,shortwave_radiation"
        ),
        "start_date": selected_date,
        "end_date": selected_date,
        "timezone": "Asia/Karachi",
    }
    response = requests.get(
        "https://api.open-meteo.com/v1/forecast", params=params, timeout=20
    )
    response.raise_for_status()
    hourly = response.json()["hourly"]
    frame = pd.DataFrame(
        {
            "time": pd.to_datetime(hourly["time"]),
            "temperature": hourly["temperature_2m"],
            "humidity": hourly["relative_humidity_2m"],
            "rain": hourly["precipitation"],
            "snowfall": hourly["snowfall"],
            "weather_code": hourly["weather_code"],
            "wind_speed": hourly["wind_speed_10m"],
            "solar_radiation": hourly["shortwave_radiation"],
        }
    )
    frame["hour"] = frame["time"].dt.strftime("%I %p")
    return frame


@st.cache_data(ttl=900)
def fetch_openweather_current(city: str):
    """Optional current conditions. Returns None when no secret key is set."""
    api_key = st.secrets.get("OPENWEATHER_API_KEY") if hasattr(st, "secrets") else None
    if not api_key:
        return None
    lat, lon = CITY_COORDS[city]
    response = requests.get(
        "https://api.openweathermap.org/data/2.5/weather",
        params={"lat": lat, "lon": lon, "appid": api_key, "units": "metric"},
        timeout=20,
    )
    response.raise_for_status()
    return response.json()


def make_feature_row(history: pd.DataFrame, city: str, feature_columns):
    """Build one next-day feature row from the last complete observed day."""
    data = history.copy().sort_values("date").reset_index(drop=True)
    data["temp_range"] = data["temp_max"] - data["temp_min"]
    data["temp_mean"] = (data["temp_max"] + data["temp_min"]) / 2

    # The API response includes today + forecast days. Use yesterday as the
    # last complete day so the model predicts today/tomorrow consistently.
    today = pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None).normalize()
    observed = data[data["date"] < today].copy()
    if len(observed) < 31:
        raise ValueError("At least 31 complete days are required for lag features.")

    for col in BASE_COLS + ["temp_range", "temp_mean"]:
        for lag in [0, 1, 2, 3, 7, 14, 30]:
            observed[f"{col}_lag{lag}"] = observed[col].shift(lag)
        observed[f"{col}_roll7"] = observed[col].shift(1).rolling(7).mean()
        observed[f"{col}_roll30"] = observed[col].shift(1).rolling(30).mean()

    row = observed.iloc[[-1]].copy()
    target_date = row["date"].iloc[0] + pd.Timedelta(days=1)
    doy = target_date.dayofyear
    month = target_date.month
    row["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    row["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    row["month_sin"] = np.sin(2 * np.pi * month / 12)
    row["month_cos"] = np.cos(2 * np.pi * month / 12)
    row["dow"] = target_date.dayofweek
    row["city"] = city

    encoded = pd.get_dummies(row, columns=["city"], dtype=float)
    encoded = encoded.reindex(columns=feature_columns, fill_value=0)
    return encoded, target_date


@st.cache_resource
def load_bundle():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="Pakistan Weather Forecast", page_icon="🌦️", layout="wide")

LOCAL_NOW = datetime.now(ZoneInfo("Asia/Karachi"))
IS_NIGHT = LOCAL_NOW.hour < 6 or LOCAL_NOW.hour >= 18
THEME_NAME = "Night" if IS_NIGHT else "Morning"
CHART_TEMPLATE = "plotly_dark" if IS_NIGHT else "plotly_white"
CHART_FONT = "#f8fbff" if IS_NIGHT else "#10233b"
BG = "radial-gradient(circle at 15% 0%, rgba(56,189,248,.38), transparent 34rem), radial-gradient(circle at 90% 0%, rgba(99,102,241,.34), transparent 30rem), linear-gradient(180deg,#040b18 0%,#0a1830 52%,#0d2440 100%)" if IS_NIGHT else "radial-gradient(circle at 12% 0%, rgba(250,204,21,.42), transparent 30rem), radial-gradient(circle at 92% 0%, rgba(56,189,248,.34), transparent 32rem), linear-gradient(180deg,#dff3ff 0%,#f4fbff 52%,#e9fff4 100%)"
TEXT = "#f8fbff" if IS_NIGHT else "#10233b"
MUTED = "#a9bed6" if IS_NIGHT else "#47627f"
CARD = "rgba(255,255,255,.09)" if IS_NIGHT else "rgba(255,255,255,.82)"
BORDER = "rgba(148,197,255,.24)" if IS_NIGHT else "rgba(14,116,233,.20)"

st.markdown(f"<style>.stApp{{background:{BG};color:{TEXT}}}.block-container{{max-width:1240px;padding-top:1.6rem;padding-bottom:3rem}}[data-testid='stMetric']{{background:{CARD};border:1px solid {BORDER};border-radius:22px;padding:18px;box-shadow:0 18px 44px rgba(0,0,0,.20)}}[data-testid='stMetricLabel']{{color:{MUTED};font-weight:800}}[data-testid='stMetricValue']{{font-size:2.15rem;font-weight:950}}div[data-testid='stVerticalBlockBorderWrapper']{{background:{CARD};border:1px solid {BORDER};border-radius:24px;box-shadow:0 18px 44px rgba(0,0,0,.18)}}.big-icon{{font-size:5.2rem;line-height:1;text-align:center;filter:drop-shadow(0 16px 24px rgba(0,0,0,.30))}}.center{{text-align:center}}.muted{{color:{MUTED}}}.hero-title{{font-size:clamp(2.4rem,5vw,4.4rem);font-weight:980;line-height:1.02;margin:.2rem 0}}.hero-sub{{font-size:1.08rem;color:{MUTED};line-height:1.65}}.badge{{display:inline-block;border-radius:999px;padding:7px 12px;background:linear-gradient(135deg,#0284c7,#14b8a6);color:white;font-weight:900;font-size:.86rem}}.stButton>button{{border-radius:999px;font-weight:850;border:1px solid {BORDER}}}div[data-testid='stSelectbox'] label,div[data-testid='stRadio'] label{{color:{TEXT}!important;font-size:1.05rem!important;font-weight:950!important}}div[data-baseweb='select']>div{{background:{CARD}!important;border:1px solid {BORDER}!important;border-radius:18px!important;color:{TEXT}!important;min-height:52px}}div[data-testid='stRadio'] [role='radiogroup']{{gap:8px;flex-wrap:wrap}}div[data-testid='stRadio'] [role='radiogroup'] label{{background:{CARD};border:1px solid {BORDER};border-radius:999px;padding:8px 13px;box-shadow:0 10px 24px rgba(0,0,0,.16)}}h1,h2,h3{{letter-spacing:-.02em}}</style>", unsafe_allow_html=True)


def condition(row):
    snowfall = float(row.get("snowfall", 0) or 0)
    rain = float(row.get("rain", 0) or 0)
    temp_max = float(row.get("temp_max", 0) or 0)
    solar = float(row.get("solar_radiation", 0) or 0)
    code = row.get("weather_code")
    try:
        code = int(code) if code is not None and not pd.isna(code) else None
    except Exception:
        code = None
    if snowfall > 0 or code in {71, 73, 75, 77, 85, 86}:
        return "❄️", "Snowfall"
    if code in {95, 96, 99}:
        return "⛈️", "Thunderstorm"
    if rain >= 5 or code in {65, 82}:
        return "🌧️", "Heavy rain"
    if rain > 0 or code in {51, 53, 55, 61, 63, 80, 81}:
        return "🌦️", "Rain"
    if code in {45, 48}:
        return "🌫️", "Fog"
    if temp_max >= 35:
        return "🌡️", "Hot day"
    if temp_max <= 8:
        return "🥶", "Cold day"
    if code == 0 or solar >= 18:
        return "☀️", "Clean / sunny"
    if code in {1, 2}:
        return "🌤️", "Partly cloudy"
    if code == 3:
        return "☁️", "Cloudy"
    return "🌤️", "Mild"


st.markdown('<span class="badge">Pakistan climate intelligence</span>', unsafe_allow_html=True)
st.markdown('<div class="hero-title">Pakistan Weather Forecast</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Change the city, explore daily and hourly weather, and compare live forecast data with machine-learning predictions.</div>', unsafe_allow_html=True)
st.write("")

with st.container(border=True):
    c1, c2, c3 = st.columns([2.2, 1.4, 1])
    with c1:
        city = st.selectbox("🏙️ Forecast city", sorted(CITY_COORDS), index=sorted(CITY_COORDS).index("Islamabad"))
    with c2:
        forecast_days = st.radio("📅 Forecast days", options=[3, 5, 7, 10, 14], index=2, horizontal=True, format_func=lambda d: f"{d} days")
    with c3:
        st.metric(f"{'🌙' if IS_NIGHT else '☀️'} {THEME_NAME} theme", LOCAL_NOW.strftime("%I:%M %p"), "Asia/Karachi")

try:
    data = fetch_open_meteo(city, forecast_days=forecast_days)
except Exception as exc:
    st.error(f"Could not fetch weather data for {city}: {exc}")
    st.stop()

today = pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None).normalize()
forecast = data[data["date"] >= today].head(forecast_days).copy()
recent = data[data["date"] < today].tail(14).copy()
if forecast.empty:
    st.error("No forecast data returned for this city.")
    st.stop()

today_row = forecast.iloc[0]
tomorrow_row = forecast.iloc[1] if len(forecast) > 1 else today_row
today_icon, today_label = condition(today_row)
tomorrow_icon, tomorrow_label = condition(tomorrow_row)

st.write("")
left, mid, right = st.columns([1.25, 1, 1])
with left:
    with st.container(border=True):
        st.markdown(f'<div class="big-icon">{today_icon}</div>', unsafe_allow_html=True)
        st.markdown(f'<h2 class="center">{city} today</h2>', unsafe_allow_html=True)
        st.markdown(f'<p class="center muted">{today_label} · {today_row["date"].strftime("%A, %d %B %Y")}</p>', unsafe_allow_html=True)
        a, b = st.columns(2)
        a.metric("High", f"{today_row['temp_max']:.0f}°C")
        b.metric("Low", f"{today_row['temp_min']:.0f}°C")
with mid:
    with st.container(border=True):
        st.markdown(f'<div class="big-icon">{tomorrow_icon}</div>', unsafe_allow_html=True)
        st.markdown('<h2 class="center">Tomorrow</h2>', unsafe_allow_html=True)
        st.markdown(f'<p class="center muted">{tomorrow_label} · {tomorrow_row["date"].strftime("%A, %d %B")}</p>', unsafe_allow_html=True)
        st.metric("Temperature", f"{tomorrow_row['temp_min']:.0f}–{tomorrow_row['temp_max']:.0f}°C", f"Rain {tomorrow_row['rain']:.1f} mm")
with right:
    with st.container(border=True):
        st.markdown(f'<div class="big-icon">{"🌙" if IS_NIGHT else "☀️"}</div>', unsafe_allow_html=True)
        st.markdown(f'<h2 class="center">{THEME_NAME} UI</h2>', unsafe_allow_html=True)
        st.markdown('<p class="center muted">Theme changes automatically by Pakistan time.</p>', unsafe_allow_html=True)
        st.metric("Rain today", f"{today_row['rain']:.1f} mm", f"Snow {float(today_row.get('snowfall',0) or 0):.1f} cm")

st.header("🤖 ML next-day prediction")
bundle = load_bundle()
if bundle is None:
    st.warning("Trained model file is missing from models/weather_models.joblib.")
else:
    try:
        features, target_date = make_feature_row(data, city, bundle["feature_columns"])
        models = bundle["models"]
        pred_max = float(models["temp_max"].predict(features)[0])
        pred_min = float(models["temp_min"].predict(features)[0])
        pred_solar = float(models["solar_radiation"].predict(features)[0])
        rain_probability = float(models["rain_event"].predict_proba(features)[0, 1])
        st.caption(f"HistGradientBoosting prediction for {city} · {target_date.strftime('%A, %d %B %Y')}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("🌡️ Temp max", f"{pred_max:.1f}°C", "Predicted daytime high")
        m2.metric("🥶 Temp min", f"{pred_min:.1f}°C", "Predicted night low")
        m3.metric("🌧️ Rain probability", f"{rain_probability:.0%}", "Chance of at least 1 mm")
        m4.metric("☀️ Solar radiation", f"{pred_solar:.1f}", "MJ/m² daily sum")
    except Exception as exc:
        st.warning(f"ML prediction could not be generated: {exc}")

st.header(f"📅 {forecast_days}-day forecast")
st.caption("Select any day to see its hourly weather below.")
if "selected_date" not in st.session_state or st.session_state.get("selected_city") != city:
    st.session_state.selected_date = forecast.iloc[0]["date"].strftime("%Y-%m-%d")
    st.session_state.selected_city = city

for start in range(0, len(forecast), 7):
    chunk = forecast.iloc[start:start + 7]
    cols = st.columns(len(chunk))
    for col, (_, row) in zip(cols, chunk.iterrows()):
        icon, label = condition(row)
        date_key = row["date"].strftime("%Y-%m-%d")
        with col:
            with st.container(border=True):
                st.markdown(f'<div class="big-icon" style="font-size:2.6rem">{icon}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="center"><b>{row["date"].strftime("%a")}</b></div>', unsafe_allow_html=True)
                st.markdown(f'<p class="center muted">{row["date"].strftime("%d %b")}<br>{label}</p>', unsafe_allow_html=True)
                st.markdown(f'<h3 class="center">{row["temp_min"]:.0f}–{row["temp_max"]:.0f}°C</h3>', unsafe_allow_html=True)
                st.caption(f"🌧️ {row['rain']:.1f} mm · ❄️ {float(row.get('snowfall',0) or 0):.1f} cm")
                if st.button("Hourly", key=f"day_{city}_{date_key}", use_container_width=True):
                    st.session_state.selected_date = date_key
                    st.rerun()

selected_date = st.session_state.selected_date
selected_row = forecast[forecast["date"].dt.strftime("%Y-%m-%d") == selected_date]
if selected_row.empty:
    selected_row = forecast.iloc[[0]]
    selected_date = selected_row.iloc[0]["date"].strftime("%Y-%m-%d")
selected = selected_row.iloc[0]
sel_icon, sel_label = condition(selected)
st.header(f"{sel_icon} Hourly weather · {city} · {selected['date'].strftime('%A, %d %B')}")
st.caption(f"{sel_label} · {selected['temp_min']:.0f}–{selected['temp_max']:.0f}°C · Rain {selected['rain']:.1f} mm · Snow {float(selected.get('snowfall',0) or 0):.1f} cm")

try:
    hourly = fetch_open_meteo_hourly(city, selected_date)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=hourly["time"], y=hourly["rain"], name="Rain (mm)", marker=dict(color="#2563eb", line=dict(color="#7dd3fc", width=1)), opacity=.82, yaxis="y2", hovertemplate="%{x|%I %p}<br>Rain %{y:.1f} mm<extra></extra>"))
    fig.add_trace(go.Bar(x=hourly["time"], y=hourly["snowfall"], name="Snowfall (cm)", marker=dict(color="#e0f2fe", line=dict(color="#93c5fd", width=1)), opacity=.9, yaxis="y2", hovertemplate="%{x|%I %p}<br>Snow %{y:.1f} cm<extra></extra>"))
    fig.add_trace(go.Scatter(x=hourly["time"], y=hourly["temperature"], name="Temperature (°C)", mode="lines+markers", line=dict(color="#facc15", width=5, shape="spline", smoothing=1.15), marker=dict(size=8, color="#ffffff", line=dict(color="#f59e0b", width=2)), fill="tozeroy", fillcolor="rgba(56,189,248,.18)", hovertemplate="%{x|%I %p}<br>Temp %{y:.1f}°C<extra></extra>"))
    warmest = hourly.loc[hourly["temperature"].idxmax()]
    coolest = hourly.loc[hourly["temperature"].idxmin()]
    fig.add_annotation(x=warmest["time"], y=warmest["temperature"], text=f"Warmest {warmest['temperature']:.0f}°C", showarrow=True, arrowcolor="#facc15", font=dict(color=CHART_FONT, size=12))
    fig.add_annotation(x=coolest["time"], y=coolest["temperature"], text=f"Coolest {coolest['temperature']:.0f}°C", showarrow=True, arrowcolor="#38bdf8", font=dict(color=CHART_FONT, size=12))
    fig.update_layout(template=CHART_TEMPLATE, height=470, margin=dict(l=20, r=20, t=35, b=20), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=CHART_FONT), hovermode="x unified", legend=dict(orientation="h", y=1.08), xaxis=dict(title="Hour", tickformat="%I %p", showgrid=False), yaxis=dict(title="Temperature (°C)", gridcolor="rgba(148,197,255,.16)"), yaxis2=dict(title="Rain / snow", overlaying="y", side="right", showgrid=False), barmode="group")
    st.plotly_chart(fig, use_container_width=True)
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Warmest hour", warmest["time"].strftime("%I %p"), f"{warmest['temperature']:.1f}°C")
    h2.metric("Coolest hour", coolest["time"].strftime("%I %p"), f"{coolest['temperature']:.1f}°C")
    h3.metric("Max hourly rain", f"{hourly['rain'].max():.1f} mm")
    h4.metric("Max wind", f"{hourly['wind_speed'].max():.0f} km/h")
    with st.expander("Hourly details table"):
        table = hourly[["hour", "temperature", "humidity", "rain", "snowfall", "wind_speed", "solar_radiation"]].copy()
        table.columns = ["Hour", "Temp °C", "Humidity %", "Rain mm", "Snow cm", "Wind km/h", "Solar W/m²"]
        st.dataframe(table, use_container_width=True, hide_index=True)
except Exception as exc:
    st.warning(f"Hourly weather could not be loaded: {exc}")

st.header("📈 Forecast temperature and rain")
fig2 = go.Figure()
fig2.add_trace(go.Bar(x=forecast["date"], y=forecast["rain"], name="Rain (mm)", marker_color="#2563eb", opacity=.78, yaxis="y2"))
fig2.add_trace(go.Scatter(x=forecast["date"], y=forecast["temp_max"], name="Temp max", mode="lines+markers", line=dict(color="#fb923c", width=5, shape="spline"), marker=dict(size=9, color="#fff7ed", line=dict(color="#ea580c", width=2))))
fig2.add_trace(go.Scatter(x=forecast["date"], y=forecast["temp_min"], name="Temp min", mode="lines+markers", line=dict(color="#38bdf8", width=5, shape="spline"), marker=dict(size=9, color="#eff6ff", line=dict(color="#0284c7", width=2)), fill="tonexty", fillcolor="rgba(56,189,248,.16)"))
fig2.update_layout(template=CHART_TEMPLATE, height=440, margin=dict(l=20, r=20, t=35, b=20), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=CHART_FONT), hovermode="x unified", legend=dict(orientation="h", y=1.08), xaxis=dict(title="Date", showgrid=False), yaxis=dict(title="Temperature (°C)", gridcolor="rgba(148,197,255,.16)"), yaxis2=dict(title="Rain (mm)", overlaying="y", side="right", showgrid=False))
st.plotly_chart(fig2, use_container_width=True)

st.header("🕒 Recent 14 days")
recent_fig = px.area(recent, x="date", y="temp_max", markers=True, labels={"date": "Date", "temp_max": "Temp max (°C)"})
recent_fig.update_traces(line=dict(color="#2dd4bf", width=5, shape="spline"), marker=dict(size=8, color="#ffffff", line=dict(color="#0d9488", width=2)), fillcolor="rgba(45,212,191,.20)")
recent_fig.update_layout(template=CHART_TEMPLATE, height=360, margin=dict(l=20, r=20, t=25, b=20), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=CHART_FONT), hovermode="x unified")
st.plotly_chart(recent_fig, use_container_width=True)

st.caption("Data: Open-Meteo live forecast · Model: HistGradientBoosting trained on Pakistan Weather Data 2014–2023 · Built by Umar Nisar")

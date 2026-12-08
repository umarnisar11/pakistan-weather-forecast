# Pakistan Weather Forecast

Portfolio project using the Kaggle dataset **Pakistan Weather Data (2014–2023)**:
daily maximum/minimum temperature, rainfall and solar radiation for 15 Pakistani cities.

## What it does

- Annotated EDA: city climate summaries, seasonality, heatmap, distributions and correlations.
- Next-day regression models for:
  - maximum temperature (°C)
  - minimum temperature (°C)
  - solar radiation (MJ/m²)
- Next-day rain-event classification: probability that rain is at least 1 mm.
- Streamlit front end with live/recent weather from Open-Meteo and ML predictions.

## Recommended model

**HistGradientBoosting** (gradient-boosted trees) with:

- lag features: 0, 1, 2, 3, 7, 14 and 30 days
- rolling means: previous 7 and 30 days
- calendar seasonality: day-of-year/month sine and cosine
- city one-hot encoding

This is a strong fit for daily tabular weather data. XGBoost or LightGBM are good alternatives.
An LSTM is possible, but it is not the first choice for 54,795 daily rows with only four weather variables.
Prophet/ARIMA can be per-city baselines, but one gradient-boosting model is easier to deploy across all cities.

Validation must be time-based: train on earlier years, validate on 2022, test on 2023. Do not shuffle.

## Files

- `pakistan_weather_forecast.ipynb` — Kaggle-ready annotated notebook.
- `app.py` — Streamlit front end.
- `models/weather_models.joblib` — trained model bundle exported by the notebook.
- `requirements.txt` — deployment dependencies.
- `.streamlit/secrets.toml.example` — optional API-key template.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Weather API

The app uses **Open-Meteo** by default. For non-commercial use it does not require an API key.
It requests daily `temperature_2m_max`, `temperature_2m_min`, `precipitation_sum` and
`shortwave_radiation_sum`, with `past_days=31`, `forecast_days=7` and `timezone=Asia/Karachi`.
Recent API data is converted to the same schema used in training, then lag features are built
for the ML model.

Optional OpenWeather current conditions are supported. Put the key in Streamlit Secrets:

```toml
OPENWEATHER_API_KEY = "your-key"
```

Locally, save that in `.streamlit/secrets.toml`. That file is gitignored.
On Streamlit Community Cloud, paste it in **Advanced settings → Secrets**.
Never commit a real API key to GitHub or Kaggle.

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository.
2. Push `app.py`, `requirements.txt`, `README.md` and `models/weather_models.joblib`.
3. Do not push `.streamlit/secrets.toml`.
4. Go to Streamlit Community Cloud and create an app from the GitHub repo.
5. Select branch and `app.py` as the main file.
6. Add `OPENWEATHER_API_KEY` in Secrets only if using OpenWeather.
7. Deploy.

## Limitations

- Training data ends in 2023; refresh with newer archive/API data before claiming current accuracy.
- The dataset has no humidity, pressure, wind or cloud-cover variables, which limits rain prediction.
- Rain amount is harder than rain occurrence. A two-stage model is the next improvement.
- ML output is educational and should not replace official meteorological forecasts or warnings.

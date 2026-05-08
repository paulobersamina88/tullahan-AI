# Tullahan No-CSV AI Rainfall-Runoff App

This Streamlit app does not require a CSV upload. It automatically fetches hourly historical rainfall from Open-Meteo ERA5-Land for selected Tullahan/Valenzuela-related coordinates, then computes rainfall-runoff proxy hydrographs and AI demonstration predictions.

## What it does

- Fetches hourly rainfall automatically
- Computes rainfall lags and accumulated rainfall
- Estimates runoff using a simple linear reservoir concept
- Produces a proxy discharge hydrograph
- Classifies flood risk as Low, Moderate, High, or Critical
- Demonstrates Random Forest AI prediction of proxy discharge

## Important limitation

This is not yet a true calibrated Tullahan River discharge model because historical Tullahan water-level and discharge data may require PAGASA/ASTI/MMDA data requests. Use this as a teaching/research prototype until measured water-level or discharge data is obtained.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Suggested data request

Ask PAGASA/ASTI/MMDA for:

- Tullahan River historical water level
- telemetered rainfall near Valenzuela, Quezon City, Caloocan, Malabon, and La Mesa
- discharge/rating-curve data if available
- station metadata and datum reference

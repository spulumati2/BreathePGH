# Manual data fallback

Use this only if `python -m src.download_data` receives HTTP 403 or another network error.

## AQI file
1. Open the WPRDC Daily AQI resource page in a browser.
2. Choose **Download CSV**.
3. Save the file exactly as `data/raw/allegheny_daily_aqi.csv`.
4. Confirm the header contains: `date`, `site`, `parameter`, `index_value`.

Resource page:
https://data.wprdc.org/dataset/allegheny-county-air-quality/resource/4ab1e23f-3262-4bd3-adbf-f72f0119108b

## Weather file
The downloader normally requests Open-Meteo historical weather. If it fails, use the Open-Meteo Historical Weather interface for Pittsburgh coordinates 40.4406, -79.9959 and export daily CSV with:

- temperature_2m_max
- temperature_2m_min
- temperature_2m_mean
- precipitation_sum
- rain_sum
- snowfall_sum
- wind_speed_10m_max
- wind_gusts_10m_max
- wind_direction_10m_dominant
- shortwave_radiation_sum

Save it as `data/raw/pittsburgh_weather.csv`. The date column must be named `date`.

## Validate before modeling
Run:

```bash
python scripts/validate_inputs.py
python -m src.pipeline
```

from datetime import date, timedelta
import io, requests, pandas as pd
from .config import RAW, AQI_URL, WEATHER_URL, LAT, LON

def _get(url, **kwargs):
    r = requests.get(url, timeout=90, headers={'User-Agent':'BreathePGH student research project/1.0'}, **kwargs)
    r.raise_for_status(); return r

def download_aqi():
    RAW.mkdir(parents=True, exist_ok=True)
    r = _get(AQI_URL)
    path = RAW / 'allegheny_daily_aqi.csv'; path.write_bytes(r.content)
    df = pd.read_csv(io.BytesIO(r.content))
    if not {'date','site','parameter','index_value'}.issubset(df.columns):
        raise ValueError(f'Unexpected AQI schema: {df.columns.tolist()}')
    return df, path

def download_weather(start, end):
    params = {
      'latitude': LAT, 'longitude': LON, 'start_date': str(start), 'end_date': str(end),
      'daily': ','.join(['temperature_2m_max','temperature_2m_min','temperature_2m_mean','precipitation_sum','rain_sum','snowfall_sum','wind_speed_10m_max','wind_gusts_10m_max','wind_direction_10m_dominant','shortwave_radiation_sum']),
      'temperature_unit':'fahrenheit','wind_speed_unit':'mph','precipitation_unit':'inch','timezone':'America/New_York'
    }
    payload = _get(WEATHER_URL, params=params).json()
    df = pd.DataFrame(payload['daily']).rename(columns={'time':'date'})
    path = RAW / 'pittsburgh_weather.csv'; df.to_csv(path, index=False)
    return df, path

def main():
    aqi, ap = download_aqi()
    dates = pd.to_datetime(aqi['date'], errors='coerce').dropna()
    start, end = dates.min().date(), min(dates.max().date(), date.today()-timedelta(days=5))
    weather, wp = download_weather(start, end)
    print(f'AQI: {len(aqi):,} rows -> {ap}')
    print(f'Weather: {len(weather):,} rows -> {wp}')

if __name__ == '__main__': main()

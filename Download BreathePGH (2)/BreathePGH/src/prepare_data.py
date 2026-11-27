import re
import numpy as np
import pandas as pd
from .config import RAW, PROCESSED

REQUIRED_AQI = {'date', 'site', 'parameter', 'index_value'}
REQUIRED_WEATHER = {'date', 'temperature_2m_max', 'temperature_2m_min', 'temperature_2m_mean', 'precipitation_sum', 'rain_sum', 'snowfall_sum', 'wind_speed_10m_max', 'wind_gusts_10m_max', 'wind_direction_10m_dominant', 'shortwave_radiation_sum'}

def _safe_parameter_name(value):
    value = re.sub(r'[^0-9A-Za-z]+', '_', str(value)).strip('_').lower()
    return value or 'unknown'

def load_and_prepare():
    aqi = pd.read_csv(RAW / 'allegheny_daily_aqi.csv')
    weather = pd.read_csv(RAW / 'pittsburgh_weather.csv')
    missing_aqi = REQUIRED_AQI - set(aqi.columns)
    missing_weather = REQUIRED_WEATHER - set(weather.columns)
    if missing_aqi: raise ValueError(f'AQI file missing columns: {sorted(missing_aqi)}')
    if missing_weather: raise ValueError(f'Weather file missing columns: {sorted(missing_weather)}')

    aqi['date'] = pd.to_datetime(aqi['date'], errors='coerce').dt.normalize()
    aqi['index_value'] = pd.to_numeric(aqi['index_value'], errors='coerce')
    aqi['parameter_clean'] = aqi['parameter'].map(_safe_parameter_name)
    aqi = aqi.dropna(subset=['date', 'index_value']).drop_duplicates()
    aqi.loc[aqi['index_value'] < 0, 'index_value'] = np.nan
    aqi = aqi.dropna(subset=['index_value'])

    base = aqi.groupby('date').agg(
        aqi_max=('index_value','max'), aqi_mean=('index_value','mean'),
        monitor_records=('site','size'), sites_reporting=('site','nunique'),
        parameters_reporting=('parameter_clean','nunique')).reset_index()
    by_param = (aqi.pivot_table(index='date', columns='parameter_clean', values='index_value', aggfunc='max').add_prefix('aqi_param_').reset_index())
    daily = base.merge(by_param, on='date', how='left').sort_values('date')

    weather['date'] = pd.to_datetime(weather['date'], errors='coerce').dt.normalize()
    weather = weather.dropna(subset=['date']).drop_duplicates(subset=['date'], keep='last')

    # Prediction occurs after the current calendar day is complete. Match the
    # outcome to the next calendar day explicitly so a gap is not mislabeled.
    daily['target_date'] = daily['date'] + pd.Timedelta(days=1)
    tomorrow = daily[['date','aqi_max']].rename(columns={'date':'target_date','aqi_max':'tomorrow_aqi_max'})
    daily = daily.merge(tomorrow, on='target_date', how='left')
    daily['target_tomorrow_unhealthy'] = (daily['tomorrow_aqi_max'] > 50).astype('Int64')
    daily.loc[daily['tomorrow_aqi_max'].isna(), 'target_tomorrow_unhealthy'] = pd.NA

    df = daily.merge(weather, on='date', how='left', validate='one_to_one').sort_values('date').reset_index(drop=True)
    for lag in [1,2,3,7]: df[f'aqi_max_lag_{lag}'] = df['aqi_max'].shift(lag)
    df['aqi_max_roll3'] = df['aqi_max'].rolling(3, min_periods=2).mean()
    df['aqi_max_roll7'] = df['aqi_max'].rolling(7, min_periods=4).mean()
    df['month'] = df['date'].dt.month
    df['month_sin'] = np.sin(2*np.pi*df['month']/12)
    df['month_cos'] = np.cos(2*np.pi*df['month']/12)
    df = df.dropna(subset=['target_tomorrow_unhealthy']).copy()
    df['target_tomorrow_unhealthy'] = df['target_tomorrow_unhealthy'].astype(int)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED/'model_data.csv', index=False)
    return df

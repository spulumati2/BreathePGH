from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[1]
aq=root/'data/raw/allegheny_daily_aqi.csv'; wx=root/'data/raw/pittsburgh_weather.csv'
errors=[]
for path in [aq,wx]:
    if not path.exists(): errors.append(f'Missing {path.relative_to(root)}')
if not errors:
    a=pd.read_csv(aq,nrows=10); w=pd.read_csv(wx,nrows=10)
    missing_a={'date','site','parameter','index_value'}-set(a.columns)
    missing_w={'date','temperature_2m_mean','precipitation_sum','wind_speed_10m_max'}-set(w.columns)
    if missing_a: errors.append(f'AQI missing columns: {sorted(missing_a)}')
    if missing_w: errors.append(f'Weather missing columns: {sorted(missing_w)}')
if errors:
    raise SystemExit('\n'.join(errors))
print('Input files and required columns look valid.')

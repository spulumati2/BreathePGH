from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
PROCESSED = ROOT / 'data' / 'processed'
CHARTS = ROOT / 'charts'
AQI_URL = 'https://data.wprdc.org/datastore/dump/4ab1e23f-3262-4bd3-adbf-f72f0119108b'
WEATHER_URL = 'https://archive-api.open-meteo.com/v1/archive'
LAT, LON = 40.4406, -79.9959
RANDOM_STATE = 42

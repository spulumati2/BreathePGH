# Data sources

## 1. Allegheny County Daily AQI

- Publisher: Allegheny County Health Department via Western Pennsylvania Regional Data Center (WPRDC)
- Resource: `https://data.wprdc.org/datastore/dump/4ab1e23f-3262-4bd3-adbf-f72f0119108b`
- Main fields: `date`, `site`, `parameter`, `index_value`, `description`, `health_advisory`, `health_effects`
- License shown by WPRDC: Creative Commons CCZero
- Important caveat: WPRDC describes these readings as unverified/preliminary. Equipment and electrical issues can create erroneous readings.

## 2. Historical Pittsburgh weather

- Provider: Open-Meteo Historical Weather API
- Coordinates used: Pittsburgh city center, 40.4406, -79.9959
- Daily fields: mean/min/max temperature, precipitation, rain, snowfall, maximum wind speed/gust, dominant wind direction, solar radiation
- Date range is automatically aligned to the AQI data.
- Important caveat: gridded/reanalysis weather at a coordinate is not the same as a physical station observation.

## Independent verification option

NOAA GHCN-Daily station `USW00094823` (Pittsburgh International Airport) has a long period of record and high reported coverage. It can be substituted for Open-Meteo if a manually downloaded NOAA CSV is preferred.

# BreathePGH

**Can recent air-quality conditions, weather, and seasonality identify the next Pittsburgh-area unhealthy-air day?**

BreathePGH is a reproducible high-school data-science project using public Allegheny County air-quality data and historical weather. It is designed as one core project that can be adapted for research applications, an AI innovation challenge, a statistics poster, and an app challenge.

## Project status

The complete code pipeline is included. Run `python -m src.download_data` to retrieve current public datasets, then `python -m src.pipeline` to clean, analyze, train, evaluate, and generate charts. Raw data is intentionally not committed because the sources update over time.

## Research design

- **Prediction target:** whether tomorrow's county maximum AQI is above 50 (`unhealthy_sensitive_or_worse`).
- **Prediction time:** end of the current day.
- **Allowed predictors:** current/past AQI summaries, weather, month/season, and lag/rolling features.
- **Leakage rule:** tomorrow's AQI and future weather observations are never predictors.
- **Primary metric:** recall for unhealthy days, because a missed unhealthy day can be more consequential than a false warning.
- **Baseline:** logistic regression.
- **Improved model:** class-balanced random forest.
- **Validation:** chronological split, not random split.

> This is an educational research prototype, not a public-health forecast or medical-advice tool.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.download_data
python -m src.pipeline
streamlit run app/app.py
```

## Repository map

- `src/download_data.py`: public-data downloader
- `src/prepare_data.py`: cleaning, aggregation, feature engineering
- `src/model.py`: chronological modeling and evaluation
- `src/pipeline.py`: one-command end-to-end run
- `app/app.py`: Streamlit explanation and prediction explorer
- `tests/`: leakage and feature tests
- `docs/RESEARCH_PLAN.md`: research protocol
- `docs/COMPETITION_REUSE.md`: how the same project becomes each submission
- `AI_USAGE.md`: transparent AI-use record
- `DATA_SOURCES.md`: source, fields, caveats, and usage notes

## Expected outputs after running

- `data/processed/model_data.csv`
- `data/processed/metrics.json`
- `data/processed/predictions.csv`
- `data/processed/feature_importance.csv`
- `charts/aqi_over_time.png`
- `charts/monthly_unhealthy_rate.png`
- `charts/confusion_matrix.png`
- `charts/precision_recall.png`
- `charts/feature_importance.png`

## Responsible use

BreathePGH should not replace official forecasts from AirNow, the Allegheny County Health Department, or healthcare guidance. Monitor data may be preliminary, stations do not represent every neighborhood equally, wildfire-smoke events can change patterns, and a historical model can fail under new conditions.

## Completion and explanation guides

- Start with `docs/MANUAL_DATA_FALLBACK.md` if downloading fails.
- Run `python scripts/validate_inputs.py` before modeling.
- Run `python scripts/project_audit.py` to see what is complete.
- Study `docs/EXPLAIN_EVERYTHING.md` before an interview or judging session.
- Use `docs/STUDENT_PRESENTATION_SCRIPT.md` only after replacing the results placeholder with real outputs.

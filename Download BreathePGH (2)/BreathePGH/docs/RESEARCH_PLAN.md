# Research plan

## Question
Can information available at the end of one day identify whether the next day will have county maximum AQI above 50?

## Why AQI > 50?
AQI 0–50 is generally categorized as Good. The target marks days that move beyond Good. The threshold should also be evaluated at AQI > 100 as a sensitivity analysis, although those events may be rare.

## Unit of analysis
One row per date. Multiple monitors and pollutants are aggregated into county/day summaries.

## Features
- current county maximum and mean AQI;
- current maximum AQI by parameter where available;
- 1-, 2-, 3-, and 7-day AQI lags;
- 3- and 7-day trailing AQI means calculated using only current/past observations;
- daily weather;
- cyclical month encoding using sine/cosine.

## Prediction time

The prediction is generated after the current calendar day is complete. Current-day AQI and observed weather are therefore available. The target is the immediately following calendar day, not merely the next row in a dataset.

## Target
`target_tomorrow_unhealthy = 1` when the next chronological day's county maximum AQI is greater than 50.

## Geographic scope

AQI is aggregated across Allegheny County while weather currently represents one central-Pittsburgh coordinate. This mismatch is a documented limitation. A stronger later version should compare multiple weather locations or a county-wide gridded summary.

## Validation
Use the oldest 70% for training and the newest 30% for testing. Do not shuffle. Fit imputers, scalers, and models only on training data through scikit-learn pipelines.

## Models
1. Dummy majority baseline for context.
2. Logistic regression for an interpretable statistical baseline.
3. Random forest with class balancing for nonlinear interactions.

## Primary metric
Recall for unhealthy days. Also report precision, F1, ROC-AUC when both classes are present, PR-AUC, confusion matrix, and predicted probabilities.

## Failure analysis
Review false negatives by season, AQI range, available monitors, missing weather values, and unusual smoke/pollution episodes.

## Sensitivity checks
- threshold AQI > 100;
- remove current-day AQI to measure incremental value;
- train before the 2023 Canadian wildfire episode and test afterward;
- compare a shorter recent period with the full record.

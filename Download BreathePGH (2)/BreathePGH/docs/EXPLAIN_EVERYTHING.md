# Explain BreathePGH confidently

## 1. One-sentence description
BreathePGH tests whether information available through the end of one day, including recent AQI, weather, and seasonality, can identify whether Allegheny County's maximum AQI will exceed 50 on the next day.

## 2. Why this problem matters
AQI above 50 moves beyond the EPA "Good" category. A one-day educational risk estimate can help demonstrate how environmental data, statistics, and machine learning work together. The project is not an official forecast or medical tool.

## 3. Why one row per day
The source contains multiple monitoring sites and pollutants. The pipeline aggregates those records into a county/day summary so each modeling row represents one date. It retains pollutant-specific maximum AQI fields and also calculates county maximum, mean, number of records, and number of reporting sites.

## 4. What the target means
`target_tomorrow_unhealthy` is 1 when the next chronological day's maximum AQI is greater than 50, otherwise 0. The final row is removed because its next-day outcome is unknown.

## 5. Why chronological splitting matters
A random split can place future dates in training and older dates in testing. That is unrealistic for forecasting and can leak changing seasonal or long-term patterns. BreathePGH trains on the oldest 70% of dates and tests on the newest 30%.

## 6. Features
- current AQI maximum and mean;
- maximum AQI for each pollutant parameter;
- monitor/reporting counts;
- 1-, 2-, 3-, and 7-day AQI lags;
- 3- and 7-day trailing AQI averages;
- daily temperature, precipitation, snow, wind, and solar radiation;
- sine/cosine month encoding to represent the January-to-December cycle.

## 7. Models
### Logistic regression
An interpretable baseline that estimates the probability of the positive class from a weighted combination of features. Numeric inputs are median-imputed and standardized. Class balancing reduces the tendency to ignore less-common elevated-AQI days.

### Random forest
An ensemble of 400 decision trees. Each tree learns nonlinear rules from a bootstrap-style sample and subset of features; probabilities are averaged. `min_samples_leaf=4` reduces highly specific leaves, and `class_weight='balanced_subsample'` gives more attention to the minority class.

## 8. Metrics
- **Accuracy:** fraction of all predictions correct. Can be misleading with rare events.
- **Precision:** of predicted elevated days, the fraction truly elevated.
- **Recall:** of truly elevated days, the fraction detected. This is the primary metric because missed elevated days are important.
- **F1:** harmonic mean of precision and recall.
- **ROC-AUC:** ranking ability across thresholds.
- **PR-AUC:** precision-recall performance, especially useful with imbalanced outcomes.
- **Confusion matrix:** true negatives, false positives, false negatives, and true positives.

## 9. Why the threshold is not automatically optimized
The initial decision threshold is 0.50. Changing it after looking at test results would overfit the test set. Any threshold selection should be performed on a separate validation period or through time-series cross-validation.

## 10. What feature importance does and does not mean
Random-forest importance shows which variables the model used most for prediction. It does not prove causation. Correlated features can split or distort importance.

## 11. Major limitations
- WPRDC warns that monitor data may be preliminary/unverified.
- County maximum AQI does not represent every neighborhood equally.
- Weather at one coordinate is an approximation.
- Monitoring coverage changes over time.
- Wildfire smoke and other rare events can differ from training history.
- A model can learn temporal correlations without identifying physical causes.

## 12. How AI was used
Copilot helped structure code, documentation, tests, and research questions. The student must run the pipeline, inspect source data, verify outputs, make final interpretive choices, reproduce results, and explain limitations.

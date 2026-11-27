# Three-minute presentation script template

## Opening
Pittsburgh has a long history of air-quality challenges. I wanted to learn whether recent monitor readings, weather, and seasonality could identify elevated air-quality risk one day ahead.

## Data
I used public daily AQI records from the Allegheny County Health Department through WPRDC and historical Pittsburgh weather. Because the air-quality file contains multiple sites and pollutants per day, I aggregated it into one county-level daily row while preserving pollutant-specific maximum values.

## Method
My target was whether the next day's maximum AQI exceeded 50. I used only information available through the current day. I trained on the oldest 70 percent of dates and tested on the newest 30 percent to imitate a real forward-looking prediction.

## Models
I compared logistic regression, an interpretable baseline, with a class-balanced random forest that can learn nonlinear relationships. My primary metric was recall because a false negative means missing an actually elevated day.

## Results
Replace this paragraph only after running the pipeline: state test dates, number of days, outcome frequency, logistic results, random-forest results, and the largest source of errors.

## Limitations
This is not an official forecast. Monitor data can be preliminary, county-wide summaries hide neighborhood differences, and rare wildfire-smoke events may not resemble historical patterns.

## Reflection
AI helped me structure and debug the code, but I ran the analysis, inspected the data, evaluated the errors, and learned to explain every modeling choice and limitation.

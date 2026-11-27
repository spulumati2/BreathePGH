import pandas as pd
from src.prepare_data import load_and_prepare
from src.model import _numeric_features, NON_FEATURES

def test_target_is_exactly_next_calendar_day():
    df=load_and_prepare(); assert (pd.to_datetime(df.target_date)-pd.to_datetime(df.date)==pd.Timedelta(days=1)).all(); assert not df.target_tomorrow_unhealthy.isna().any()
def test_future_and_target_fields_are_not_features():
    df=load_and_prepare(); assert set(_numeric_features(df)).isdisjoint(NON_FEATURES); assert 'tomorrow_aqi_max' not in _numeric_features(df)
def test_rows_are_sorted_and_unique_by_date():
    df=load_and_prepare(); assert df.date.is_monotonic_increasing; assert df.date.is_unique
def test_binary_target():
    df=load_and_prepare(); assert set(df.target_tomorrow_unhealthy.unique()).issubset({0,1})

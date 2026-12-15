"""Serving-time features must equal training features for the same data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from griddemand.features.build import FEATURE_COLS, TARGET, add_features
from griddemand.features.online import FeatureError, build_forecast_features


def frame(days: int = 10) -> pd.DataFrame:
    n = days * 48
    ts = pd.date_range("2026-03-20", periods=n, freq="30min", tz="UTC")  # spans the UK clock change
    t = np.arange(n)
    rng = np.random.default_rng(5)
    return pd.DataFrame({
        "ts_utc": ts,
        TARGET: 30000 + 8000 * np.sin(2 * np.pi * t / 48) + rng.normal(0, 300, n),
        "temperature_2m": 8 + 4 * np.sin(2 * np.pi * t / 48),
        "wind_speed_10m": 12.0,
        "cloud_cover": 55.0,
    })


def test_online_features_match_training_features():
    df = frame()
    offline = add_features(df).set_index("ts_utc")[FEATURE_COLS]
    targets = df.tail(48)
    history = df.iloc[:-48][["ts_utc", TARGET]]
    online = build_forecast_features(history, targets).set_index("ts_utc")[FEATURE_COLS]
    pd.testing.assert_frame_equal(online, offline.loc[online.index], check_freq=False)


def test_insufficient_history_is_reported():
    df = frame()
    with pytest.raises(FeatureError, match="not enough history"):
        build_forecast_features(df.iloc[200:-48][["ts_utc", TARGET]], df.tail(48))


def test_targets_must_not_overlap_history():
    df = frame()
    with pytest.raises(FeatureError, match="overlap"):
        build_forecast_features(df[["ts_utc", TARGET]], df.tail(2))


def test_timestamps_must_be_half_hourly():
    df = frame()
    targets = df.tail(1).copy()
    targets["ts_utc"] = targets["ts_utc"] + pd.Timedelta(minutes=7)
    with pytest.raises(FeatureError, match="half-hour"):
        build_forecast_features(df.iloc[:-48][["ts_utc", TARGET]], targets)


def test_fractional_seconds_are_rejected():
    df = frame()
    targets = df.tail(1).copy()
    targets["ts_utc"] = targets["ts_utc"] + pd.Timedelta(milliseconds=500)
    with pytest.raises(FeatureError, match="half-hour"):
        build_forecast_features(df.iloc[:-48][["ts_utc", TARGET]], targets)


def test_huge_timestamp_span_is_rejected_before_building_grid():
    df = frame()
    history = df.iloc[:-48][["ts_utc", TARGET]].copy()
    history.loc[history.index[0], "ts_utc"] = pd.Timestamp("1900-01-01", tz="UTC")
    with pytest.raises(FeatureError, match="span more than"):
        build_forecast_features(history, df.tail(48))

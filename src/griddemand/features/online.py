"""Serving-time feature construction from raw history, sharing the training code.

The original ``/predict`` endpoint expected callers to send all 15 engineered
features (lags, rolling stats, sin/cos hour, weekend flag...). Every client had
to re-implement the feature pipeline, and nothing stopped an inconsistent row
(say ``day_of_week=2`` with ``is_weekend=1``) from reaching the model.

:func:`build_forecast_features` takes what a caller actually has (recent
observed demand, and a weather forecast for the periods to predict) and runs
the same :func:`compute_features` used in training, so the two cannot drift.
"""

from __future__ import annotations

import pandas as pd

from griddemand.features.build import FEATURE_COLS, HORIZON, TARGET, compute_features

WEATHER_COLS = ["temperature_2m", "wind_speed_10m", "cloud_cover"]
# lag_336 reaches back one week; rolling stats need 48 periods ending HORIZON back.
MAX_LOOKBACK = 336
# Upper bound on first-to-last timestamp across history and targets. The API
# accepts at most 2,000 history rows and HORIZON targets, so a contiguous
# request spans ~2,050 periods; anything wider is sparse junk that would make
# compute_features allocate a huge 30-minute grid (memory exhaustion).
MAX_SPAN_PERIODS = 2_100


class FeatureError(ValueError):
    """The supplied history cannot produce complete features for a target."""


def _as_utc(series: pd.Series) -> pd.Series:
    ts = pd.to_datetime(series, utc=True)
    # Comparing with the floored value also catches sub-second parts (".500Z"),
    # which would otherwise miss the 30-minute grid and silently drop a target.
    if (ts != ts.dt.floor("30min")).any():
        raise FeatureError("timestamps must fall exactly on half-hour boundaries")
    return ts


def build_forecast_features(history: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Feature rows for ``targets`` computed from ``history``.

    ``history``: ``ts_utc`` and ``nd_mw`` for observed periods.
    ``targets``: ``ts_utc`` plus the weather columns for each period to forecast.

    Every target needs observed demand from ``MAX_LOOKBACK`` periods before it
    up to ``HORIZON`` periods before it. Returns ``ts_utc`` + ``FEATURE_COLS``.
    """
    if history.empty or targets.empty:
        raise FeatureError("history and targets must both be non-empty")
    hist = history[["ts_utc", TARGET]].copy()
    hist["ts_utc"] = _as_utc(hist["ts_utc"])
    if hist["ts_utc"].duplicated().any():
        raise FeatureError("history has duplicate timestamps")

    tgt = targets[["ts_utc", *WEATHER_COLS]].copy()
    tgt["ts_utc"] = _as_utc(tgt["ts_utc"])
    if tgt["ts_utc"].duplicated().any():
        raise FeatureError("targets have duplicate timestamps")
    if tgt["ts_utc"].isin(hist["ts_utc"]).any():
        raise FeatureError("targets overlap observed history; forecast only unobserved periods")

    first = min(hist["ts_utc"].min(), tgt["ts_utc"].min())
    last = max(hist["ts_utc"].max(), tgt["ts_utc"].max())
    if (last - first) / pd.Timedelta(minutes=30) > MAX_SPAN_PERIODS:
        raise FeatureError(
            f"history and targets span more than {MAX_SPAN_PERIODS} half-hours; "
            "send only the recent history the forecast needs"
        )

    frame = pd.concat([hist, tgt], ignore_index=True).sort_values("ts_utc")
    for col in WEATHER_COLS:
        # Weather only matters on target rows; history rows just need a value.
        frame[col] = frame[col].fillna(0.0)
    feats = compute_features(frame)
    out = feats[feats["ts_utc"].isin(tgt["ts_utc"])][["ts_utc", *FEATURE_COLS]]

    incomplete = out[FEATURE_COLS].isna().any(axis=1)
    if incomplete.any():
        missing = out.loc[incomplete, "ts_utc"].dt.strftime("%Y-%m-%dT%H:%MZ").tolist()
        raise FeatureError(
            f"not enough history for {len(missing)} target(s), e.g. {missing[:3]}: each target "
            f"needs observed demand from {MAX_LOOKBACK} to {HORIZON} half-hours before it"
        )
    return out.reset_index(drop=True)

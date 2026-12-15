from __future__ import annotations

from datetime import datetime

from pydantic import AwareDatetime, BaseModel, Field


class FeatureVector(BaseModel):
    lag_48: float = Field(gt=0, description="Demand (MW) same period yesterday")
    lag_96: float = Field(gt=0, description="Demand (MW) same period 2 days ago")
    lag_336: float = Field(gt=0, description="Demand (MW) same period last week")
    roll_mean_48: float = Field(gt=0, description="Yesterday's mean demand (MW)")
    roll_max_48: float = Field(gt=0, description="Yesterday's max demand (MW)")
    roll_min_48: float = Field(gt=0, description="Yesterday's min demand (MW)")
    hour: float = Field(ge=0, lt=24, description="Local wall-clock hour (0-23.5)")
    day_of_week: int = Field(ge=0, le=6, description="0=Monday .. 6=Sunday")
    is_weekend: int = Field(ge=0, le=1)
    month: int = Field(ge=1, le=12)
    hour_sin: float = Field(ge=-1, le=1)
    hour_cos: float = Field(ge=-1, le=1)
    temperature_2m: float = Field(gt=-30, lt=45, description="National weighted °C")
    wind_speed_10m: float = Field(ge=0, lt=200, description="km/h")
    cloud_cover: float = Field(ge=0, le=100, description="%")


class PredictRequest(BaseModel):
    rows: list[FeatureVector] = Field(min_length=1, max_length=96)


class PredictResponse(BaseModel):
    predictions_mw: list[float]
    n: int
    model_name: str
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool

class DemandObservation(BaseModel):
    ts_utc: AwareDatetime
    nd_mw: float = Field(gt=0, lt=100_000, description="Observed national demand (MW)")


class WeatherForecast(BaseModel):
    ts_utc: AwareDatetime = Field(description="Half-hour period to forecast (UTC)")
    temperature_2m: float = Field(gt=-30, lt=45, description="National weighted °C")
    wind_speed_10m: float = Field(ge=0, lt=200, description="km/h")
    cloud_cover: float = Field(ge=0, le=100, description="%")


class ForecastRequest(BaseModel):
    history: list[DemandObservation] = Field(
        min_length=48, max_length=2_000,
        description="Observed half-hourly demand; must cover 336 to 48 periods before each target",
    )
    # Each target needs observed demand from HORIZON (48) periods before it, so
    # a request can forecast at most the next 48 half-hours past its history.
    targets: list[WeatherForecast] = Field(min_length=1, max_length=48)


class ForecastPoint(BaseModel):
    ts_utc: datetime
    demand_mw: float


class ForecastResponse(BaseModel):
    forecast: list[ForecastPoint]
    model_name: str
    model_version: str

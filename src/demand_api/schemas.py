"""Request and response models.

Timestamps are naive local time, the same convention as the training data.
A timezone-aware value is rejected rather than converted: the service does
not know the system's local zone, and guessing would shift every hour-of-day
feature without any error.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    NaiveDatetime,
    StrictBool,
    StrictInt,
)

MAX_PREDICT_BATCH = 256
MAX_ACTUALS_BATCH = 1000

# Bounds that catch typos such as year 202 or 20120. They also keep the level
# window arithmetic (eight days back) inside what datetime can represent.
_MIN_YEAR = 2000
_MAX_YEAR = 2100


def _check_year(value: datetime) -> datetime:
    if not _MIN_YEAR <= value.year <= _MAX_YEAR:
        raise ValueError(f"year must be between {_MIN_YEAR} and {_MAX_YEAR}")
    return value


def _truncate_to_hour(value: datetime) -> datetime:
    return _check_year(value).replace(minute=0, second=0, microsecond=0)


def _require_whole_hour(value: datetime) -> datetime:
    if value.minute or value.second or value.microsecond:
        raise ValueError("must be the start of an hour, for example 2012-03-05T14:00:00")
    return _check_year(value)


PredictedHour = Annotated[NaiveDatetime, AfterValidator(_truncate_to_hour)]
ObservedHour = Annotated[NaiveDatetime, AfterValidator(_require_whole_hour)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class PredictRequest(_Strict):
    timestamp: PredictedHour = Field(
        description="Hour to predict, naive local time. Minutes and seconds are dropped.",
        examples=["2012-03-05T08:00:00"],
    )
    is_holiday: StrictBool
    weather: StrictInt = Field(
        ge=1, le=4, description="1 clear, 2 mist or cloud, 3 light rain or snow, 4 heavy rain"
    )
    temp_c: float = Field(ge=-40, le=55)
    feels_like_c: float = Field(ge=-60, le=65)
    humidity_pct: float = Field(ge=0, le=100)
    wind_kmh: float = Field(ge=0, le=150)


class DemandLevel(BaseModel):
    value: float = Field(description="The recent_level the model was given.")
    source: Literal["observed", "fallback"]
    hours_observed: int = Field(description="Actuals the store held in the level window.")


class PredictResponse(BaseModel):
    request_id: str
    timestamp: datetime
    predicted_rentals: float
    model_version: str
    demand_level: DemandLevel


class BatchPredictRequest(_Strict):
    items: list[PredictRequest] = Field(min_length=1, max_length=MAX_PREDICT_BATCH)


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]


class Actual(_Strict):
    timestamp: ObservedHour = Field(description="Start of the observed hour, naive local time.")
    rentals: StrictInt = Field(ge=0, le=1_000_000)


class ActualsRequest(_Strict):
    items: list[Actual] = Field(min_length=1, max_length=MAX_ACTUALS_BATCH)


class ActualsResponse(BaseModel):
    stored: int


class Health(BaseModel):
    status: Literal["ok"]


class Readiness(BaseModel):
    status: Literal["ready", "unavailable"]
    reason: str | None = None
    model_version: str | None = None


class ModelInfo(BaseModel):
    model_version: str
    metadata: dict[str, Any]

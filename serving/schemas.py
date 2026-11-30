"""Strict serving contract. Jaimin Ashokkumar Purohit, 2025EM1200262."""

from typing import Annotated
from pydantic import BaseModel, ConfigDict, Field, model_validator

NonnegativeInt = Annotated[int, Field(strict=True, ge=0, le=2147483647)]


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid")
    call_failures: NonnegativeInt | None = None
    complaints: Annotated[int, Field(strict=True, ge=0, le=1)] | None = None
    subscription_months: NonnegativeInt | None = None
    charge_band: Annotated[int, Field(strict=True, ge=0, le=10)] | None = None
    seconds_of_use: NonnegativeInt | None = None
    call_frequency: NonnegativeInt | None = None
    sms_frequency: NonnegativeInt | None = None
    distinct_called_numbers: NonnegativeInt | None = None
    tariff_plan: (
        Annotated[str, Field(strict=True, pattern=r"^[a-z][a-z0-9_]{0,31}$")] | None
    ) = None

    @model_validator(mode="after")
    def require_information(self):
        if all(v is None for v in self.model_dump().values()):
            raise ValueError("At least one feature must be supplied.")
        return self


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    record_id: Annotated[
        str, Field(strict=True, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
    ]
    features: Features


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: list[PredictRequest] = Field(min_length=1, max_length=128)

    @model_validator(mode="after")
    def unique_ids(self):
        if len({r.record_id for r in self.records}) != len(self.records):
            raise ValueError("record_id values must be unique within the batch.")
        return self


class Prediction(BaseModel):
    record_id: str
    risk_score: float = Field(ge=0, le=1, allow_inf_nan=False)
    flag_for_retention: bool
    threshold: float
    model_version: str
    warnings: list[str]

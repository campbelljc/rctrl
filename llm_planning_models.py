# rctrl

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from gen_envs.rct import RCTEnv
from gen_envs.helpers import prettify_ride_name


ride_type_names = [
    prettify_ride_name(ride_data.name) for ride_data in RCTEnv.ride_types
] + ['none']
RideType = Literal[tuple(ride_type_names)]
BuildRideType = Literal[tuple(ride_type_names[:-1])]
ParallelMode = Literal[
    "build",
    "marketing",
    "price_change",
    "hire",
    "fire",
    "no-op",
]
StaffType = Literal["handyman", "mechanic", "security", "entertainer"]
PricePercent = Literal[50, 100, 150]
QueueLineLength = Literal[5, 10, 15]
MarketingCampaignType = Literal["ride_advertising", "park_advertising", "free_ride"]
MAX_PLAN_ACTIONS = 8


class RCTParallelAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    day: int = Field(ge=0)
    remaining_cash: int | None = Field(ge=0)
    modes: list[ParallelMode] = Field(
        min_length=1,
        max_length=5,
        json_schema_extra={"uniqueItems": True},
    )

    build_ride_type: RideType | None
    build_default_price_percent: PricePercent | None
    build_queue_length: QueueLineLength | None
    marketing_campaign_type: MarketingCampaignType | None
    marketing_ride_id: int | None
    price_change_ride_id: int | None
    price_change_default_price_percent: PricePercent | None
    hire_employee_type: StaffType | None
    fire_employee_type: StaffType | None

    @model_validator(mode="after")
    def validate_modes_and_parameters(self):
        selected_modes = set(self.modes)
        if len(selected_modes) != len(self.modes):
            raise ValueError("modes must not contain duplicates")
        if "no-op" in selected_modes and len(selected_modes) != 1:
            raise ValueError("no-op cannot be combined with another mode")

        parameters_by_mode = {
            "build": (
                self.build_ride_type,
                self.build_default_price_percent,
                self.build_queue_length,
            ),
            "marketing": (self.marketing_campaign_type,),
            "price_change": (
                self.price_change_ride_id,
                self.price_change_default_price_percent,
            ),
            "hire": (self.hire_employee_type,),
            "fire": (self.fire_employee_type,),
        }
        for mode_name, parameters in parameters_by_mode.items():
            if mode_name in selected_modes:
                if any(parameter is None for parameter in parameters):
                    raise ValueError(
                        f"mode='{mode_name}' requires all of its parameters"
                    )
                if mode_name == "build" and self.build_ride_type == "none":
                    raise ValueError("mode='build' requires a real ride type")
            elif any(parameter is not None for parameter in parameters):
                raise ValueError(
                    f"parameters for unselected mode='{mode_name}' must be null"
                )
        if "marketing" in selected_modes:
            if self.marketing_campaign_type == "park_advertising":
                if self.marketing_ride_id is not None:
                    raise ValueError("Park advertising must not specify a ride")
            elif self.marketing_ride_id is None or self.marketing_ride_id < 0:
                raise ValueError("Ride campaigns require a nonnegative ride ID")
        elif self.marketing_ride_id is not None:
            raise ValueError("Unselected marketing must not specify a ride")
        return self


class RCTPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actions: list[RCTParallelAction] = Field(max_length=MAX_PLAN_ACTIONS)


class RCTBuildPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ride_type: BuildRideType
    default_price_percent: PricePercent
    queue_length: QueueLineLength


class RCTParkMarketingPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    campaign_type: Literal["park_advertising"]
    ride_id: None


class RCTRideMarketingPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    campaign_type: Literal["ride_advertising", "free_ride"]
    ride_id: int = Field(ge=0)


RCTMarketingPlan = RCTParkMarketingPlan | RCTRideMarketingPlan


class RCTPriceChangePlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ride_id: int = Field(ge=0)
    default_price_percent: PricePercent


class RCTLLMActionWithoutEstimate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    build: RCTBuildPlan | None
    marketing: RCTMarketingPlan | None
    price_change: RCTPriceChangePlan | None
    hire: StaffType | None
    fire: StaffType | None


class RCTLLMAction(RCTLLMActionWithoutEstimate):
    remaining_cash: int = Field(ge=0)


class RCTLLMPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actions: list[RCTLLMAction] = Field(
        min_length=MAX_PLAN_ACTIONS,
        max_length=MAX_PLAN_ACTIONS,
    )


class RCTLLMPlanWithoutEstimate(RCTLLMPlan):
    actions: list[RCTLLMActionWithoutEstimate] = Field(
        min_length=MAX_PLAN_ACTIONS,
        max_length=MAX_PLAN_ACTIONS,
    )


class RCTGoalSelection(BaseModel):
    """Select one of the executor's currently feasible goal candidates."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: int = Field(ge=0, strict=True)
    reason: str = Field(min_length=1, max_length=500)

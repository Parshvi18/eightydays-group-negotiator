from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field


class Member(BaseModel):
    user_id: str
    name: str
    budget_tier: int = Field(ge=1, le=3, description="1=Budget, 2=Mid, 3=Splurge")
    dietary: List[str] = Field(default_factory=list)  # e.g. ["vegan"], ["vegetarian"], ["seafood"]
    walking_pace: str = "moderate"  # relaxed | moderate | fast
    vibe_preferences: List[str] = Field(default_factory=list)


class TripPin(BaseModel):
    pin_id: str
    name: str
    lat: float
    lng: float
    area: str
    category: str  # restaurant | cafe | beach | culture | nightlife | nature
    price_tier: int = Field(ge=1, le=3)
    dietary_tags: List[str] = Field(default_factory=list)
    vibe_tags: List[str] = Field(default_factory=list)
    closed_days: List[str] = Field(default_factory=list)  # e.g. ["Mon"]
    avg_duration_mins: int = 90
    added_by: str
    upvotes: List[str] = Field(default_factory=list)
    vetoes: List[str] = Field(default_factory=list)
    source_note: str = ""


class NegotiateRequest(BaseModel):
    trip_id: str = "trip_goa_2026"
    num_days: int = Field(default=3, ge=1, le=7)
    start_day_of_week: str = "Fri"
    members: List[Member]
    pins: List[TripPin]


class RenegotiateRequest(BaseModel):
    trip_id: str
    instruction: str
    current_request: NegotiateRequest
    current_itinerary: Dict[str, Any]

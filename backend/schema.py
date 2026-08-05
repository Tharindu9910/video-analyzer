"""Structured output schema for a single video analysis.

This module is the source of truth for the analysis shape. The M5 prompt and the
constrained-decoding grammar are both generated from `VideoAnalysis.model_json_schema()`,
so they cannot drift from what we actually validate against.

Imports nothing from the engine. Must stay testable with `mlx_vlm` absent.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# Bump whenever the shape below changes in a way that makes older stored results
# non-comparable. Written into every file in data/results/ so a folder of results
# from different iterations stays interpretable.
SCHEMA_VERSION = 1


# Allowed-value sets are named so the prompt, the grammar and the UI all quote the
# same list rather than three hand-copied ones.
LocationType = Literal["indoor", "outdoor", "mixed", "unknown"]
Weather = Literal[
    "clear", "cloudy", "rain", "snow", "fog", "night", "not_visible", "unknown"
]
CameraMovement = Literal[
    "static", "pan", "tilt", "zoom", "handheld", "tracking", "unknown"
]


class Person(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str  # "adult, medium build, short dark hair"
    clothing: list[str] = Field(default_factory=list)  # ["red jacket", "jeans"]
    activity: str


class Detection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    count: int | None = Field(default=None, ge=0)


class Confidence(BaseModel):
    """Model self-reported confidence, 0.0-1.0. Advisory only.

    Deliberately three named floats rather than `dict[str, float]`: open-ended object
    keys are the construct JSON-schema grammar compilers handle worst, and these are
    exactly the three fields the UI surfaces. They are also the three least reliable
    fields -- `camera_movement` especially, at ~1 fps sampling.
    """

    model_config = ConfigDict(extra="forbid")

    mood: float = Field(ge=0.0, le=1.0)
    weather: float = Field(ge=0.0, le=1.0)
    camera_movement: float = Field(ge=0.0, le=1.0)


class VideoAnalysis(BaseModel):
    """One video's analysis.

    Qwen2.5-VL sees frames only -- it has no audio. `mood`, `weather` and `ocr` are all
    visual inferences, and `ocr` means on-screen/in-frame text, never speech.
    """

    model_config = ConfigDict(extra="forbid")

    summary: str  # 2-4 sentences, human readable
    location: str  # "indoor kitchen", "urban street"
    location_type: LocationType
    environment: str
    mood: str
    actions: list[str] = Field(default_factory=list)  # observed events, chronological
    people: list[Person] = Field(default_factory=list)
    people_count: int = Field(ge=0)
    weather: Weather
    camera_movement: CameraMovement
    objects: list[Detection] = Field(default_factory=list)
    ocr: list[str] = Field(default_factory=list)  # on-screen / in-frame text only
    confidence: Confidence
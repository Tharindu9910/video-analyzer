"""Structured output schema for a single video analysis.

This module is the source of truth for the analysis shape. The M5 prompt and the
constrained-decoding grammar are both generated from `VideoAnalysis.model_json_schema()`,
so they cannot drift from what we actually validate against.

Imports nothing from the engine. Must stay testable with `mlx_vlm` absent.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

# Bump whenever the shape below changes in a way that makes older stored results
# non-comparable. Written into every file in data/results/ so a folder of results
# from different iterations stays interpretable.
# 2: added length bounds to every list and free-text field (M5).
SCHEMA_VERSION = 2

# Length bounds exist to stop degenerate repetition, not because these limits are
# meaningful in themselves. At temperature 0 the model can fall into a loop and
# emit the same phrase until it runs out of tokens — observed on `text.mp4`, which
# tried to transcribe a whole framed poem off a 560 px frame and produced 1200
# tokens of "O'er the rockers red glare" before dying mid-string. Prompt wording
# did not stop it; it just moved the loop from inside one string to the array
# around it. These bounds become `maxLength`/`maxItems` in the JSON schema, which
# llguidance enforces during decoding, so the loop cannot start. See NOTES.md M5.
ShortText = Annotated[str, StringConstraints(max_length=200)]
Sentence = Annotated[str, StringConstraints(max_length=400)]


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

    description: ShortText  # "adult, medium build, short dark hair"
    clothing: list[ShortText] = Field(default_factory=list, max_length=10)
    activity: ShortText


class Detection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: ShortText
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

    summary: Annotated[str, StringConstraints(max_length=1000)]  # 2-4 sentences
    location: ShortText  # "indoor kitchen", "urban street"
    location_type: LocationType
    environment: Sentence
    mood: ShortText
    # observed events, chronological
    actions: list[Sentence] = Field(default_factory=list, max_length=15)
    people: list[Person] = Field(default_factory=list, max_length=25)
    people_count: int = Field(ge=0, le=1000)
    weather: Weather
    camera_movement: CameraMovement
    objects: list[Detection] = Field(default_factory=list, max_length=30)
    # on-screen / in-frame text only. Short fragments — signs, captions, labels —
    # never a transcription of a long passage.
    ocr: list[ShortText] = Field(default_factory=list, max_length=15)
    confidence: Confidence
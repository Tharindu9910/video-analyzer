"""Structured output schema for a single video analysis.

This module is the source of truth for the analysis shape. The M5 prompt and the
constrained-decoding grammar are both generated from `VideoAnalysis.model_json_schema()`,
so they cannot drift from what we actually validate against.

There are two root models and therefore two prompts and two grammars: `VideoAnalysis`
for the main pass, and `ExpressionAnalysis` for the M9 face pass that runs after it.

Imports nothing from the engine. Must stay testable with `mlx_vlm` absent.
"""

from collections import Counter
from dataclasses import dataclass, field
from typing import Annotated, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

# Bump whenever the shape below changes in a way that makes older stored results
# non-comparable. Written into every file in data/results/ so a folder of results
# from different iterations stays interpretable.
# 2: added length bounds to every list and free-text field (M5).
# 3: added ExpressionAnalysis and the `expressions` block in the result file (M9).
SCHEMA_VERSION = 3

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


# --- Advanced expression analysis (M9) ----------------------------------------
#
# A second root model with its own grammar, deliberately NOT extra fields on
# `VideoAnalysis`. That schema is rendered into the main prompt (~2000 tokens) and
# compiled into the main grammar; four more nested models would inflate every
# generation, and the main pass only ever sees 560 px frames — too small to read a
# face well. The face pass gets its own clip at a higher resolution instead.
#
# Qwen2.5-VL produces text, not landmarks. There is no face mesh here and nothing
# below is a measurement: `cues` is the model describing what a region of the face
# is doing, in words. Do not add a field named `landmarks`, `blendshape` or `au_*` —
# it would promise a precision this cannot deliver.

Expression = Literal[
    "neutral", "happy", "sad", "angry", "surprised", "fearful",
    "disgusted", "confused", "focused", "pained", "unknown",
]
HeadPose = Literal[
    "facing_camera", "three_quarter", "profile", "turned_away", "unknown"
]
Gaze = Literal["at_camera", "away", "down", "up", "left", "right", "unknown"]
FaceRegion = Literal[
    "brows", "eyes", "mouth", "jaw", "cheeks", "nose", "forehead"
]


class FaceCue(BaseModel):
    """One region of one face, described. The stand-in for mesh geometry."""

    model_config = ConfigDict(extra="forbid")

    region: FaceRegion
    observation: ShortText  # "brows drawn together and lowered"


class FaceExpression(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Assigned by the model, 1-based. `ExpressionMoment.face_id` refers to it. No
    # attempt is made to join these to `VideoAnalysis.people` — the two come from
    # separate generations over differently-sampled frames, so an index join would
    # be a guess wearing a schema. `position` is what makes them human-linkable.
    face_id: int = Field(ge=1, le=25)
    position: ShortText  # "left of frame, foreground"
    description: ShortText
    dominant_expression: Expression
    secondary_expression: Expression
    intensity: float = Field(ge=0.0, le=1.0)
    head_pose: HeadPose
    gaze: Gaze
    cues: list[FaceCue] = Field(default_factory=list, max_length=6)
    notes: Sentence
    confidence: float = Field(ge=0.0, le=1.0)


class ExpressionMoment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # A frame ORDINAL, not seconds: 0 is the first frame the model was shown. The
    # model can count the frames in front of it; it cannot ground a timestamp. The
    # frontend converts with `frame / effective_fps`, which is exact because the
    # frames are evenly spaced. Bounded by mlx-vlm's 768-frame decoder ceiling
    # (video.DECODER_MAX_FRAMES) — not imported, because the grammar needs a literal
    # and schema.py imports nothing local.
    frame: int = Field(ge=0, le=768)
    face_id: int = Field(ge=1, le=25)
    expression: Expression
    change: ShortText  # "smile broadens"


class ExpressionAnalysis(BaseModel):
    """Per-face expressions and when they change, from the second pass.

    `faces_visible: false` with empty lists is a correct answer for a clip with no
    legible face, not a failed one.
    """

    model_config = ConfigDict(extra="forbid")

    faces_visible: bool
    face_count: int = Field(ge=0, le=25)
    faces: list[FaceExpression] = Field(default_factory=list, max_length=6)
    timeline: list[ExpressionMoment] = Field(default_factory=list, max_length=16)
    overall: Sentence


class ExpressionConsistency(NamedTuple):
    """What the grammar structurally cannot check about an `ExpressionAnalysis`.

    The face grammar is compiled once at startup against fixed literals, so it knows
    nothing about a given clip's frame count, and nothing about which ids the model
    chose to list. These four checks close that gap. They are counted and reported,
    never used to drop data: a timeline the model got slightly wrong is still
    evidence, and quietly deleting it would hide the problem.
    """

    timeline_out_of_range: int
    unknown_face_ids: list[int]
    face_count_mismatch: bool
    duplicate_face_ids: list[int]


def check_expression_consistency(
    parsed: ExpressionAnalysis, n_frames: int
) -> ExpressionConsistency:
    """Lives here, not in `engine.py`, so it is testable with the engine stubbed out.

    The last two checks were added by the NOTES.md M9 fix. Until then the pass
    returned zero faces on every run, so `faces` was always empty and nothing about
    it could be wrong; the first working run immediately returned `face_count: 1`
    alongside two entries that were both `face_id: 1`.
    """
    listed = [f.face_id for f in parsed.faces]
    seen = Counter(listed)
    return ExpressionConsistency(
        timeline_out_of_range=sum(1 for m in parsed.timeline if m.frame >= n_frames),
        unknown_face_ids=sorted({m.face_id for m in parsed.timeline} - set(listed)),
        face_count_mismatch=parsed.face_count != len(parsed.faces),
        duplicate_face_ids=sorted(i for i, n in seen.items() if n > 1),
    )


@dataclass
class FacePass:
    """The face pass's output, plus why it did not produce one.

    Non-fatal by design: a failure here is recorded and rendered, never raised past
    `Engine.analyze`. `raw_text` survives whatever happened (CLAUDE.md hard rule 6).
    """

    status: str  # "ok" | "invalid" | "failed" | "skipped"
    raw_text: str = ""
    parsed: ExpressionAnalysis | None = None
    parse_error: str | None = None
    error: str | None = None  # the non-fatal failure, in words
    prompt_version: str = ""
    n_frames: int = 0
    frame_size: tuple[int, int] = (0, 0)
    effective_fps: float = 0.0
    vision_tokens: int = 0
    generation_tokens: int = 0
    finish_reason: str | None = None
    # The grammar bounds `frame` and `face_id` to fixed literals, so it cannot know
    # this clip's frame count or which ids the model actually listed. These record
    # where it went outside them. Counted, never used to drop data.
    #
    # The first two were written at M9 against a pass that always returned zero
    # faces, so they had nothing to catch. The last two were added when the M9 fix
    # first exercised the non-empty branch and it immediately emitted `face_count: 1`
    # alongside two `faces` entries that were both `face_id: 1`. `unknown_face_ids`
    # only ever checked timeline -> faces; nothing looked at `faces` itself.
    timeline_out_of_range: int = 0
    unknown_face_ids: list[int] = field(default_factory=list)
    face_count_mismatch: bool = False
    duplicate_face_ids: list[int] = field(default_factory=list)


@dataclass
class Result:
    """One analysis: the model's output plus what it cost to get it.

    Lives here rather than in `engine.py` because nothing about it needs `mlx_vlm` —
    and because `tests/test_api.py` stubs the engine out entirely and still has to
    build one of these. It was duplicated there for exactly that reason, with a
    contract test keeping the copies aligned; one definition both sides import is
    simpler and cannot drift at all.

    `raw_text` is always populated, even when parsing fails (CLAUDE.md hard rule 6).
    """

    raw_text: str
    parsed: VideoAnalysis | None
    parse_error: str | None
    prompt_version: str
    n_frames: int
    frame_size: tuple[int, int]
    vision_tokens: int
    prompt_tokens: int
    generation_tokens: int
    finish_reason: str | None
    peak_memory_gb: float
    timings: dict[str, float] = field(default_factory=dict)
    # The M5 signal: which scored fields came back "unknown"/empty. A grammar
    # guarantees structure, not sense, so parse success alone proves nothing.
    unknown_field_names: list[str] = field(default_factory=list)
    # How the frames were chosen. `n_frames` alone cannot distinguish 24 frames
    # sampled out of a 4-minute clip from 24 frames that are the whole clip, and M8
    # compares runs across exactly that difference.
    effective_fps: float = 0.0
    all_frames: bool = False
    # The M9 second pass. Defaulted so anything that builds a `Result` without one —
    # the API tests' stub engine, chiefly — keeps working unchanged.
    faces: FacePass | None = None

    @property
    def ok(self) -> bool:
        return self.parsed is not None

    @property
    def unknown_fraction(self) -> float | None:
        # Imported here, not at module scope: `prompts` imports this module for
        # `VideoAnalysis`, so a top-level import would be circular.
        from backend.prompts import scored_fields

        if self.parsed is None:
            return None
        return len(self.unknown_field_names) / len(scored_fields())
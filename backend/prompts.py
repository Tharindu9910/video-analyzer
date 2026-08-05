"""The prompt, and the diagnostic that tells us whether it works.

Imports only `backend.schema` — no `mlx_vlm` (CLAUDE.md hard rule 1). The grammar
that constrains generation is built in `engine.py` from the same
`VideoAnalysis.model_json_schema()` rendered here, so prompt and grammar cannot drift.

Bump PROMPT_VERSION on any change to the text below. It is stored with every result,
so a folder of results from different iterations stays interpretable.
"""

from __future__ import annotations

import json
from typing import Any

from backend.schema import VideoAnalysis

PROMPT_VERSION = "m5-constrained-5"

# Prepended to the user turn rather than sent as a system message. A separate system
# turn is not usable here: `get_message_json` takes `skip_image_token` and
# `skip_audio_token` but has **no `skip_video_token`**, so every message in a role
# list gets its own `<|video_pad|>`. Two pads for one video makes the Qwen2.5-VL
# processor index past the end of `video_grid_thw`:
#     IndexError: index 1 is out of bounds for axis 0 with size 1
# Same family as the `num_videos` trap in NOTES.md M1 Q2. See NOTES.md M5.
INSTRUCTIONS = (
    "You are a video analyst. You are shown frames sampled from a single video, in "
    "chronological order. Report what is visible in those frames.\n"
    "Reply with one JSON object and nothing else. No prose, no explanation, no "
    "markdown code fences.\n"
    "You cannot hear the video — there is no audio. Judge mood from what you see. "
    "'ocr' means text visible on screen or in the scene, never speech.\n"
    "\n"
    "Fill in every field. \"unknown\" is a last resort, not a default — an analysis "
    "full of \"unknown\" is a failed analysis. Specifically:\n"
    "- summary: 2 to 4 full sentences describing what happens over the whole clip.\n"
    "- location, location_type and environment: always describe something. A "
    "close-up of an object is still somewhere — name the surface, backdrop or room "
    "it sits on, and pick indoor or outdoor accordingly. A studio or tabletop shot "
    "with no sky visible is \"indoor\".\n"
    "- actions: at least three, in the order they happen.\n"
    "- ocr: short pieces of on-screen text only — signs, captions, titles, labels. "
    "At most about eight words per entry. If a long passage of text appears, give "
    "only its title or opening words; never attempt to transcribe all of it.\n"
    "- objects: the notable things you can see, including furniture, surfaces, "
    "clothing items, vehicles, plants and equipment. Give a count only when you can "
    "actually count them, otherwise use null. This list should rarely be empty.\n"
    "- weather: use \"not_visible\" when the scene is indoors or the sky is never "
    "shown. Reserve \"unknown\" for outdoor scenes where you genuinely cannot tell.\n"
    "- camera_movement: choose the closest match rather than \"unknown\". If the "
    "framing barely changes, that is \"static\"; if it drifts and wobbles, that is "
    "\"handheld\". Express your uncertainty in confidence.camera_movement instead.\n"
    "- confidence: your own honest 0.0 to 1.0 estimate for those three fields. Low "
    "numbers are fine and expected — camera movement is genuinely hard to judge from "
    "sampled frames."
)

# One-shot example. Deliberately an indoor domestic scene: none of the three sample
# clips look anything like this, so it teaches the shape without leaking content into
# the M5 unknown-fraction measurement.
ONE_SHOT: dict[str, Any] = {
    "summary": (
        "Two people prepare food together in a small kitchen. One chops vegetables at "
        "the counter while the other stirs a pot on the stove. The scene is busy and "
        "domestic, lit by a window on the left."
    ),
    "location": "domestic kitchen",
    "location_type": "indoor",
    "environment": "small kitchen with wooden counters, tiled backsplash, daylight from a window",
    "mood": "relaxed and busy",
    "actions": [
        "a person chops vegetables on a cutting board",
        "a second person stirs a pot on the stove",
        "the first person scrapes the vegetables into a bowl",
    ],
    "people": [
        {
            "description": "adult with short dark hair",
            "clothing": ["blue apron", "white t-shirt"],
            "activity": "chopping vegetables at the counter",
        },
        {
            "description": "adult with hair tied back",
            "clothing": ["grey jumper"],
            "activity": "stirring a pot at the stove",
        },
    ],
    "people_count": 2,
    "weather": "not_visible",
    "camera_movement": "static",
    "objects": [
        {"label": "cutting board", "count": 1},
        {"label": "saucepan", "count": 2},
        {"label": "vegetable", "count": None},
    ],
    "ocr": ["FRESCO"],
    "confidence": {"mood": 0.7, "weather": 0.2, "camera_movement": 0.8},
}


def json_schema() -> dict[str, Any]:
    """The grammar and the prompt are both generated from this."""
    return VideoAnalysis.model_json_schema()


def build_question() -> str:
    """The one and only user turn. The engine attaches the video to it.

    Field guidance goes first, ahead of the schema. Moving it after the schema and
    example — on the theory that ~2000 tokens of schema dilute it — measurably made
    things worse on `text.mp4` (`actions` emptied out too), so recency is not the
    lever here. What did work was the short imperative at the very end.
    """
    return (
        f"{INSTRUCTIONS}\n\n"
        "Analyze this video and return one JSON object matching this schema:\n\n"
        f"{json.dumps(json_schema(), indent=None, separators=(',', ':'))}\n\n"
        "Here is an example of a correctly filled-in response, for a different video:\n\n"
        f"{json.dumps(ONE_SHOT, indent=None, separators=(',', ':'))}\n\n"
        "Now do the same for the video you were shown. Every shot happens somewhere, "
        "so location, location_type and environment must never be \"unknown\" — "
        "describe the setting even if it is only a plain backdrop or a tabletop. "
        "Reply with the JSON object only."
    )


# --- The M5 signal ------------------------------------------------------------
#
# A grammar guarantees structure, not sense: the model can be forced into perfect
# JSON while answering "unknown" for every scalar and [] for every list. That is
# valid and useless, and a 100% parse rate will never reveal it. This is the number
# that does. See PLAN.md M5.

# Scalars whose "I don't know" value is the literal string "unknown", plus the free
# text fields, where an empty or near-empty answer means the same thing.
_TEXT_FIELDS = ("summary", "location", "environment", "mood")
_ENUM_FIELDS = ("location_type", "weather", "camera_movement")
_LIST_FIELDS = ("actions", "people", "objects", "ocr")


def unknown_fields(analysis: VideoAnalysis) -> list[str]:
    """Which fields came back uninformative. `ocr` is excluded — see below."""
    empty: list[str] = []

    for name in _TEXT_FIELDS:
        value = getattr(analysis, name).strip().lower()
        if not value or value in {"unknown", "n/a", "none"}:
            empty.append(name)

    for name in _ENUM_FIELDS:
        if getattr(analysis, name) == "unknown":
            empty.append(name)

    for name in _LIST_FIELDS:
        # `ocr` is legitimately empty for a video with no on-screen text, and
        # `people`/`people_count` for a video with no people. Counting those as
        # failures would make an honest answer look like a broken prompt, so only
        # `actions` and `objects` — which every video has — are scored.
        if name in ("ocr", "people"):
            continue
        if not getattr(analysis, name):
            empty.append(name)

    return empty


def scored_fields() -> tuple[str, ...]:
    return _TEXT_FIELDS + _ENUM_FIELDS + ("actions", "objects")


def unknown_fraction(analysis: VideoAnalysis) -> float:
    return len(unknown_fields(analysis)) / len(scored_fields())
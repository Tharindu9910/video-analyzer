"""M2 acceptance: a hand-written example round-trips, malformed examples raise.

Deliberately imports only `backend.schema` -- this must pass with mlx_vlm uninstalled.
"""

import json

import pytest
from pydantic import ValidationError

from backend.schema import SCHEMA_VERSION, Confidence, Detection, Person, VideoAnalysis

# A hand-written example of exactly what we expect the model to emit at M5.
# Also serves as the one-shot example the prompt is built from.
VALID_EXAMPLE = {
    "summary": (
        "A person crouches in a sunlit meadow, examining the grass. Several others in "
        "green clothing move through the field behind them. The light is warm and low, "
        "suggesting early morning or late afternoon."
    ),
    "location": "open grass field",
    "location_type": "outdoor",
    "environment": "tall grass meadow under a clear sky, golden low-angle sunlight",
    "mood": "calm",
    "actions": [
        "a person crouches down in the grass",
        "the person reaches toward the ground",
        "a group walks through the field in the background",
    ],
    "people": [
        {
            "description": "adult with long blonde hair",
            "clothing": ["green t-shirt"],
            "activity": "crouching and reaching toward the ground",
        },
        {
            "description": "adult in the background, features not discernible",
            "clothing": ["green jacket"],
            "activity": "walking through the field",
        },
    ],
    "people_count": 2,
    "weather": "clear",
    "camera_movement": "handheld",
    "objects": [
        {"label": "grass", "count": None},
        {"label": "person", "count": 2},
    ],
    "ocr": [],
    "confidence": {"mood": 0.6, "weather": 0.9, "camera_movement": 0.35},
}


def test_valid_example_round_trips():
    parsed = VideoAnalysis.model_validate_json(json.dumps(VALID_EXAMPLE))

    assert parsed.location_type == "outdoor"
    assert parsed.people_count == 2
    assert len(parsed.people) == 2
    assert parsed.people[0].clothing == ["green t-shirt"]
    assert parsed.ocr == []
    assert parsed.confidence.camera_movement == 0.35
    assert parsed.objects[0].count is None

    # Round trip: dumping and re-parsing must be a fixed point.
    again = VideoAnalysis.model_validate_json(parsed.model_dump_json())
    assert again == parsed


def test_lists_default_to_empty_not_none():
    """Plan rule: every list field defaults to [], never None."""
    minimal = {
        "summary": "s",
        "location": "l",
        "location_type": "unknown",
        "environment": "e",
        "mood": "m",
        "people_count": 0,
        "weather": "unknown",
        "camera_movement": "unknown",
        "confidence": {"mood": 0.0, "weather": 0.0, "camera_movement": 0.0},
    }
    parsed = VideoAnalysis.model_validate(minimal)
    assert parsed.actions == []
    assert parsed.people == []
    assert parsed.objects == []
    assert parsed.ocr == []


@pytest.mark.parametrize(
    "mutation, reason",
    [
        ({"location_type": "underwater"}, "value outside the Literal set"),
        ({"weather": "drizzle"}, "plausible-but-not-allowed weather"),
        ({"camera_movement": "dolly"}, "plausible-but-not-allowed movement"),
        ({"people_count": -1}, "negative count"),
        ({"people_count": "two"}, "count as a word, a classic 7B failure"),
        ({"ocr": None}, "None where the plan mandates []"),
        ({"actions": "walked around"}, "bare string where a list is required"),
        ({"confidence": {"mood": 0.5}}, "confidence missing named fields"),
        ({"confidence": {"mood": 1.4, "weather": 0.5, "camera_movement": 0.5}}, "out of 0-1"),
        ({"confidence": {"a": 0.5, "b": 0.5, "c": 0.5}}, "old dict[str, float] shape"),
        ({"summary": None}, "null summary"),
        ({"extra_field": "nope"}, "extra='forbid' must reject unknown keys"),
    ],
)
def test_malformed_examples_raise(mutation, reason):
    bad = {**VALID_EXAMPLE, **mutation}
    with pytest.raises(ValidationError):
        VideoAnalysis.model_validate_json(json.dumps(bad))


def test_missing_required_field_raises():
    bad = {k: v for k, v in VALID_EXAMPLE.items() if k != "summary"}
    with pytest.raises(ValidationError):
        VideoAnalysis.model_validate(bad)


@pytest.mark.parametrize(
    "model, payload",
    [
        (Person, {"description": "d", "activity": "a", "surname": "x"}),
        (Detection, {"label": "cat", "colour": "grey"}),
        (Confidence, {"mood": 0.1, "weather": 0.1, "camera_movement": 0.1, "ocr": 0.1}),
    ],
)
def test_nested_models_forbid_extra(model, payload):
    with pytest.raises(ValidationError):
        model.model_validate(payload)


def test_schema_version_is_set():
    assert isinstance(SCHEMA_VERSION, int) and SCHEMA_VERSION >= 1


def test_json_schema_is_generatable():
    """M5 feeds this to the grammar compiler and renders it into the prompt."""
    js = VideoAnalysis.model_json_schema()
    assert js["additionalProperties"] is False
    # The three Literal sets must survive into the schema as enums, since that is what
    # constrains the model to the allowed values.
    props = js["properties"]
    assert props["location_type"]["enum"] == ["indoor", "outdoor", "mixed", "unknown"]
    assert "clear" in props["weather"]["enum"]
    assert "handheld" in props["camera_movement"]["enum"]
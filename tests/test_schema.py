"""M2 acceptance: a hand-written example round-trips, malformed examples raise.

Deliberately imports only `backend.schema` -- this must pass with mlx_vlm uninstalled.
"""

import json

import pytest
from pydantic import ValidationError

from backend.schema import (
    SCHEMA_VERSION,
    Confidence,
    Detection,
    ExpressionAnalysis,
    ExpressionMoment,
    FaceCue,
    FaceExpression,
    Person,
    VideoAnalysis,
    check_expression_consistency,
)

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


# --- M9: advanced expression analysis ----------------------------------------

VALID_EXPRESSIONS = {
    "faces_visible": True,
    "face_count": 1,
    "faces": [
        {
            "face_id": 1,
            "position": "centre of frame",
            "description": "adult with short hair",
            "dominant_expression": "happy",
            "secondary_expression": "neutral",
            "intensity": 0.55,
            "head_pose": "facing_camera",
            "gaze": "at_camera",
            "cues": [{"region": "mouth", "observation": "corners raised"}],
            "notes": "Smiles throughout the second half.",
            "confidence": 0.4,
        }
    ],
    "timeline": [
        {"face_id": 1, "frame": 0, "expression": "neutral", "change": "resting"},
        {"face_id": 1, "frame": 7, "expression": "happy", "change": "starts smiling"},
    ],
    "overall": "One face, moving from neutral to a clear smile.",
}


def test_expression_example_round_trips():
    parsed = ExpressionAnalysis.model_validate_json(json.dumps(VALID_EXPRESSIONS))

    assert parsed.faces_visible is True
    assert parsed.faces[0].dominant_expression == "happy"
    assert parsed.faces[0].cues[0].region == "mouth"
    # A frame ORDINAL, not seconds. The frontend divides by effective_fps.
    assert parsed.timeline[1].frame == 7

    again = ExpressionAnalysis.model_validate_json(parsed.model_dump_json())
    assert again == parsed


def test_no_faces_is_a_valid_answer():
    """The whole point of `faces_visible`: "nobody legible" must not need a fake face."""
    parsed = ExpressionAnalysis.model_validate(
        {"faces_visible": False, "face_count": 0, "overall": "No faces in this clip."}
    )
    assert parsed.faces == []
    assert parsed.timeline == []


def test_consistency_checks_pass_on_a_well_formed_answer():
    parsed = ExpressionAnalysis.model_validate(VALID_EXPRESSIONS)
    checks = check_expression_consistency(parsed, n_frames=16)

    assert not any(checks)


def test_consistency_catches_a_timeline_ordinal_past_the_last_frame():
    """Measured on the first working run: `frame: 16` on a 16-frame clip.

    The grammar's bound is a fixed `le=768` and cannot know this clip's count.
    """
    parsed = ExpressionAnalysis.model_validate(VALID_EXPRESSIONS)
    parsed.timeline[0].frame = 16

    assert check_expression_consistency(parsed, n_frames=16).timeline_out_of_range == 1
    # ...and is in range for a longer clip. The check is about the clip, not the value.
    assert check_expression_consistency(parsed, n_frames=32).timeline_out_of_range == 0


def test_consistency_catches_a_duplicated_face_id():
    """Also measured on the first working run: `face_count: 1`, two entries, both id 1.

    Nothing caught this before the M9 fix, because `faces` was always empty.
    """
    parsed = ExpressionAnalysis.model_validate(VALID_EXPRESSIONS)
    parsed.faces.append(parsed.faces[0].model_copy())
    checks = check_expression_consistency(parsed, n_frames=16)

    assert checks.duplicate_face_ids == [parsed.faces[0].face_id]
    # The same mutation also desynchronises the model's own count.
    assert checks.face_count_mismatch is True


def test_consistency_catches_a_face_count_that_disagrees_with_the_list():
    parsed = ExpressionAnalysis.model_validate(VALID_EXPRESSIONS)
    parsed.face_count = len(parsed.faces) + 3

    assert check_expression_consistency(parsed, n_frames=16).face_count_mismatch is True


def test_consistency_catches_a_timeline_id_that_was_never_listed():
    parsed = ExpressionAnalysis.model_validate(VALID_EXPRESSIONS)
    parsed.timeline[0].face_id = 9

    assert check_expression_consistency(parsed, n_frames=16).unknown_face_ids == [9]


def test_consistency_is_clean_on_the_no_faces_answer():
    """The empty branch must not read as four defects."""
    parsed = ExpressionAnalysis.model_validate(
        {"faces_visible": False, "face_count": 0, "overall": "No faces in this clip."}
    )

    assert not any(check_expression_consistency(parsed, n_frames=16))


@pytest.mark.parametrize(
    "mutation, reason",
    [
        ({"face_count": -1}, "negative count"),
        # Not "yes"/"no" — pydantic coerces those, so they are not malformed input.
        ({"faces_visible": None}, "null where a bool is required"),
        ({"faces": None}, "None where a list is required"),
        ({"overall": None}, "null overall"),
        ({"extra_field": "nope"}, "extra='forbid' must reject unknown keys"),
        ({"faces": [{**VALID_EXPRESSIONS["faces"][0], "face_id": 0}]}, "face_id is 1-based"),
        ({"faces": [{**VALID_EXPRESSIONS["faces"][0], "intensity": 1.5}]}, "intensity out of 0-1"),
        ({"faces": [{**VALID_EXPRESSIONS["faces"][0], "confidence": -0.1}]}, "confidence below 0"),
        (
            {"faces": [{**VALID_EXPRESSIONS["faces"][0], "dominant_expression": "smug"}]},
            "plausible-but-not-allowed expression",
        ),
        (
            {"faces": [{**VALID_EXPRESSIONS["faces"][0], "head_pose": "upside_down"}]},
            "value outside the HeadPose Literal set",
        ),
        (
            {"faces": [{**VALID_EXPRESSIONS["faces"][0], "cues": [{"region": "ears", "observation": "x"}]}]},
            "ears is not a FaceRegion",
        ),
        ({"timeline": [{**VALID_EXPRESSIONS["timeline"][0], "frame": -1}]}, "negative ordinal"),
        (
            {"timeline": [{**VALID_EXPRESSIONS["timeline"][0], "frame": 3.5}]},
            "a fractional frame is a timestamp in disguise",
        ),
        ({"faces": [VALID_EXPRESSIONS["faces"][0]] * 7}, "over max_length=6"),
        ({"timeline": [VALID_EXPRESSIONS["timeline"][0]] * 17}, "over max_length=16"),
    ],
)
def test_malformed_expressions_raise(mutation, reason):
    bad = {**VALID_EXPRESSIONS, **mutation}
    with pytest.raises(ValidationError):
        ExpressionAnalysis.model_validate_json(json.dumps(bad))


@pytest.mark.parametrize(
    "model, payload",
    [
        (FaceCue, {"region": "brows", "observation": "raised", "weight": 0.5}),
        (
            ExpressionMoment,
            {**VALID_EXPRESSIONS["timeline"][0], "at_s": 1.0},
        ),
        (
            FaceExpression,
            {**VALID_EXPRESSIONS["faces"][0], "landmarks": [[0, 0]]},
        ),
    ],
)
def test_expression_models_forbid_extra(model, payload):
    """`at_s` and `landmarks` specifically: neither is something this can produce."""
    with pytest.raises(ValidationError):
        model.model_validate(payload)


def test_expression_json_schema_is_generatable():
    """Compiled into the face pass's grammar at startup, and rendered into its prompt."""
    js = ExpressionAnalysis.model_json_schema()
    assert js["additionalProperties"] is False

    defs = js["$defs"]
    assert "neutral" in defs["FaceExpression"]["properties"]["dominant_expression"]["enum"]
    assert "profile" in defs["FaceExpression"]["properties"]["head_pose"]["enum"]
    assert "at_camera" in defs["FaceExpression"]["properties"]["gaze"]["enum"]
    assert "brows" in defs["FaceCue"]["properties"]["region"]["enum"]

    # The bounds are what stop the M5 repetition loop, and llguidance only enforces
    # what reaches the schema. Every list and free-text field needs one.
    blob = json.dumps(js)
    assert "maxItems" in blob and "maxLength" in blob
    assert js["properties"]["faces"]["maxItems"] == 6
    assert js["properties"]["timeline"]["maxItems"] == 16
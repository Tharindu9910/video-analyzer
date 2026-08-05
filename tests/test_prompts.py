"""M5: the prompt is well-formed and the unknown-field metric measures what it claims.

Imports only `backend.prompts` / `backend.schema` — must pass with `mlx_vlm` absent.
"""

import json

import pytest

from backend.prompts import (
    INSTRUCTIONS,
    ONE_SHOT,
    PROMPT_VERSION,
    build_question,
    json_schema,
    scored_fields,
    unknown_fields,
    unknown_fraction,
)
from backend.schema import VideoAnalysis

# A fully answered analysis: every scored field informative.
FULL = {
    "summary": "A person walks a dog along a canal path in the late afternoon.",
    "location": "canal towpath",
    "location_type": "outdoor",
    "environment": "narrow paved path beside still water, bare trees, low sun",
    "mood": "quiet and unhurried",
    "actions": ["a person walks along the path", "a dog trots ahead", "the dog stops to sniff"],
    "people": [{"description": "adult in a long coat", "clothing": ["long coat"], "activity": "walking a dog"}],
    "people_count": 1,
    "weather": "clear",
    "camera_movement": "tracking",
    "objects": [{"label": "dog", "count": 1}, {"label": "canal", "count": None}],
    "ocr": [],
    "confidence": {"mood": 0.6, "weather": 0.8, "camera_movement": 0.4},
}

# Structurally perfect and completely uninformative — exactly what a grammar
# guarantees and what parse success alone would not catch.
EMPTY = {
    "summary": "unknown",
    "location": "unknown",
    "location_type": "unknown",
    "environment": "unknown",
    "mood": "unknown",
    "actions": [],
    "people": [],
    "people_count": 0,
    "weather": "unknown",
    "camera_movement": "unknown",
    "objects": [],
    "ocr": [],
    "confidence": {"mood": 0.0, "weather": 0.0, "camera_movement": 0.0},
}


def test_one_shot_example_validates():
    """A malformed example would teach the model the wrong shape."""
    VideoAnalysis.model_validate(ONE_SHOT)


def test_one_shot_example_is_fully_answered():
    """It is also the implicit definition of a good answer."""
    assert unknown_fields(VideoAnalysis.model_validate(ONE_SHOT)) == []


def test_question_contains_the_schema_and_the_example():
    q = build_question()
    assert '"location_type"' in q and '"camera_movement"' in q
    # The enum values must reach the model, not just the field names.
    assert "not_visible" in q
    assert ONE_SHOT["location"] in q
    assert INSTRUCTIONS in q


def test_question_is_valid_json_bearing_text():
    """The schema is embedded as JSON; if it cannot round-trip, neither can the model."""
    schema = json_schema()
    assert json.loads(json.dumps(schema)) == schema
    assert json.loads(json.dumps(ONE_SHOT)) == ONE_SHOT


def test_schema_carries_the_length_bounds_that_stop_repetition_loops():
    """These are what actually stop a degenerate loop — the wording did not."""
    props = json_schema()["properties"]
    assert props["ocr"]["maxItems"] == 15
    assert props["ocr"]["items"]["maxLength"] > 0
    assert props["actions"]["maxItems"] == 15
    assert props["objects"]["maxItems"] == 30
    assert props["summary"]["maxLength"] == 1000


def test_prompt_version_is_set():
    assert PROMPT_VERSION and isinstance(PROMPT_VERSION, str)


# --- The metric ---------------------------------------------------------------


def test_full_answer_scores_zero_unknown():
    assert unknown_fields(VideoAnalysis.model_validate(FULL)) == []
    assert unknown_fraction(VideoAnalysis.model_validate(FULL)) == 0.0


def test_empty_answer_scores_everything_unknown():
    """The failure mode the metric exists to catch: valid JSON, no content."""
    analysis = VideoAnalysis.model_validate(EMPTY)
    assert unknown_fraction(analysis) == 1.0
    assert set(unknown_fields(analysis)) == set(scored_fields())


@pytest.mark.parametrize("blank", ["", "   ", "N/A", "None", "UNKNOWN"])
def test_blank_free_text_counts_as_unknown(blank):
    analysis = VideoAnalysis.model_validate({**FULL, "location": blank})
    assert "location" in unknown_fields(analysis)


def test_empty_ocr_and_people_are_not_penalised():
    """A video with no on-screen text and no people is an honest [] on both.

    Scoring those would make a correct answer look like a broken prompt.
    """
    analysis = VideoAnalysis.model_validate({**FULL, "ocr": [], "people": [], "people_count": 0})
    assert unknown_fields(analysis) == []
    assert "ocr" not in scored_fields() and "people" not in scored_fields()


def test_empty_actions_and_objects_are_penalised():
    """Every video has something happening and something in it."""
    analysis = VideoAnalysis.model_validate({**FULL, "actions": [], "objects": []})
    assert set(unknown_fields(analysis)) == {"actions", "objects"}
"""M5: the prompt is well-formed and the unknown-field metric measures what it claims.

Imports only `backend.prompts` / `backend.schema` — must pass with `mlx_vlm` absent.
"""

import json

import pytest

from backend.prompts import (
    FACE_INSTRUCTIONS,
    FACE_ONE_SHOT,
    FACE_PROMPT_VERSION,
    INSTRUCTIONS,
    ONE_SHOT,
    PROMPT_VERSION,
    build_face_question,
    build_question,
    face_json_schema,
    json_schema,
    scored_fields,
    unknown_fields,
    unknown_fraction,
)
from backend.schema import ExpressionAnalysis, VideoAnalysis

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


# --- M9: the face pass's prompt ------------------------------------------------


def test_face_one_shot_example_validates():
    """A malformed example would teach the model the wrong shape."""
    ExpressionAnalysis.model_validate(FACE_ONE_SHOT)


def test_face_one_shot_is_internally_consistent():
    """It is the model's template for the two rules the grammar cannot enforce."""
    parsed = ExpressionAnalysis.model_validate(FACE_ONE_SHOT)
    assert parsed.face_count == len(parsed.faces)
    listed = {f.face_id for f in parsed.faces}
    assert {m.face_id for m in parsed.timeline} <= listed
    # Ordinals, and inside the count the example's own text claims.
    assert all(m.frame < 16 for m in parsed.timeline)


def test_face_question_states_the_frame_count_and_duration():
    """`timeline[].frame` is an ordinal into these; the model has to be told them."""
    q = build_face_question(16, 12.0)
    assert "16 frames" in q
    assert "12.0 second" in q
    # The upper ordinal, spelled out — the grammar's bound is a fixed 768 and cannot
    # say anything about this clip.
    assert "0 to 15" in q
    assert FACE_INSTRUCTIONS in q
    assert '"dominant_expression"' in q and '"faces_visible"' in q
    assert "three_quarter" in q  # enum values, not just field names


def test_face_question_survives_a_four_frame_clip():
    """MIN_FRAMES is 4; `n - 1` must not go negative or read as a range of one."""
    q = build_face_question(4, 2.0)
    assert "4 frames" in q and "0 to 3" in q


def test_face_schema_carries_the_length_bounds():
    """Same lesson as the main schema: bounds stop the loop, wording does not."""
    js = face_json_schema()
    assert js["properties"]["faces"]["maxItems"] == 6
    assert js["properties"]["timeline"]["maxItems"] == 16
    assert js["properties"]["overall"]["maxLength"] > 0
    assert js["$defs"]["FaceExpression"]["properties"]["cues"]["maxItems"] == 6
    assert json.loads(json.dumps(js)) == js
    assert json.loads(json.dumps(FACE_ONE_SHOT)) == FACE_ONE_SHOT


def test_face_question_does_not_prime_the_model_toward_no_faces():
    """The M9 bug, as a test. See NOTES.md M9 "The fix".

    `faces_visible` is the first field in the schema, so at temperature 0 it is the
    first token generated — committed before the model has described anything. The
    `face-1` wording put three separate nudges toward "false" ahead of that token and
    the pass answered `faces_visible: false` on 13 of 13 real runs, including a 4K
    clip that is nothing but a close-up face. Removing them flipped it on identical
    pixels and an identical grammar.

    The honest guard ("do not invent a face") is not what this forbids; a thumb on
    the scale ahead of the first token is.
    """
    q = build_face_question(16, 12.0)
    lowered = q.lower()
    assert "set faces_visible to false rather than guessing" not in lowered
    assert "that is a correct answer, not a failure" not in lowered
    # The guard itself must survive — without it the failure inverts into invention.
    assert "do not invent a face" in lowered


def test_face_question_spells_out_the_last_ordinal():
    """The de-primed prompt still emitted `frame: 16` on a 16-frame clip once.

    `timeline_out_of_range` caught it, which is why that counter exists. The wording
    names the off-by-one directly rather than only stating the range.
    """
    q = build_face_question(16, 12.0)
    assert "0 to 15" in q
    assert "is 15, not 16" in q


def test_face_prompt_version_is_separate_from_the_main_one():
    """The two passes are tuned independently; a shared version would hide that."""
    assert FACE_PROMPT_VERSION and isinstance(FACE_PROMPT_VERSION, str)
    assert FACE_PROMPT_VERSION != PROMPT_VERSION


def test_face_pass_is_not_scored_by_the_main_metric():
    """The denominator is stored in every result file written since M5.

    Adding face fields here would silently invalidate the M5 baseline and every M8
    comparison against it.
    """
    assert len(scored_fields()) == 9
    assert not any(f.startswith("face") or f == "expressions" for f in scored_fields())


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
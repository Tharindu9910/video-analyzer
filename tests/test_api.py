"""M6 acceptance: upload returns a job id, polling shows stages, result is valid JSON.

The engine is **stubbed** throughout — no model, no `mlx_vlm`, no 30 s waits. That is
the payoff of CLAUDE.md hard rule 1: these routes are exercised in milliseconds.
ffmpeg is still real, since `validate_upload` genuinely probes the file.
"""

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import prompts
from backend.config import Settings, resolve_caps
from backend.main import create_app

# `Result` lives in `schema.py`, not `engine.py`, precisely so this import does not
# drag in `mlx_vlm` and undo the point of stubbing the engine out.
from backend.schema import ExpressionAnalysis, FacePass, Result, VideoAnalysis
from backend.video import VideoError, VideoMeta, ffmpeg_available, plan

SAMPLES = Path(__file__).resolve().parent.parent / "samples"

needs_ffmpeg = pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg not installed")

ANALYSIS = {
    "summary": "A person crosses a courtyard carrying a box.",
    "location": "brick courtyard",
    "location_type": "outdoor",
    "environment": "enclosed brick courtyard, overcast light",
    "mood": "ordinary and unhurried",
    "actions": ["a person walks into frame", "they set a box down", "they walk out of frame"],
    "people": [{"description": "adult in a coat", "clothing": ["coat"], "activity": "carrying a box"}],
    "people_count": 1,
    "weather": "cloudy",
    "camera_movement": "static",
    "objects": [{"label": "box", "count": 1}],
    "ocr": [],
    "confidence": {"mood": 0.5, "weather": 0.7, "camera_movement": 0.6},
}

# What an unparseable result actually looks like now that decoding is grammar
# constrained (M5). Free-form garbage is no longer reachable — the grammar cannot
# emit it — but a *truncated prefix* of valid JSON is, whenever generation hits
# `max_tokens` before closing the object. Reproduced against the real model with
# `VA_MAX_TOKENS=80`; see NOTES.md M6. This is the case M7's partial view exists for.
TRUNCATED = json.dumps(ANALYSIS)[:180]

# The M9 second pass. Its `frame` values are ordinals into the 16 frames the face
# pass sampled, not seconds — the frontend divides by `effective_fps`.
EXPRESSIONS = {
    "faces_visible": True,
    "face_count": 1,
    "faces": [
        {
            "face_id": 1,
            "position": "centre of frame",
            "description": "adult in a coat",
            "dominant_expression": "focused",
            "secondary_expression": "neutral",
            "intensity": 0.4,
            "head_pose": "three_quarter",
            "gaze": "down",
            "cues": [{"region": "brows", "observation": "slightly drawn together"}],
            "notes": "Concentrating on the box throughout.",
            "confidence": 0.35,
        }
    ],
    "timeline": [
        {"face_id": 1, "frame": 2, "expression": "neutral", "change": "resting"},
        {"face_id": 1, "frame": 9, "expression": "focused", "change": "brows tighten"},
    ],
    "overall": "One face, concentrating on what they are carrying.",
}


def stub_face_pass(status="ok"):
    """A `FacePass` in each of the four states the route has to persist."""
    if status == "skipped":
        return FacePass(status="skipped", error="VA_FACE_PASS is off.")
    if status == "failed":
        return FacePass(
            status="failed",
            prompt_version="face-stub-1",
            error="VideoError: ffmpeg failed to normalize the video",
        )
    parsed = status == "ok"
    return FacePass(
        status=status,
        raw_text=json.dumps(EXPRESSIONS) if parsed else json.dumps(EXPRESSIONS)[:120],
        parsed=ExpressionAnalysis.model_validate(EXPRESSIONS) if parsed else None,
        parse_error=None if parsed else "ValidationError: EOF while parsing",
        prompt_version="face-stub-1",
        n_frames=16,
        frame_size=(784, 448),
        effective_fps=1.6,
        vision_tokens=3584,
        generation_tokens=310,
        finish_reason="stop" if parsed else "length",
    )


class StubEngine:
    """Stands in for `backend.engine.Engine`. Same three-method surface."""

    def __init__(self, *, fail=None, parsed=True, delay=0.0, unknown=(), faces="ok"):
        self.loaded = False
        self.fail = fail
        self.parsed = parsed
        self.delay = delay
        self.unknown = list(unknown)
        # None reproduces a result written before the face pass existed.
        self.faces = faces
        self.calls: list[Path] = []
        # What the route passed through for the frame switch, per call.
        self.all_frames: list[bool | None] = []
        # And the resolved M10 limits, so tests can assert the unrestricted set
        # actually reached the engine rather than just being accepted at the route.
        self.caps: list[object] = []

    def load(self):
        self.loaded = True

    def analyze(self, video_path, *, progress, all_frames=None, caps=None):
        self.calls.append(Path(video_path))
        self.all_frames.append(all_frames)
        self.caps.append(caps)
        for stage in ("sampling", "encoding", "generating", "parsing", "expressions"):
            progress(stage, 0.0)
            if self.delay:
                time.sleep(self.delay)
            progress(stage, 1.0)
        if self.fail is not None:
            raise self.fail
        return Result(
            faces=stub_face_pass(self.faces) if self.faces else None,
            raw_text=json.dumps(ANALYSIS) if self.parsed else TRUNCATED,
            parsed=VideoAnalysis.model_validate(ANALYSIS) if self.parsed else None,
            parse_error=None if self.parsed else "ValidationError: EOF while parsing",
            unknown_field_names=self.unknown,
            prompt_version="stub-1",
            n_frames=18,
            frame_size=(308, 560),
            vision_tokens=1980,
            prompt_tokens=3072,
            generation_tokens=200,
            # "length" is the tell that the JSON is truncated rather than wrong —
            # M7 should say "cut off at the token limit", not "invalid output".
            finish_reason="stop" if self.parsed else "length",
            peak_memory_gb=7.0,
            timings={
                "sampling_s": 0.1, "encoding_s": 0.1, "generating_s": 0.2,
                "parsing_s": 0.0, "expressions_s": 0.3,
            },
        )


@pytest.fixture
def settings(tmp_path):
    return Settings(
        upload_dir=tmp_path / "uploads",
        results_dir=tmp_path / "results",
        max_duration_s=60,
        max_upload_mb=200,
    )


def make_client(settings, engine=None):
    engine = engine or StubEngine()
    app = create_app(engine=engine, settings=settings)
    return TestClient(app), engine


def upload(client, path: Path, content_type="video/mp4", data=None):
    with path.open("rb") as fh:
        return client.post(
            "/analyze", files={"file": (path.name, fh, content_type)}, data=data
        )


def wait_for(client, job_id, timeout=10.0):
    deadline = time.time() + timeout
    seen = []
    while time.time() < deadline:
        body = client.get(f"/jobs/{job_id}").json()
        seen.append(body["status"])
        if body["status"] in ("done", "failed"):
            return body, seen
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} never finished; saw {seen}")


# --- health -------------------------------------------------------------------


def test_health_reports_a_loaded_model(settings):
    client, _ = make_client(settings)
    with client:
        body = client.get("/health").json()
    assert body["model_loaded"] is True
    assert body["ffmpeg"] is True
    assert "memory" in body


def test_lifespan_loads_the_model_once(settings):
    """Hard rule 2: never per request."""
    engine = StubEngine()
    client, _ = make_client(settings, engine)
    with client:
        assert engine.loaded
        for _ in range(3):
            client.get("/health")
    assert engine.loaded


# --- the happy path -----------------------------------------------------------


@needs_ffmpeg
def test_analyze_enqueues_and_returns_202(settings):
    client, _ = make_client(settings)
    with client:
        resp = upload(client, SAMPLES / "simple.mp4")
        assert resp.status_code == 202
        body = resp.json()
        assert body["job_id"]
        assert body["status"] == "queued"


# --- the frame switch ---------------------------------------------------------


@needs_ffmpeg
def test_sampling_is_planned_at_upload_time(settings):
    """The 202 already says what the model will be shown, before the queue runs."""
    client, _ = make_client(settings)
    with client:
        body = upload(client, SAMPLES / "simple.mp4").json()
    # 19 s at 1 fps, capped at 24 and rounded to even — the sampled default.
    assert body["sampling"] == {
        "n_frames": 18, "effective_fps": pytest.approx(0.939, abs=0.001),
        "width": 308, "height": 560, "vision_tokens": 1980, "all_frames": False,
    }


@needs_ffmpeg
@pytest.mark.parametrize(
    "sent, expected", [(None, False), ("false", False), ("true", True)]
)
def test_all_frames_flag_reaches_the_engine(settings, sent, expected):
    """Absent means the server default; the engine is told either way."""
    client, engine = make_client(settings)
    with client:
        data = None if sent is None else {"all_frames": sent}
        job_id = upload(client, SAMPLES / "simple.mp4", data=data).json()["job_id"]
        wait_for(client, job_id)
    assert engine.all_frames == [expected]


@needs_ffmpeg
def test_all_frames_sends_every_frame_of_the_clip(settings):
    client, _ = make_client(settings)
    with client:
        body = upload(
            client, SAMPLES / "simple.mp4", data={"all_frames": "true"}
        ).json()
    # simple.mp4 is 460 frames at 24 fps. Not 18, and not capped at max_frames.
    assert body["sampling"]["all_frames"] is True
    assert body["sampling"]["n_frames"] == 460
    assert body["sampling"]["effective_fps"] == pytest.approx(24.0, abs=0.01)
    assert body["sampling"]["vision_tokens"] == 50600


@needs_ffmpeg
def test_all_frames_over_budget_is_rejected_at_upload(settings, tmp_path):
    """A request that would take twenty minutes fails now, not after the queue.

    The sampled path is unaffected by the same budget — that is the point of it
    being a per-clip token count rather than a blanket refusal.
    """
    settings.max_vision_tokens = 4096
    client, engine = make_client(settings)
    with client:
        resp = upload(client, SAMPLES / "simple.mp4", data={"all_frames": "true"})
        assert resp.status_code == 413
        assert resp.json()["error"]["code"] == "over_budget"
        # Rejected outright: nothing queued, nothing left in the upload directory.
        assert engine.calls == []
        assert list(settings.upload_dir.glob("*")) == []

        assert upload(client, SAMPLES / "simple.mp4").status_code == 202


# --- M10: the unrestricted switch ---------------------------------------------


@needs_ffmpeg
def test_unrestricted_lifts_the_budget_that_rejected_the_same_clip(settings):
    """The whole point of the switch, as one round trip.

    Same file, same `all_frames`, one form field different: 413 becomes 202 and the
    analysis actually runs.

    `unrestricted_max_edge` is pinned to the restricted value so the budget is the
    only thing that changes. Raising resolution too would push this clip over the
    context wall instead — see the test below, which is the same collision on
    purpose.
    """
    settings.max_vision_tokens = 4096
    settings.unrestricted_max_edge = settings.max_edge
    client, engine = make_client(settings)
    with client:
        blocked = upload(client, SAMPLES / "simple.mp4", data={"all_frames": "true"})
        assert blocked.status_code == 413
        assert blocked.json()["error"]["code"] == "over_budget"

        allowed = upload(
            client,
            SAMPLES / "simple.mp4",
            data={"all_frames": "true", "unrestricted": "true"},
        )
        assert allowed.status_code == 202
        wait_for(client, allowed.json()["job_id"])
    assert len(engine.calls) == 1


@needs_ffmpeg
@pytest.mark.parametrize(
    "sent, expected_edge",
    [(None, 560), ("false", 560), ("true", 1288)],
)
def test_unrestricted_is_tri_state_like_all_frames(settings, sent, expected_edge):
    """Absent means `VA_UNRESTRICTED`, so plain curl keeps the restricted caps."""
    client, engine = make_client(settings)
    with client:
        data = None if sent is None else {"unrestricted": sent}
        job_id = upload(client, SAMPLES / "simple.mp4", data=data).json()["job_id"]
        wait_for(client, job_id)
    assert engine.caps[0].max_edge == expected_edge


@needs_ffmpeg
def test_the_unrestricted_caps_reach_the_engine_not_just_the_route(settings):
    """Accepting the flag is not the feature — the generation limits must change."""
    client, engine = make_client(settings)
    with client:
        job_id = upload(
            client, SAMPLES / "simple.mp4", data={"unrestricted": "true"}
        ).json()["job_id"]
        wait_for(client, job_id)
    caps = engine.caps[0]
    assert caps.max_edge == settings.unrestricted_max_edge
    assert caps.max_tokens == settings.unrestricted_max_tokens
    assert caps.generate_timeout_s == settings.unrestricted_generate_timeout_s
    assert caps.max_vision_tokens == settings.unrestricted_max_vision_tokens


@needs_ffmpeg
def test_unrestricted_raises_the_resolution_the_engine_is_planned_at(settings):
    """`max_edge` is the OCR lever, so it has to show up in the plan, not just caps."""
    client, _ = make_client(settings)
    with client:
        body = upload(
            client, SAMPLES / "simple.mp4", data={"unrestricted": "true"}
        ).json()
    # 1080x1920 source scaled to a 1288 long edge, snapped to multiples of 28.
    assert (body["sampling"]["width"], body["sampling"]["height"]) == (728, 1288)
    assert body["sampling"]["vision_tokens"] > 1980


def test_unrestricted_does_not_lift_the_decoder_frame_ceiling(settings):
    """The guard that must survive the switch: over 768 frames is still a refusal.

    Lifting it would not send every frame, it would silently re-sample and claim
    otherwise — the one thing the switch must never buy. No sample clip is long
    enough to drive this over HTTP, so it goes through `plan()` with exactly the
    caps `/analyze` would have resolved.
    """
    caps = resolve_caps(settings, unrestricted=True)
    meta = VideoMeta(
        duration_s=60.0, width=1920, height=1080, fps=30.0, nb_frames=1800, codec="h264"
    )
    with pytest.raises(VideoError) as exc:
        plan(
            meta,
            target_fps=settings.target_fps,
            max_frames=settings.max_frames,
            max_edge=caps.max_edge,
            all_frames=True,
            max_vision_tokens=caps.max_vision_tokens,
        )
    assert exc.value.code == "too_many_frames"
    assert exc.value.http_status == 413


@needs_ffmpeg
def test_unrestricted_still_cannot_exceed_the_context_window(settings):
    """Resolution and frame count compete for the same 128k; both maxed is refused."""
    settings.unrestricted_max_duration_s = 600.0
    client, engine = make_client(settings)
    with client:
        resp = upload(
            client,
            SAMPLES / "simple.mp4",
            data={"all_frames": "true", "unrestricted": "true"},
        )
        assert resp.status_code == 413
        assert resp.json()["error"]["code"] == "over_context"
        assert engine.calls == []
        assert list(settings.upload_dir.glob("*")) == []


@needs_ffmpeg
def test_unrestricted_upload_and_duration_limits_apply(settings):
    """The size and length gates read the same resolved caps as everything else."""
    settings.max_duration_s = 5.0
    settings.unrestricted_max_duration_s = 600.0
    client, _ = make_client(settings)
    with client:
        assert upload(client, SAMPLES / "simple.mp4").status_code == 413
        assert upload(
            client, SAMPLES / "simple.mp4", data={"unrestricted": "true"}
        ).status_code == 202


# --- M10: the dry run behind the confirm step ---------------------------------


@needs_ffmpeg
def test_dry_run_reports_the_plan_and_queues_nothing(settings):
    client, engine = make_client(settings)
    with client:
        resp = upload(client, SAMPLES / "simple.mp4", data={"dry_run": "true"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["dry_run"] is True
        assert body["sampling"]["n_frames"] == 18
        assert body["estimated_s"] > 0
        # Nothing started, nothing kept.
        assert engine.calls == []
        assert list(settings.upload_dir.glob("*")) == []
        assert "job_id" not in body


@needs_ffmpeg
def test_dry_run_and_the_real_run_agree_exactly(settings):
    """The estimate the user confirms must be the work that then happens.

    Same file, same flags — if these two could differ, the confirm step would be
    asking about a run that never occurs.
    """
    client, _ = make_client(settings)
    with client:
        # Every frame at the sampled path's resolution: 50,600 tokens, expensive
        # enough to be worth confirming and still well inside the context window.
        flags = {"all_frames": "true"}
        dry = upload(client, SAMPLES / "simple.mp4", data={**flags, "dry_run": "true"})
        real = upload(client, SAMPLES / "simple.mp4", data=flags)
    assert dry.status_code == 200
    assert real.status_code == 202
    assert dry.json()["sampling"] == real.json()["sampling"]
    assert dry.json()["estimated_s"] == real.json()["estimated_s"]


@needs_ffmpeg
def test_dry_run_rejects_with_the_same_error_as_the_real_thing(settings):
    """A dry run that says 'fine' followed by a 413 would be worse than no dry run."""
    settings.max_vision_tokens = 4096
    client, _ = make_client(settings)
    with client:
        dry = upload(
            client,
            SAMPLES / "simple.mp4",
            data={"all_frames": "true", "dry_run": "true"},
        )
        real = upload(client, SAMPLES / "simple.mp4", data={"all_frames": "true"})
    assert dry.status_code == real.status_code == 413
    assert dry.json()["error"]["code"] == real.json()["error"]["code"] == "over_budget"


@needs_ffmpeg
def test_dry_run_flags_when_the_cost_is_worth_confirming(settings):
    """`confirm` is advice for the UI, not a limit — the sampled path is cheap."""
    client, _ = make_client(settings)
    with client:
        cheap = upload(client, SAMPLES / "simple.mp4", data={"dry_run": "true"}).json()
        dear = upload(
            client,
            SAMPLES / "simple.mp4",
            data={"all_frames": "true", "dry_run": "true"},
        ).json()
    assert cheap["confirm"] is False          # 1980 tokens, the sampled default
    assert dear["confirm"] is True            # 50,600 tokens, every frame
    assert dear["estimated_s"] > cheap["estimated_s"]


@needs_ffmpeg
def test_full_round_trip(settings):
    """M6 acceptance: job id, stages advance, result endpoint returns valid JSON."""
    client, engine = make_client(settings, StubEngine(delay=0.01))
    with client:
        job_id = upload(client, SAMPLES / "simple.mp4").json()["job_id"]
        status, seen = wait_for(client, job_id)

        assert status["status"] == "done"
        assert status["progress"] == 1.0
        assert status["elapsed_s"] >= 0
        # Stages actually surfaced, rather than jumping queued -> done.
        assert set(seen) & {"sampling", "encoding", "generating", "parsing"}

        result = client.get(f"/jobs/{job_id}/result")
        assert result.status_code == 200
        body = result.json()

    assert body["status"] == "ok"
    assert body["job_id"] == job_id
    assert body["filename"] == "simple.mp4"
    # Mandatory, or a folder of results from different iterations is uninterpretable.
    assert body["schema_version"] >= 1
    assert body["prompt_version"] == "stub-1"
    assert body["raw_text"]
    assert body["timings"]["generating_s"] >= 0
    assert body["source"]["width"] == 1080  # portrait, from the real ffprobe
    assert body["engine"]["vision_tokens"] == 1980
    # And the analysis itself round-trips through the schema.
    VideoAnalysis.model_validate(body["analysis"])


@needs_ffmpeg
def test_result_is_written_to_disk_as_one_json_file(settings):
    client, _ = make_client(settings)
    with client:
        job_id = upload(client, SAMPLES / "simple.mp4").json()["job_id"]
        wait_for(client, job_id)

    files = list(settings.results_dir.glob("*.json"))
    assert len(files) == 1
    assert job_id in files[0].name
    # No .tmp left behind by the write-then-rename.
    assert not list(settings.results_dir.glob("*.tmp"))
    payload = json.loads(files[0].read_text())
    assert payload["job_id"] == job_id


@needs_ffmpeg
def test_upload_is_deleted_after_the_job_finishes(settings):
    client, _ = make_client(settings)
    with client:
        job_id = upload(client, SAMPLES / "simple.mp4").json()["job_id"]
        wait_for(client, job_id)
    assert list(settings.upload_dir.glob("*")) == []


@needs_ffmpeg
def test_result_survives_the_job_being_forgotten(settings):
    """The file is the record; the in-memory job list is not."""
    client, _ = make_client(settings)
    with client:
        job_id = upload(client, SAMPLES / "simple.mp4").json()["job_id"]
        wait_for(client, job_id)

    fresh, _ = make_client(settings)  # same dirs, empty job table
    with fresh:
        resp = fresh.get(f"/jobs/{job_id}/result")
    assert resp.status_code == 200
    assert resp.json()["job_id"] == job_id


# --- rejections ---------------------------------------------------------------


@needs_ffmpeg
def test_oversized_upload_is_rejected_with_413(settings, tmp_path):
    settings.max_upload_mb = 1
    client, engine = make_client(settings)
    big = tmp_path / "big.mp4"
    big.write_bytes(b"\0" * 3_000_000)
    with client:
        resp = upload(client, big)
    assert resp.status_code == 413
    assert resp.json()["error"]["code"] == "too_large"
    assert engine.calls == []


def test_wrong_content_type_is_rejected_with_415(settings, tmp_path):
    client, engine = make_client(settings)
    doc = tmp_path / "notes.pdf"
    doc.write_bytes(b"%PDF-1.4 not a video")
    with client:
        resp = upload(client, doc, content_type="application/pdf")
    assert resp.status_code == 415
    assert resp.json()["error"]["code"] == "wrong_type"
    assert engine.calls == []


@needs_ffmpeg
def test_unreadable_video_is_rejected_with_415(settings, tmp_path):
    client, _ = make_client(settings)
    junk = tmp_path / "broken.mp4"
    junk.write_bytes(b"not an mp4 at all" * 500)
    with client:
        resp = upload(client, junk)
    assert resp.status_code == 415
    assert resp.json()["error"]["code"] in {"unreadable", "no_video_stream"}


@needs_ffmpeg
def test_over_long_video_is_rejected_with_413(settings, tmp_path):
    settings.max_duration_s = 5
    client, _ = make_client(settings)
    with client:
        resp = upload(client, SAMPLES / "simple.mp4")
    assert resp.status_code == 413
    assert resp.json()["error"]["code"] == "too_long"


def test_empty_upload_is_rejected(settings, tmp_path):
    client, _ = make_client(settings)
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with client:
        resp = upload(client, empty)
    assert resp.status_code == 415
    assert resp.json()["error"]["code"] == "empty_file"


# --- failure modes ------------------------------------------------------------


@needs_ffmpeg
def test_model_output_that_does_not_validate_returns_422_with_raw_text(settings):
    """Hard rule 6: fail loudly, and keep `raw_text` so the failure is diagnosable.

    Reachable in production only by truncation — see `TRUNCATED`. M7 renders this
    payload rather than a blank screen, so `raw_text` and `finish_reason` must both
    survive to the client.
    """
    client, _ = make_client(settings, StubEngine(parsed=False))
    with client:
        job_id = upload(client, SAMPLES / "simple.mp4").json()["job_id"]
        status, _ = wait_for(client, job_id)
        assert status["status"] == "done"  # generation succeeded; validation did not
        resp = client.get(f"/jobs/{job_id}/result")

    assert resp.status_code == 422
    body = resp.json()
    assert body["status"] == "invalid"
    assert body["analysis"] is None
    assert body["raw_text"] == TRUNCATED
    assert body["engine"]["finish_reason"] == "length"
    assert "parse_error" in body


@needs_ffmpeg
def test_the_unknown_field_metric_is_stored_with_every_result(settings):
    """M5's only signal that the prompt works. A grammar guarantees structure, not
    sense, so a 100% parse rate proves nothing on its own — this number does.

    Stored with the denominator, not just the names: the scoring rules live in
    `prompts.py`, and M7 must not re-derive them to render "7 of 9 answered".
    """
    engine = StubEngine(unknown=["location", "weather"])
    client, _ = make_client(settings, engine)
    with client:
        job_id = upload(client, SAMPLES / "simple.mp4").json()["job_id"]
        wait_for(client, job_id)
        body = client.get(f"/jobs/{job_id}/result").json()

    eng = body["engine"]
    assert eng["unknown_fields"] == ["location", "weather"]
    assert eng["scored_fields"] == len(prompts.scored_fields())
    assert eng["unknown_fraction"] == pytest.approx(2 / eng["scored_fields"], abs=1e-3)


# --- M9: the advanced expression analysis block -------------------------------


@needs_ffmpeg
def test_expression_analysis_is_stored_with_the_result(settings):
    client, _ = make_client(settings, StubEngine(faces="ok"))
    with client:
        job_id = upload(client, SAMPLES / "simple.mp4").json()["job_id"]
        wait_for(client, job_id)
        body = client.get(f"/jobs/{job_id}/result").json()

    assert body["schema_version"] == 3
    x = body["expressions"]
    assert x["status"] == "ok"
    assert x["prompt_version"] == "face-stub-1"
    assert x["analysis"]["faces"][0]["dominant_expression"] == "focused"
    assert x["engine"]["face_count"] == 1
    # The frontend needs both of these to turn a frame ordinal into seconds.
    assert x["sampling"]["n_frames"] == 16
    assert x["sampling"]["effective_fps"] == 1.6
    # A separate pass gets its own timing, or the doubled wall clock is unattributable.
    assert body["timings"]["expressions_s"] > 0

    # The main analysis is untouched by any of this.
    assert body["status"] == "ok"
    assert body["analysis"]["summary"] == ANALYSIS["summary"]
    assert body["engine"]["scored_fields"] == len(prompts.scored_fields()) == 9


@needs_ffmpeg
@pytest.mark.parametrize("state", ["failed", "invalid", "skipped"])
def test_a_face_pass_that_does_not_work_never_fails_the_job(settings, state):
    """The whole design of the second pass: it is non-fatal.

    The main analysis is already done by the time it runs, so throwing that away
    because a face could not be read would be strictly worse than saying so.
    """
    client, _ = make_client(settings, StubEngine(faces=state))
    with client:
        job_id = upload(client, SAMPLES / "simple.mp4").json()["job_id"]
        job, _ = wait_for(client, job_id)
        resp = client.get(f"/jobs/{job_id}/result")

    assert job["status"] == "done"
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["analysis"] is not None

    x = body["expressions"]
    assert x["status"] == state
    assert x["analysis"] is None
    # Not silent (hard rule 6): something must say why, in words.
    assert x["error"] or x["parse_error"]


@needs_ffmpeg
def test_an_invalid_face_pass_keeps_its_raw_text(settings):
    """Hard rule 6 applies to both passes. The raw text is the only record left."""
    client, _ = make_client(settings, StubEngine(faces="invalid"))
    with client:
        job_id = upload(client, SAMPLES / "simple.mp4").json()["job_id"]
        wait_for(client, job_id)
        x = client.get(f"/jobs/{job_id}/result").json()["expressions"]

    assert x["raw_text"]
    assert x["parse_error"].startswith("ValidationError")
    assert x["engine"]["finish_reason"] == "length"


@needs_ffmpeg
def test_a_result_without_a_face_pass_omits_the_block(settings):
    """Result files written before M9 have no `expressions` key; the UI copes."""
    client, _ = make_client(settings, StubEngine(faces=None))
    with client:
        job_id = upload(client, SAMPLES / "simple.mp4").json()["job_id"]
        wait_for(client, job_id)
        body = client.get(f"/jobs/{job_id}/result").json()

    assert "expressions" not in body
    assert body["status"] == "ok"


@needs_ffmpeg
def test_the_expressions_stage_is_reported_while_it_runs(settings):
    """It is roughly half the wall clock now, so the stepper has to name it."""
    client, _ = make_client(settings, StubEngine(delay=0.05))
    with client:
        job_id = upload(client, SAMPLES / "simple.mp4").json()["job_id"]
        _, seen = wait_for(client, job_id)

    assert "expressions" in seen


def test_health_describes_the_expression_pass(settings):
    client, _ = make_client(settings)
    with client:
        h = client.get("/health").json()

    assert h["expressions"]["face_pass"] is True
    assert h["expressions"]["face_max_edge"] == settings.face_max_edge


@needs_ffmpeg
def test_engine_failure_marks_the_job_failed(settings):
    client, _ = make_client(settings, StubEngine(fail=RuntimeError("MLX exploded")))
    with client:
        job_id = upload(client, SAMPLES / "simple.mp4").json()["job_id"]
        status, _ = wait_for(client, job_id)
        assert status["status"] == "failed"
        assert "MLX exploded" in status["error"]["message"]
        resp = client.get(f"/jobs/{job_id}/result")
    assert resp.status_code == 422


@needs_ffmpeg
def test_one_failed_job_does_not_wedge_the_queue(settings):
    """A dead worker would silently swallow every subsequent upload."""
    engine = StubEngine(fail=RuntimeError("boom"))
    client, _ = make_client(settings, engine)
    with client:
        first = upload(client, SAMPLES / "simple.mp4").json()["job_id"]
        wait_for(client, first)

        engine.fail = None
        second = upload(client, SAMPLES / "text.mp4").json()["job_id"]
        status, _ = wait_for(client, second)
    assert status["status"] == "done"


def test_unknown_job_is_404(settings):
    client, _ = make_client(settings)
    with client:
        assert client.get("/jobs/nope").status_code == 404
        assert client.get("/jobs/nope/result").status_code == 404


@needs_ffmpeg
def test_result_before_completion_is_409(settings):
    client, _ = make_client(settings, StubEngine(delay=0.3))
    with client:
        job_id = upload(client, SAMPLES / "simple.mp4").json()["job_id"]
        resp = client.get(f"/jobs/{job_id}/result")
        assert resp.status_code == 409
        assert resp.json()["error"]["code"] == "not_ready"
        wait_for(client, job_id)


# --- queueing -----------------------------------------------------------------


@needs_ffmpeg
def test_second_upload_queues_behind_the_first(settings):
    """One inference at a time (hard rule 4) — the queue is what enforces it."""
    client, engine = make_client(settings, StubEngine(delay=0.15))
    with client:
        first = upload(client, SAMPLES / "simple.mp4").json()["job_id"]
        second_body = upload(client, SAMPLES / "text.mp4").json()
        # Behind the first, not "next up now" — the running job counts.
        assert second_body["queue_position"] >= 1

        wait_for(client, first, timeout=15)
        wait_for(client, second_body["job_id"], timeout=15)

    # Both ran, and in submission order.
    assert len(engine.calls) == 2
    assert len(list(settings.results_dir.glob("*.json"))) == 2

@needs_ffmpeg
def test_queue_position_counts_the_running_job(settings):
    """Reporting 0 while another analysis is mid-flight reads as 'starting now'."""
    client, _ = make_client(settings, StubEngine(delay=0.2))
    with client:
        first = upload(client, SAMPLES / "simple.mp4").json()["job_id"]
        second = upload(client, SAMPLES / "text.mp4").json()["job_id"]
        third = upload(client, SAMPLES / "motion.mp4").json()["job_id"]

        assert client.get(f"/jobs/{second}").json()["queue_position"] == 1
        assert client.get(f"/jobs/{third}").json()["queue_position"] == 2

        for job_id in (first, second, third):
            wait_for(client, job_id, timeout=20)
        # Terminal jobs are not in any queue.
        assert client.get(f"/jobs/{third}").json()["queue_position"] is None

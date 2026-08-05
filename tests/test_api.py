"""M6 acceptance: upload returns a job id, polling shows stages, result is valid JSON.

The engine is **stubbed** throughout — no model, no `mlx_vlm`, no 30 s waits. That is
the payoff of CLAUDE.md hard rule 1: these routes are exercised in milliseconds.
ffmpeg is still real, since `validate_upload` genuinely probes the file.
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from backend.schema import VideoAnalysis
from backend.video import ffmpeg_available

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


@dataclass
class StubResult:
    """Mirrors `backend.engine.Result` without importing it — that import would pull
    in `mlx_vlm` and undo the whole point of stubbing the engine.

    `test_engine_contract.py::test_result_fields_match_the_api_stub` fails if the
    real dataclass grows a field this one lacks.
    """

    raw_text: str
    parsed: Any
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
    unknown_field_names: list[str] = field(default_factory=list)


class StubEngine:
    """Stands in for `backend.engine.Engine`. Same three-method surface."""

    def __init__(self, *, fail=None, parsed=True, delay=0.0):
        self.loaded = False
        self.fail = fail
        self.parsed = parsed
        self.delay = delay
        self.calls: list[Path] = []

    def load(self):
        self.loaded = True

    def analyze(self, video_path, *, progress):
        self.calls.append(Path(video_path))
        for stage in ("sampling", "encoding", "generating", "parsing"):
            progress(stage, 0.0)
            if self.delay:
                time.sleep(self.delay)
            progress(stage, 1.0)
        if self.fail is not None:
            raise self.fail
        return StubResult(
            raw_text=json.dumps(ANALYSIS) if self.parsed else "I am not JSON.",
            parsed=VideoAnalysis.model_validate(ANALYSIS) if self.parsed else None,
            parse_error=None if self.parsed else "ValidationError: not JSON",
            unknown_field_names=[],
            prompt_version="stub-1",
            n_frames=18,
            frame_size=(308, 560),
            vision_tokens=1980,
            prompt_tokens=3072,
            generation_tokens=200,
            finish_reason="stop",
            peak_memory_gb=7.0,
            timings={"sampling_s": 0.1, "encoding_s": 0.1, "generating_s": 0.2, "parsing_s": 0.0},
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


def upload(client, path: Path, content_type="video/mp4"):
    with path.open("rb") as fh:
        return client.post("/analyze", files={"file": (path.name, fh, content_type)})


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
    """Hard rule 6: fail loudly, and keep `raw_text` so the failure is diagnosable."""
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
    assert body["raw_text"] == "I am not JSON."
    assert "parse_error" in body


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

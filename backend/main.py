"""FastAPI app. Localhost, single user, no auth (CLAUDE.md).

Inference takes 30-120 s, so `POST /analyze` enqueues and returns 202 immediately.
That is what makes the progress bar in M7 real rather than a fake timer.

`backend.engine` is imported **inside** `lifespan`, not at module scope, so importing
this module does not pull in `mlx_vlm` — the routes stay testable with the engine
stubbed out (CLAUDE.md hard rule 1). `create_app(engine=...)` is how tests inject one.

There is no listing endpoint and no database. See "OUT OF SCOPE" in PLAN.md.
"""

from __future__ import annotations

import logging
import shutil
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend import prompts, store
from backend.config import Settings, get_settings, resolve_caps
from backend.jobs import FAILED, Job, JobQueue
from backend.video import (
    DECODER_MAX_FRAMES,
    HARD_MAX_VISION_TOKENS,
    VideoError,
    plan,
    require_ffmpeg,
    validate_upload,
)

log = logging.getLogger(__name__)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


def error(code: str, message: str, status: int) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


def create_app(engine: Any | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # ffmpeg is a hard dependency. Fail with a readable message at startup, not
        # with a stack trace on the first upload (CLAUDE.md).
        require_ffmpeg()

        eng = engine
        if eng is None:
            from backend.engine import Engine  # local: keeps mlx_vlm out of import

            eng = Engine(settings.model_path, settings=settings)
        # Once, at startup. Never per request (hard rule 2).
        t0 = time.perf_counter()
        eng.load()
        log.info("engine ready in %.1fs", time.perf_counter() - t0)

        def analyze(path: Path, progress, options: dict[str, Any]):
            return eng.analyze(
                path,
                progress=progress,
                all_frames=options.get("all_frames"),
                caps=options.get("caps"),
            )

        queue = JobQueue(analyze, on_finish=lambda job: _persist(job, settings))
        queue.start()

        app.state.engine = eng
        app.state.queue = queue
        app.state.settings = settings
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        settings.results_dir.mkdir(parents=True, exist_ok=True)
        try:
            yield
        finally:
            await queue.stop()

    app = FastAPI(title="Video Analyzer", lifespan=lifespan)

    @app.exception_handler(VideoError)
    async def _video_error(request: Request, exc: VideoError):
        return error(exc.code, exc.message, exc.http_status)

    @app.post("/analyze", status_code=202)
    async def analyze(
        request: Request,
        file: UploadFile = File(...),
        # Opt-in per request: send every frame instead of sampling at `target_fps`.
        # Absent means the server default (`VA_ALL_FRAMES`), so plain
        # `curl -F file=@clip.mp4` keeps working unchanged.
        all_frames: bool | None = Form(default=None),
        # Same tri-state, for the M10 switch that lifts the policy caps. Absent means
        # `VA_UNRESTRICTED`. It does not lift DECODER_MAX_FRAMES or the context
        # window — `plan()` still refuses those, with `too_many_frames` and
        # `over_context` respectively.
        unrestricted: bool | None = Form(default=None),
        # Plan the work, report what it would cost, enqueue nothing. Runs the
        # identical validate -> plan path, so the estimate the UI confirms against
        # and the run it starts can never disagree.
        dry_run: bool = Form(default=False),
    ):
        s: Settings = request.app.state.settings
        queue: JobQueue = request.app.state.queue
        if not getattr(request.app.state.engine, "loaded", False):
            return error("model_not_loaded", "The model is not loaded yet.", 503)

        # Resolved once, here. Nothing below this line knows a mode exists — it all
        # reads numbers off `caps`.
        caps = resolve_caps(s, s.unrestricted if unrestricted is None else unrestricted)

        name = Path(file.filename or "upload.mp4").name
        dest = s.upload_dir / f"{int(time.time() * 1000)}-{name}"
        try:
            written = await _save_upload(file, dest, caps.max_upload_mb)
        except VideoError as exc:
            dest.unlink(missing_ok=True)
            return error(exc.code, exc.message, exc.http_status)
        if written == 0:
            dest.unlink(missing_ok=True)
            return error("empty_file", "The uploaded file is empty.", 415)

        try:
            meta = validate_upload(
                dest,
                content_type=file.content_type,
                max_duration_s=caps.max_duration_s,
                max_upload_mb=caps.max_upload_mb,
            )
        except VideoError as exc:
            dest.unlink(missing_ok=True)
            return error(exc.code, exc.message, exc.http_status)

        every_frame = s.all_frames if all_frames is None else all_frames
        # Decide the sampling here, not just in the engine: a request that cannot be
        # executed — "every frame" of a clip with more frames than the decoder will
        # accept — should be a rejection now, while the user is still looking at the
        # upload, rather than a job that waits in a queue to fail. `normalize()`
        # recomputes the identical plan; this is pure arithmetic over the probe.
        try:
            sampling = plan(
                meta,
                target_fps=s.target_fps,
                max_frames=s.max_frames,
                max_edge=caps.max_edge,
                all_frames=every_frame,
                max_vision_tokens=caps.max_vision_tokens,
            )
        except VideoError as exc:
            dest.unlink(missing_ok=True)
            return error(exc.code, exc.message, exc.http_status)

        if dry_run:
            # Everything above already happened — the upload was saved, probed and
            # planned — so this is the real answer, not a guess. Drop the file and
            # let the client decide whether to pay for it.
            dest.unlink(missing_ok=True)
            return JSONResponse(
                {
                    "dry_run": True,
                    "sampling": sampling.model_dump(),
                    "estimated_s": _estimate_s(sampling.vision_tokens, s),
                    "confirm": sampling.vision_tokens > s.confirm_above_vision_tokens,
                },
                status_code=200,
            )

        job = queue.submit(
            name,
            dest,
            extra={
                "source": {
                    "duration_s": round(meta.duration_s, 3),
                    "width": meta.width,
                    "height": meta.height,
                    "fps": round(meta.fps, 3),
                    "codec": meta.codec,
                },
                "sampling": sampling.model_dump(),
            },
            options={"all_frames": every_frame, "caps": caps},
        )
        return {
            "job_id": job.id,
            "status": job.status,
            "queue_position": queue.position(job.id),
            # So the UI can say "573 frames, 63,140 vision tokens, this will take a
            # while" before the wait rather than after it.
            "sampling": sampling.model_dump(),
            "estimated_s": _estimate_s(sampling.vision_tokens, s),
        }

    @app.get("/jobs/{job_id}")
    async def job_status(request: Request, job_id: str):
        queue: JobQueue = request.app.state.queue
        job = queue.get(job_id)
        if job is None:
            return error("not_found", f"No job {job_id}.", 404)
        body: dict[str, Any] = {
            "job_id": job.id,
            "filename": job.filename,
            "status": job.status,
            "progress": round(job.progress, 3),
            "elapsed_s": round(job.elapsed_s, 2),
            "queue_position": queue.position(job.id),
            "created_at": job.created_at.isoformat(),
        }
        if job.status == FAILED:
            body["error"] = {"code": job.error_code, "message": job.error_message}
        return body

    @app.get("/jobs/{job_id}/result")
    async def job_result(request: Request, job_id: str):
        s: Settings = request.app.state.settings
        queue: JobQueue = request.app.state.queue
        job = queue.get(job_id)

        if job is None:
            # Survives a restart: the file is the record, the job list is not.
            stored = store.load(s.results_dir, job_id)
            if stored is None:
                return error("not_found", f"No job {job_id}.", 404)
            return stored

        if not job.done:
            return error(
                "not_ready",
                f"Job {job_id} is still {job.status}.",
                409,
            )
        if job.status == FAILED:
            return error(job.error_code or "analysis_failed", job.error_message or "", 422)

        stored = store.load(s.results_dir, job_id)
        if stored is None:
            return error("not_found", f"No stored result for job {job_id}.", 404)
        if stored.get("status") != "ok":
            # Model output that did not validate. The raw text is in the payload —
            # that is the point of keeping it (hard rule 6).
            return JSONResponse(stored, status_code=422)
        return stored

    @app.get("/health")
    async def health(request: Request):
        s: Settings = request.app.state.settings
        engine_obj = getattr(request.app.state, "engine", None)
        body = {
            "model_loaded": bool(getattr(engine_obj, "loaded", False)),
            "model_path": str(s.model_path),
            "ffmpeg": _ffmpeg_ok(),
            "memory": _memory(),
            # M7 does a client-side size check before uploading, so it needs the
            # numbers the server would reject on. The server still enforces them —
            # this only saves a doomed 200 MB POST.
            "limits": {
                "max_upload_mb": s.max_upload_mb,
                "max_duration_s": s.max_duration_s,
            },
            # The frame switch renders from these: its default position, and what the
            # sampled path costs so the UI can say what "every frame" is instead of.
            "sampling": {
                "target_fps": s.target_fps,
                "max_frames": s.max_frames,
                "all_frames": s.all_frames,
                "max_vision_tokens": s.max_vision_tokens,
                "max_edge": s.max_edge,
            },
            # Both cap sets, so the M10 switch can state what it actually changes and
            # the client-side prechecks can use whichever set is currently selected.
            # `hard_max_vision_tokens` is the wall neither set moves.
            "unrestricted": {
                "default": s.unrestricted,
                "max_upload_mb": s.unrestricted_max_upload_mb,
                "max_duration_s": s.unrestricted_max_duration_s,
                "max_edge": s.unrestricted_max_edge,
                "max_vision_tokens": s.unrestricted_max_vision_tokens,
                "max_tokens": s.unrestricted_max_tokens,
                "generate_timeout_s": s.unrestricted_generate_timeout_s,
                "confirm_above_vision_tokens": s.confirm_above_vision_tokens,
                "decoder_max_frames": DECODER_MAX_FRAMES,
                "hard_max_vision_tokens": HARD_MAX_VISION_TOKENS,
            },
            # So the expression section can describe itself — and say why it is
            # missing when the pass is off — instead of hardcoding the numbers.
            "expressions": {
                "face_pass": s.face_pass,
                "face_max_frames": s.face_max_frames,
                "face_max_edge": s.face_max_edge,
            },
        }
        return body

    if FRONTEND_DIR.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

    return app


# --- helpers ------------------------------------------------------------------


def _estimate_s(tokens: int, s: Settings) -> float:
    """Rough wall clock for a run of this size. Display only — never a limit.

    Quadratic in vision tokens: prefill dominates the run and attention is quadratic,
    so a straight line fitted at the sampled path underestimates every-frame runs by
    3x. Measured 21 s / 90 s / 693 s at 1,980 / 10,764 / 50,600 tokens on this
    machine (NOTES.md M10). The UI renders "roughly N minutes" — precision beyond
    that would claim more than a three-point fit on one laptop can support.
    """
    k = tokens / 1000.0
    return round(s.estimate_fixed_s + s.estimate_s_per_ktok * k + s.estimate_s_per_ktok2 * k * k, 1)


async def _save_upload(file: UploadFile, dest: Path, max_upload_mb: float) -> int:
    """Stream to disk, aborting once over the limit.

    Reading the whole upload before checking its size would let a 4 GB post decide
    how much memory this process uses.
    """
    limit = int(max_upload_mb * 1024 * 1024)
    written = 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            written += len(chunk)
            if written > limit:
                raise VideoError(
                    "too_large",
                    f"File exceeds the {max_upload_mb:.0f} MB limit.",
                    http_status=413,
                )
            out.write(chunk)
    return written


def _persist(job: Job, settings: Settings) -> None:
    """Write the result file. Called on the worker once a job reaches a terminal state."""
    result = job.result
    parsed = getattr(result, "parsed", None)
    if job.status == FAILED:
        status = "failed"
    elif parsed is None:
        status = "invalid"  # generated, but did not validate
    else:
        status = "ok"

    extra = dict(job.extra)
    if result is not None:
        extra["engine"] = {
            "n_frames": result.n_frames,
            "frame_size": list(result.frame_size),
            "effective_fps": round(result.effective_fps, 3),
            "all_frames": result.all_frames,
            "vision_tokens": result.vision_tokens,
            "prompt_tokens": result.prompt_tokens,
            "generation_tokens": result.generation_tokens,
            "finish_reason": result.finish_reason,
            "peak_memory_gb": round(result.peak_memory_gb, 2),
            # The M5 signal, stored per result so M7 can show it and M8 can compare
            # across prompt versions. The names alone are not enough — the UI would
            # have to re-derive the denominator, and the scoring rules live in
            # prompts.py. See PLAN.md M5.
            "unknown_fields": result.unknown_field_names,
            "scored_fields": len(prompts.scored_fields()),
            "unknown_fraction": (
                None
                if result.unknown_fraction is None
                else round(result.unknown_fraction, 3)
            ),
        }
    # The M9 face pass. Shaped like the top-level record on purpose — status,
    # analysis, raw_text, sampling, engine — so the frontend reads it the same way it
    # reads the main result. Absent entirely on results written before M9.
    fp = getattr(result, "faces", None)
    if fp is not None:
        extra["expressions"] = {
            "status": fp.status,
            "prompt_version": fp.prompt_version,
            "analysis": fp.parsed.model_dump() if fp.parsed is not None else None,
            # Kept whatever happened, exactly as for the main pass (hard rule 6).
            "raw_text": fp.raw_text,
            "parse_error": fp.parse_error,
            "error": fp.error,
            "sampling": {
                "n_frames": fp.n_frames,
                "frame_size": list(fp.frame_size),
                # The frontend divides `timeline[].frame` by this to get seconds.
                "effective_fps": round(fp.effective_fps, 3),
                "vision_tokens": fp.vision_tokens,
            },
            "engine": {
                "generation_tokens": fp.generation_tokens,
                "finish_reason": fp.finish_reason,
                "face_count": fp.parsed.face_count if fp.parsed is not None else 0,
                "timeline_out_of_range": fp.timeline_out_of_range,
                "unknown_face_ids": fp.unknown_face_ids,
                "face_count_mismatch": fp.face_count_mismatch,
                "duplicate_face_ids": fp.duplicate_face_ids,
            },
        }

    if job.status == FAILED:
        extra["error"] = {"code": job.error_code, "message": job.error_message}
    if result is not None and getattr(result, "parse_error", None):
        extra["parse_error"] = result.parse_error

    try:
        job.result_path = store.save(
            settings.results_dir,
            job_id=job.id,
            filename=job.filename,
            created_at=job.created_at,
            duration_s=job.elapsed_s,
            status=status,
            prompt_version=getattr(result, "prompt_version", "unknown"),
            raw_text=getattr(result, "raw_text", ""),
            analysis=parsed.model_dump() if parsed is not None else None,
            timings=getattr(result, "timings", {}) or {},
            extra=extra,
        )
    except Exception:
        log.exception("could not write result for job %s", job.id)


def _ffmpeg_ok() -> bool:
    try:
        require_ffmpeg()
        return True
    except VideoError:
        return False


def _memory() -> dict[str, float]:
    usage = shutil.disk_usage(Path.cwd())
    body = {"disk_free_gb": round(usage.free / 1e9, 1)}
    try:
        import mlx.core as mx

        body["peak_gb"] = round(mx.get_peak_memory() / 1e9, 2)
    except ImportError:
        pass
    return body


app = create_app()
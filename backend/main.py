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

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend import store
from backend.config import Settings, get_settings
from backend.jobs import FAILED, Job, JobQueue
from backend.video import VideoError, require_ffmpeg, validate_upload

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

        def analyze(path: Path, progress):
            return eng.analyze(path, progress=progress)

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
    async def analyze(request: Request, file: UploadFile = File(...)):
        s: Settings = request.app.state.settings
        queue: JobQueue = request.app.state.queue
        if not getattr(request.app.state.engine, "loaded", False):
            return error("model_not_loaded", "The model is not loaded yet.", 503)

        name = Path(file.filename or "upload.mp4").name
        dest = s.upload_dir / f"{int(time.time() * 1000)}-{name}"
        try:
            written = await _save_upload(file, dest, s.max_upload_mb)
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
                max_duration_s=s.max_duration_s,
                max_upload_mb=s.max_upload_mb,
            )
        except VideoError as exc:
            dest.unlink(missing_ok=True)
            return error(exc.code, exc.message, exc.http_status)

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
                }
            },
        )
        return {
            "job_id": job.id,
            "status": job.status,
            "queue_position": queue.position(job.id),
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
        }
        return body

    if FRONTEND_DIR.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

    return app


# --- helpers ------------------------------------------------------------------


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
            "vision_tokens": result.vision_tokens,
            "prompt_tokens": result.prompt_tokens,
            "generation_tokens": result.generation_tokens,
            "finish_reason": result.finish_reason,
            "peak_memory_gb": round(result.peak_memory_gb, 2),
            "unknown_fields": result.unknown_field_names,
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
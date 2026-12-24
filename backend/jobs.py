"""In-process job queue: one `asyncio.Queue`, exactly one worker task.

Imports no engine (CLAUDE.md hard rule 1) — the analysis callable is injected, so
this is testable with `mlx_vlm` absent and with a stub that finishes instantly.

One worker is not a placeholder for a pool. MLX generation is single-inference-only
on 24 GB (hard rule 4), so the queue *is* the concurrency control: the engine's own
lock would otherwise just make requests block invisibly inside the executor.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger(__name__)

# `queued` then the engine's own four stages, then a terminal state.
QUEUED = "queued"
DONE = "done"
FAILED = "failed"
TERMINAL = (DONE, FAILED)


@dataclass
class Job:
    id: str
    filename: str
    upload_path: Path
    created_at: datetime
    status: str = QUEUED
    progress: float = 0.0
    started_at: float | None = None
    finished_at: float | None = None
    error_code: str | None = None
    error_message: str | None = None
    result: Any | None = None
    result_path: Path | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    # Per-request analysis switches, passed through to the injected `analyze`. Kept
    # apart from `extra` (which is only ever written to the result file) because the
    # worker acts on these.
    options: dict[str, Any] = field(default_factory=dict)

    @property
    def elapsed_s(self) -> float:
        if self.started_at is None:
            return 0.0
        return (self.finished_at or time.perf_counter()) - self.started_at

    @property
    def done(self) -> bool:
        return self.status in TERMINAL


class JobQueue:
    """Single-worker queue. `analyze` is called in a thread — it is blocking."""

    def __init__(
        self,
        analyze: Callable[[Path, Callable[[str, float], None], dict[str, Any]], Any],
        *,
        on_finish: Callable[[Job], None] | None = None,
    ) -> None:
        self._analyze = analyze
        self._on_finish = on_finish
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._jobs: dict[str, Job] = {}
        # Insertion-ordered ids still waiting, so queue position is answerable.
        self._pending: list[str] = []
        self._running: str | None = None
        self._worker: asyncio.Task | None = None

    # --- lifecycle ------------------------------------------------------------

    def start(self) -> None:
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run(), name="job-worker")

    async def stop(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            try:
                await self._worker
            except asyncio.CancelledError:
                pass
            self._worker = None

    # --- api ------------------------------------------------------------------

    def submit(
        self,
        filename: str,
        upload_path: Path,
        extra: dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
    ) -> Job:
        # `extra` and `options` are passed in rather than assigned afterwards so the
        # worker cannot observe a half-populated job.
        job = Job(
            id=uuid.uuid4().hex[:12],
            filename=filename,
            upload_path=upload_path,
            created_at=datetime.now(timezone.utc),
            extra=dict(extra or {}),
            options=dict(options or {}),
        )
        self._jobs[job.id] = job
        self._pending.append(job.id)
        self._queue.put_nowait(job.id)
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def position(self, job_id: str) -> int | None:
        """How many jobs must finish before this one starts. None once terminal.

        The currently running job counts, so a job submitted while another is mid
        analysis reports 1, not 0. Reporting 0 there is technically "next to run"
        and reads to a waiting user as "starting now".
        """
        if job_id == self._running:
            return 0
        try:
            ahead = self._pending.index(job_id)
        except ValueError:
            return None
        return ahead + (1 if self._running is not None else 0)

    # --- worker ---------------------------------------------------------------

    async def _run(self) -> None:
        while True:
            job_id = await self._queue.get()
            job = self._jobs[job_id]
            try:
                self._pending.remove(job_id)
            except ValueError:
                pass
            self._running = job_id
            try:
                await self._process(job)
            except asyncio.CancelledError:
                raise
            except Exception:
                # A crash here would kill the worker and silently wedge every
                # subsequent job. Never let that happen.
                log.exception("job %s crashed outside the analysis", job.id)
                _fail(job, "internal", "The job failed unexpectedly.")
            finally:
                self._running = None
                self._queue.task_done()

    async def _process(self, job: Job) -> None:
        job.started_at = time.perf_counter()

        def progress(stage: str, fraction: float) -> None:
            # Called from the worker thread. Plain attribute writes only — they are
            # atomic under the GIL and the reader tolerates a stale value.
            job.status = stage
            job.progress = fraction

        try:
            # `analyze` is blocking MLX work. Off the event loop, or polling stalls
            # for the whole 30-120 s and the progress bar is a lie.
            job.result = await asyncio.to_thread(
                self._analyze, job.upload_path, progress, job.options
            )
            job.status = DONE
            job.progress = 1.0
        except Exception as exc:
            log.exception("job %s failed", job.id)
            _fail(job, getattr(exc, "code", "analysis_failed"), str(exc))
        finally:
            job.finished_at = time.perf_counter()
            job.upload_path.unlink(missing_ok=True)
            if self._on_finish is not None:
                try:
                    self._on_finish(job)
                except Exception:
                    log.exception("on_finish hook failed for job %s", job.id)


def _fail(job: Job, code: str, message: str) -> None:
    job.status = FAILED
    job.error_code = code
    job.error_message = message
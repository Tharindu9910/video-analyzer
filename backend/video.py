"""Probing, upload validation, and ffmpeg normalization.

Deliberately imports no `mlx_vlm` (CLAUDE.md hard rule 1) — everything here is
testable with the engine absent, using ffmpeg alone.

The output of `normalize()` is built so the engine consumes it *without resampling
or rescaling*: the temp mp4 holds exactly `n_frames` frames at exactly
`effective_fps`, so `load_video(path, fps=effective_fps)` returns those same frames
at those same dimensions. That is why `normalize()` returns the fps and frame count
alongside the path — the engine cannot reconstruct them and must not guess.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from pydantic import BaseModel

# --- Constants mirroring mlx_vlm.utils.load_video -----------------------------
# load_video quantizes its frame count to a multiple of `frame_factor` (2) and
# refuses fewer than `min_frames` (4). We pre-round to those so the engine gets
# exactly the frame count we planned rather than a silently reduced one. Verified
# against mlx-vlm 0.6.10 — see NOTES.md M1 Q4. video.py must not import mlx_vlm,
# hence the duplicated numbers.
FRAME_FACTOR = 2
MIN_FRAMES = 4

# --- Constant mirroring the Qwen2.5-VL video processor ------------------------
# Its `_smart_resize_video` rounds both edges to a multiple of
# `patch_size * merge_size` = 14 * 2 = 28 before patching, and raises outright if
# either edge is below that. Scaling to a multiple of 28 here means ffmpeg does the
# resize once, with a good filter, and the processor's own resize is a no-op — any
# multiple of 28 is a fixed point of its rounding. Otherwise every frame gets
# resampled a second time, bilinearly, after ffmpeg already did the work.
# engine.py asserts this against the live processor at load time.
SIZE_FACTOR = 28

# "I don't know what this is" content types. Not a claim that the file is not a
# video, so they go to ffprobe rather than being rejected on the header.
GENERIC_CONTENT_TYPES = frozenset(
    {"application/octet-stream", "binary/octet-stream", "application/x-binary"}
)

# ffmpeg/ffprobe wall-clock ceilings. A hung ffmpeg must fail, not wedge the queue.
PROBE_TIMEOUT_S = 30
NORMALIZE_TIMEOUT_S = 180


class VideoError(Exception):
    """A rejected or unprocessable video.

    Carries the HTTP status M6 should return, so routes map errors without
    re-deriving the reason.
    """

    def __init__(self, code: str, message: str, http_status: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status


class VideoMeta(BaseModel):
    """What ffprobe found. Dimensions are *display* dimensions."""

    duration_s: float
    width: int
    height: int
    fps: float
    codec: str
    nb_frames: int | None = None
    has_audio: bool = False
    rotation: int = 0


class NormalizedVideo(BaseModel):
    """A temp clip prepared for the engine. The caller deletes `path`."""

    path: Path
    n_frames: int
    effective_fps: float
    width: int
    height: int
    source: VideoMeta


# --- ffmpeg availability ------------------------------------------------------


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def require_ffmpeg() -> None:
    """Fail at startup with a readable message, not a stack trace (CLAUDE.md)."""
    missing = [b for b in ("ffmpeg", "ffprobe") if shutil.which(b) is None]
    if missing:
        raise VideoError(
            "ffmpeg_missing",
            f"{' and '.join(missing)} not found on PATH. Install with: brew install ffmpeg",
            http_status=503,
        )


# --- Probing ------------------------------------------------------------------


def _parse_rate(rate: str | None) -> float:
    """ffprobe reports frame rates as the string "num/den"."""
    if not rate:
        return 0.0
    num, _, den = rate.partition("/")
    try:
        d = float(den) if den else 1.0
        return float(num) / d if d else 0.0
    except ValueError:
        return 0.0


def probe(path: Path) -> VideoMeta:
    require_ffmpeg()
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=PROBE_TIMEOUT_S)
    except subprocess.TimeoutExpired as exc:
        raise VideoError(
            "probe_timeout",
            f"ffprobe did not finish within {PROBE_TIMEOUT_S}s — the file is likely corrupt.",
            http_status=415,
        ) from exc

    if proc.returncode != 0:
        raise VideoError(
            "unreadable", "ffprobe could not read this file as a video.", http_status=415
        )
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise VideoError("unreadable", "ffprobe returned no usable metadata.", 415) from exc

    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise VideoError("no_video_stream", "This file contains no video stream.", 415)

    # Duration can live on the stream or only on the container.
    duration = video.get("duration") or data.get("format", {}).get("duration")
    if duration is None:
        raise VideoError("unreadable", "Could not determine the video duration.", 415)

    width, height = int(video["width"]), int(video["height"])

    # A display-matrix rotation of +/-90 means the coded dimensions are transposed
    # relative to what a player (and ffmpeg's autorotate) actually shows. Scale
    # decisions must use the displayed dimensions or portrait phone clips come out
    # sideways and mis-sized.
    rotation = 0
    for sd in video.get("side_data_list", []):
        if "rotation" in sd:
            rotation = int(round(float(sd["rotation"])))
    if rotation == 0:
        tag = video.get("tags", {}).get("rotate")
        if tag:
            rotation = int(round(float(tag)))
    rotation %= 360
    if rotation in (90, 270):
        width, height = height, width

    nb = video.get("nb_frames")
    return VideoMeta(
        duration_s=float(duration),
        width=width,
        height=height,
        fps=_parse_rate(video.get("avg_frame_rate")) or _parse_rate(video.get("r_frame_rate")),
        codec=video.get("codec_name", "unknown"),
        nb_frames=int(nb) if nb is not None else None,
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
        rotation=rotation,
    )


# --- Upload validation --------------------------------------------------------


def validate_upload(
    path: Path,
    *,
    content_type: str | None,
    max_duration_s: float,
    max_upload_mb: float,
) -> VideoMeta:
    """Reject before any decoding happens. Raises `VideoError`, returns the meta."""
    # The header is a hint, not the authority — ffprobe below is. Reject only types
    # that positively claim to be something else, and let the generic binary types
    # through: `curl -F file=@clip.mp4` sends `application/octet-stream`, and so do
    # several browsers for less common containers. Rejecting those would fail the
    # plain-curl case in PLAN.md M6 while doing nothing for actual safety.
    if content_type and not (
        content_type.startswith("video/") or content_type in GENERIC_CONTENT_TYPES
    ):
        raise VideoError(
            "wrong_type",
            f"Expected a video file, got content type {content_type!r}.",
            http_status=415,
        )

    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > max_upload_mb:
        raise VideoError(
            "too_large",
            f"File is {size_mb:.0f} MB, over the {max_upload_mb:.0f} MB limit.",
            http_status=413,
        )

    meta = probe(path)  # also the "unreadable by ffprobe" rejection

    if meta.duration_s > max_duration_s:
        raise VideoError(
            "too_long",
            f"Video is {meta.duration_s:.1f}s, over the {max_duration_s:.0f}s limit.",
            http_status=413,
        )

    # Below MIN_FRAMES the engine's decoder raises instead of returning frames, so
    # catch it here where the message can say something useful.
    if meta.duration_s <= 0 or (meta.nb_frames is not None and meta.nb_frames < MIN_FRAMES):
        raise VideoError(
            "too_short",
            f"Video is too short to analyze — at least {MIN_FRAMES} frames are needed.",
            http_status=415,
        )

    return meta


# --- Sampling plan (pure, no ffmpeg) -----------------------------------------


def plan_sampling(duration_s: float, target_fps: float, max_frames: int) -> tuple[int, float]:
    """Return `(n_frames, effective_fps)`.

    At `target_fps` a long clip would exceed `max_frames`; rather than truncating to
    the first `max_frames` we lower the rate so the sample still spans the whole
    duration. `n_frames` is rounded down to a multiple of FRAME_FACTOR and floored
    at MIN_FRAMES so the engine's decoder returns exactly this many frames.
    """
    if duration_s <= 0:
        raise VideoError("too_short", "Video has no duration.", http_status=415)

    n = int(duration_s * target_fps)
    n = min(n, max_frames)
    n -= n % FRAME_FACTOR
    n = max(n, MIN_FRAMES)
    return n, n / duration_s


def target_size(width: int, height: int, max_edge: int) -> tuple[int, int]:
    """Scale the longest edge to about `max_edge`, preserving aspect as far as the
    grid allows. Never upscales the long edge.

    Both edges are rounded to a multiple of SIZE_FACTOR, which is what the video
    processor would do anyway — doing it here means it happens once, in ffmpeg,
    instead of again in a second bilinear pass. 28 is even, so yuv420p is satisfied
    as a side effect.

    Quantizing to 28 can nudge the short edge by up to half a patch block, so a
    320x240 clip becomes 308x252 rather than 320x240. That distortion is inherent to
    the model's patch grid, not something this function introduces: pass 320x240
    through untouched and the processor produces the same 308x252, just with a worse
    resampling filter.
    """
    scale = min(1.0, max_edge / max(width, height))
    w = max(SIZE_FACTOR, round(width * scale / SIZE_FACTOR) * SIZE_FACTOR)
    h = max(SIZE_FACTOR, round(height * scale / SIZE_FACTOR) * SIZE_FACTOR)
    return w, h


# --- Normalization ------------------------------------------------------------


def normalize(
    path: Path,
    *,
    target_fps: float,
    max_frames: int,
    max_edge: int,
    meta: VideoMeta | None = None,
) -> NormalizedVideo:
    """Transcode to a temp mp4 holding exactly the frames the engine should see.

    The caller is responsible for deleting the returned path.
    """
    require_ffmpeg()
    meta = meta or probe(path)
    n_frames, effective_fps = plan_sampling(meta.duration_s, target_fps, max_frames)
    width, height = target_size(meta.width, meta.height, max_edge)

    fd, tmp = tempfile.mkstemp(prefix="va_norm_", suffix=".mp4")
    os.close(fd)
    out = Path(tmp)

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(path),
        "-an",  # Qwen2.5-VL has no audio; dropping it saves bytes and decode time
        "-vf", f"fps={effective_fps:.9f},scale={width}:{height}",
        "-frames:v", str(n_frames),
        # Without an explicit output rate the mp4 muxer rejects the fractional
        # timebase that a sub-1 fps stream produces ("Not yet implemented").
        "-r", f"{effective_fps:.9f}",
        "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
        "-pix_fmt", "yuv420p",
        str(out),
    ]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=NORMALIZE_TIMEOUT_S
        )
    except subprocess.TimeoutExpired as exc:
        out.unlink(missing_ok=True)
        raise VideoError(
            "normalize_timeout",
            f"ffmpeg did not finish within {NORMALIZE_TIMEOUT_S}s.",
            http_status=422,
        ) from exc

    if proc.returncode != 0 or not out.exists() or out.stat().st_size == 0:
        out.unlink(missing_ok=True)
        detail = (proc.stderr or "").strip().splitlines()
        raise VideoError(
            "normalize_failed",
            f"ffmpeg failed to normalize the video: {detail[-1] if detail else 'no output'}",
            http_status=422,
        )

    return NormalizedVideo(
        path=out,
        n_frames=n_frames,
        effective_fps=effective_fps,
        width=width,
        height=height,
        source=meta,
    )
"""Probing, upload validation, and ffmpeg normalization.

Deliberately imports no `mlx_vlm` (CLAUDE.md hard rule 1) — everything here is
testable with the engine absent. Probing and encoding go through ffmpeg/ffprobe;
`normalize()` also opens its own output with OpenCV directly (not through
mlx_vlm) to re-verify the frame count against the same `cv2.CAP_PROP_FRAME_COUNT`
property `load_video()` will read later, rather than trusting ffprobe's `nb_frames`
tag, which is a metadata estimate and can silently disagree with OpenCV's own
count at the fractional, sub-1 fps rates this pipeline produces.

The output of `normalize()` is built so the engine consumes it *without resampling
or rescaling*: the temp mp4 holds exactly `n_frames` frames at exactly
`effective_fps`, and the engine reads those same frames at those same dimensions.
That is why `normalize()` returns the fps and frame count alongside the path — the
engine cannot reconstruct them and must not guess. It passes `n_frames` to the
decoder outright rather than letting it re-derive a count from the rate, which is
float arithmetic that quietly loses two frames; see `engine._prepare`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
from pydantic import BaseModel

from backend.config import CONTEXT_LIMIT, CONTEXT_RESERVE_TOKENS

# --- Constants mirroring mlx_vlm.utils.load_video -----------------------------
# load_video quantizes its frame count to a multiple of `frame_factor` (2) and
# refuses fewer than `min_frames` (4). We pre-round to those so the engine gets
# exactly the frame count we planned rather than a silently reduced one. Verified
# against mlx-vlm 0.6.10 — see NOTES.md M1 Q4. video.py must not import mlx_vlm,
# hence the duplicated numbers.
FRAME_FACTOR = 2
MIN_FRAMES = 4
# The other end of the same clamp: `load_video(max_frames=768)`, and there is no way
# to raise it from here — `prepare_inputs` calls `load_video(path, fps=...)` and
# forwards nothing else, so a longer clip is *uniformly re-sampled* down to 768
# rather than refused. That silently turns "every frame" back into sampling, so
# `plan()` rejects above this instead of letting it happen. All three constants are
# checked against the live signature by engine._assert_contract.
DECODER_MAX_FRAMES = 768

# --- Constant mirroring the Qwen2.5-VL video processor ------------------------
# Its `_smart_resize_video` rounds both edges to a multiple of
# `patch_size * merge_size` = 14 * 2 = 28 before patching, and raises outright if
# either edge is below that. Scaling to a multiple of 28 here means ffmpeg does the
# resize once, with a good filter, and the processor's own resize is a no-op — any
# multiple of 28 is a fixed point of its rounding. Otherwise every frame gets
# resampled a second time, bilinearly, after ffmpeg already did the work.
# engine.py asserts this against the live processor at load time.
SIZE_FACTOR = 28

# `temporal_patch_size` — two adjacent frames are packed into one patch, so the token
# cost of a clip is halved along time. Also asserted against the live processor.
TEMPORAL_PATCH_SIZE = 2

# "I don't know what this is" content types. Not a claim that the file is not a
# video, so they go to ffprobe rather than being rejected on the header.
GENERIC_CONTENT_TYPES = frozenset(
    {"application/octet-stream", "binary/octet-stream", "application/x-binary"}
)

# The second thing no caller may raise, and the reason `max_vision_tokens=0` no
# longer means "no check at all". Over this the model does not fail — mRoPE
# positions run past what the weights were trained on and it answers fluently and
# wrongly, which is the one outcome this app must never produce. `unrestricted`
# raises the *policy* budget up to exactly here and no further. See config.py.
HARD_MAX_VISION_TOKENS = CONTEXT_LIMIT - CONTEXT_RESERVE_TOKENS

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


class SamplingPlan(BaseModel):
    """What the engine will be handed, decided before any decoding happens.

    Pure arithmetic over the probe result, so `/analyze` can compute it at upload
    time and reject an impossible request in milliseconds instead of at the end of a
    queue. `normalize()` computes the same plan and executes it.
    """

    n_frames: int
    effective_fps: float
    width: int
    height: int
    vision_tokens: int
    all_frames: bool = False


class NormalizedVideo(BaseModel):
    """A temp clip prepared for the engine. The caller deletes `path`."""

    path: Path
    n_frames: int
    effective_fps: float
    width: int
    height: int
    source: VideoMeta
    all_frames: bool = False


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


def plan_sampling(
    duration_s: float,
    target_fps: float,
    max_frames: int,
    *,
    all_frames: bool = False,
    source_fps: float = 0.0,
    source_nb_frames: int | None = None,
) -> tuple[int, float]:
    """Return `(n_frames, effective_fps)`.

    At `target_fps` a long clip would exceed `max_frames`; rather than truncating to
    the first `max_frames` we lower the rate so the sample still spans the whole
    duration. `n_frames` is rounded down to a multiple of FRAME_FACTOR and floored
    at MIN_FRAMES so the engine's decoder returns exactly this many frames.

    With `all_frames`, both knobs are bypassed: every frame the source holds goes to
    the model at the source's own rate. `target_fps` and `max_frames` are ignored
    (the caller still passes them; nothing here silently half-applies them). The
    frame count is still rounded down to FRAME_FACTOR — an odd count is not
    representable, the decoder would drop the last frame either way, and saying 300
    when the model sees 300 is the whole point of this function.
    """
    if duration_s <= 0:
        raise VideoError("too_short", "Video has no duration.", http_status=415)

    if all_frames:
        # nb_frames when the container reports it, since duration * fps is a rounding
        # away from the truth in both directions; over-asking makes ffmpeg produce
        # fewer frames than promised, which the engine then reads as re-sampling.
        if source_nb_frames:
            n = source_nb_frames
        elif source_fps > 0:
            n = int(duration_s * source_fps)
        else:
            raise VideoError(
                "unreadable",
                "Could not determine the frame rate, so 'every frame' has no meaning "
                "for this file. Turn it off to sample instead.",
                http_status=415,
            )
    else:
        n = min(int(duration_s * target_fps), max_frames)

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


def vision_tokens(n_frames: int, width: int, height: int) -> int:
    """Tokens the vision tower will hand the language model for this clip.

    Frames pair up along time (TEMPORAL_PATCH_SIZE) and each 28x28 block of pixels
    becomes one token after the 2x2 merge, so the whole clip costs
    `n * w * h / (28 * 28 * 2)`. Exact, not an estimate — engine.py derives the same
    number from the real grid and the two agree (18 frames at 308x560 -> 1980).

    This is the quantity that decides whether an analysis takes 40 s or 20 minutes,
    which is why `plan()` budgets on it rather than on the frame count.
    """
    return (n_frames * width * height) // (SIZE_FACTOR * SIZE_FACTOR * TEMPORAL_PATCH_SIZE)


def _largest_edge_within(n_frames: int, src_width: int, src_height: int) -> int:
    """The biggest `max_edge` that keeps `n_frames` inside HARD_MAX_VISION_TOKENS.

    Advice for the `over_context` message, not a decision — `plan()` refuses rather
    than quietly resizing to this. Solves `n * w * h / 1568 <= HARD` for the scale
    factor, then steps down until `target_size`'s rounding-to-nearest-28 agrees;
    rounding up on either edge can otherwise put the answer back over the line.
    """
    if n_frames <= 0 or src_width <= 0 or src_height <= 0:
        return SIZE_FACTOR
    budget_px = HARD_MAX_VISION_TOKENS * SIZE_FACTOR * SIZE_FACTOR * TEMPORAL_PATCH_SIZE
    scale = (budget_px / n_frames / (src_width * src_height)) ** 0.5
    edge = min(max(src_width, src_height), max(src_width, src_height) * scale)
    edge = int(edge // SIZE_FACTOR) * SIZE_FACTOR
    while edge > SIZE_FACTOR:
        w, h = target_size(src_width, src_height, edge)
        if vision_tokens(n_frames, w, h) <= HARD_MAX_VISION_TOKENS:
            break
        edge -= SIZE_FACTOR
    return max(edge, SIZE_FACTOR)


def plan(
    meta: VideoMeta,
    *,
    target_fps: float,
    max_frames: int,
    max_edge: int,
    all_frames: bool = False,
    max_vision_tokens: int = 0,
) -> SamplingPlan:
    """Decide the whole sampling plan, and refuse one that cannot be executed.

    Pure — no ffmpeg, no decoding. `normalize()` calls this and then carries it out;
    `/analyze` calls it at upload time so an over-budget request is a 413 in
    milliseconds rather than a job that fails after waiting in a queue.

    Three separate refusals, each with its own code, because only one of them is
    something the caller can turn off:

    - `too_many_frames` — over DECODER_MAX_FRAMES. Not optional: exceeding it does
      not fail, it silently re-samples, so "every frame" would become a lie.
    - `over_context` — over HARD_MAX_VISION_TOKENS. Not optional either, and checked
      even when `max_vision_tokens <= 0`; past the context window the model returns
      confident nonsense rather than an error.
    - `over_budget` — over the caller's `max_vision_tokens`. The only policy limit
      here, and the only one the unrestricted switch clears.

    `max_vision_tokens <= 0` disables just that last check.
    """
    n_frames, effective_fps = plan_sampling(
        meta.duration_s,
        target_fps,
        max_frames,
        all_frames=all_frames,
        source_fps=meta.fps,
        source_nb_frames=meta.nb_frames,
    )
    width, height = target_size(meta.width, meta.height, max_edge)
    tokens = vision_tokens(n_frames, width, height)

    if n_frames > DECODER_MAX_FRAMES:
        raise VideoError(
            "too_many_frames",
            f"Every frame of this clip is {n_frames} frames, and the decoder "
            f"uniformly re-samples anything over {DECODER_MAX_FRAMES} — so 'every "
            "frame' cannot be honoured here. Trim the clip to about "
            f"{DECODER_MAX_FRAMES / max(meta.fps, 1):.0f}s, or turn 'send every "
            "frame' off.",
            http_status=413,
        )

    # Before the policy budget, and independent of it: this one cannot be turned off,
    # and it is the reason resolution and frame count cannot both be maximal. At 768
    # frames the whole context affords only ~494 px per edge.
    if tokens > HARD_MAX_VISION_TOKENS:
        raise VideoError(
            "over_context",
            f"{n_frames} frames at {width}x{height} is {tokens:,} vision tokens, and "
            f"the model can attend over {HARD_MAX_VISION_TOKENS:,} at most — past that "
            "it does not fail, it answers confidently and wrongly. Nothing lifts this. "
            f"At {n_frames} frames the largest edge that fits is about "
            f"{_largest_edge_within(n_frames, meta.width, meta.height)} px; either "
            "lower the resolution or send fewer frames.",
            http_status=413,
        )

    if max_vision_tokens > 0 and tokens > max_vision_tokens:
        raise VideoError(
            "over_budget",
            f"{n_frames} frames at {width}x{height} is {tokens:,} vision tokens, over "
            f"the {max_vision_tokens:,} budget. Turn on 'unrestricted' to lift it — "
            "expect minutes, not seconds — or use a shorter clip, turn 'every frame' "
            "off, or lower VA_MAX_EDGE.",
            http_status=413,
        )

    return SamplingPlan(
        n_frames=n_frames,
        effective_fps=effective_fps,
        width=width,
        height=height,
        vision_tokens=tokens,
        all_frames=all_frames,
    )


# --- Normalization ------------------------------------------------------------


def normalize(
    path: Path,
    *,
    target_fps: float,
    max_frames: int,
    max_edge: int,
    meta: VideoMeta | None = None,
    all_frames: bool = False,
    max_vision_tokens: int = 0,
) -> NormalizedVideo:
    """Transcode to a temp mp4 holding exactly the frames the engine should see.

    The caller is responsible for deleting the returned path.
    """
    require_ffmpeg()
    meta = meta or probe(path)
    sampling = plan(
        meta,
        target_fps=target_fps,
        max_frames=max_frames,
        max_edge=max_edge,
        all_frames=all_frames,
        max_vision_tokens=max_vision_tokens,
    )
    n_frames, effective_fps = sampling.n_frames, sampling.effective_fps
    width, height = sampling.width, sampling.height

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

    # What we promised the engine must be what the file holds, or the engine's grid
    # assert fires with "the clip was re-sampled" and no clue why. ffmpeg can write
    # fewer frames than asked for whenever the plan overshot the source — mostly an
    # `all_frames` risk, where the count comes from container metadata rather than
    # from a rate we chose.
    #
    # Checked with OpenCV, not ffprobe. `engine._prepare` decodes via
    # `mlx_vlm.utils.load_video`, which reads `total_frames` from
    # `cv2.VideoCapture(...).get(cv2.CAP_PROP_FRAME_COUNT)`. ffprobe's `nb_frames`
    # stream tag is a separate, metadata-based estimate (duration * declared rate)
    # that can disagree with OpenCV's own count at the fractional, sub-1 fps rates
    # `effective_fps` lands on — and when it does, this file's `n_frames` would be
    # correct by ffprobe's count but wrong by the time the engine's own OpenCV call
    # sees it, tripping the grid_t assert with an "expected" figure that was itself
    # wrong. Asking OpenCV here instead means both counts come from the same
    # property read on the same file, so they cannot drift apart. Cheap in-process
    # check (no subprocess), so check it always.
    cap = cv2.VideoCapture(str(out))
    if not cap.isOpened():
        cap.release()
        out.unlink(missing_ok=True)
        raise VideoError(
            "normalize_failed",
            "OpenCV could not open the clip ffmpeg just normalized.",
            http_status=422,
        )
    actual_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if actual_frames != n_frames:
        actual = actual_frames - (actual_frames % FRAME_FACTOR)
        if actual < MIN_FRAMES:
            out.unlink(missing_ok=True)
            raise VideoError(
                "too_short",
                f"Only {actual_frames} frames survived normalization — at least "
                f"{MIN_FRAMES} are needed.",
                http_status=415,
            )
        # Only n_frames moves — effective_fps is already baked into the file
        # ffmpeg wrote and must stay accurate to it.
        n_frames = actual

    return NormalizedVideo(
        path=out,
        n_frames=n_frames,
        effective_fps=effective_fps,
        width=width,
        height=height,
        source=meta,
        all_frames=all_frames,
    )
"""M4: the assumptions `video.py` makes about mlx-vlm, checked against mlx-vlm.

`video.py` cannot import `mlx_vlm` (CLAUDE.md hard rule 1), so it hardcodes three
constants and a resize rule. This file is where those get verified. It does not load
the model — everything here is signature and arithmetic, so it runs in milliseconds.

Skips wholesale when mlx_vlm is absent, keeping the rest of the suite installable-free.
"""

import shutil
import subprocess
import tempfile
from inspect import signature
from pathlib import Path

import pytest

from backend.video import FRAME_FACTOR, MIN_FRAMES, SIZE_FACTOR, normalize, target_size

mlx_vlm = pytest.importorskip("mlx_vlm")


# name -> (n_frames, width, height) as normalize() produces at the defaults
NORMALIZED = {
    "simple.mp4": (18, 308, 560),
    "text.mp4": (12, 560, 308),
    "motion.mp4": (12, 560, 308),
}


def test_load_video_sampling_constants_have_not_drifted():
    """`plan_sampling` pre-rounds to these so the decoder returns what we planned.

    They are default *parameters* of load_video, not module constants.
    """
    params = signature(mlx_vlm.utils.load_video).parameters
    assert params["frame_factor"].default == FRAME_FACTOR
    assert params["min_frames"].default == MIN_FRAMES


def test_load_video_still_takes_an_explicit_frame_count():
    """`_prepare` passes `nframes`, which is the only way to state a count.

    Without it load_video infers one from the rate, and that inference loses
    frames — see the two tests below. If this parameter ever goes away, the engine
    is back to hoping the arithmetic lands on an integer.
    """
    assert "nframes" in signature(mlx_vlm.utils.load_video).parameters


# --- The frame count the decoder returns --------------------------------------
#
# Slower than the rest of this file: each case transcodes a short synthetic clip.
# It has to be a real decode — the bug is in float arithmetic over values that a
# hand-built fixture would round off.

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="ffmpeg not installed"
)

# (duration, source rate) lengths measured to lose two frames on the inferred path.
# Nothing distinguishes them from their neighbours except where the division lands.
LOSSY_LENGTHS = [(26.3, "30000/1001"), (52.9, "25")]


def _synth(duration_s: str | float, rate: str) -> Path:
    fd, tmp = tempfile.mkstemp(prefix="va_test_src_", suffix=".mp4")
    Path(tmp).unlink()
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
         "-i", f"testsrc=size=640x480:rate={rate}:duration={duration_s}",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", tmp],
        check=True, timeout=60,
    )
    return Path(tmp)


@needs_ffmpeg
@pytest.mark.parametrize("duration,rate", LOSSY_LENGTHS)
def test_the_decoder_returns_exactly_the_frames_normalize_planned(duration, rate):
    """The M9-era crash: "Expected 24 frames (12 temporal patches), got grid_t=11".

    `normalize` writes exactly `n_frames` at exactly `effective_fps` and the file
    reads back correct, so the clip really is intact. Asking for the count directly
    is what makes that survive the trip through the decoder.
    """
    src = _synth(duration, rate)
    nv = normalize(src, target_fps=1.0, max_frames=24, max_edge=560)
    try:
        frames, _ = mlx_vlm.utils.load_video(str(nv.path), nframes=nv.n_frames)
        assert frames.shape[0] == nv.n_frames
    finally:
        nv.path.unlink(missing_ok=True)
        src.unlink(missing_ok=True)


@needs_ffmpeg
@pytest.mark.parametrize("duration,rate", LOSSY_LENGTHS)
def test_inferring_the_count_from_the_rate_loses_two_frames(duration, rate):
    """Why `nframes` is not belt-and-braces. Delete this when mlx-vlm fixes it.

    load_video derives `total_frames / video_fps * fps` and floors that to a
    multiple of FRAME_FACTOR, so being one ULP under the integer costs two frames,
    not one. Both inputs are exactly what we wrote; only the division is wrong.
    """
    src = _synth(duration, rate)
    nv = normalize(src, target_fps=1.0, max_frames=24, max_edge=560)
    try:
        frames, _ = mlx_vlm.utils.load_video(str(nv.path), fps=nv.effective_fps)
        assert frames.shape[0] == nv.n_frames - FRAME_FACTOR
    finally:
        nv.path.unlink(missing_ok=True)
        src.unlink(missing_ok=True)


def test_engine_contract_check_passes():
    from backend.engine import _assert_contract

    _assert_contract()  # raises EngineError on drift


# --- The resize contract ------------------------------------------------------


def _smart_resize():
    from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import _smart_resize_video

    return _smart_resize_video


def test_size_factor_matches_the_processor_patch_grid():
    from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import Qwen3VLVideoProcessor

    vp = Qwen3VLVideoProcessor(patch_size=14, merge_size=2)
    assert vp.patch_size * vp.merge_size == SIZE_FACTOR


@pytest.mark.parametrize("name", sorted(NORMALIZED))
def test_normalized_dimensions_survive_the_processor_untouched(name):
    """The whole point of snapping to 28 and sizing the budget per-clip.

    If this fails, ffmpeg's careful scaling is thrown away and every frame is
    resampled a second time on the way in.
    """
    n, w, h = NORMALIZED[name]
    budget = n * w * h  # what engine.py sets max_pixels to
    got_h, got_w = _smart_resize()(
        num_frames=n, height=h, width=w,
        temporal_factor=2, factor=SIZE_FACTOR, min_pixels=3136, max_pixels=budget,
    )
    assert (got_w, got_h) == (w, h)


@pytest.mark.parametrize("name", sorted(NORMALIZED))
def test_max_edge_squared_would_crush_the_video(name):
    """Guards the M4 bug fix, and documents why PLAN.md's figure was wrong.

    For the VIDEO processor `max_pixels` budgets `t * h * w` across the whole clip,
    not one frame. `max_edge ** 2` — correct for the IMAGE processor, and what
    PLAN.md M3 and CLAUDE.md both specify — divides one frame's worth of pixels
    among every frame. Measured on simple.mp4 it gave 84x168 and 162 vision tokens
    instead of 308x560 and 1980.
    """
    n, w, h = NORMALIZED[name]
    got_h, got_w = _smart_resize()(
        num_frames=n, height=h, width=w,
        temporal_factor=2, factor=SIZE_FACTOR, min_pixels=3136, max_pixels=560**2,
    )
    assert (got_w, got_h) != (w, h)
    assert got_w * got_h < (w * h) / 4, "expected a drastic downscale, not a nudge"


def test_target_size_output_is_a_fixed_point_for_arbitrary_sources():
    """Not just the three samples — any source shape must land on the grid."""
    sizes = [(1080, 1920), (1920, 1080), (4096, 2160), (640, 480), (1001, 999), (720, 1280)]
    for w, h in sizes:
        tw, th = target_size(w, h, 560)
        n = 12
        got_h, got_w = _smart_resize()(
            num_frames=n, height=th, width=tw,
            temporal_factor=2, factor=SIZE_FACTOR, min_pixels=3136,
            max_pixels=n * tw * th,
        )
        assert (got_w, got_h) == (tw, th), f"{w}x{h} -> {tw}x{th} was resized to {got_w}x{got_h}"


# --- M10: the unrestricted resolution goes through the same processor ---------


def test_unrestricted_max_edge_is_a_fixed_point_of_the_processor():
    """`unrestricted_max_edge` raises the OCR lever, so it must land on the grid too.

    1288 = 28 * 46. If it were not a multiple of SIZE_FACTOR every frame would be
    resampled a second time after ffmpeg already scaled it, and `_prepare` would
    raise "Frames were rescaled after normalization" on every unrestricted run.
    """
    from backend.config import Settings

    s = Settings()
    assert s.unrestricted_max_edge % SIZE_FACTOR == 0
    for w, h in [(1080, 1920), (1920, 1080), (3840, 2160), (1001, 999)]:
        tw, th = target_size(w, h, s.unrestricted_max_edge)
        n = 12
        got_h, got_w = _smart_resize()(
            num_frames=n, height=th, width=tw,
            temporal_factor=2, factor=SIZE_FACTOR, min_pixels=3136,
            max_pixels=n * tw * th,
        )
        assert (got_w, got_h) == (tw, th), f"{w}x{h} -> {tw}x{th} became {got_w}x{got_h}"


def test_the_unrestricted_budget_cannot_exceed_the_model_context():
    """The invariant the whole M10 design rests on.

    `unrestricted` raises the policy budget to the architectural wall and no
    further. If someone later sets `VA_UNRESTRICTED_MAX_VISION_TOKENS` above
    CONTEXT_LIMIT, `plan()` still refuses — but this says so at the source.
    """
    from backend.config import CONTEXT_LIMIT, Settings, resolve_caps
    from backend.video import HARD_MAX_VISION_TOKENS

    caps = resolve_caps(Settings(), unrestricted=True)
    assert caps.max_vision_tokens <= HARD_MAX_VISION_TOKENS
    assert HARD_MAX_VISION_TOKENS < CONTEXT_LIMIT  # room left for prompt and answer


def test_the_two_unrestricted_knobs_cannot_both_be_maxed():
    """Documents the collision rather than pretending the switch removes it.

    Resolution and frame count compete for one context window. At DECODER_MAX_FRAMES
    the unrestricted resolution does not fit, and that is a refusal by design.
    """
    from backend.config import Settings
    from backend.video import (
        DECODER_MAX_FRAMES,
        HARD_MAX_VISION_TOKENS,
        _largest_edge_within,
        vision_tokens,
    )

    s = Settings()
    w, h = target_size(1920, 1080, s.unrestricted_max_edge)
    assert vision_tokens(DECODER_MAX_FRAMES, w, h) > HARD_MAX_VISION_TOKENS
    # And the advice `plan()` gives instead is genuinely inside the wall.
    edge = _largest_edge_within(DECODER_MAX_FRAMES, 1920, 1080)
    fw, fh = target_size(1920, 1080, edge)
    assert vision_tokens(DECODER_MAX_FRAMES, fw, fh) <= HARD_MAX_VISION_TOKENS


# --- M9: the face pass's clip goes through the same processor -----------------


@pytest.mark.parametrize("name", sorted(NORMALIZED))
def test_face_pass_dimensions_also_survive_the_processor_untouched(name):
    """The second pass reuses `_prepare`, so it inherits the same rescale assert.

    Its clip is bigger in both directions — `face_max_edge` is 784 against 560, and
    `face_max_frames` is its own number — and `max_pixels` is set from those. If the
    processor moves them, `_prepare` raises and every face pass fails.
    """
    from backend.config import Settings

    s = Settings()
    _, w, h = NORMALIZED[name]
    # The source aspect, rescaled to the face pass's edge rather than the main one's.
    tw, th = target_size(w, h, s.face_max_edge)
    n = s.face_max_frames
    got_h, got_w = _smart_resize()(
        num_frames=n, height=th, width=tw,
        temporal_factor=2, factor=SIZE_FACTOR, min_pixels=3136, max_pixels=n * tw * th,
    )
    assert (got_w, got_h) == (tw, th)


def test_face_pass_worst_case_stays_inside_both_ceilings():
    """Why `/analyze` computes one sampling plan and not two.

    The face plan is never checked at upload time. That is only sound while its
    worst case — the largest clip `face_max_frames` and `face_max_edge` allow —
    cannot exceed either limit `plan()` would have rejected on.
    """
    from backend.config import Settings
    from backend.video import DECODER_MAX_FRAMES, vision_tokens

    s = Settings()
    assert s.face_max_frames <= DECODER_MAX_FRAMES
    worst = vision_tokens(s.face_max_frames, s.face_max_edge, s.face_max_edge)
    assert worst <= s.max_vision_tokens, (
        f"{s.face_max_frames} frames at {s.face_max_edge}px is {worst:,} vision "
        f"tokens, over the {s.max_vision_tokens:,} budget. /analyze would need to "
        "plan the face pass too, or large clips will fail it."
    )

"""M4: the assumptions `video.py` makes about mlx-vlm, checked against mlx-vlm.

`video.py` cannot import `mlx_vlm` (CLAUDE.md hard rule 1), so it hardcodes three
constants and a resize rule. This file is where those get verified. It does not load
the model — everything here is signature and arithmetic, so it runs in milliseconds.

Skips wholesale when mlx_vlm is absent, keeping the rest of the suite installable-free.
"""

from inspect import signature

import pytest

from backend.video import FRAME_FACTOR, MIN_FRAMES, SIZE_FACTOR, target_size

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


def test_result_fields_match_the_api_stub():
    """`tests/test_api.py` mirrors `Result` rather than importing it, so that the API
    tests run without mlx_vlm. This is what stops the two drifting apart.
    """
    from dataclasses import fields

    from backend.engine import Result
    from tests.test_api import StubResult

    assert {f.name for f in fields(Result)} == {f.name for f in fields(StubResult)}

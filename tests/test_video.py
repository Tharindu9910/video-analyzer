"""M3 acceptance: the three sample clips normalize as expected, an over-long clip
is rejected instantly.

Imports only `backend.video` / `backend.config` — must pass with `mlx_vlm` absent.
Needs ffmpeg, which is a hard dependency of this project anyway.
"""

import subprocess
from pathlib import Path

import pytest

from backend.video import (
    MIN_FRAMES,
    SIZE_FACTOR,
    VideoError,
    ffmpeg_available,
    normalize,
    plan_sampling,
    probe,
    target_size,
    validate_upload,
)

SAMPLES = Path(__file__).resolve().parent.parent / "samples"

needs_ffmpeg = pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg not installed")

# Ground truth from `ffprobe`, recorded so a swapped sample clip fails loudly
# rather than quietly changing what the M5/M8 regression set means.
# name -> (duration_s, width, height, has_audio)
SAMPLE_FACTS = {
    "simple.mp4": (19.178333, 1080, 1920, True),   # portrait, has an audio track
    "text.mp4": (12.766667, 1920, 1080, False),
    "motion.mp4": (13.600000, 4096, 2160, False),  # 4K
}


# --- Pure helpers: no ffmpeg needed -------------------------------------------


@pytest.mark.parametrize(
    "duration, target_fps, max_frames, expected_n",
    [
        (19.178333, 1.0, 24, 18),  # 19 frames -> rounded down to even
        (12.766667, 1.0, 24, 12),
        (13.600000, 1.0, 24, 12),  # 13 -> 12
        (60.0, 1.0, 24, 24),       # would be 60 frames; capped
        (300.0, 1.0, 24, 24),      # long clip still capped, not truncated
        (3.0, 1.0, 24, MIN_FRAMES),  # below the decoder's floor, lifted to 4
        (24.0, 2.0, 24, 24),
    ],
)
def test_plan_sampling_counts(duration, target_fps, max_frames, expected_n):
    n, fps = plan_sampling(duration, target_fps, max_frames)
    assert n == expected_n
    assert n % 2 == 0 and n >= MIN_FRAMES
    # The whole point of lowering the rate rather than truncating: the sample must
    # still span the entire clip.
    assert fps == pytest.approx(n / duration)


def test_plan_sampling_spreads_a_long_clip_over_its_whole_duration():
    """A 60s clip at 1 fps would be 60 frames. It must not become 'the first 24'."""
    n, fps = plan_sampling(60.0, target_fps=1.0, max_frames=24)
    assert n == 24
    assert fps == pytest.approx(0.4)
    # Last sampled frame lands near the end of the clip, not at the 24s mark.
    assert (n - 1) / fps > 55.0


@pytest.mark.parametrize(
    "w, h, max_edge, expected",
    [
        (1080, 1920, 560, (308, 560)),   # portrait: height is the long edge
        (1920, 1080, 560, (560, 308)),
        (4096, 2160, 560, (560, 308)),   # 4K
        (320, 240, 560, (308, 252)),     # long edge not upscaled; both snap to 28
        (561, 561, 560, (560, 560)),
    ],
)
def test_target_size(w, h, max_edge, expected):
    assert target_size(w, h, max_edge) == expected


def test_target_size_snaps_to_the_patch_grid():
    """Multiples of SIZE_FACTOR are fixed points of the processor's own resize.

    If these drift off the grid, every frame is silently resampled a second time
    after ffmpeg already scaled it. Cannot import mlx_vlm here to check directly
    (CLAUDE.md rule 1) — engine.py asserts SIZE_FACTOR against the live processor.
    """
    for w, h in [(1001, 999), (333, 777), (17, 5), (4096, 2160), (640, 480)]:
        tw, th = target_size(w, h, 560)
        assert tw % SIZE_FACTOR == 0 and th % SIZE_FACTOR == 0
        # The processor raises outright below one patch block.
        assert tw >= SIZE_FACTOR and th >= SIZE_FACTOR
        # 28 is even, so yuv420p is satisfied for free.
        assert tw % 2 == 0 and th % 2 == 0


def test_target_size_never_upscales_the_long_edge():
    for w, h, max_edge in [(320, 240, 560), (100, 50, 560), (1920, 1080, 560)]:
        tw, th = target_size(w, h, max_edge)
        assert max(tw, th) <= max(max(w, h), max_edge)
        assert max(tw, th) <= max_edge


def test_target_size_keeps_aspect_within_one_patch_block():
    """Snapping to 28 perturbs aspect; it must not mangle it."""
    for w, h in [(1080, 1920), (1920, 1080), (4096, 2160), (640, 480)]:
        tw, th = target_size(w, h, 560)
        assert abs((tw / th) - (w / h)) < 0.15


# --- Probing ------------------------------------------------------------------


@needs_ffmpeg
@pytest.mark.parametrize("name", sorted(SAMPLE_FACTS))
def test_probe_sample_clips(name):
    duration, width, height, has_audio = SAMPLE_FACTS[name]
    meta = probe(SAMPLES / name)
    assert meta.duration_s == pytest.approx(duration, abs=0.05)
    assert (meta.width, meta.height) == (width, height)
    assert meta.codec == "h264"
    assert meta.has_audio is has_audio


@needs_ffmpeg
def test_probe_rejects_a_non_video(tmp_path):
    junk = tmp_path / "not-a-video.mp4"
    junk.write_bytes(b"this is definitely not an mp4" * 100)
    with pytest.raises(VideoError) as exc:
        probe(junk)
    assert exc.value.http_status == 415
    assert "video" in exc.value.message.lower()


# --- Upload validation --------------------------------------------------------


@needs_ffmpeg
def test_validate_accepts_the_sample_clips():
    for name in SAMPLE_FACTS:
        meta = validate_upload(
            SAMPLES / name, content_type="video/mp4", max_duration_s=60, max_upload_mb=200
        )
        assert meta.duration_s > 0


@needs_ffmpeg
def test_five_minute_clip_is_rejected_quickly(tmp_path):
    """M3 acceptance: rejected with a clear error rather than hanging.

    The rejection is decided from ffprobe metadata, so no decoding happens at all.
    """
    long_clip = tmp_path / "five_minutes.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10:duration=300",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(long_clip),
        ],
        check=True,
        timeout=180,
    )
    assert probe(long_clip).duration_s == pytest.approx(300, abs=1)

    with pytest.raises(VideoError) as exc:
        validate_upload(
            long_clip, content_type="video/mp4", max_duration_s=60, max_upload_mb=200
        )
    assert exc.value.code == "too_long"
    assert exc.value.http_status == 413
    assert "60s limit" in exc.value.message


def test_wrong_content_type_is_rejected_before_touching_the_file(tmp_path):
    missing = tmp_path / "never-read.pdf"  # deliberately does not exist
    with pytest.raises(VideoError) as exc:
        validate_upload(
            missing, content_type="application/pdf", max_duration_s=60, max_upload_mb=200
        )
    assert exc.value.code == "wrong_type"
    assert exc.value.http_status == 415


@needs_ffmpeg
def test_oversized_file_is_rejected(tmp_path):
    f = tmp_path / "big.mp4"
    f.write_bytes(b"\0" * 2_000_000)
    with pytest.raises(VideoError) as exc:
        validate_upload(f, content_type="video/mp4", max_duration_s=60, max_upload_mb=1)
    assert exc.value.code == "too_large"
    assert exc.value.http_status == 413


# --- Normalization ------------------------------------------------------------


@needs_ffmpeg
@pytest.mark.parametrize(
    "name, expected_n, expected_size",
    [
        ("simple.mp4", 18, (308, 560)),  # portrait stays portrait
        ("text.mp4", 12, (560, 308)),
        ("motion.mp4", 12, (560, 308)),
    ],
)
def test_normalize_sample_clips(name, expected_n, expected_size):
    result = normalize(
        SAMPLES / name, target_fps=1.0, max_frames=24, max_edge=560
    )
    try:
        assert result.n_frames == expected_n
        assert (result.width, result.height) == expected_size

        # What ffmpeg actually wrote must match what we promised the engine.
        written = probe(result.path)
        assert (written.width, written.height) == expected_size
        assert written.nb_frames == expected_n
        assert written.has_audio is False
        assert written.duration_s == pytest.approx(result.source.duration_s, rel=0.02)
    finally:
        result.path.unlink(missing_ok=True)


@needs_ffmpeg
def test_normalize_output_is_consumed_without_resampling():
    """The contract the engine relies on at M4.

    OpenCV — which is what the engine's decoder uses — must report exactly the frame
    count and rate we wrote, so asking it for `effective_fps` returns precisely our
    frames at precisely our resolution. If this drifts, the engine silently
    re-samples and the max_edge knob stops meaning anything.
    """
    cv2 = pytest.importorskip("cv2")
    result = normalize(SAMPLES / "simple.mp4", target_fps=1.0, max_frames=24, max_edge=560)
    try:
        cap = cv2.VideoCapture(str(result.path))
        try:
            assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == result.n_frames
            assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(result.effective_fps, rel=1e-3)
        finally:
            cap.release()
    finally:
        result.path.unlink(missing_ok=True)


# --- Rotation -----------------------------------------------------------------
#
# The path every phone upload takes. None of the three sample clips carry rotation
# metadata, so the fixture is built by remuxing `simple.mp4` with a display matrix.
# Generated rather than committed: it would be a 9.6 MB near-duplicate of simple.mp4
# differing in one metadata field, and building it here keeps the two in sync.
#
# Note `-metadata:s:v rotate=90` is a no-op on ffmpeg 8 — the legacy tag was dropped
# in favour of display-matrix side data, which is what `-display_rotation` writes.


@pytest.fixture(scope="module")
def rotated_clip(tmp_path_factory):
    if not ffmpeg_available():
        pytest.skip("ffmpeg not installed")
    out = tmp_path_factory.mktemp("rotated") / "rotated.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-display_rotation", "90",
            "-i", str(SAMPLES / "simple.mp4"),
            "-c", "copy",
            str(out),
        ],
        check=True,
        timeout=120,
    )
    return out


@needs_ffmpeg
def test_probe_reports_display_dimensions_for_a_rotated_clip(rotated_clip):
    """A +/-90 display matrix means coded dimensions are transposed vs. what plays.

    ffmpeg autorotates on decode, so scaling off the coded dimensions would produce
    a sideways, wrongly-sized clip.
    """
    meta = probe(rotated_clip)
    assert meta.rotation == 90
    # simple.mp4 is coded 1080x1920; rotated 90 it displays as 1920x1080.
    assert (meta.width, meta.height) == (1920, 1080)


@needs_ffmpeg
def test_normalize_rotated_clip_comes_out_upright(rotated_clip):
    """The pixels, not just the dimensions — a squashed frame passes a shape check."""
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")

    upright = normalize(SAMPLES / "simple.mp4", target_fps=1.0, max_frames=24, max_edge=560)
    rotated = normalize(rotated_clip, target_fps=1.0, max_frames=24, max_edge=560)
    try:
        # Landscape out, aspect preserved -- not the portrait 316x560 of the source.
        assert (rotated.width, rotated.height) == (560, 308)
        # And no residual rotation for the engine's decoder to re-apply.
        assert probe(rotated.path).rotation == 0

        def first_frame(p):
            cap = cv2.VideoCapture(str(p))
            try:
                ok, frame = cap.read()
                assert ok, f"could not read a frame from {p}"
                return frame
            finally:
                cap.release()

        a, b = first_frame(upright.path), first_frame(rotated.path)
        turned = cv2.rotate(a, cv2.ROTATE_90_COUNTERCLOCKWISE)
        turned = cv2.resize(turned, (b.shape[1], b.shape[0]))
        diff = float(np.abs(turned.astype(int) - b.astype(int)).mean())

        # Identical up to codec noise. An un-rotated (squashed) frame scores ~54 here,
        # a frame turned the wrong way ~77, so the margin is not subtle.
        assert diff < 5.0, f"rotated output is not the upright clip turned 90deg (diff {diff:.1f})"
    finally:
        upright.path.unlink(missing_ok=True)
        rotated.path.unlink(missing_ok=True)


@needs_ffmpeg
def test_normalize_respects_max_edge():
    result = normalize(SAMPLES / "motion.mp4", target_fps=1.0, max_frames=24, max_edge=448)
    try:
        assert max(result.width, result.height) == 448
    finally:
        result.path.unlink(missing_ok=True)


@needs_ffmpeg
def test_normalize_caps_frames_on_a_long_clip(tmp_path):
    clip = tmp_path / "ninety.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=size=640x480:rate=25:duration=90",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(clip),
        ],
        check=True,
        timeout=180,
    )
    result = normalize(clip, target_fps=1.0, max_frames=24, max_edge=560)
    try:
        assert result.n_frames == 24
        # Spread across all 90s rather than the first 24.
        assert result.effective_fps == pytest.approx(24 / 90, rel=0.02)
        assert probe(result.path).duration_s == pytest.approx(90, rel=0.05)
    finally:
        result.path.unlink(missing_ok=True)

@needs_ffmpeg
def test_generic_content_type_is_accepted_and_left_to_ffprobe():
    """`curl -F file=@clip.mp4` sends application/octet-stream.

    PLAN.md M6's own acceptance command does exactly this. The header is a hint;
    ffprobe is the authority.
    """
    meta = validate_upload(
        SAMPLES / "simple.mp4",
        content_type="application/octet-stream",
        max_duration_s=60,
        max_upload_mb=200,
    )
    assert meta.duration_s > 0


@needs_ffmpeg
def test_generic_content_type_does_not_smuggle_a_non_video_through(tmp_path):
    """Accepting the header does not mean accepting the file."""
    junk = tmp_path / "payload.mp4"
    junk.write_bytes(b"definitely not a video" * 200)
    with pytest.raises(VideoError) as exc:
        validate_upload(
            junk, content_type="application/octet-stream", max_duration_s=60, max_upload_mb=200
        )
    assert exc.value.code in {"unreadable", "no_video_stream"}
    assert exc.value.http_status == 415

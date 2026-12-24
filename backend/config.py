"""Settings, from environment with defaults. See `.env.example`.

Imports nothing from the engine — must stay importable with `mlx_vlm` absent.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent

# --- The wall that no setting can move ----------------------------------------
# `max_position_embeddings` from models/Qwen2.5-VL-7B/config.json, with
# `use_sliding_window=false` and `max_window_layers=28` — so all 28 layers attend
# over the full window and this figure is the real one, not a per-layer slice.
# Exceeding it does not raise and does not slow down: mRoPE positions simply run
# past anything the weights were trained on and the model answers fluently and
# wrongly. That makes it the one limit "unrestricted" must NOT lift; it is a
# property of the weights, not a policy, and running locally does not change it.
CONTEXT_LIMIT = 128_000
# Held back from CONTEXT_LIMIT for the instruction prompt, the chat template, and
# the generated answer. `prompts.INSTRUCTIONS` plus the grammar-constrained result
# is well under 4 k; the rest is slack, because being wrong in this direction
# means silent nonsense rather than a clean rejection.
CONTEXT_RESERVE_TOKENS = 8_192


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VA_",
        env_file=REPO_ROOT / ".env",
        extra="ignore",
        # `model_path` would otherwise collide with pydantic's own `model_` namespace.
        protected_namespaces=(),
    )

    # --- Model ---
    # Local path only. Never a Hugging Face repo ID (CLAUDE.md).
    model_path: Path = REPO_ROOT / "models" / "Qwen2.5-VL-7B"

    # --- Upload limits ---
    max_duration_s: float = 60.0
    max_upload_mb: float = 200.0

    # --- Sampling ---
    target_fps: float = 1.0
    max_frames: int = 24
    # Default state of the frontend's "send every frame" switch, and what the engine
    # does when a caller says nothing. On, `target_fps`/`max_frames` are bypassed and
    # the model gets every frame the clip holds — minutes of latency instead of
    # seconds, so it stays opt-in per request.
    all_frames: bool = False
    # Ceiling on `n_frames * w * h / 1568`, the tokens the vision tower produces (see
    # video.vision_tokens). The sampled default path costs ~2 k; every frame of a 20 s
    # 30 fps clip at max_edge=560 costs ~63 k. 65536 is half the model's 128 k window,
    # which leaves room for the prompt and the answer and is about as far as this
    # fanless machine is worth pushing. 0 disables the check — the decoder's own
    # 768-frame ceiling still applies. Over budget is a 413 at upload, not a slow
    # failure later.
    max_vision_tokens: int = 65536
    # Longest edge in px, snapped to a multiple of 28 by video.target_size().
    # The engine separately sets processor.video_processor.max_pixels from the
    # normalized clip's own dimensions (n_frames * w * h) — that setting is a
    # whole-clip budget, so max_edge**2 is NOT the right value. See NOTES.md M4.
    # The main quality knob at 4-bit — see PLAN.md M8.
    max_edge: int = 560

    # --- Unrestricted mode (M10) ---
    # The switch that lifts the caps above. Every number here is *policy* — tuned for
    # the sampled path on a fanless M4 Air — and none of it is a hardware wall. The
    # two real walls, DECODER_MAX_FRAMES and CONTEXT_LIMIT, survive this mode; see
    # video.plan(). Expect 5-20 minutes and a hot chassis, almost all of it prefill.
    unrestricted: bool = False
    # With `all_frames` on, DECODER_MAX_FRAMES binds long before this does: 768 frames
    # is 25 s of 30 fps footage. It matters for the sampled path and for slow clips.
    unrestricted_max_duration_s: float = 600.0
    unrestricted_max_upload_mb: float = 4000.0
    # The OCR lever. 4-bit degrades small on-screen text first and resolution — not
    # frame count — is what recovers it (CLAUDE.md). 1288 = 28 * 46, a fixed point of
    # the video processor's rounding, so ffmpeg's resize stays a no-op.
    unrestricted_max_edge: int = 1288
    # NOT the context window (119,808) — this machine runs out of memory first, and
    # that was measured, not assumed. Peak resident scales at ~0.196 GB per 1000
    # vision tokens: 6.6 GB at 1,980 tokens, 16.1 GB at 50,600. Prefill activations
    # dominate, not the KV cache. Extrapolated, the context ceiling would want ~30 GB
    # on a 24 GB machine; 70,000 lands near 19.9 GB and leaves macOS about 4 GB.
    # Raise it toward the wall only if you are willing to swap. `plan()` still
    # enforces the context ceiling independently — see NOTES.md M10.
    unrestricted_max_vision_tokens: int = 70_000
    unrestricted_max_tokens: int = 3000
    # Still counted from the first token, not from the start of the call — prefill is
    # one uninterruptible MLX call and under this mode it is most of the run.
    unrestricted_generate_timeout_s: float = 3600.0
    # Display only. Above this many vision tokens the UI shows the cost and asks for a
    # second click instead of just starting. Nothing server-side enforces it.
    confirm_above_vision_tokens: int = 16384
    # Display only, for the /analyze?dry_run estimate. Quadratic in thousands of
    # vision tokens because attention is: measured 21 s / 90 s / 693 s at 1,980 /
    # 10,764 / 50,600 tokens, which a single seconds-per-token constant fits badly
    # at both ends. Fitted on this machine in throttled steady state; the UI rounds
    # the result to "roughly N minutes". See NOTES.md M10.
    estimate_fixed_s: float = 8.8
    estimate_s_per_ktok: float = 5.9
    estimate_s_per_ktok2: float = 0.15

    # --- Advanced expression analysis (M9) ---
    # A second constrained generation over its own, higher-resolution normalization
    # of the same upload. It roughly doubles wall-clock per analysis; that was the
    # accepted trade for reading faces at more than 30-40 px. Off means the result's
    # `expressions` block reports "skipped" and nothing else changes.
    face_pass: bool = True
    # Only bites on clips under ~8 s. Above that `face_max_frames` caps the count and
    # `plan_sampling` lowers the rate to spread those frames over the whole clip,
    # which is what makes the timeline span the video.
    face_target_fps: float = 2.0
    face_max_frames: int = 16
    # The quality knob for this pass, and the reason it exists at all: 784 = 28 * 28,
    # a fixed point of the processor's rounding. Keep `face_max_frames * face_max_edge
    # ** 2 / 1568` under `max_vision_tokens` — at 16 and 784 that is 6,272, so the
    # face plan can never trip the budget and /analyze needs no second check.
    face_max_edge: int = 784
    face_max_tokens: int = 900

    # --- Generation ---
    max_tokens: int = 1200
    temperature: float = 0.0
    generate_timeout_s: float = 300.0

    # --- Paths ---
    upload_dir: Path = REPO_ROOT / "data" / "uploads"
    results_dir: Path = REPO_ROOT / "data" / "results"


@dataclass(frozen=True)
class Caps:
    """The limits for one request, after the unrestricted switch has been resolved.

    Exists so that exactly one place — `resolve_caps`, called once in `/analyze` —
    knows a mode exists. Everything downstream reads numbers and cannot tell which
    set it got, which keeps `video.plan()` and `engine.analyze()` free of any
    "am I unrestricted?" branch.
    """

    max_duration_s: float
    max_upload_mb: float
    max_edge: int
    max_vision_tokens: int
    max_tokens: int
    generate_timeout_s: float


def resolve_caps(settings: Settings, unrestricted: bool) -> Caps:
    """Pick the restricted or unrestricted number for each knob."""
    if unrestricted:
        return Caps(
            max_duration_s=settings.unrestricted_max_duration_s,
            max_upload_mb=settings.unrestricted_max_upload_mb,
            max_edge=settings.unrestricted_max_edge,
            max_vision_tokens=settings.unrestricted_max_vision_tokens,
            max_tokens=settings.unrestricted_max_tokens,
            generate_timeout_s=settings.unrestricted_generate_timeout_s,
        )
    return Caps(
        max_duration_s=settings.max_duration_s,
        max_upload_mb=settings.max_upload_mb,
        max_edge=settings.max_edge,
        max_vision_tokens=settings.max_vision_tokens,
        max_tokens=settings.max_tokens,
        generate_timeout_s=settings.generate_timeout_s,
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
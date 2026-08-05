"""Settings, from environment with defaults. See `.env.example`.

Imports nothing from the engine — must stay importable with `mlx_vlm` absent.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent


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
    # Longest edge in px. Also applied by the engine as
    # processor.video_processor.max_pixels = max_edge**2, since load_video() does
    # no resizing of its own. The main quality knob at 4-bit — see PLAN.md M8.
    max_edge: int = 560

    # --- Generation ---
    max_tokens: int = 1200
    temperature: float = 0.0
    generate_timeout_s: float = 300.0

    # --- Paths ---
    upload_dir: Path = REPO_ROOT / "data" / "uploads"
    results_dir: Path = REPO_ROOT / "data" / "results"


@lru_cache
def get_settings() -> Settings:
    return Settings()
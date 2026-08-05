"""The model. **The only module in this project that imports `mlx_vlm`** (CLAUDE.md
hard rule 1) — routes, schema and video handling must stay testable with it absent.

Loaded once at FastAPI startup, guarded by a lock so exactly one generation runs at
a time. The interesting work here is making sure the pixels we planned in `video.py`
are the pixels the vision tower actually sees; see `_prepare` and `_assert_contract`.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from inspect import signature
from pathlib import Path
from typing import Any, Callable

import mlx.core as mx
from mlx_vlm import load, stream_generate
from mlx_vlm.generate.dispatch import should_add_special_tokens
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.structured import build_json_schema_logits_processor
from mlx_vlm.utils import load_video, prepare_inputs

from backend import prompts
from backend import video as videolib
from backend.schema import VideoAnalysis

log = logging.getLogger(__name__)

STAGES = ("sampling", "encoding", "generating", "parsing")

ProgressFn = Callable[[str, float], None]


class EngineError(RuntimeError):
    """Generation failed or was abandoned. Never swallowed silently."""


@dataclass
class Result:
    """One analysis. `raw_text` is always populated, even when parsing fails."""

    raw_text: str
    parsed: VideoAnalysis | None
    parse_error: str | None
    prompt_version: str
    n_frames: int
    frame_size: tuple[int, int]
    vision_tokens: int
    prompt_tokens: int
    generation_tokens: int
    finish_reason: str | None
    peak_memory_gb: float
    timings: dict[str, float] = field(default_factory=dict)
    # The M5 signal: which scored fields came back "unknown"/empty. A grammar
    # guarantees structure, not sense, so parse success alone proves nothing.
    unknown_field_names: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.parsed is not None

    @property
    def unknown_fraction(self) -> float | None:
        if self.parsed is None:
            return None
        return len(self.unknown_field_names) / len(prompts.scored_fields())


def _noop(stage: str, fraction: float) -> None:
    pass


class Engine:
    def __init__(self, model_path: Path, settings: Any | None = None) -> None:
        from backend.config import get_settings

        self.model_path = Path(model_path)
        self.settings = settings or get_settings()
        self.model: Any | None = None
        self.processor: Any | None = None
        self.config: dict[str, Any] | None = None
        # Compiled once at load; llguidance rebuilds its state per generation.
        self._logits_processor: Any | None = None
        # CLAUDE.md hard rule 4 — concurrent MLX generation on 24 GB thrashes.
        self._lock = threading.Lock()

    # --- Loading --------------------------------------------------------------

    def load(self) -> None:
        """Called once, at startup. Never per request (CLAUDE.md hard rule 2)."""
        if self.model is not None:
            return
        if not self.model_path.exists():
            raise EngineError(
                f"Model not found at {self.model_path}. It is a local directory, never "
                "a Hugging Face repo ID — check VA_MODEL_PATH."
            )

        _assert_contract()

        t0 = time.perf_counter()
        mx.reset_peak_memory()
        # `mlx_vlm.load`, not `AutoProcessor.from_pretrained` — the latter demands
        # torch under transformers 5, which this project deliberately does not install.
        self.model, self.processor = load(str(self.model_path))
        self.config = json.loads((self.model_path / "config.json").read_text())
        elapsed = time.perf_counter() - t0

        vp = self.processor.video_processor
        log.info(
            "model loaded in %.1fs, %.2f GB resident (patch=%d merge=%d tps=%d)",
            elapsed,
            mx.get_peak_memory() / 1e9,
            vp.patch_size,
            vp.merge_size,
            vp.temporal_patch_size,
        )

        # Compile the grammar at startup, not per request — and so a schema change
        # that llguidance cannot express fails here rather than mid-analysis. The
        # processor is stateful; `analyze()` clones it per generation.
        t0 = time.perf_counter()
        self._logits_processor = build_json_schema_logits_processor(
            self.processor.tokenizer, prompts.json_schema()
        )
        log.info(
            "json grammar compiled in %.2fs (prompt %s)",
            time.perf_counter() - t0, prompts.PROMPT_VERSION,
        )

        factor = vp.patch_size * vp.merge_size
        if factor != videolib.SIZE_FACTOR:
            raise EngineError(
                f"video.py SIZE_FACTOR is {videolib.SIZE_FACTOR} but this processor "
                f"patches on {factor} (patch_size={vp.patch_size} * "
                f"merge_size={vp.merge_size}). Normalized clips would be resized a "
                "second time. Update SIZE_FACTOR."
            )

    @property
    def loaded(self) -> bool:
        return self.model is not None

    # --- Analysis -------------------------------------------------------------

    def analyze(self, video_path: Path, *, progress: ProgressFn = _noop) -> Result:
        if self.model is None:
            raise EngineError("Engine.load() was not called.")

        s = self.settings
        timings: dict[str, float] = {}

        progress("sampling", 0.0)
        t0 = time.perf_counter()
        nv = videolib.normalize(
            Path(video_path),
            target_fps=s.target_fps,
            max_frames=s.max_frames,
            max_edge=s.max_edge,
        )
        timings["sampling_s"] = time.perf_counter() - t0
        progress("sampling", 1.0)

        try:
            # Only one generation at a time, and the lock covers encoding too —
            # prepare_inputs allocates the full pixel tensor.
            with self._lock:
                return self._analyze_locked(nv, timings, progress)
        finally:
            nv.path.unlink(missing_ok=True)

    def _analyze_locked(
        self, nv: videolib.NormalizedVideo, timings: dict[str, float], progress: ProgressFn
    ) -> Result:
        s = self.settings
        progress("encoding", 0.0)
        t0 = time.perf_counter()

        # A single user turn carrying the instructions — NOT a [system, user] role
        # list. There is no `skip_video_token`, so every message in a list gets its
        # own `<|video_pad|>` and the processor then indexes past the end of
        # `video_grid_thw`. `prompts.INSTRUCTIONS` is prepended to the user turn
        # instead. There is also no `system=` parameter; it would vanish into
        # **kwargs exactly like `num_videos` does (NOTES.md M1 Q2).
        prompt = apply_chat_template(
            self.processor, self.config, prompts.build_question(),
            video=[str(nv.path)], fps=nv.effective_fps,
        )
        # NOTES.md M1: `num_videos=1` is swallowed by **kwargs and emits no vision
        # tokens at all, producing fluent text that never saw the video. This assert
        # makes that class of bug impossible to ship. Do not remove (CLAUDE.md).
        pads = prompt.count("<|video_pad|>")
        if pads != 1:
            raise EngineError(
                f"Prompt has {pads} <|video_pad|> tokens, expected exactly 1. "
                "Zero means the model would never see the video (call "
                "apply_chat_template with video=[path], never num_videos=); more than "
                "one means a multi-message prompt duplicated it and the processor will "
                "index past the end of video_grid_thw."
            )

        inputs, grid = self._prepare(prompt, nv)
        timings["encoding_s"] = time.perf_counter() - t0
        progress("encoding", 1.0)

        grid_t, grid_h, grid_w = grid
        vision_tokens = (grid_t * grid_h * grid_w) // (
            self.processor.video_processor.merge_size ** 2
        )
        log.info(
            "video tensor: %d frames %dx%d -> grid %s -> %d vision tokens",
            nv.n_frames, nv.width, nv.height, grid, vision_tokens,
        )

        # --- generate ---
        progress("generating", 0.0)
        t0 = time.perf_counter()
        chunks: list[str] = []
        last: Any = None
        timed_out = False

        # A cooperative timeout: stream_generate yields per token, so we can stop
        # between them. A thread with a join(timeout) would return control but leave
        # the MLX call running and the lock held, which is worse than useless.
        for res in stream_generate(
            self.model, self.processor, prompt,
            max_tokens=s.max_tokens,
            temperature=s.temperature,
            # `clone()`, not the shared instance: LLGuidanceLogitsProcessor carries
            # per-generation matcher state, and a spent matcher silently stops
            # constraining. Reusing one across two analyses made the second emit
            # llguidance's own grammar spec instead of an analysis. The clone shares
            # the compiled grammar and tokenizer, so it costs nothing.
            logits_processors=[self._logits_processor.clone()],
            **inputs,
        ):
            chunks.append(res.text)
            last = res
            elapsed = time.perf_counter() - t0
            if elapsed > s.generate_timeout_s:
                timed_out = True
                break
            progress("generating", min(0.99, res.generation_tokens / s.max_tokens))

        timings["generating_s"] = time.perf_counter() - t0
        progress("generating", 1.0)

        raw_text = "".join(chunks)
        if last is None:
            raise EngineError("Generation produced no tokens at all.")
        if timed_out:
            raise EngineError(
                f"Generation exceeded {s.generate_timeout_s:.0f}s and was abandoned "
                f"after {last.generation_tokens} tokens."
            )

        # --- parse ---
        progress("parsing", 0.0)
        t0 = time.perf_counter()
        parsed, parse_error = _parse(raw_text)
        timings["parsing_s"] = time.perf_counter() - t0
        progress("parsing", 1.0)

        return Result(
            raw_text=raw_text,
            parsed=parsed,
            parse_error=parse_error,
            unknown_field_names=prompts.unknown_fields(parsed) if parsed else [],
            prompt_version=prompts.PROMPT_VERSION,
            n_frames=nv.n_frames,
            frame_size=(nv.width, nv.height),
            vision_tokens=vision_tokens,
            prompt_tokens=last.prompt_tokens,
            generation_tokens=last.generation_tokens,
            finish_reason=last.finish_reason,
            peak_memory_gb=mx.get_peak_memory() / 1e9,
            timings=timings,
        )

    # --- Input preparation ----------------------------------------------------

    def _prepare(
        self, prompt: str, nv: videolib.NormalizedVideo
    ) -> tuple[dict[str, Any], tuple[int, int, int]]:
        """Build the model inputs once, and verify nothing rescaled them.

        `stream_generate` calls `prepare_inputs` itself when given `video=[path]`.
        Doing it here instead lets us inspect the real tensor before generating —
        and passing the result back through the public `input_ids`/`pixel_values`
        kwargs means the video is decoded once, not twice.
        """
        vp = self.processor.video_processor

        # `max_pixels` on the VIDEO processor is a budget over `t * h * w` — the whole
        # clip, not one frame (`_smart_resize_video`). PLAN.md M3 and CLAUDE.md both
        # say `max_edge ** 2`, which is the correct figure for the IMAGE processor and
        # divides one frame's budget across every frame here: measured, it crushed an
        # 18-frame 308x560 clip to 84x168 and 162 vision tokens. Sizing the budget to
        # exactly what the normalized clip needs makes the processor's resize a no-op
        # while still capping a clip that somehow arrives oversized. See NOTES.md M4.
        vp.max_pixels = nv.n_frames * nv.width * nv.height

        inputs = prepare_inputs(
            self.processor,
            videos=[str(nv.path)],
            prompts=prompt,
            image_token_index=getattr(self.model.config, "image_token_index", None),
            add_special_tokens=should_add_special_tokens(
                self.model.config.model_type, self.processor
            ),
            fps=nv.effective_fps,
            return_tensors="mlx",
        )

        thw = inputs.get("video_grid_thw")
        if thw is None:
            raise EngineError(
                "prepare_inputs returned no video_grid_thw — the clip was not "
                "processed as a video."
            )
        grid_t, grid_h, grid_w = (int(x) for x in thw[0])
        got_w, got_h = grid_w * vp.patch_size, grid_h * vp.patch_size
        if (got_w, got_h) != (nv.width, nv.height):
            raise EngineError(
                f"Frames were rescaled after normalization: {nv.width}x{nv.height} -> "
                f"{got_w}x{got_h}. max_edge no longer controls the resolution the model "
                f"sees. (max_pixels={vp.max_pixels}, grid={(grid_t, grid_h, grid_w)})"
            )
        expected_t = nv.n_frames // vp.temporal_patch_size
        if grid_t != expected_t:
            raise EngineError(
                f"Expected {nv.n_frames} frames ({expected_t} temporal patches), got "
                f"grid_t={grid_t}. The clip was re-sampled."
            )

        # Mirrors what stream_generate does with prepare_inputs' output: the three
        # named tensors are positional, everything else (pixel_values_videos,
        # video_grid_thw, ...) rides along as kwargs into generate_step.
        prepared: dict[str, Any] = {
            "input_ids": inputs["input_ids"],
            "pixel_values": inputs.get("pixel_values"),
            "mask": inputs.get("attention_mask"),
        }
        prepared.update(
            {
                k: v
                for k, v in inputs.items()
                if k not in ("input_ids", "pixel_values", "attention_mask")
            }
        )
        return prepared, (grid_t, grid_h, grid_w)


# --- Library contract checks --------------------------------------------------


def _assert_contract() -> None:
    """Fail at startup if mlx-vlm's sampling constants have drifted.

    `video.py` hardcodes these because it must not import mlx_vlm (hard rule 1). They
    are default *parameters* of `load_video`, not module constants, so the check reads
    the signature. If they change, `normalize()` starts handing the decoder a frame
    count it will quietly round off.
    """
    params = signature(load_video).parameters
    for name, ours in (
        ("frame_factor", videolib.FRAME_FACTOR),
        ("min_frames", videolib.MIN_FRAMES),
    ):
        theirs = params[name].default
        if theirs != ours:
            raise EngineError(
                f"mlx_vlm.load_video defaults have drifted: {name}={theirs}, but "
                f"video.py assumes {ours}. Update video.py and re-check the frame "
                "counts in tests/test_video.py."
            )


def _parse(raw_text: str) -> tuple[VideoAnalysis | None, str | None]:
    """Validate, always. Never trust model output as JSON (CLAUDE.md hard rule 6).

    No repair retry — decided 2026-08-05. M5's grammar makes structure a given; this
    still runs, because the grammar guarantees structure and not sense.
    """
    try:
        return VideoAnalysis.model_validate_json(raw_text), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"

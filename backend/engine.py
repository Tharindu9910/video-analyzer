"""The model. **The only module in this project that imports `mlx_vlm`** (CLAUDE.md
hard rule 1) — routes, schema and video handling must stay testable with it absent.

Loaded once at FastAPI startup, guarded by a lock so exactly one generation runs at
a time. The interesting work here is making sure the pixels we planned in `video.py`
are the pixels the vision tower actually sees; see `_prepare` and `_assert_contract`.

One analysis is **two** generations: the main pass over a 560 px clip, then the M9
face pass over its own higher-resolution normalization of the same upload. Two root
schemas, two prompts, two compiled grammars — and two logits processors that must
each be `.clone()`d per generation. The face pass is non-fatal by construction and
must stay that way; see `_face_pass`.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from inspect import signature
from pathlib import Path
from typing import Any, Callable, TypeVar

import mlx.core as mx
from mlx_vlm import load, stream_generate
from mlx_vlm.generate.dispatch import should_add_special_tokens
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.structured import build_json_schema_logits_processor
from mlx_vlm.utils import load_video, prepare_inputs
from pydantic import BaseModel

from backend import prompts
from backend import video as videolib
from backend.config import Caps, resolve_caps
from backend.schema import (
    ExpressionAnalysis,
    ExpressionConsistency,
    FacePass,
    Result,
    VideoAnalysis,
    check_expression_consistency,
)

# `Result` is defined in `schema.py` — it holds no mlx_vlm state, and the API tests
# construct one with the engine stubbed out. Re-exported here because this is where
# callers expect the analysis result type to live.
__all__ = ["Engine", "EngineError", "FacePass", "Result", "STAGES"]

log = logging.getLogger(__name__)

# The first four are the main pass. `expressions` is the whole M9 second pass —
# its own sampling, encoding, generation and validation — reported as one stage
# because splitting it would give the UI two identically-named steppers.
STAGES = ("sampling", "encoding", "generating", "parsing", "expressions")

ProgressFn = Callable[[str, float], None]

# `_parse` is shared by both passes; this is the root model it validates against.
M = TypeVar("M", bound=BaseModel)


class EngineError(RuntimeError):
    """Generation failed or was abandoned. Never swallowed silently."""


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
        # The M9 face pass's grammar. A second root schema means a second processor —
        # they are not interchangeable, and neither may be shared across generations.
        self._face_logits_processor: Any | None = None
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
        self._face_logits_processor = build_json_schema_logits_processor(
            self.processor.tokenizer, prompts.face_json_schema()
        )
        log.info(
            "json grammars compiled in %.2fs (prompt %s, face %s)",
            time.perf_counter() - t0,
            prompts.PROMPT_VERSION,
            prompts.FACE_PROMPT_VERSION,
        )

        factor = vp.patch_size * vp.merge_size
        if factor != videolib.SIZE_FACTOR:
            raise EngineError(
                f"video.py SIZE_FACTOR is {videolib.SIZE_FACTOR} but this processor "
                f"patches on {factor} (patch_size={vp.patch_size} * "
                f"merge_size={vp.merge_size}). Normalized clips would be resized a "
                "second time. Update SIZE_FACTOR."
            )
        if vp.temporal_patch_size != videolib.TEMPORAL_PATCH_SIZE:
            raise EngineError(
                f"video.py TEMPORAL_PATCH_SIZE is {videolib.TEMPORAL_PATCH_SIZE} but "
                f"this processor packs {vp.temporal_patch_size} frames per patch. "
                "video.vision_tokens() — and the budget /analyze rejects on — would be "
                "off by that factor."
            )

    @property
    def loaded(self) -> bool:
        return self.model is not None

    # --- Analysis -------------------------------------------------------------

    def analyze(
        self,
        video_path: Path,
        *,
        progress: ProgressFn = _noop,
        all_frames: bool | None = None,
        caps: Caps | None = None,
    ) -> Result:
        """`all_frames=True` sends every frame of the clip instead of sampling.

        None means "whatever `VA_ALL_FRAMES` says". The cost is entirely in the
        prefill: 30x the frames is 30x the vision tokens, and this machine is fanless.
        `video.plan()` refuses the sizes that are not worth attempting.

        `caps` carries the per-request limits `/analyze` already resolved, so the two
        agree on resolution and budget and `plan()` cannot reach a different verdict
        here than it did at upload. None falls back to the settings' own defaults,
        which is what `scripts/smoke_test.py` and any direct caller get.
        """
        if self.model is None:
            raise EngineError("Engine.load() was not called.")

        s = self.settings
        if caps is None:
            caps = resolve_caps(s, s.unrestricted)
        timings: dict[str, float] = {}
        if all_frames is None:
            all_frames = s.all_frames

        progress("sampling", 0.0)
        t0 = time.perf_counter()
        nv = videolib.normalize(
            Path(video_path),
            target_fps=s.target_fps,
            max_frames=s.max_frames,
            max_edge=caps.max_edge,
            all_frames=all_frames,
            max_vision_tokens=caps.max_vision_tokens,
        )
        timings["sampling_s"] = time.perf_counter() - t0
        progress("sampling", 1.0)

        try:
            # Only one generation at a time, and the lock covers encoding too —
            # prepare_inputs allocates the full pixel tensor. The face pass is a
            # second generation and stays inside the same lock (hard rule 4).
            with self._lock:
                result = self._analyze_locked(nv, timings, progress, caps)
                # After the main pass, deliberately: the primary analysis is already
                # in hand, so a face pass that fails costs nothing. It reads the
                # ORIGINAL upload, not `nv` — the whole point is more pixels per
                # face than the 560 px main clip has. `timings` is the same dict the
                # Result holds, so `expressions_s` lands in the stored file.
                result.faces = self._face_pass(Path(video_path), timings, progress)
                return result
        finally:
            nv.path.unlink(missing_ok=True)

    def _analyze_locked(
        self,
        nv: videolib.NormalizedVideo,
        timings: dict[str, float],
        progress: ProgressFn,
        caps: Caps,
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
            "video tensor: %d frames %dx%d at %.3f fps%s -> grid %s -> %d vision tokens",
            nv.n_frames, nv.width, nv.height, nv.effective_fps,
            " (every frame)" if nv.all_frames else "", grid, vision_tokens,
        )
        # The pure arithmetic in video.py is what `/analyze` budgets on before any
        # decoding happens. If it ever disagrees with the real grid, that budget is
        # fiction and every rejection message is wrong.
        predicted = videolib.vision_tokens(nv.n_frames, nv.width, nv.height)
        if predicted != vision_tokens:
            raise EngineError(
                f"video.vision_tokens() predicted {predicted} tokens but the real grid "
                f"{grid} gives {vision_tokens}. The upload-time budget check is no "
                "longer measuring what it claims to."
            )

        # --- generate ---
        progress("generating", 0.0)
        t0 = time.perf_counter()
        chunks: list[str] = []
        last: Any = None
        timed_out = False
        first_token_at: float | None = None

        # A cooperative timeout: stream_generate yields per token, so we can stop
        # between them. A thread with a join(timeout) would return control but leave
        # the MLX call running and the lock held, which is worse than useless.
        #
        # The clock starts at the FIRST TOKEN, not here. Everything before it is
        # prefill — one uninterruptible MLX call that no timeout can shorten, and the
        # part that grows with frame count: seconds when sampling, minutes with
        # `all_frames`. Counting it against the budget only meant aborting *after*
        # paying for it, throwing away the expensive half of the work to save the
        # cheap half. Prefill is recorded in timings instead, where it is useful.
        for res in stream_generate(
            self.model, self.processor, prompt,
            max_tokens=caps.max_tokens,
            temperature=s.temperature,
            # `clone()`, not the shared instance: LLGuidanceLogitsProcessor carries
            # per-generation matcher state, and a spent matcher silently stops
            # constraining. Reusing one across two analyses made the second emit
            # llguidance's own grammar spec instead of an analysis. The clone shares
            # the compiled grammar and tokenizer, so it costs nothing.
            logits_processors=[self._logits_processor.clone()],
            **inputs,
        ):
            if first_token_at is None:
                first_token_at = time.perf_counter()
                timings["prefill_s"] = first_token_at - t0
            chunks.append(res.text)
            last = res
            if time.perf_counter() - first_token_at > caps.generate_timeout_s:
                timed_out = True
                break
            progress("generating", min(0.99, res.generation_tokens / caps.max_tokens))

        timings["generating_s"] = time.perf_counter() - t0
        progress("generating", 1.0)

        raw_text = "".join(chunks)
        if last is None:
            raise EngineError("Generation produced no tokens at all.")
        if timed_out:
            raise EngineError(
                f"Generation exceeded {caps.generate_timeout_s:.0f}s and was abandoned "
                f"after {last.generation_tokens} tokens "
                f"(prefill took {timings.get('prefill_s', 0.0):.0f}s and is not "
                "counted against that budget)."
            )

        # --- parse ---
        progress("parsing", 0.0)
        t0 = time.perf_counter()
        parsed, parse_error = _parse(raw_text, VideoAnalysis)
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
            effective_fps=nv.effective_fps,
            all_frames=nv.all_frames,
            vision_tokens=vision_tokens,
            prompt_tokens=last.prompt_tokens,
            generation_tokens=last.generation_tokens,
            finish_reason=last.finish_reason,
            peak_memory_gb=mx.get_peak_memory() / 1e9,
            timings=timings,
        )

    # --- Advanced expression analysis (M9) ------------------------------------

    def _face_pass(
        self, video_path: Path, timings: dict[str, float], progress: ProgressFn
    ) -> FacePass:
        """The second pass. **This never raises** — that is its contract.

        A face pass that fails must not throw away a main analysis that already
        succeeded, so every exception below becomes a recorded `FacePass`. Not
        silent, though (CLAUDE.md hard rule 6): it is logged with a traceback, the
        message is written into the result file, and the UI renders it.
        """
        s = self.settings
        if not s.face_pass:
            return FacePass(status="skipped", error="VA_FACE_PASS is off.")

        progress("expressions", 0.0)
        t0 = time.perf_counter()
        nv: videolib.NormalizedVideo | None = None
        try:
            # Its own normalization of the original upload, at `face_max_edge`. No
            # `all_frames`: this pass wants resolution, and evenly spaced frames so
            # the timeline spans the clip. Sending every frame would cost both.
            nv = videolib.normalize(
                video_path,
                target_fps=s.face_target_fps,
                max_frames=s.face_max_frames,
                max_edge=s.face_max_edge,
                max_vision_tokens=s.max_vision_tokens,
            )
            return self._face_pass_locked(nv, progress)
        except Exception as exc:
            log.exception("expression pass failed for %s", video_path)
            return FacePass(
                status="failed",
                prompt_version=prompts.FACE_PROMPT_VERSION,
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            if nv is not None:
                nv.path.unlink(missing_ok=True)
            timings["expressions_s"] = time.perf_counter() - t0
            progress("expressions", 1.0)

    def _face_pass_locked(
        self, nv: videolib.NormalizedVideo, progress: ProgressFn
    ) -> FacePass:
        s = self.settings

        prompt = apply_chat_template(
            self.processor, self.config,
            prompts.build_face_question(nv.n_frames, nv.source.duration_s),
            video=[str(nv.path)], fps=nv.effective_fps,
        )
        # The same trap as the main pass, and just as invisible: no pad means the
        # model never sees the video and answers fluently anyway. See NOTES.md M1 Q2.
        pads = prompt.count("<|video_pad|>")
        if pads != 1:
            raise EngineError(
                f"Face prompt has {pads} <|video_pad|> tokens, expected exactly 1."
            )

        inputs, grid = self._prepare(prompt, nv)
        grid_t, grid_h, grid_w = grid
        vision_tokens = (grid_t * grid_h * grid_w) // (
            self.processor.video_processor.merge_size ** 2
        )
        log.info(
            "expression pass: %d frames %dx%d at %.3f fps -> %d vision tokens",
            nv.n_frames, nv.width, nv.height, nv.effective_fps, vision_tokens,
        )

        chunks: list[str] = []
        last: Any = None
        timed_out = False
        first_token_at: float | None = None
        t0 = time.perf_counter()

        for res in stream_generate(
            self.model, self.processor, prompt,
            max_tokens=s.face_max_tokens,
            temperature=s.temperature,
            # `clone()` for the same reason as the main pass, and with more at stake:
            # this is now the *second* generation of every analysis, which is exactly
            # the position where a spent llguidance matcher stops constraining and
            # the model emits llguidance's own grammar spec. NOTES.md M5 bug 2.
            logits_processors=[self._face_logits_processor.clone()],
            **inputs,
        ):
            if first_token_at is None:
                first_token_at = time.perf_counter()
            chunks.append(res.text)
            last = res
            if time.perf_counter() - first_token_at > s.generate_timeout_s:
                timed_out = True
                break
            progress("expressions", min(0.99, res.generation_tokens / s.face_max_tokens))

        raw_text = "".join(chunks)
        if last is None:
            raise EngineError("The expression pass produced no tokens at all.")
        if timed_out:
            raise EngineError(
                f"The expression pass exceeded {s.generate_timeout_s:.0f}s and was "
                f"abandoned after {last.generation_tokens} tokens."
            )
        log.info("expression pass generated %d tokens in %.1fs",
                 last.generation_tokens, time.perf_counter() - t0)

        parsed, parse_error = _parse(raw_text, ExpressionAnalysis)

        # The grammar bounds `frame` and `face_id` to fixed literals — it is compiled
        # once at startup and cannot know this clip's frame count or which ids the
        # model chose to list. These two checks close that gap. Counted and reported,
        # never used to drop entries: a timeline the model got slightly wrong is
        # still evidence, and quietly deleting it would hide the problem.
        checks = ExpressionConsistency(0, [], False, [])
        if parsed is not None:
            checks = check_expression_consistency(parsed, nv.n_frames)
            if any(checks):
                log.warning(
                    "expression output is inconsistent: %d frame ordinals past "
                    "n_frames=%d, face ids not in `faces`: %s, face_count=%d vs "
                    "%d listed, duplicate ids: %s",
                    checks.timeline_out_of_range, nv.n_frames,
                    checks.unknown_face_ids or "none",
                    parsed.face_count, len(parsed.faces),
                    checks.duplicate_face_ids or "none",
                )

        return FacePass(
            status="ok" if parsed is not None else "invalid",
            raw_text=raw_text,
            parsed=parsed,
            parse_error=parse_error,
            prompt_version=prompts.FACE_PROMPT_VERSION,
            n_frames=nv.n_frames,
            frame_size=(nv.width, nv.height),
            effective_fps=nv.effective_fps,
            vision_tokens=vision_tokens,
            generation_tokens=last.generation_tokens,
            finish_reason=last.finish_reason,
            timeline_out_of_range=checks.timeline_out_of_range,
            unknown_face_ids=checks.unknown_face_ids,
            face_count_mismatch=checks.face_count_mismatch,
            duplicate_face_ids=checks.duplicate_face_ids,
        )

    # --- Input preparation ----------------------------------------------------

    def _prepare(
        self, prompt: str, nv: videolib.NormalizedVideo
    ) -> tuple[dict[str, Any], tuple[int, int, int]]:
        """Build the model inputs once, and verify nothing resized or re-sampled them.

        `stream_generate` calls `prepare_inputs` itself when given `video=[path]`.
        Doing it here instead lets us inspect the real tensor before generating —
        and passing the result back through the public `input_ids`/`pixel_values`
        kwargs means the video is decoded once, not twice.

        Decoding is one step further in for the same reason: the frame count and the
        resolution are both decided in `video.py`, and both are checked here against
        what the vision tower actually got.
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

        # Decode here rather than letting `prepare_inputs` do it, so the frame count
        # can be *stated* instead of inferred. Given a path it calls
        # `load_video(path, fps=hint)`, which ignores the hint as a count and
        # re-derives one: `total_frames / video_fps * fps`, floored to a multiple of
        # FRAME_FACTOR. That arithmetic is a knife edge — the file holds exactly the
        # frames at exactly the rate we asked ffmpeg for, and cv2 reads both back
        # correctly, but the division still lands an ULP under the integer often
        # enough to matter, and flooring to an even number turns one ULP into two
        # lost frames. Measured: 5 of 24 clip lengths planned at 24 frames decoded
        # 22, failing the grid_t check below with "the clip was re-sampled" and no
        # hint as to why. `nframes` skips the arithmetic. `prepare_inputs` forwards
        # no such argument, but it takes an already-decoded clip in place of a path.
        try:
            frames, _ = load_video(str(nv.path), nframes=nv.n_frames)
        except ValueError as exc:
            raise EngineError(
                f"The decoder would not return {nv.n_frames} frames from the "
                f"normalized clip: {exc}"
            ) from exc
        # It also stops early on a failed read instead of raising, so the count it
        # returns is not necessarily the count it was asked for.
        if frames.shape[0] != nv.n_frames:
            raise EngineError(
                f"Decoded {frames.shape[0]} frames from the normalized clip, expected "
                f"{nv.n_frames}. The temp file is truncated or unreadable past that point."
            )

        inputs = prepare_inputs(
            self.processor,
            videos=[frames],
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
        # The ceiling `all_frames` is rejected against. Drift here would let a clip
        # past `plan()` that the decoder then quietly thins back down.
        ("max_frames", videolib.DECODER_MAX_FRAMES),
    ):
        theirs = params[name].default
        if theirs != ours:
            raise EngineError(
                f"mlx_vlm.load_video defaults have drifted: {name}={theirs}, but "
                f"video.py assumes {ours}. Update video.py and re-check the frame "
                "counts in tests/test_video.py."
            )


def _parse(raw_text: str, model: type[M]) -> tuple[M | None, str | None]:
    """Validate, always. Never trust model output as JSON (CLAUDE.md hard rule 6).

    No repair retry — decided 2026-08-05. M5's grammar makes structure a given; this
    still runs, because the grammar guarantees structure and not sense. Both root
    models go through here — the reasoning does not change with the schema.
    """
    try:
        return model.model_validate_json(raw_text), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"

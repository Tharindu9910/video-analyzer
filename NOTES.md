# NOTES.md — verified facts, benchmarks, deviations

Everything here was **observed on this machine**, not recalled. Dated entries; re-verify after
any dependency bump.

---

## M1 — Environment + API reconnaissance (2026-08-05)

### Installed versions (observed)

```
mlx==0.32.0            mlx-metal==0.32.0      mlx-lm==0.31.3      mlx-audio==0.4.7
mlx-vlm==0.6.10        transformers==5.14.1   llguidance==1.7.6
fastapi==0.141.1       uvicorn==0.52.1        starlette==1.3.1
pydantic==2.13.4       pydantic-settings==2.14.2
numpy==2.5.1           pillow==12.3.0         opencv-python==5.0.0.93
pytest==9.1.1          httpx==0.28.1
Python 3.12.13         ffmpeg 8.1.2 (/opt/homebrew/bin/ffmpeg)
```

### Model artifact

Path is **`models/Qwen2.5-VL-7B/`**, not `model/` as PLAN.md says.

`config.json` confirms the expected artifact:
- `"architectures": ["Qwen2_5_VLForConditionalGeneration"]`, `"model_type": "qwen2_5_vl"`
- `"quantization": {"group_size": 64, "bits": 4}` ✔ 4-bit
- `du -sh` → **5.3 GB** (plan expected 4.5–5 GB — close enough, not "materially different")

`preprocessor_config.json` **already contains `"image_processor_type": "Qwen2VLImageProcessor"`**,
so documented failure mode #1 (`Unrecognized image processor`) does not apply here.

One oddity, harmless: `vision_config.skip_vision: true` is present in `config.json`. It is **not**
honoured as a "skip vision" switch — vision demonstrably works (see the probe tests below). Left
alone.

### Q5 — Does the 0.1.11-era conversion load on 0.6.x? **Yes, cleanly.**

```
LOAD OK in 3.0s
model: Model
processor: Qwen2_5_VLProcessor
peak mem: 5.64 GB
```

No re-quantization needed.

### Chat template — vision handling is CORRECT, no swap needed

Documented failure mode #2 does **not** apply. The model ships a `chat_template.json` (separate
from `tokenizer_config.json`) whose Jinja explicitly handles both image and video content parts,
emitting `<|vision_start|><|image_pad|><|vision_end|>` and `<|vision_start|><|video_pad|><|vision_end|>`.

Observed, image path:
```
'<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe this.<|im_end|>\n<|im_start|>assistant\n'
vision_start: True | image_pad: True
```

**The template check in PLAN.md M1 cannot be run as written.** `AutoProcessor.from_pretrained()`
raises under transformers 5.14 without PyTorch:
```
ImportError: Qwen2VLVideoProcessor requires the PyTorch library but it was not found
```
Use `mlx_vlm.load()` instead — it resolves the sub-processors differently and needs no torch.
**Do not install torch to work around this.**

> Side note worth remembering: transformers 5.x resolves the sub-processors to
> `Qwen3VLImageProcessor` / `Qwen3VLVideoProcessor` (not the Qwen2VL ones) for this model.
> That mapping is why no torch is required. Preprocessing is empirically compatible — both probe
> tests below produced accurate, grounded output — but if visual quality ever looks subtly wrong,
> this is the first thing to suspect.

### Q1 — Does this version accept video directly? **Yes, natively.**

`generate()` takes a `video=` kwarg directly. No frame-list workaround needed.

```
generate(model, processor, prompt, image=None, audio=None, video=None, verbose=False, **kwargs)
load(path_or_hf_repo, adapter_path=None, lazy=False, revision=None, strict=True, **kwargs)
```

`mlx_vlm.generate.video.processor_handles_video(processor)` → **True** for our processor
(it declares a `videos` param *and* has a non-None `video_processor` component). That means we get
the **native video path** with real `<|video_pad|>` tokens and mRoPE temporal positions — not
mlx-vlm's degraded "send frames as ordered images" fallback.

`mlx_vlm.video_generate` **no longer exists** in 0.6.10 (`ModuleNotFoundError`). CLAUDE.md hard
rule #3 forbids shelling out to it; that's now moot but still correct in spirit.

`qwen_vl_utils` is **not installed and not needed**. Video decoding is `mlx_vlm.utils.load_video`,
which uses OpenCV.

### Q2 — Exact call shape for visual input

```python
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template

model, processor = load("./models/Qwen2.5-VL-7B")
config = json.load(open("./models/Qwen2.5-VL-7B/config.json"))   # plain dict is fine

# VIDEO — note: video=[path] is passed to BOTH calls
prompt = apply_chat_template(processor, config, question, video=[path], fps=1.0)
result = generate(model, processor, prompt, video=[path], max_tokens=..., temperature=0.0)

# IMAGE
prompt = apply_chat_template(processor, config, question, num_images=1)
result = generate(model, processor, prompt, image=[path], ...)
```

**TRAP — the single most dangerous finding in M1.** `apply_chat_template(..., num_videos=1)` is
accepted without error and **silently emits no vision tokens at all**:

```
num_videos kwarg OK: '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nDescribe this video.<|im_end|>\n<|im_start|>assistant\n'
```

No `<|vision_start|>`, no `<|video_pad|>`. `get_message_json()` has `num_images` and `num_audios`
parameters but **no `num_videos`** — the kwarg is swallowed by `**kwargs`. This reproduces exactly
the failure mode CLAUDE.md warns about (fluent, confident text that never saw the video), with no
error anywhere. **Always pass `video=[path]`, never `num_videos=`.**

`backend/engine.py` must assert `"<|video_pad|>" in prompt` before generating. Cheap, and it makes
this class of bug impossible to ship.

### Q3 — Structured output? **YES — available now, no server needed.**

This is better than PLAN.md M8 item 3 assumed. It is a direct library call, not an
`mlx_vlm.server` feature:

```python
from mlx_vlm.structured import build_json_schema_logits_processor
proc = build_json_schema_logits_processor(tokenizer, schema)   # schema: str | dict
generate(..., logits_processors=[proc])
```

`generate()` accepts `logits_processors` via `GenerateKwargs`. Backed by `llguidance==1.7.6`.
Feeding it `VideoAnalysis.model_json_schema()` should make malformed JSON structurally impossible
and delete the M5 repair path.

**Flagged, not adopted** — per PLAN.md M1 Q3 this is a decision to surface, not to take silently.
Recommendation in the M1 report.

### Q4 — Resolution and frame-count knobs

**Resolution — `processor.video_processor.max_pixels` is THE lever.** Defaults observed:

```
max_pixels = 12845056    min_pixels = 3136     fps = 2.0
patch_size = 14          merge_size = 2        temporal_patch_size = 2    max_frames = 768
```

That default is dangerously permissive. **`load_video()` does not resize**, and 4096×2160 =
8.8 M pixels sits *under* the 12.8 M default cap, so a 4K clip passes through at full resolution:

```
load_video(fps=1.0) -> array (12, 3, 2160, 4096) sampled_fps=0.882
frames=12 4096x2160 -> ~11242 tokens/frame -> ~67452 total vision tokens
```

~67 k vision tokens for a 13.6 s clip. Setting `max_pixels` fixes it — measured
below. `GenerateKwargs` also exposes `resize_shape: tuple[int,int]`, but `max_pixels` preserves
aspect ratio, so prefer it.

**Frame count — `fps`**, passed to `apply_chat_template(..., fps=)` and used by `load_video`.
Signature:
```
load_video(video_path, fps=2.0, nframes=None, min_frames=4, max_frames=768, frame_factor=2)
```
Note `fps=1.0` on a 13.6 s clip yielded **12 frames at an effective 0.882 fps**, not 13 —
`load_video` quantizes to `frame_factor=2`. Expect the frame count to be approximate.

### Proof that vision actually works — two grounded probes

Both used deliberately unguessable content so that "plausible text" could not pass.

**1. Still image** (red circle, blue rect, yellow triangle, 5 green squares, text `PURPLE ZEBRA 7412`):

```
1. **Circle**:   Color: Red      Quantity: 1
2. **Rectangle**: Color: Blue     Quantity: 1
3. **Triangle**:  Color: Yellow   Quantity: 1
4. **Small Squares**: Color: Green Quantity: 5
5. **Text**: "PURPLE ZEBRA7412"
```
Every shape, colour and count correct; OCR correct but for the dropped space. **10.9 s.**
Encouraging for OCR at 4-bit.

**2. Synthetic video** (640×480, 8 s — red ball moving left→right, static blue square bottom-left,
static yellow triangle bottom-right, text `ORANGE FALCON 8395`):

```
1. **Text**: "ORANGE FALCON 8395" displayed at the top center.
2. **Shapes and Colors**:
   - Two red circles are moving horizontally from left to right.
   - A blue square is stationary in the bottom left corner.
   - A yellow triangle is stationary in the bottom right corner.
3. **Movement**: ... blue square and yellow triangle remain stationary.
```
**41.0 s, peak 6.64 GB.** Text exact, positions exact, motion direction exact, static/moving
correctly separated. The "two red circles" is a real artifact — `temporal_patch_size=2` packs two
adjacent frames into one patch, so a fast-moving object reads as duplicated. Worth remembering
when `people_count` looks inflated on high-motion clips.

**3. Real 4 K sample** (`samples/9303549-uhd_4096_2160_25fps.mp4`, 4096×2160, 13.6 s, h264, 24.9 MB,
no audio stream) with `max_pixels = 560*560 = 313600`, `fps=1.0`:

Produced a coherent, detailed outdoor description (field/meadow, golden hour, person in green
crouching in grass, group in the background, clear sky, correctly reported **no visible text**).

**19.1 s, peak 5.97 GB.** Confirms the `max_pixels` clamp works and is the difference between a
usable 19 s analysis and a ~67 k-token stall.

### Benchmark summary

| Run | Config | Wall clock | Peak mem |
|---|---|---|---|
| Model load | — | 3.0 s | 5.64 GB |
| Still image | 800×600 | 10.9 s | — |
| Synthetic video | 640×480, 8 s, fps=1 | 41.0 s | 6.64 GB |
| Real 4 K clip | max_pixels=313600, fps=1 | 19.1 s | 5.97 GB |

Memory is nowhere near the 24 GB ceiling — CLAUDE.md is right that latency, not memory, binds.

---

## Deviations from PLAN.md / CLAUDE.md (M1)

| # | Plan says | Reality | Action |
|---|---|---|---|
| 1 | `transformers>=4.49` | mlx-vlm 0.6.10 **requires `transformers>=5.14.0`** | Pinned 5.14.1. Do not downgrade — it would uninstall mlx-vlm's own dependency. |
| 2 | Model at `model/` | Model at `models/Qwen2.5-VL-7B/` | Use the real path via `config.py`. Model not moved. |
| 3 | venv at `.venv/` | venv at `venv/` | Kept `venv/`. Both in `.gitignore`. |
| 4 | `pip install qwen-vl-utils` | Not needed on 0.6.10 | Not installed. |
| 5 | M1 template check via `AutoProcessor` | Raises without torch under transformers 5 | Verified via `mlx_vlm.load()` instead. |
| 6 | `mlx_vlm.video_generate` exists | Removed in 0.6.10 | N/A. |
| 7 | Structured decoding is an M8 maybe | Available now as a plain library call | Flagged for decision. |
| 8 | 3 sample clips | 1 clip present | Blocking M5/M8 regression testing. |
| 9 | `git log` has an M0 commit | Not a git repository | Awaiting go-ahead to `git init`. |

---

## Decisions taken after M1 (2026-08-05, user sign-off)

**1. M3 uses the native video path.** ffmpeg normalizes to a temp `.mp4` at `target_fps` /
`max_edge`; the engine passes `video=[path]` and clamps `max_pixels`. Rejected the
plan's JPEG-stills route — mlx-vlm's own source treats frames-as-images as a *fallback* for
processors that can't do video, and it costs the `<|video_pad|>` tokens and mRoPE temporal
encoding. PLAN.md M3 updated.

**2. M5 uses constrained decoding. No repair retry, ever.** Building the repair path in M5 would
mean building something we'd delete at M8. So M5 adopts
`build_json_schema_logits_processor` directly, and **M8 item 3 is struck as done**.

Three constraints on this, all from the user and all now in PLAN.md M5:

- **Pydantic validation stays.** Microseconds, and it catches grammar-implementation bugs rather
  than trusting llguidance blindly. `raw_text` is preserved on every result regardless.
- **A grammar guarantees structure, not sense.** The model can be forced into perfect JSON while
  emitting `"unknown"` for every scalar and `[]` for every list — valid and useless. A 100 % parse
  rate would never reveal it, and that crude "malformed output means the prompt is confusing the
  model" signal is exactly what we give up. Replacement diagnostic: log the **fraction of fields
  returning `"unknown"` or empty** across the three sample clips. That number, not parse success,
  is the M5 acceptance signal.
- **Timeboxed to one session.** If constrained decoding isn't producing valid output against the
  real schema by then, fall back to M5 as originally written and record the call here. **Not
  building both paths behind a flag.**

Explicitly *not* a goal: measuring how bad unconstrained 4-bit format adherence would have been.
That number isn't a deliverable and doesn't justify a throwaway subsystem.

**3. `confidence` is a fixed model, not `dict[str, float]`.** Open-ended object keys are what
JSON-schema grammar compilers handle worst. Now three named floats — `mood`, `weather`,
`camera_movement` — matching exactly the fields the UI surfaces. Simpler schema, tighter
constraint, less to go wrong. PLAN.md M2 updated.

**4. Staying on 4-bit weights.** OCR is a nice-to-have, not a primary requirement. The M1 probes
were encouraging (both probe strings read correctly at moderate size). Revisit the 8-bit weights
only if M8 shows OCR actually failing.

---

## M0 — Repo skeleton and sample clips (2026-08-05)

Tree created per PLAN.md, with `store.py` writing flat JSON (no database — see the scope lock).
`.gitignore` covers `venv/`, `.venv/`, `models/`, `data/`, `__pycache__/`, `*.pyc`, `.DS_Store`,
`.pytest_cache/`.

Regression clips, all ≤ 30 s, all `ffprobe`-readable:

| Clip | Resolution | Duration | Size | Audio | Role |
|---|---|---|---|---|---|
| `simple.mp4` | 1080×1920 **(portrait)** | 19.2 s | 9.6 MB | yes | single subject/location |
| `text.mp4` | 1920×1080 | 12.8 s | 5.2 MB | no | OCR ruler |
| `motion.mp4` | 4096×2160 **(4 K)** | 13.6 s | 24.9 MB | no | outdoor, moving camera, people |

Two useful properties fell out of this set: `simple.mp4` is **portrait**, which exercises
aspect-ratio handling in the `max_pixels` clamp, and `motion.mp4` is **4 K**, which is the clip
that proved the clamp is mandatory. `simple.mp4` has an audio stream — irrelevant, the model is
deaf, and the UI must not imply otherwise.

Removed an empty stray `backend/requirements.txt`; the real one lives at the repo root per PLAN.md.

---

## M2 — Output schema (2026-08-05)

`backend/schema.py`, Pydantic v2, `extra="forbid"` on every model including the nested ones.
`SCHEMA_VERSION = 1`. `tests/test_schema.py`: **20 tests, all passing in 0.44 s**, and they import
only `backend.schema` — they pass with `mlx_vlm` uninstalled, per hard rule 1.

Beyond the plan's two required cases (valid round-trip, malformed raises), the malformed set
covers the failure modes a 7B model actually produces: plausible-but-disallowed enum values
(`"drizzle"`, `"dolly"`, `"underwater"`), `people_count: "two"` as a word, `null` where the plan
mandates `[]`, a bare string where a list is required, and the **old `dict[str, float]` confidence
shape** so a regression to it can't pass silently.

Added beyond the plan's literal spec, all cheap and all defensible:
- `people_count: int = Field(ge=0)` and `Detection.count: int | None = Field(ge=0)` — a negative
  count is never a valid answer.
- `Confidence` floats bounded `ge=0.0, le=1.0`.
- `LocationType` / `Weather` / `CameraMovement` are named aliases, so the prompt, the grammar and
  the UI quote one list instead of three hand-copied ones.

### Grammar compile verified early (de-risks M5)

The schema was redesigned specifically for grammar-friendliness, so it was worth proving the
redesign works before building on it:

```
GRAMMAR COMPILED OK -> LLGuidanceLogitsProcessor
```

`build_json_schema_logits_processor(tokenizer, VideoAnalysis.model_json_schema())` compiles
cleanly — including the `$defs`/`$ref` indirection Pydantic emits for the nested `Person`,
`Detection` and `Confidence` models, the `int | None` union on `Detection.count`, and the numeric
`ge`/`le` bounds. None of the constructs I was unsure about are rejected.

This retires the main risk behind the M5 timebox. It does **not** prove the model produces *good*
content under the grammar — that is what the unknown/empty-field fraction is for at M5.
---

## M3 — Video handling (2026-08-05)

`backend/video.py` (probe / validate / normalize) and `backend/config.py` (env settings).
`pytest -q` → **48 passed in 4.75 s**, of which 28 are M3. Neither module imports `mlx_vlm`.

### Sample clip ground truth (ffprobe)

| clip | source | duration | fps | codec | audio |
|---|---|---|---|---|---|
| `simple.mp4` | 1080×1920 **portrait** | 19.18 s | 24 | h264 | **yes** |
| `text.mp4` | 1920×1080 | 12.77 s | 30 | h264 | no |
| `motion.mp4` | 4096×2160 **4K** | 13.60 s | 25 | h264 | no |

These are pinned in `tests/test_video.py::SAMPLE_FACTS`. Swapping a sample clip now fails the
suite loudly instead of quietly changing what the M5/M8 regression set means.

`simple.mp4` carries an **audio stream**. The model is deaf (CLAUDE.md); `normalize()` passes
`-an` so the audio never reaches it, and the UI must not imply otherwise at M7.

### Normalization results at the defaults (`target_fps=1.0`, `max_frames=24`, `max_edge=560`)

| clip | frames | effective fps | output size |
|---|---|---|---|
| `simple.mp4` | 18 | 0.9391 | 316×560 |
| `text.mp4` | 12 | 0.9399 | 560×316 |
| `motion.mp4` | 12 | 0.8824 | 560×296 |

Verified end to end — `load_video(normalized_path, fps=effective_fps)` returned
`(18, 3, 560, 316)`, `(12, 3, 316, 560)` and `(12, 3, 296, 560)` respectively, at exactly the
requested effective fps. **Zero re-sampling, zero re-scaling.**

### Deviation: `normalize()` returns `NormalizedVideo`, not `Path`

PLAN.md M3 specifies `normalize(...) -> Path`. It returns a small model carrying
`path`, `n_frames`, `effective_fps`, `width`, `height`, `source` instead.

`load_video` computes its own frame count as `total_frames / video_fps * fps`. The engine must
therefore pass the *same* fps the clip was written at, or it re-samples our carefully chosen
frames — silently, and `max_edge` stops meaning anything. That number is computed inside
`normalize()` and cannot be reconstructed from a bare `Path` without a second ffprobe. The
alternative was for the engine to re-probe and re-derive it, which is the same work plus a
chance to disagree. `test_normalize_output_is_consumed_without_resampling` locks the contract in.

### Frame counts are rounded down to even, floor 4

`load_video` quantizes to `frame_factor=2` and rejects fewer than `min_frames=4`. `plan_sampling`
pre-applies both, so the engine gets exactly the frame count we planned rather than a silently
reduced one. This is why `simple.mp4` yields 18 frames from 19.18 s, not 19. FRAME_FACTOR and
MIN_FRAMES are duplicated as constants in `video.py` — it must not import `mlx_vlm` (hard rule 1),
so the coupling is a comment rather than an import. If mlx-vlm changes them, this is the seam.

### Over-`max_frames` clips: rate is lowered, never truncated

A 90 s clip at `target_fps=1.0` would be 90 frames. `plan_sampling` returns 24 frames at
0.267 fps, so the sample still spans all 90 s. Confirmed by test: the normalized output's own
duration is still ~90 s. Never "the first 24 frames".

### ffmpeg gotcha: sub-1 fps output needs an explicit `-r`

Writing a 1.04 fps stream to mp4 with only `-vf fps=...` fails:

```
Error submitting a packet to the muxer: Not yet implemented in FFmpeg, patches welcome
[out#0/mp4] Error muxing a packet
```

The muxer cannot handle the fractional timebase the filter produces. Passing the same rate again
as an output option (`-r {effective_fps}`) fixes it. Since every clip longer than `max_frames`
seconds normalizes to *below* 1 fps, this would have broken exactly the long clips the cap exists
to handle. Not obvious from the error text.

### Additions beyond the plan's literal spec

- **Rotation handling.** `probe()` reads the display-matrix rotation from `side_data_list` (or the
  legacy `rotate` tag) and transposes width/height for ±90. ffmpeg autorotates on decode, so
  scaling off the coded dimensions would come out sideways and mis-sized on phone footage.
  **Now verified** — see below.
- **`too_short` rejection.** Below 4 frames `load_video` raises from inside the engine. Caught at
  upload time instead, where the message can say something useful.
- **Timeouts** on both ffprobe (30 s) and ffmpeg (180 s). A hung ffmpeg must fail, not wedge the
  M6 queue.
- **`VideoError` carries `code` + `http_status`**, so M6 maps errors without re-deriving the
  reason. 413 too_long/too_large, 415 wrong_type/unreadable/too_short, 422 normalize_failed.
- **`require_ffmpeg()`** for the M6 lifespan check and `/health`, per CLAUDE.md.
- CRF 18 for the intermediate. It is fed straight to a 4-bit model that already loses fine detail;
  no reason to add compression artifacts on top of quantization loss.

### Rotation: verified (2026-08-05, before M4)

`-metadata:s:v rotate=90` is a **no-op on ffmpeg 8.1.2**. The legacy `rotate` tag was dropped in
favour of display-matrix side data; the remux succeeds, ffprobe reports no rotation at all, and
you get a fixture that silently tests nothing. Use **`-display_rotation 90` as an *input* option**:

```bash
ffmpeg -y -display_rotation 90 -i samples/simple.mp4 -c copy rotated.mp4
```

Result on a 1080×1920 portrait clip remuxed to rotation 90:

| stage | outcome |
| --- | --- |
| `probe()` | 1920×1080, `rotation=90` — display dims, coded dims transposed |
| `normalize()` | 18 frames, **560×316** landscape (not the source's portrait 316×560) |
| re-probe of output | 560×316, `rotation=0` — no residual for the decoder to re-apply |

Dimensions alone don't prove this: a squashed frame has the right shape too. Compared pixels
against `simple.mp4` normalized the same way — first frame, mean abs difference:

| candidate | diff |
| --- | --- |
| upright turned 90° CCW | **0.48** (codec noise) |
| upright turned 90° CW | 77.22 |
| upright not turned, just resized | 54.41 |

So the rotated clip normalizes to exactly the upright clip turned 90°, aspect preserved. The
margin is wide enough that the test threshold (5.0) is not delicate.

The fixture is **generated in a module-scoped pytest fixture, not committed**: it is a 9.6 MB
near-duplicate of `simple.mp4` differing in one metadata field, and generating it keeps the two
from drifting apart. `tests/test_video.py::test_normalize_rotated_clip_comes_out_upright`.

---

## M4 — Engine wrapper (2026-08-05)

`backend/engine.py` is the only `mlx_vlm` importer. `scripts/smoke_test.py` is the debug loop.

### PLAN.md and CLAUDE.md were wrong about `max_pixels` — corrected

**On the video processor, `max_pixels` is a budget across the whole clip, not one frame.**
`_smart_resize_video` compares `t_bar * h_bar * w_bar` against it. So `max_edge ** 2` — the figure
in PLAN.md M3, and correct for the *image* processor — hands one frame's worth of pixels to all
`n` frames at once. Measured on `simple.mp4` with `max_pixels = 560**2 = 313600`:

| | frames × size | grid (t,h,w) | vision tokens |
| --- | --- | --- | --- |
| `max_pixels = max_edge**2` | 18 × **84×168** | (9, 12, 6) | **162** |
| `max_pixels = n*w*h` | 18 × **308×560** | (9, 40, 22) | **1980** |

A 12× loss of resolution, silently, on every clip — and it gets *worse* the more frames you
sample, which is exactly backwards. All three samples were affected (`text.mp4` and `motion.mp4`
both fell to 196×112).

The engine now sets `max_pixels = nv.n_frames * nv.width * nv.height`, derived from the clip
rather than from `max_edge`. That is immune to rounding in `target_size()`, makes the processor's
resize a provable no-op, and still clamps anything that arrives oversized. `_prepare()` asserts
the returned `video_grid_thw` matches the normalized dimensions and raises if not, so a silent
rescale cannot recur.

### The third rescale stage is real — `target_size` now snaps to 28

Even with the budget fixed, `_smart_resize_video` rounds both edges to
`patch_size * merge_size = 28`. The old even-number rounding put us off that grid (316 → 308,
296 → 308), so every frame was resampled a second time, bilinearly, after ffmpeg had already
scaled it. `video.SIZE_FACTOR = 28` fixes this; any multiple of 28 is a fixed point of the
processor's rounding, so ffmpeg does the resize once with a better filter.

Cost: snapping can nudge the short edge by up to half a patch block (320×240 → 308×252). That
distortion is inherent to the patch grid, not introduced by us — pass 320×240 through untouched
and the processor produces the same 308×252 anyway.

Normalized geometry changed as a result: **308×560 / 560×308 / 560×308**, was 316×560 / 560×316 /
560×296.

### Library contract checks (fail at startup, not at 3 a.m.)

- `_assert_contract()` reads `frame_factor` and `min_frames` from `load_video`'s **signature** —
  they are default parameters, not module constants — and raises if they no longer match
  `video.py`'s hardcoded copies.
- `load()` compares `patch_size * merge_size` against `SIZE_FACTOR`.
- `tests/test_engine_contract.py` covers both plus the resize arithmetic, without loading the
  model, so the whole file runs in milliseconds.

### Single decode, not two

`stream_generate` calls `prepare_inputs` itself when handed `video=[path]`, which would mean
decoding the clip a second time just to inspect the tensor. Instead `_prepare()` calls
`prepare_inputs` once and passes the result back through the public `GenerateKwargs` fields
`input_ids` / `pixel_values` / `mask`; `dispatch.py` skips its own call when `input_ids` is set.
The remaining keys (`pixel_values_videos`, `video_grid_thw`) ride along as kwargs, mirroring what
`dispatch.py` does with them.

Also note `prepare_inputs` does `fps_hint = kwargs.pop("fps", 2.0)` — **`generate()` defaults to
2.0 fps, not the value given to `apply_chat_template`.** Harmless on a normalized clip (the frame
count is capped at `total_frames` regardless) but it must be passed explicitly or the mRoPE
timestamps are wrong.

### Timeout is cooperative, not a thread

`stream_generate` yields per token, so the elapsed check sits between tokens. A worker thread with
`join(timeout)` would hand back control while leaving the MLX call running and the lock held —
strictly worse than not having a timeout.

### Smoke test results, all three clips

| clip | frames × size | vision tok | prompt tok | gen tok | generate | peak mem |
| --- | --- | --- | --- | --- | --- | --- |
| `simple.mp4` | 18 × 308×560 | 1980 | 2031 | 219 | 23.9 s | 7.02 GB |
| `text.mp4` | 12 × 560×308 | 1320 | 1371 | 310 | 22.7 s | 6.69 GB |
| `motion.mp4` | 12 × 560×308 | 1320 | 1371 | 246 | 20.6 s | 6.69 GB |

Load 2.2–2.3 s, 5.64 GB resident. Sampling 0.3–1.1 s, encoding 0.2–0.3 s. Well inside the
30–120 s envelope CLAUDE.md predicts, and ~7 GB peak against ~24 GB — memory is indeed not the
binding constraint.

Output is grounded on all three: `simple.mp4` gets the reindeer costume and wooden floor,
`motion.mp4` the children in green setting out a tarp in a field, and `text.mp4` **reads**
"The Star-Spangled Banner" off the framed document and the cursive "America" on the star. OCR
survives 4-bit at 560 px — worth remembering when tuning `max_edge` in M8.

Parsing fails on all three, as expected: `PROMPT_VERSION = "m4-placeholder"` asks for prose.
M5 replaces it with the schema-constrained prompt.

---

## M5 — Prompting and constrained decoding (2026-08-05)

**Constrained decoding was adopted. The fallback path in PLAN.md M5 (fence-stripping,
balanced-brace extraction, one repair call, `status="partial"`) was never built.** Well inside the
one-session timebox — most of the session went on prompt content, not on the grammar, which worked
first try as M1 predicted.

### Acceptance

3 clips × 3 consecutive runs, `PROMPT_VERSION = "m5-constrained-5"`, `SCHEMA_VERSION = 2`:

| clip | parsed | unknown | gen tokens | generate |
| --- | --- | --- | --- | --- |
| `simple.mp4` ×3 | yes | **0/9** | 221 | 30.6 / 37.0 / 40.1 s |
| `text.mp4` ×3 | yes | 3/9 | 364 | 32.4 / 42.5 / 41.5 s |
| `motion.mp4` ×3 | yes | **0/9** | 293 | 30.7 / 41.3 / 37.7 s |

**9/9 parsed first try. Mean unknown/empty fraction 11 %.** Token counts are identical across
runs — temperature 0 with a fixed grammar is deterministic, so a change in output is a real signal.

Generation time drifts up ~30 % over nine consecutive runs (30 s → 40 s). That is the fanless M4
throttling exactly as CLAUDE.md warns. Benchmark on a cold machine or the numbers lie.

### Three bugs, in the order they bit

**1. A separate system turn duplicates the vision token.** Sending
`[{"role":"system",...},{"role":"user",...}]` put a `<|video_pad|>` on *both* messages, and the
processor then indexed past the end of `video_grid_thw`:

```
IndexError: index 1 is out of bounds for axis 0 with size 1
```

`get_message_json` has `skip_image_token` and `skip_audio_token` but **no `skip_video_token`**, so
non-target messages keep their video pad. Same family as the `num_videos` trap in M1 Q2 — the
video path keeps being the one nobody wired up. Fixed by folding the instructions into the single
user turn. `engine.py` now asserts the pad count is **exactly 1**, not merely present; the old
`in` check would have passed this happily.

**2. The logits processor is stateful and must not be reused.** One
`LLGuidanceLogitsProcessor` shared across analyses left a spent matcher on the second call, and
`text.mp4` came back as llguidance's *own serialized grammar spec* instead of an analysis — 1200
tokens of `{"grammars":[{"name":"json_schema",...`. The class provides `clone()` and `reset()` for
exactly this. `analyze()` now passes `self._logits_processor.clone()`; the clone shares the
compiled grammar and tokenizer, so it costs nothing and the grammar is still compiled once at
startup.

Worth noting how this failed: the *first* clip of every run was always fine. A single-clip smoke
test would never have caught it.

**3. Repetition loops are stopped by the schema, not by the prompt.** `text.mp4` tried to
transcribe a whole framed poem off a 560 px frame, degenerated, and burned all 1200 tokens:

```
"...O'er the rockers red glare O'er the rockers red glare O'er the rockers red glare..."
```

Telling the prompt "at most about eight words per entry" only moved the loop from *inside one
string* to *the array around it* — same 1200 tokens, now as 60 short entries. What fixed it was
adding `max_length` to the lists and free-text fields in `schema.py`, which Pydantic emits as
`maxItems`/`maxLength` and llguidance enforces during decoding. The loop becomes structurally
impossible. 1200 tokens → 364, and it parses.

This is the argument for constrained decoding restated: the grammar is a place to put invariants,
not just a JSON-shape guarantee. `SCHEMA_VERSION` 1 → 2.

### Prompt ordering: recency did not help

Field guidance sits **before** the schema and example. Moving it after them — on the theory that
~2000 tokens of schema dilute it — measurably made things worse (`text.mp4` also emptied
`actions`). Reverted. A short imperative appended at the very end is worth keeping; the long block
is not.

### Known weakness: `text.mp4` location fields

`location`, `location_type` and `environment` come back `"unknown"` on all three runs. This is the
entire 11 %. The model is not confused — its own summary says *"suggesting an indoor setting"* in
the same response where `location_type` is `"unknown"`. Four prompt revisions, including an
explicit "every shot happens somewhere, these must never be unknown" at the tail, did not move it.

Stopped there deliberately: the other two clips are at 0/9, and further tuning would be fitting
the prompt to one clip rather than improving it. Logged for M8. If it matters, the lever to try is
resolution (`max_edge`), since the clip is an abstract close-up on a plain blue backdrop and
detail is what is missing.

### Content quality

Grounded on all three, and the constrained output is not obviously worse than M4's free prose:
`motion.mp4` gets *"children in green uniforms pulling a large net through tall grass"* with a
red-haired girl inspecting it; `text.mp4` reads the anthem text and the cursive "America";
`simple.mp4` gets the reindeer costume, the wooden floor and the child leaving frame.

`people_count` on `motion.mp4` reads 4 against a visibly larger group — consistent with the
`temporal_patch_size=2` caveat in CLAUDE.md, and a high-motion clip is exactly where that bites.
Not chased at M5.

---

## M6 — FastAPI backend (2026-08-05)

`backend/main.py`, `backend/jobs.py`, `backend/store.py`. Flat JSON files, no database.

### Acceptance, against the real model

```
$ curl -s -F file=@samples/simple.mp4 localhost:8000/analyze
{"job_id":"841cc5318e93","status":"queued","queue_position":0}
```

Polling showed `sampling → generating → done`, `progress` climbing, `elapsed_s` advancing;
`GET /jobs/{id}/result` returned 200 with a valid `VideoAnalysis`, `schema_version: 2`,
`prompt_version: "m5-constrained-5"`, timings and source metadata. One file in `data/results/`,
`data/uploads/` empty afterwards.

Two more uploads while the first was running queued correctly and ran one at a time.

### `curl -F` does not send a video content type — the plan's own command was rejected

```
{"error":{"code":"wrong_type","message":"Expected a video file, got content type 'application/octet-stream'."}}
```

`curl -F file=@clip.mp4` sends `application/octet-stream`, and so do several browsers for less
common containers. The header is a hint; **ffprobe is the authority**, and it runs a moment later
anyway. `validate_upload` now rejects only content types that positively claim to be something
else, and passes the generic binary types through to ffprobe. A junk file uploaded as
`application/octet-stream` is still rejected 415 — by ffprobe, which is the check that means
something.

Worth noting how this was found: 98 tests passed first, because every test sent
`content_type="video/mp4"` like a browser would. Running the acceptance command from the plan
verbatim is what caught it.

### `queue_position` counts the running job

Originally it was the index in the pending list, so a job submitted while another was mid-analysis
reported `0`. Technically "next to run"; reads to a waiting user as "starting now". It now means
*how many jobs must finish before this one starts* — the running job counts, so that case reports
1, and a terminal job reports `null`.

### Design notes

- **The queue is the concurrency control.** One `asyncio.Queue`, one worker task. Not a
  placeholder for a pool — MLX is single-inference-only on 24 GB (hard rule 4), and without the
  queue the engine's own lock would just make requests block invisibly inside the executor.
- **`analyze()` runs via `asyncio.to_thread`.** It is blocking MLX work; on the event loop it
  would stall polling for the whole 30–120 s and make the progress bar a lie.
- **The worker cannot die.** A crash outside the analysis is caught, logged and marked
  `failed` — otherwise the worker task ends and every later upload sits in `queued` forever.
  `test_one_failed_job_does_not_wedge_the_queue` covers it.
- **Uploads stream to disk with the size limit enforced per chunk**, so a 4 GB POST cannot decide
  how much memory this process uses.
- **`store.save` writes to `.tmp` then renames**, so a reader never sees a half-written file.
- **`backend.engine` is imported inside `lifespan`**, not at module scope. Importing
  `backend.main` therefore does not import `mlx_vlm`, and `tests/test_api.py` runs the whole
  route surface against a stub in milliseconds — 22 tests, no model.

`tests/test_api.py` mirrors `engine.Result` as a local `StubResult` rather than importing it (that
import would pull in mlx_vlm). `test_engine_contract.py::test_result_fields_match_the_api_stub`
fails if the two drift.

### For M7: the progress bar will sit at zero for ~20 s

Observed on `simple.mp4`: `generating` reported `progress=0.0` for the first ~20 s of a 30 s
generation, then climbed 0.037 → 0.15 → done. The stall is prefill — ~2000 vision tokens plus a
~3000-token prompt are processed before the first token is yielded, and `progress` is
`generation_tokens / max_tokens`, which is honestly zero until then.

The `encoding` stage does **not** cover this: it is only `prepare_inputs` (0.29 s). The expensive
vision encoding happens inside `stream_generate`'s prefill, where there is no hook to observe it.

So M7 should render `generating` with `progress == 0` as an indeterminate/busy state rather than a
0 % bar. Do not paper over it with a timer — PLAN.md M6 is explicit that the bar is driven by real
stages, not a fake clock.

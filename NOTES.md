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

`Result` now lives in `schema.py` and both sides import it — see "Pre-M7" below.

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

---

## Pre-M7 — four checks before building the frontend

### 1. `Result` moved to `schema.py`

It was defined in `engine.py` and copy-pasted into `tests/test_api.py`, with
`test_result_fields_match_the_api_stub` keeping the two aligned. Two definitions of one thing,
plus a test to make up for it. `Result` holds no `mlx_vlm` state, so it now lives in `schema.py`;
`engine.py` and `test_api.py` both import it and the contract test is deleted.

One wrinkle: `Result.unknown_fraction` needs `prompts.scored_fields()`, and `prompts` imports
`schema` for `VideoAnalysis`. The import is therefore inside the property body, not at module
scope. Noted in the code so nobody "tidies" it back up into a circular import.

### 2. `prompt_progress_callback` — **does not exist in mlx-vlm.** No prefill progress bar.

The parameter exists in **mlx-lm** (`mlx_lm/generate.py:320`, called per prefill chunk at
`:429`/`:444`/`:463`). mlx-vlm does not use it. `mlx_vlm.stream_generate` takes
`**kwargs: Unpack[GenerateKwargs]`, and that TypedDict has 40 keys — none of them a progress
callback. mlx-vlm has its own `generate/ar.py::generate_step` with its own chunked prefill loop,
and the only callback it takes is `prompt_cache_checkpoint`, which is a cache-persistence hook,
not a progress hook. Zero occurrences of `prompt_progress_callback` anywhere under `mlx_vlm/`.

So the ~20 s prefill stall stands. **M7 renders it as indeterminate.** No estimator, no timer.

### 3. `status="partial"` is unreachable — but the *view* is not dead. It is reachable by truncation.

Two separate things, and they were conflated:

- The literal status string `"partial"` belongs to the M5 fallback path (fence-stripping,
  brace extraction, one repair call) that **was never built**. It appears nowhere in the code.
  `_persist` writes exactly three statuses: `ok`, `invalid`, `failed`.
- The *state* M7's partial view exists for — parsed output missing, `raw_text` present — is
  `status="invalid"`, and it is very much reachable. The grammar guarantees every emitted token
  is a valid JSON prefix. It does not guarantee generation finishes. Hit `max_tokens` mid-object
  and you get a well-formed prefix that Pydantic rejects.

Reproduced against the real model, not argued from first principles:

```
$ venv/bin/python scripts/smoke_test.py samples/simple.mp4 --max-tokens 80
{"summary": "A child in a reindeer costume dances and moves around in a room with a plain
wall and wooden floor. ...", "mood": "play
NOT VALID against the schema: ValidationError: 1 validation error for VideoAnalysis
  Invalid JSON: EOF while parsing a string at line 1 column 347
gen tokens     80  (finish: length)
```

**How to trigger it for M7:** `VA_MAX_TOKENS=80 venv/bin/uvicorn backend.main:app --port 8000`,
then upload any clip. The result endpoint returns 422 with the truncated `raw_text`.

`finish_reason` distinguishes the two causes and is already in the stored payload:
`"length"` means truncated (raise `VA_MAX_TOKENS`), anything else means genuinely malformed —
which would be an llguidance bug worth reporting. M7 says "cut off at the token limit" for the
first and "invalid output" for the second. `tests/test_api.py`'s unparseable stub now returns a
truncated prefix with `finish_reason="length"` rather than the fictional `"I am not JSON."`,
because free-form garbage is no longer a reachable failure mode.

### 4. Yes, M5 logs the empty-field fraction — and it is now in the result payload

It already existed in three places: `Result.unknown_field_names` / `Result.unknown_fraction`,
computed by `prompts.unknown_fields()`; `scripts/smoke_test.py` printing it per run and
aggregating across clips (`mean unknown/empty fraction`, plus `unknown on EVERY run`); and the
M5 acceptance table above — 9/9 parsed, mean 11 %, all of it `text.mp4`'s location fields.

What was missing was the **denominator** in the stored result. `extra["engine"]` carried
`unknown_fields` (the names) but nothing to divide by, so the UI would have had to re-derive the
scoring rules that live in `prompts.py`. `_persist` now also stores `scored_fields` (currently 9)
and `unknown_fraction`. M7 shows it as "N of 9 fields answered".

Covered by `test_the_unknown_field_metric_is_stored_with_every_result`.

99 tests pass.

---

## M7 — Frontend (2026-08-05)

Three files, no build step, no framework, no CDN: `frontend/index.html`, `style.css`, `app.js`.
Served by the `StaticFiles` mount `main.py` already had at `/`. One backend change: `/health` now
returns a `limits` block, because the client-side size check needs the number the server rejects
on. The server still enforces it — the client check only saves a doomed 200 MB POST.

### Acceptance

Driven end to end through the real page code under jsdom against the running server — a real
`File` handed to `submit()`, exactly as a drop does — so this exercises the actual upload, the
actual poll loop and the actual DOM, not a description of them.

```
--- motion.mp4
after POST : queued | One analysis runs at a time.
   0s  stage=sampling…    bar=indeterminate
   1s  stage=encoding…    bar=indeterminate
   2s  stage=generating…  bar=indeterminate
  30s  stage=done         bar=settled
stage chips: sampling:done encoding:done generating:done parsing:done
metric     : 9 of 9 fields answered
summary    : A group of children in green uniforms are working together in a grassy field…
raw open   : false | Raw JSON
```

Rejections, all three legible and in the right place:

| file | caught by | shown where | message |
|---|---|---|---|
| 210 MB `big.mp4` | client, before upload | drop zone | "That file is 210 MB. The limit is 200 MB." |
| `notes.txt` (`text/plain`) | client, before upload | drop zone | "That looks like a text/plain file, not a video." |
| text file named `fake.mp4`, typed `video/mp4` | server → ffprobe | work pane | "That file could not be read as a video" |

The third is the interesting one: it passes the client check by lying about its type, and ffprobe
rejects it anyway. The client check is a courtesy, not a gate — same position the server takes.

### The bar is indeterminate, and that is the honest answer

`GET /jobs/{id}` does report a numeric `progress`, and it is tempting to bind a bar to it. Don't.
Measured on `simple.mp4`:

```
sampling     progress=0.0    elapsed=0.01
generating   progress=0.0    elapsed=6.1     <- prefill
generating   progress=0.0    elapsed=18.26   <- still prefill
generating   progress=0.065  elapsed=24.38
generating   progress=0.175  elapsed=30.49
done         progress=1.0    elapsed=30.97
```

Two separate lies in one number. It sits at 0 for 18 of 31 seconds (prefill, and mlx-vlm exposes
no hook to observe it — see "Pre-M7" #2), and then it stops at 0.175 and jumps to 1.0, because
the denominator is `max_tokens` and the model finished at 221 of 1200. A bar that crawls to 17%
and teleports to done is worse than one that says it doesn't know.

What *is* honest is which of the four stages we are in — four discrete facts the API reports
truthfully — so that is the stepper, with a shuttling indeterminate sliver beneath it and the
elapsed clock beside it. The `generating` hint says out loud what the bar cannot: *"the first
~20 s is the model reading the frames, before any text appears."*

### Other decisions

- **All model text goes in via `textContent`, never `innerHTML`.** It is untrusted generated text
  landing in a page. Checked: a `summary` of `<img src=x onerror=…>` renders as visible text,
  injects 0 elements, and does not fire. There is one `text()` helper and everything routes
  through it.
- **The unknown-field metric is on the result card** — "9 of 9 fields answered", amber below 75%,
  with the missing field names in the tooltip. `text.mp4` shows "6 of 9" in amber, which is the
  known `location`/`location_type`/`environment` weakness from M5 surfacing on its own rather
  than sitting in a log nobody reads.
- **The invalid-output case renders, and distinguishes its two causes** via `finish_reason`:
  `"length"` gets "the model ran out of room" plus the raise-`VA_MAX_TOKENS` remedy; anything
  else gets "this should not happen, investigate" — because under a grammar it genuinely
  shouldn't. Raw pane auto-opens, status line reads "done — output did not validate" rather than
  a bare green "done".
- **"There is no audio" is stated twice** — under the drop zone and above the on-screen-text
  block — per CLAUDE.md. `ocr` is labelled "On-screen text", never "transcript".
- **`<video>` preview hides itself on `error`**, so a rejected non-video shows the filename and
  the rejection rather than a black rectangle.

Verified under jsdom against the two real payloads (`status: ok` and `status: invalid`) captured
from the running server, plus the live drop-to-render run above. 99 tests still pass.

---

# Post-M8 — "Send every frame" (2026-08-06)

Requested directly by the user: a switch that stops sampling the clip and sends every frame to
the model. Not in PLAN.md; recorded here rather than folded into a milestone, because M0–M8 are
finished and this changes the sampling contract they were written against.

### What it is

- `POST /analyze` takes an optional `all_frames` form field. Absent means the server default,
  `VA_ALL_FRAMES` (off), so plain `curl -F file=@clip.mp4` is unchanged.
- On, `target_fps` and `max_frames` are bypassed **entirely** — no half-applied compromise
  between "1 fps" and "everything". `max_edge` still applies: resolution is the quality knob
  (CLAUDE.md), and dropping it here would multiply the token cost a second time.
- `video.plan()` is now the one place sampling is decided. `/analyze` calls it at upload time so
  a request that cannot be executed is a 413 while the user is still looking at the upload;
  `normalize()` calls it again and carries it out. Pure arithmetic over the ffprobe result, so
  calling it twice costs nothing.

### The two ceilings, and why neither is optional

1. **768 frames.** `prepare_inputs` calls `load_video(path, fps=…)` and forwards nothing else —
   there is no way to raise its `max_frames=768` from here. Over that it does not fail, it
   *uniformly re-samples*, which is precisely the sampling this switch exists to turn off. So
   `plan()` refuses above 768 rather than let it quietly happen. `_assert_contract` now checks
   the `max_frames` default alongside `frame_factor`/`min_frames`.
2. **`VA_MAX_VISION_TOKENS`, default 65536.** The cost that matters is
   `n_frames × w × h / (28 × 28 × 2)` — the same number `engine.py` derives from the real grid,
   and it now cross-checks the two agree. Measured on the regression set at `max_edge=560`:

   | clip | sampled | every frame |
   |---|---|---|
   | simple.mp4 (19.2 s, 24 fps) | 18 frames, 1 980 tokens | 460 frames, 50 600 tokens |
   | text.mp4 (12.8 s, 30 fps) | 12 frames, 1 320 tokens | 382 frames, 42 020 tokens |
   | motion.mp4 (13.6 s, 25 fps) | 12 frames, 1 320 tokens | 340 frames, 37 400 tokens |

   All three fit under 65536, which is how the default was chosen: it admits the regression set
   and is half the model's 128 k window, leaving room for the prompt and the answer. A 60 s
   30 fps clip is 1 800 frames and fails the 768 ceiling first.

### Things this surfaced

- **`normalize()` now reconciles against what ffmpeg actually wrote.** With `all_frames` the
  count comes from container metadata rather than a rate we chose, so an overshoot is possible
  and shows up as the engine's "the clip was re-sampled" assert with no clue why. It reprobes the
  output and lowers `n_frames` if the file holds fewer. `text.mp4` is the live case: `nb_frames`
  383, so the plan is 382 at 29.92 fps rather than 30.
- **The generation timeout was measuring the wrong thing.** It ran from before
  `stream_generate`, so prefill counted against it — but prefill is a single uninterruptible MLX
  call, so the check could only ever fire *after* the expensive part was paid for, throwing away
  the whole run to save the cheap half. It now starts at the first token, and prefill is recorded
  as `timings["prefill_s"]` (a subset of `generating_s` — do not sum the dict blindly).
  At 25× the frames, prefill is most of the run.

### UI

The switch sits under the drop zone, before a file is chosen, because it is sent with the upload
and cannot be changed after. Its caption says what it costs in the terms that matter — "minutes,
not seconds" — rather than naming a mode. The 202 response now carries the plan, so the status
card shows "460 frames at 308×560 · 50,600 vision tokens · every frame" *during* the wait, in
amber, and the `generating` hint becomes "reading all 460 frames … can take several minutes"
instead of the "~20 s" line, which would read as a stall.

**Not measured yet:** actual wall-clock and peak memory for a full 460-frame run on this machine.
`scripts/smoke_test.py --all-frames` is the way to get it. Expect several minutes and a peak well
above the 5.6 GB the sampled path uses.

---

## M9 — Advanced expression analysis (2026-08-06)

Added after M8 was scoped, at the user's request. Not part of the original build.

### What was asked for, and what was built

The ask was "analyze the face mesh to get exact facial expressions". Two approaches were
put to the user with measured costs:

| | Added latency | New deps | What it produces |
|---|---|---|---|
| MediaPipe Face Landmarker | ~1–2 s | mediapipe, matplotlib, opencv-contrib + a 3.7 MB model | 478 landmarks, 52 ARKit blendshapes, head transform — measured |
| Second VLM pass at 784 px | ~45–90 s | none | model inference over pixels — described |
| Fold into the existing pass | ~5–15 s | none | same, but at 560 px where faces are 30–40 px wide |

`mediapipe==1.0.0` was checked and *is* installable here — there is a
`py3-none-macosx_11_0_arm64` wheel, and its only hard requirement is `numpy>=2`. It is the
**fast** option, not the slow one; the counter-intuitive part is that a small CNN emitting
coordinates costs milliseconds while a second language-model generation costs a minute.

**The user chose the second VLM pass**, latency understood and accepted, to avoid a new
dependency. So: **there is no face mesh in this build.** The section is model inference and
every surface says so — the schema (`cues`, plain-word observations), the UI note, and the
OUT OF SCOPE entry forbidding a `landmarks`/`blendshape`/`au_*` field later.

### Shape

Second constrained generation after the main one, inside the same lock, over its own
`normalize()` of the **original upload** at `face_max_edge=784` / `face_max_frames=16`
(vs 560 / 24). Own root model, own prompt version, own compiled grammar. Result files gain
a top-level `expressions` block; `SCHEMA_VERSION` → 3.

Three things worth writing down:

- **`plan_sampling` makes `face_target_fps` almost irrelevant.** `effective_fps` is
  `n_frames / duration_s`, so above ~8 s the 16-frame cap binds first and the frames spread
  evenly across the whole clip regardless of the requested rate. That is exactly what a
  timeline wants, so the setting is kept for short clips and otherwise ignored.
- **The face plan is never checked at upload time, and does not need to be.** Its worst
  case is `16 × 784 × 784 / 1568` = 6 272 vision tokens, under the 65 536 budget, and 16
  frames is far under the 768 decoder ceiling. `test_engine_contract.py` asserts both, so
  raising either knob past the point where a second `plan()` call in `/analyze` becomes
  necessary fails a test rather than failing on a large clip in production.
- **Timeline entries are frame ordinals, not seconds.** The model can count the frames in
  front of it; it cannot ground a timestamp. The frontend divides by `effective_fps`. The
  grammar is compiled once against a fixed `le=768`, so it cannot know a given clip's frame
  count — `timeline_out_of_range` and `unknown_face_ids` are recorded per result to catch
  what the grammar structurally cannot. Neither is used to drop entries.

### Cost of the design

`_parse` was generalized over the root model, `STAGES` gained a fifth entry (mirrored in
`app.js` and `StubEngine`), and `peak_memory_gb` now reports the high-water mark across
both passes — deliberately not reset between them, or the number would describe only the
face pass. Expect it to rise from ~7 GB.

### MEASURED (2026-08-07) — and the pass was broken

The block that stood here said none of this had been run against the real model. It has
now, on a `samples/face.mp4` added for the purpose: 31.6 s, 4096×2160, one large frontal
face on a plain red backdrop, slow push-in. **The measurement immediately failed**, and
finding out why is the substance of this section.

#### The bug: the prompt talked the model out of the answer

`face-1` returned `faces_visible: false` on **13 of 13 runs** — the 11 stored results in
`data/results/`, plus both runs of the new close-up clip. On a clip that is nothing but a
face. The flat `expressions_s ≈ 35 s` in every one of those files was never the cost of
analysing a face; it was the cost of generating

```json
{"faces_visible": false, "face_count": 0, "faces": [], "timeline": [],
 "overall": "No faces are visible in the video."}
```

— 35 tokens, the same 35 tokens, every time.

It was not the pixels. The face pass runs at **higher** resolution than the main pass, and
the main pass on the same clip described the face fine ("red hair and freckles… a wide,
open-mouthed scream to a neutral, serious look"). Same normalization, same grammar, same
`.clone()`, 3 360 real vision tokens, `<|video_pad|>` assert passing.

It was the prompt. **`faces_visible` is the first field in `ExpressionAnalysis`, so at
temperature 0 it is the first token generated** — committed before the model has described
anything at all. `face-1` put three separate nudges toward "false" ahead of that token:
the `faces_visible` bullet ("that is a correct answer, not a failure", "do not invent a
face"), the closing "if you cannot clearly see a face, set faces_visible to false rather
than guessing", and the confidence tail. A controlled probe, one loaded model, identical
clip and grammar, only the priming changed:

| arm | faces_visible | gen tokens | expressions_s |
|---|---|---|---|
| A — `face-1` verbatim | **false** | 35 | 34.8 |
| B — priming removed | **true**, 1 face, 5 timeline entries | 505 | 57.6 |
| C — B + "a close-up is still a face" | **true**, 1 face, 4 timeline entries | 478 | 59.2 |

C bought nothing over B, so the shipped fix is B: `FACE_PROMPT_VERSION` → **`face-2`**,
the `faces_visible` bullet rewritten and the closing nudge deleted. The honest guard
survives — *"do not invent a face, and do not talk yourself out of one"* — because
removing it entirely inverts the failure into invention.
`test_face_question_does_not_prime_the_model_toward_no_faces` pins this.

**The general lesson, and it outlives M9:** under a grammar, schema field order *is*
decode order, and any field the model must commit to before it has generated its evidence
will be answered from the prompt's tone rather than from the video. This is the same
argument M11 makes for putting `evidence` ahead of `label`, arrived at from the opposite
direction — by watching it go wrong.

#### Regression: does the de-primed prompt now invent faces?

No. The 784/16 defaults, one session, four clips:

| clip | ground truth | `faces_visible` | gen tokens |
|---|---|---|---|
| `face.mp4` | one large frontal face | **true**, 1 face | 511 |
| `text.mp4` | a framed document, no people at all | **false** | 35 |
| `simple.mp4` | one child, small in a portrait frame | false | 35 |
| `motion.mp4` | four children, distant | **true**, 1 face | 257 |

`text.mp4` is the true-negative control and it holds. `simple.mp4` is a miss rather than a
defect — the child is small and mostly turned away — but it is the one to watch if the
bullet is ever reworded again.

#### Latency, memory, determinism

Defaults (784/16 face, 560/24 main). Sequential runs on a fanless M4, so later rows carry
thermal drift; `text.mp4` and `motion.mp4` were a second, cooler process.

| clip | prefill_s | main gen_s | expressions_s | inference total | peak GB |
|---|---|---|---|---|---|
| `face.mp4` | 25.9 | 35.3 | **58.6** | 97.4 | 6.63 |
| `simple.mp4` | 21.2 | 31.5 | 41.0 | 73.2 | 6.70 |
| `text.mp4` | — | — | 35.2 | 68.7 | 6.54 |
| `motion.mp4` | — | — | 45.7 | 76.4 | 6.77 |

**`expressions_s` is a function of what the pass finds, not of the clip.** An empty answer
is 35 tokens and 24–36 s; a real one is 250–511 tokens and 46–59 s. Every pre-fix number in
this repo — including "roughly half the wall clock" in `smoke_test.py` — was measured
against the empty branch and understates a working pass. A full analysis of a clip with a
face is now **~95–100 s**, not ~70 s.

Peak memory across both passes is **6.5–6.8 GB**, unchanged by the fix (it is set by
prefill, not by how many tokens come out) and comfortably inside the ~15 GB of headroom.

Determinism holds: two runs at 560 were byte-identical (514 tokens each), and the main pass
returned exactly 205 tokens on every single `face.mp4` run across every configuration.
The `.clone()` check is satisfied well past its original terms — four clips back to back in
one session, eight consecutive constrained generations, none of which emitted llguidance's
grammar spec.

#### `face_max_edge=784` earns its latency — but only where it matters

The open question from M9. Measured on both a close-up and a distant-face clip:

| clip | at 784 | at 560 |
|---|---|---|
| `face.mp4` (face fills frame) | 1 face, 511 tok, 58.6 s | **identical content**, 514 tok, 46.9 / 50.0 s |
| `motion.mp4` (children, distant) | 1 face, 257 tok, 45.7 s | **no faces**, 35 tok, 23.7 s |
| `simple.mp4` (child, small) | none | none |

On the close-up, 784 buys **nothing** — same cues, same expressions, same timeline, same
confidences, 8–12 s slower. On distant faces it is the difference between an answer and
`faces_visible: false`. Since the close-up is the case that does not need help, **784 stays
the default.** Do not "optimise" it to 560 on the strength of the first row alone.

#### Two defects the fix exposed, now counted but not solved

Reaching the non-empty branch for the first time made `faces` checkable, and it was wrong
on the first working run and every one since:

1. **Duplicate `face_id`.** `face.mp4` returns `face_count: 1` with **two** entries in
   `faces`, both `face_id: 1` — one "angry (0.8) / neutral", one "neutral (0.6) / angry",
   carrying identical `cues`. Reproduces at both 784 and 560.
2. **A timeline ordinal one past the end** — `frame: 16` on a 16-frame clip, in the probe.
   The prompt now spells out the off-by-one ("the last frame you were shown is 15, not 16")
   and it has not recurred, but the counter is what caught it.

`unknown_face_ids` only ever checked timeline → `faces`; nothing looked at `faces` itself,
because until now it was always empty. So `FacePass` gains **`face_count_mismatch`** and
**`duplicate_face_ids`**, and the four checks moved into
`schema.check_expression_consistency()` — pure, and testable with the engine stubbed out,
which the inline version was not.

**These counters record the defect; they do not fix it.** Defect 1 is live on `face.mp4`
today. It is a prompt/schema question (the model is using `faces` as an expression list
rather than a face list) and deliberately left for a future pass rather than fixed blind
here, since the M11 brief fences off M9's schema.

#### Accuracy, hand-scored — the number that should temper M11

Nine frames sampled by hand. Ground truth: neutral-to-serious throughout, mouth closed,
slight brow furrow, **one broad grin with teeth visible** (~frame 100), under a slow
push-in. The model reports dominant **"angry", intensity 0.8, confidence 0.85**:

| cue | verdict |
|---|---|
| `mouth: open, teeth visible` | partly — real, but it is a *grin*, not a scream |
| `brows: raised, furrowed` | partly — a faint furrow, not raised |
| `eyes: widened` | no |
| `pupils: constricted` | **unverifiable at 784×420** — fabricated precision |

Roughly **2 of 6 cues survive checking, and the dominant expression is wrong.** The main
pass makes the same misread independently ("open-mouthed scream"), so this is the model's
reading of the clip, not a face-pass artefact. Worth stating plainly: a *working* face pass
costs ~58 s and is, on this evidence, about half right. M11's evidence-support check should
expect a low score rather than treat one as a surprise.

# M10 — "Unrestricted" mode (2026-08-06)

Requested directly: *"a button to skip all the hardcoded max limitations."* Built as a
switch beside "send every frame", not folded into an existing milestone. Not in PLAN.md,
same standing as the every-frame switch (Post-M8 above).

## The premise that had to be corrected first

The request came with the reasoning *"token budget is not a factor here, because model
runs local."* That is true of API billing and false of `VA_MAX_VISION_TOKENS`, which
counts tokens entering the **model's context window**. From `models/Qwen2.5-VL-7B/config.json`,
read this session:

```
max_position_embeddings = 128000
use_sliding_window      = False      # so all 28 layers attend over the full window
max_window_layers       = 28
num_hidden_layers       = 28
num_attention_heads     = 28
num_key_value_heads     = 4          # GQA
hidden_size             = 3584       # head_dim = 3584/28 = 128
rope_scaling            = mrope, sections [16, 24, 24]
```

Past 128 000 the model does not raise and does not slow down — mRoPE positions run off
the end of what the weights were trained on and it answers fluently and wrongly. For an
app whose entire output is structured claims about a video, that is the worst available
failure mode, and strictly worse than a rejection.

So the switch does **not** drop the budget. It raises it to
`CONTEXT_LIMIT - CONTEXT_RESERVE_TOKENS` = **119 808** and no further. That is the honest
reading of "no limit": as much as the model can actually attend over.

## What the switch lifts, and what survives it

| Knob | Standard | Unrestricted |
|---|---|---|
| `max_duration_s` | 60 | 600 |
| `max_upload_mb` | 200 | 4000 |
| `max_edge` | 560 | 1288 (= 28 × 46) |
| `max_vision_tokens` | 65 536 | 70 000 (memory, not the wall — see below) |
| `max_tokens` | 1 200 | 3 000 |
| `generate_timeout_s` | 300 | 3 600 |

Survives it, both as 413s at upload:

1. `too_many_frames` — `DECODER_MAX_FRAMES` = 768. Unchanged from Post-M8: over it
   `load_video` silently uniformly re-samples, so lifting the guard would not send every
   frame, it would send sampling while the UI claimed otherwise.
2. `over_context` — 119 808 vision tokens. **Checked even when `max_vision_tokens=0`**,
   which closes a real footgun: `smoke_test.py --max-vision-tokens 0` could previously
   plan a clip past the context window.

`plan()`'s two guards used to share the code `too_many_frames`, so nothing downstream
could tell them apart. Now three distinct codes — `too_many_frames`, `over_context`,
`over_budget` — and only the last is something a switch can clear.

## Resolution and frame count compete for one window

The finding that shaped the UI copy. They multiply into the same budget, so both maxed is
a rejection, not a slow run:

```
768 frames × 728×1288 (max_edge 1288 on 1080p) = 459,264 tokens   → over_context
768 frames × 560×308  (max_edge  560 on 1080p) =  84,480 tokens   → fits
460 frames × 728×1288                          = 275,072 tokens   → over_context
```

At `DECODER_MAX_FRAMES` the whole context affords about **644 px** on a 16:9 source and
**476 px** on a square one. `_largest_edge_within()` computes this and the `over_context`
message quotes it, so the rejection names which of the two knobs to turn down rather than
just refusing. Three API tests failed on first run for exactly this reason — the design
working, the tests conflating the knobs.

## Measured: prefill and memory on this machine

`scripts/smoke_test.py samples/simple.mp4 --no-face-pass -q`, back to back, M4 Air 24 GB:

| Frames × size | Vision tokens | prefill_s | generating_s | Peak memory |
|---|---|---|---|---|
| 18 × 308×560 | 1 980 | 21.1 | 31.3 | 6.56 GB |
| 18 × 728×1288 | 10 764 | 89.8 | 100.9 | 8.09 GB |
| 460 × 308×560 | 50 600 | **692.9** | 718.7 | **16.07 GB** |

### Time is quadratic, and a linear fit is useless

The first two points alone suggest ~7.8 s per 1 000 tokens. That predicts 400 s for the
third, which actually took **693 s**. Attention is quadratic and so is this. Fitted over
all three, with `k` in thousands of vision tokens:

```
seconds ≈ 8.8 + 5.9k + 0.15k²      # 21 / 90 / 693 predicted vs 21.1 / 89.8 / 692.9
```

That is `VA_ESTIMATE_*`, used only for the dry-run estimate. Rendered as "roughly N
minutes", because a three-point fit on one laptop cannot support a false `11:33`.

### Memory binds before the context window does — this changed a default

The finding that mattered most, and the one prior reasoning got wrong. Peak resident rises
**~0.196 GB per 1 000 vision tokens**, essentially linearly:

```
 1 980 tok ->  6.6 GB        65 536 tok -> ~19.0 GB   (the STANDARD budget, already tight)
10 764 tok ->  8.1 GB        70 000 tok -> ~19.9 GB
50 600 tok -> 16.1 GB       119 808 tok -> ~29.6 GB   -- over 24 GB. Not reachable.
```

A KV-cache estimate says `119808 × 2 × 28 × 4 × 128 × 2 B` ≈ 6.9 GB, which is **wrong by
3x** as a prediction of peak — prefill activations dominate, not the cache. Do not size
this budget from KV arithmetic.

Consequence: `unrestricted_max_vision_tokens` is **70 000**, not the 119 808 context wall.
The wall is still enforced by `plan()` independently, because it is a correctness limit;
70 000 is a memory limit measured on this machine. They are different things and both
belong.

CLAUDE.md's "memory is not the binding constraint here" is true of the ~2 k sampled path
it was written about, and false above ~30 k tokens.

## The confirm step is a dry run, not an estimate of a plan

`POST /analyze` with `dry_run=true` saves, probes and plans the real file, unlinks it, and
returns the plan plus `estimated_s` and a `confirm` flag — without enqueuing. So the
numbers the user confirms against and the run they start cannot disagree; a test asserts
the two responses are byte-identical. Cost is a second upload, which on a localhost-only
app is a memcpy, and it buys exactness with zero retained server state.

The UI only spends that round trip when a switch is on. The sampled default path posts
once and behaves exactly as before.

## Design: `Caps`, resolved once

`config.Caps` is a frozen dataclass of the six per-request knobs; `resolve_caps(settings,
unrestricted)` is the only place the two sets are chosen between, called once in
`/analyze`. Nothing below that line knows a mode exists — `video.plan()` and
`engine.analyze()` read numbers and cannot branch on it. `backend/jobs.py` needed no
change at all: `options` was already an opaque dict.

## Left alone: the face pass

Its caps are untouched. `/analyze` never plans the face pass, and the reason that is safe
is the invariant in `test_face_pass_worst_case_stays_inside_both_ceilings`:
`16 × 784² / 1568` = 6 272 tokens, which cannot trip any budget. Raising `face_max_frames`
or `face_max_edge` would require planning and budget-checking it at upload too, and it is
a *second* full generation on an already-long run. Deliberately out of scope.

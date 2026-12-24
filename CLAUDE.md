# CLAUDE.md — Video Analyzer

Standing context for this repo. Read before touching code.

## What this is

Local video → structured JSON analyzer. Qwen2.5-VL running on MLX, FastAPI backend,
vanilla HTML/CSS/JS frontend. Single user, localhost only, no auth, no cloud calls.

## Hardware / runtime facts

- MacBook Air M4, 24 GB unified memory, **fanless** — sustained inference throttles after
  a few minutes. Assume ~30–120 s per video analysis, not sub-second.
- Apple Silicon GPU via MLX. No CUDA. No `torch.cuda`. No `bitsandbytes`.
- Model is **`Qwen2.5-VL-7B-Instruct-4bit` (MLX), already downloaded to `./models/Qwen2.5-VL-7B/`**
  (note: `models/`, not `model/` as older text in PLAN.md says) — do not re-download, do not pass
  a Hugging Face repo ID anywhere. Every model reference is the local path, via `config.py`.
- Weights are ~4.5–5 GB at 4-bit. With ~24 GB unified memory shared with the OS, that leaves
  roughly 15 GB of working headroom — **memory is not the binding constraint here.** Latency and
  4-bit quality degradation are. Don't over-optimize frame counts for memory you aren't using.

## Hard rules

1. **`mlx_vlm` is imported in exactly one file: `backend/engine.py`.** Nothing else touches it.
   Routes, schema, and video code must be testable with the engine stubbed out.
2. **Load the model once**, at FastAPI startup via `lifespan`. Never per request. A per-request
   load is a 10–30 s bug that will look like "the model is slow."
3. **Never shell out to `python -m mlx_vlm.video_generate`** from the API. Use the Python API.
   Subprocess is fine for one-off spikes in `scripts/`, never in the request path.
4. **One inference at a time.** Guard the engine with a lock or a single-worker queue.
   Concurrent MLX generation on 24 GB will OOM or thrash. Note one analysis is now **two**
   sequential generations (M9); both stay inside the same lock.
5. **Verify the installed mlx-vlm API before writing against it.** This library changes fast and
   your training data is probably stale. Run the checks in `PLAN.md` M1 and write down what you
   actually found. Do not guess function signatures.
6. **Never trust model output as JSON.** Generation is grammar-constrained
   (`mlx_vlm.structured`, see PLAN.md M5), but still validate with Pydantic and still preserve
   `raw_text` on every result. The grammar guarantees structure, not sense. Fail loudly.
   No silent `except: pass`. There is deliberately **no repair retry** — decided 2026-08-05.
7. **Build only what M0–M9 in `PLAN.md` specify.** No database of any kind — results are flat
   JSON files in `data/results/`. No search, no history view, no batch upload, no CSV export,
   no Whisper, no auth, no Docker, **no second model of any kind** (no MediaPipe, no face
   detector, no landmark model). See "OUT OF SCOPE" in `PLAN.md`. Do not scaffold, stub, or
   abstract in anticipation of these. If one seems necessary, stop and ask first.
8. Don't add Redis, Celery, Postgres, React, or a build step. Stdlib is enough.

## Known gotchas

- **There are two passes, two prompts and two grammars** since M9. `VideoAnalysis` for the
  main pass; `ExpressionAnalysis` for the face pass that follows it over its own,
  higher-resolution normalization of the same upload. Consequences:
  - **Both logits processors must be `.clone()`d per generation.** The face pass is the
    *second* generation of every analysis, which is precisely where a spent llguidance
    matcher stops constraining and the model emits llguidance's own grammar spec instead
    of an answer. A single-clip smoke test used to miss this; now it cannot.
  - **The `<|video_pad|>` assert is repeated on the face prompt.** Same trap, same cost.
  - The face pass is **non-fatal by design and must stay that way** — it runs after the
    main analysis is already in hand, so it records failures rather than raising them.
    Non-fatal is not silent: it logs a traceback, stores the message, and renders it.
  - **`scored_fields()` stays at 9.** That denominator is written into every result file
    since M5; adding face fields to it would invalidate the M5 baseline and every M8
    comparison. The face pass has its own counters in `expressions.engine` — four of
    them since the M9 fix, in `schema.check_expression_consistency()`.
  - **Under a grammar, schema field order is decode order.** `faces_visible` is the first
    field in `ExpressionAnalysis`, so at temperature 0 it is the first token generated —
    decided before the model has described anything. The `face-1` prompt nudged toward
    "false" three times ahead of that token and the pass answered `faces_visible: false`
    on **13 of 13 runs**, including a 4K clip that is nothing but a close-up face.
    Removing the nudges flipped it on identical pixels. Fixed as `face-2`; pinned by
    `test_face_question_does_not_prime_the_model_toward_no_faces`. Do not soften the
    wording back. See NOTES.md M9.
  - **`expressions_s` depends on what the pass finds, not on the clip.** An empty answer
    is ~35 tokens and 24–36 s; a real one is 250–500 tokens and 46–59 s. A clip with a
    face costs **~95–100 s end to end**, not the ~70 s that pre-fix numbers suggest.
  - **`face_max_edge=784` is measured and stays.** On a close-up it is identical to 560
    and 8–12 s slower; on distant faces 784 finds a face and 560 returns none. Don't
    drop it to 560 on the close-up result alone.
- **M9 does not produce a face mesh.** Qwen2.5-VL emits text, not landmarks. `cues` is the
  model describing a region of a face in words. Do not add a field called `landmarks`,
  `blendshape`, `mesh` or `au_*`, and do not let the UI imply measurement. MediaPipe was
  considered and declined — see PLAN.md M9.

- **The two documented failure modes below were both CHECKED IN M1 AND DO NOT APPLY.** Kept for
  history; don't go hunting them again. See NOTES.md M1.
  1. ~~`Unrecognized image processor`~~ — `preprocessor_config.json` already has
     `image_processor_type`. Note the plan's `transformers>=4.49` figure is **wrong**: mlx-vlm
     0.6.10 requires **`transformers>=5.14.0`**, pinned at 5.14.1. Do not downgrade.
  2. ~~Chat template omits vision~~ — this model ships a `chat_template.json` that handles both
     image and video parts correctly, emitting `<|image_pad|>` / `<|video_pad|>`. No swap needed.
- **The live version of failure mode 2 is different and worse.**
  `apply_chat_template(..., num_videos=1)` is accepted silently and emits **no vision tokens at
  all** — `get_message_json()` has no `num_videos` parameter, so it vanishes into `**kwargs`.
  You get fluent text that never saw the video. **Always pass `video=[path]`.** `engine.py`
  asserts `"<|video_pad|>" in prompt` before generating; keep that assert.
- **"Send every frame" is a real feature, added 2026-08-06 at the user's request** — a
  switch in the UI, `all_frames` on `POST /analyze`, `VA_ALL_FRAMES` as the default.
  On, `target_fps`/`max_frames` are bypassed entirely; `max_edge` still applies.
  It is **not** in PLAN.md and is not a scope violation to be tidied away. Two guards
  make it safe, both in `video.plan()` and both non-negotiable:
  1. `load_video(max_frames=768)` cannot be raised through `prepare_inputs` — over 768
     frames it *uniformly re-samples*, silently turning "every frame" back into
     sampling. `plan()` rejects instead.
  2. `VA_MAX_VISION_TOKENS` (default 65536) caps `n_frames × w × h / 1568`. The sampled
     path costs ~2 k; every frame of a 20 s 30 fps clip costs ~63 k. Rejected at upload
     with a 413, not after a queue wait.
- **"Unrestricted" is a real feature, added 2026-08-06 at the user's request** — a second
  switch, `unrestricted` on `POST /analyze`, `VA_UNRESTRICTED` as the default. It lifts the
  *policy* caps (duration, upload size, `max_edge` → 1288, `max_tokens`, timeout) and raises
  the vision-token budget. Like "send every frame" it is **not** in PLAN.md and is not a
  scope violation. See NOTES.md M10. Three things about it are non-negotiable:
  1. It does **not** lift `DECODER_MAX_FRAMES` (768) — same reason as before, over it the
     decoder re-samples silently.
  2. It does **not** lift the context window. `CONTEXT_LIMIT` is 128000 with
     `use_sliding_window=false`, verified from the local `config.json`; `plan()` enforces
     `HARD_MAX_VISION_TOKENS` (119,808) **even when `max_vision_tokens=0`**. Past the window
     the model does not fail — it answers fluently and wrongly, which is worse.
     The unrestricted budget defaults to **70,000, not the wall**, because memory binds
     first — see below.
  3. `plan()` has three distinct rejection codes now — `too_many_frames` (768),
     `over_context` (the window), `over_budget` (policy, the only one a switch clears).
     Don't collapse them back into one; the UI reacts differently to each.
- **Resolution and frame count compete for the same context window.** `max_edge=1288` and
  every-frame cannot both apply: 768 frames of 1080p at 1288 px is 459 k vision tokens. At
  768 frames the window affords ~644 px (16:9) or ~476 px (square). This is why the
  `over_context` message quotes `_largest_edge_within()` — a bare refusal would leave the
  user guessing which knob to move.
- **Per-request limits travel as `config.Caps`, not `Settings`.** `resolve_caps()` is called
  once, in `/analyze`. Below that line nothing knows a mode exists; `engine.analyze(caps=...)`
  and `plan()` read numbers. Don't reintroduce `settings.max_edge` reads into the engine's
  main pass — the face pass is the deliberate exception, on its own fixed caps.
- The generation timeout counts **from the first token**, not from the start of the
  call. Prefill is one uninterruptible MLX call that grows with frame count (minutes
  under `all_frames`), so counting it only meant aborting after paying for it. It is
  recorded as `timings["prefill_s"]`, which is a subset of `generating_s` — don't sum
  the timings dict blindly.
- `load_video()` does **not** resize. A 4K clip sails under the default 12.8 M `max_pixels` cap
  and produces ~67 k vision tokens. Always set `processor.video_processor.max_pixels` — but on
  the **video** processor that is a budget across the *whole clip* (`t × h × w`), not per frame.
  Setting it to `max_edge ** 2` is the image-processor answer and silently crushed an 18-frame
  308×560 clip to 84×168 / 162 vision tokens. Use `n_frames × width × height`. See NOTES.md M4.
- **Frame dimensions must be multiples of 28** (`patch_size × merge_size`), or the video
  processor resamples every frame a second time after ffmpeg already scaled it. `video.py` snaps
  to `SIZE_FACTOR`; `engine.py` asserts it against the live processor at load.
- **`normalize()` verifies its own output with OpenCV, not ffprobe** — a 2026-08-06 fix.
  `engine._prepare` decodes via `mlx_vlm.utils.load_video`, which gets `total_frames` from
  `cv2.VideoCapture(...).get(cv2.CAP_PROP_FRAME_COUNT)`. ffprobe's `nb_frames` stream tag is a
  separate, metadata-based estimate (duration × declared rate) that can silently disagree with
  OpenCV's own count at the fractional, sub-1 fps rates `effective_fps` lands on — a normalized
  clip planned at 24 frames wrote fine, ffprobe agreed it held 24, and the engine's own OpenCV
  read still only saw 22, tripping the grid_t assert with an "expected" figure that was already
  wrong. `normalize()` now re-opens its ffmpeg output with `cv2.VideoCapture` directly and reads
  `CAP_PROP_FRAME_COUNT` itself, so the count `NormalizedVideo.n_frames` promises and the count
  `load_video()` sees later come from the same property read on the same file and cannot drift
  apart. This is why `video.py` now imports `cv2` directly — still not `mlx_vlm` (hard rule 1
  only restricts that import, not OpenCV).
- The mlx-community 4-bit conversion (mlx-vlm 0.1.11 era) **loads cleanly on 0.6.10** — 3.0 s,
  5.64 GB. No re-quantization needed.
- Do **not** install torch/torchvision. `AutoProcessor.from_pretrained()` demands it under
  transformers 5, but `mlx_vlm.load()` does not. Use the latter.
- `This is a beta version of the video understanding` on stderr is expected, not an error.
- **Qwen2.5-VL has no audio.** It sees frames only. `mood`, `weather`, `ocr` are all
  visual inferences; `ocr` means on-screen text, not speech. Don't imply otherwise in the UI.
- **4-bit degrades text legibility first.** OCR and small on-screen text are the weakest areas.
  Resolution is the lever that helps; frame count is not.
- **`camera_movement` is a weak field** at 1 fps sampling. Expect low reliability; report
  confidence rather than pretending certainty.
- Vision tokens, not video length, drive memory. Frames × resolution is the knob that OOMs you.
- **"Memory is not the binding constraint" above is only true of the sampled path.** Measured
  M10: peak resident rises ~0.196 GB per 1000 vision tokens — 6.6 GB at 1,980, 8.1 GB at
  10,764, **16.1 GB at 50,600**. Extrapolated, the 119,808 context ceiling wants ~30 GB and
  is unreachable on 24 GB. This is why `VA_UNRESTRICTED_MAX_VISION_TOKENS` is 70,000 (~19.9 GB).
  **Do not size this from KV-cache arithmetic** — that predicts 6.9 GB and is wrong by 3x,
  because prefill activations dominate, not the cache. See NOTES.md M10.
- **Prefill time is quadratic in vision tokens, not linear.** Measured 21 s / 90 s / 693 s at
  1,980 / 10,764 / 50,600. A line fitted on the first two predicts 400 s for the third. The
  dry-run estimate uses `8.8 + 5.9k + 0.15k²` (k = thousands of tokens); don't "simplify" it
  back to a single seconds-per-token constant.
- `qwen_vl_utils` is **not needed** on mlx-vlm 0.6.10 and is not installed. Video decoding is
  `mlx_vlm.utils.load_video` (OpenCV).
- `temporal_patch_size=2` packs two adjacent frames into one patch, so a fast-moving object can
  read as duplicated. Suspect this first when `people_count` looks inflated on high-motion clips.
- ffmpeg is a hard dependency for probing/decoding. Check for it at startup and fail with a
  clear message, not a stack trace. Installed: ffmpeg 8.1.2 at `/opt/homebrew/bin/ffmpeg`.
- Python 3.12. Avoid 3.13 unless every dependency has wheels.

## Commands

```bash
source venv/bin/activate   # note: venv/, not .venv/
uvicorn backend.main:app --reload --port 8000   # dev server
python scripts/smoke_test.py samples/simple.mp4 # engine-only, no HTTP
python scripts/smoke_test.py --no-face-pass …   # skip M9; roughly halves time per clip
pytest -q                                       # tests
```

## Working style

- Work milestone by milestone (M0 → M9 in `PLAN.md`). Each milestone has acceptance criteria.
  Do not start the next one until the current one passes.
- Commit at each milestone with the tag, e.g. `M3: video sampling + engine wrapper`.
- After each milestone, report: what passed, what you had to change from the plan, and why.
- If the plan is wrong, say so and propose the fix before implementing it. Don't silently deviate.

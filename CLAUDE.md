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
   Concurrent MLX generation on 24 GB will OOM or thrash.
5. **Verify the installed mlx-vlm API before writing against it.** This library changes fast and
   your training data is probably stale. Run the checks in `PLAN.md` M1 and write down what you
   actually found. Do not guess function signatures.
6. **Never trust model output as JSON.** Generation is grammar-constrained
   (`mlx_vlm.structured`, see PLAN.md M5), but still validate with Pydantic and still preserve
   `raw_text` on every result. The grammar guarantees structure, not sense. Fail loudly.
   No silent `except: pass`. There is deliberately **no repair retry** — decided 2026-08-05.
7. **Build only what M0–M8 in `PLAN.md` specify.** No database of any kind — results are flat
   JSON files in `data/results/`. No search, no history view, no batch upload, no CSV export,
   no Whisper, no auth, no Docker. See "OUT OF SCOPE" in `PLAN.md`. Do not scaffold, stub, or
   abstract in anticipation of these. If one seems necessary, stop and ask first.
8. Don't add Redis, Celery, Postgres, React, or a build step. Stdlib is enough.

## Known gotchas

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
- `load_video()` does **not** resize. A 4K clip sails under the default 12.8 M `max_pixels` cap
  and produces ~67 k vision tokens. Always set `processor.video_processor.max_pixels` — but on
  the **video** processor that is a budget across the *whole clip* (`t × h × w`), not per frame.
  Setting it to `max_edge ** 2` is the image-processor answer and silently crushed an 18-frame
  308×560 clip to 84×168 / 162 vision tokens. Use `n_frames × width × height`. See NOTES.md M4.
- **Frame dimensions must be multiples of 28** (`patch_size × merge_size`), or the video
  processor resamples every frame a second time after ffmpeg already scaled it. `video.py` snaps
  to `SIZE_FACTOR`; `engine.py` asserts it against the live processor at load.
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
pytest -q                                       # tests
```

## Working style

- Work milestone by milestone (M0 → M8 in `PLAN.md`). Each milestone has acceptance criteria.
  Do not start the next one until the current one passes.
- Commit at each milestone with the tag, e.g. `M3: video sampling + engine wrapper`.
- After each milestone, report: what passed, what you had to change from the plan, and why.
- If the plan is wrong, say so and propose the fix before implementing it. Don't silently deviate.

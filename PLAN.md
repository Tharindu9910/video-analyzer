# Video Analyzer — Implementation Plan

Target: MacBook Air M4, 24 GB. Model: **Qwen2.5-VL-7B-Instruct-4bit (MLX)**, already present
at `./models/Qwen2.5-VL-7B/`.
Read `CLAUDE.md` first. Work M0 → M9 in order.

---

## Target file layout

```
video-analyzer/
├── CLAUDE.md
├── PLAN.md
├── NOTES.md              # you write this: verified API facts, benchmarks, deviations
├── requirements.txt
├── .env.example
├── models/Qwen2.5-VL-7B/ # ALREADY PRESENT — do not modify
├── backend/
│   ├── __init__.py
│   ├── main.py           # FastAPI app, lifespan, routes, static mount
│   ├── config.py         # settings from env, with defaults
│   ├── engine.py         # ONLY file that imports mlx_vlm
│   ├── video.py          # ffprobe, validation, frame sampling
│   ├── schema.py         # Pydantic models for the analysis output
│   ├── prompts.py        # prompt + schema text, versioned
│   ├── jobs.py           # single-worker job queue, status tracking
│   └── store.py          # write/read result JSON files on disk — no database
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
├── scripts/
│   └── smoke_test.py     # engine only, bypasses HTTP
├── samples/              # 3 test clips, see M0
├── tests/
└── data/
    ├── uploads/
    └── results/          # one JSON file per analysis
```

---

## M0 — Repo skeleton and sample clips

- Create the tree above. `.gitignore`: `.venv/`, `models/`, `data/`, `__pycache__/`.
- Put three clips in `samples/`, all ≤ 30 s:
  - `simple.mp4` — one person, one indoor location, static camera
  - `text.mp4` — contains legible on-screen or in-frame text (tests OCR)
  - `motion.mp4` — outdoors, moving camera, multiple people
- These are your regression set for every prompt change. Everything downstream is judged
  against them.

**Done when:** tree exists, three clips play, `git log` has an M0 commit.

---

## M1 — Environment + API reconnaissance

This milestone is mostly *reading*, not writing. Do not skip it.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install mlx mlx-vlm "transformers>=4.49" qwen-vl-utils \
            fastapi "uvicorn[standard]" python-multipart pydantic pydantic-settings
brew install ffmpeg   # if `which ffmpeg` is empty
```

`transformers>=4.49` is not optional: earlier versions don't recognise the Qwen2.5-VL image
processor and this repo fails to load with `Unrecognized image processor`. Pin it in
`requirements.txt` along with the mlx-vlm version you end up on.

Then establish ground truth about the installed library and write it into `NOTES.md`:

```bash
pip show mlx-vlm | head -3
python - <<'PY'
import inspect, mlx_vlm
print(mlx_vlm.__version__ if hasattr(mlx_vlm,'__version__') else 'n/a')
print(dir(mlx_vlm))
from mlx_vlm import load, generate
print('load   ', inspect.signature(load))
print('generate', inspect.signature(generate))
PY
python -c "import mlx_vlm.video_generate as v; import inspect; print(inspect.signature(v.generate))" || echo "no video_generate module"
python -c "import qwen_vl_utils" || echo "qwen_vl_utils not installed"
```

Also inspect `./models/Qwen2.5-VL-7B/`. Confirm `config.json` shows the Qwen2.5-VL architecture and a
`quantization` block with `"bits": 4`, then `du -sh models/Qwen2.5-VL-7B/` — expect roughly 4.5–5 GB. If it's
materially different, stop and say so before proceeding.

**Then verify the chat template handles vision.** This is the highest-value five minutes in the
whole project. The Qwen2.5-VL template in `tokenizer_config.json` has historically omitted vision
logic, which produces the worst possible failure: the model returns fluent, confident text that
completely ignores the video, with no error anywhere.

```bash
python - <<'PY'
from transformers import AutoProcessor
p = AutoProcessor.from_pretrained("./model")
msgs = [{"role":"user","content":[
    {"type":"video","video":"x.mp4"},{"type":"text","text":"hi"}]}]
out = p.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
print(out)
print("VISION TOKENS PRESENT:", "<|vision_start|>" in out)
PY
```

If that prints `False`, swap in the Qwen2-VL chat template (the documented fix) before writing
any other code. Record which template you ended up using in `NOTES.md`.

Answer these in `NOTES.md` before writing any engine code:

1. Does this version accept video directly (`--video` / a `video=` kwarg), or must frames be
   passed as a list of images?
2. What is the exact call shape for a chat template with visual input?
3. Is there a structured-output / JSON-schema-constrained generation path in this version?
   (Recent versions ship an `mlx_vlm.server`; check whether it supports schema-constrained
   decoding. If yes, that's a strong option for M5 — flag it, don't silently adopt it.)
   This matters more at 4-bit than it would at 8-bit, since instruction-following on strict
   output formats is one of the first things quantization erodes.
4. What knobs exist for resolution and frame count (`max_pixels`, `fps`, `resize_shape`)?
5. Does the 0.1.11-era conversion in `models/Qwen2.5-VL-7B/` load cleanly on the installed 0.6.x? If not,
   re-quantize from the original weights rather than debugging the old artifact.

**Then run one throwaway CLI inference** to prove the model loads at all:

```bash
python -m mlx_vlm.generate --model ./model --max-tokens 100 \
  --prompt "Describe this image." --image samples/frame.jpg
```

**Done when:** `NOTES.md` answers Q1–Q5 with observed output pasted in, the chat template is
confirmed to emit vision tokens, and a single image inference has produced text that
*demonstrably describes the actual image* — not just plausible text. Use an image with something
unguessable in it so you can tell the difference.

---

## M2 — Output schema (do this before any prompting)

The original plan listed field names only. That's the main reason a 7B model returns
inconsistent shapes. Define types and allowed values first; the prompt is generated *from*
the schema, not written by hand alongside it.

`backend/schema.py`, Pydantic v2, `extra="forbid"`:

```python
class Person(BaseModel):
    description: str                    # "adult, medium build, short dark hair"
    clothing: list[str]                 # ["red jacket", "jeans"]
    activity: str

class Detection(BaseModel):
    label: str
    count: int | None = None

class Confidence(BaseModel):
    # Fixed named fields, NOT dict[str, float]. Open-ended object keys are what
    # JSON-schema grammar compilers handle worst, and these three are the only
    # ones the UI surfaces anyway. See M5.
    mood: float
    weather: float
    camera_movement: float

class VideoAnalysis(BaseModel):
    summary: str                        # 2-4 sentences, human readable
    location: str                       # "indoor kitchen", "urban street"
    location_type: Literal["indoor", "outdoor", "mixed", "unknown"]
    environment: str
    mood: str
    actions: list[str]                  # observed events, chronological
    people: list[Person]
    people_count: int
    weather: Literal["clear","cloudy","rain","snow","fog","night","not_visible","unknown"]
    camera_movement: Literal["static","pan","tilt","zoom","handheld","tracking","unknown"]
    objects: list[Detection]
    ocr: list[str]                      # on-screen / in-frame text only
    confidence: Confidence              # 0.0-1.0 each, model self-reported
```

Rules:
- Every list field defaults to `[]`, never `None`. Unknown scalars use the literal `"unknown"`.
- `confidence` is advisory. Surface all three values in the UI — they map exactly to
  `camera_movement`, `weather`, and `mood`, the least reliable fields.
- Version the schema: `SCHEMA_VERSION = 1`, stored on every saved record. You will change this.

**Done when:** `pytest` round-trips a hand-written example JSON through the model, and a
deliberately malformed example raises `ValidationError`.

---

## M3 — Video handling

`backend/video.py`:

- `probe(path) -> VideoMeta` via `ffprobe -v quiet -print_format json -show_format -show_streams`.
  Return duration, fps, width, height, codec.
- Reject at upload time: duration > `MAX_DURATION_S` (default 60), file > 200 MB,
  non-`video/*` content type, unreadable by ffprobe.
- `normalize(path, *, target_fps, max_frames, max_edge) -> NormalizedVideo`:
  - transcode with ffmpeg to a temp `.mp4`; caller cleans up
  - sample at `target_fps` (default 1.0)
  - if that yields more than `max_frames` (default 24), spread the sample **evenly across the
    whole duration** instead — never just take the first 24
  - scale longest edge to `max_edge` (default 560), preserve aspect ratio, and snap both edges
    to a multiple of 28 (`patch_size * merge_size`) so the video processor's own resize is a
    no-op instead of a second bilinear pass
  - the engine additionally sets `processor.video_processor.max_pixels`, since `load_video()`
    does no resizing of its own. **Corrected at M4: the value is `n_frames * width * height`,
    NOT `max_edge ** 2` as this plan originally said.** On the *video* processor `max_pixels`
    budgets `t * h * w` across the whole clip, not one frame, so `max_edge ** 2` divides one
    frame's pixels among all of them — measured, it crushed an 18-frame 308×560 clip to
    84×168 and 162 vision tokens. See NOTES.md M4.

  **Returns a `NormalizedVideo`, not a bare `Path`** (changed at M3 — the plan originally said
  `-> Path`). `load_video()` recomputes its own frame count as `total_frames / video_fps * fps`,
  so the engine must pass back the *same* fps the clip was written at or it silently re-samples
  and `max_edge` stops meaning anything. That number is computed inside `normalize()` and cannot
  be recovered from a path without a second ffprobe. So the model carries
  `path, n_frames, effective_fps, width, height, source: VideoMeta`, and the engine calls
  `load_video(nv.path, fps=nv.effective_fps)`. `plan_sampling()` pre-rounds `n_frames` to a
  multiple of `load_video`'s `frame_factor` (2) with its `min_frames` (4) floor, so the decoder
  returns exactly the planned count rather than a quietly reduced one. See NOTES.md M3.

**M1 changed this milestone.** The original plan decoded to a directory of JPEGs and passed them
as an ordered image list. M1 established that the **native video path works**
(`processor_handles_video(processor)` → True), which the plan predated. Native video gives real
`<|video_pad|>` tokens and mRoPE temporal position encoding; the stills route is what mlx-vlm's
own source calls a *fallback* for processors that cannot do video, and the model reads it as a
slideshow rather than a sequence. Same three knobs, better path. See NOTES.md M1 Q1/Q4.

Why these numbers: at 4-bit the weights are only ~5 GB, so ~15 GB of headroom is free and memory
is not the binding constraint. Spend it on resolution, which is what 4-bit quantization hurts
most (small text, fine detail). 24 frames at 560 px is a comfortable starting point — the real
cost is latency, so watch wall-clock time rather than memory when tuning in M8.

**Done when:** all three sample clips normalize to the expected duration, frame count and
dimensions (including portrait `simple.mp4`, 1080×1920), and a 5-minute clip is rejected with a
clear error rather than hanging.

---

## M4 — Engine wrapper

`backend/engine.py` — the only `mlx_vlm` importer. Implement against what M1 actually found.

```python
class Engine:
    def __init__(self, model_path: Path): ...
    def load(self) -> None:            # called once at startup
    def analyze(self, video_path: Path, *, progress: Callable[[str, float], None]) -> Result
```

- `load()` logs wall-clock load time and resident memory. If either is surprising, stop and
  investigate before continuing.
- `analyze()` reports coarse progress through the callback: `sampling` → `encoding` →
  `generating` → `parsing`. The frontend progress bar is driven by these, not by a fake timer.
- `Result` carries: raw text, parsed `VideoAnalysis | None`, timings, frame count, prompt version.
- Wrap generation in a timeout. A hung MLX call must not wedge the queue forever.

`scripts/smoke_test.py` runs `analyze()` on a path and prints raw + parsed output, with no
FastAPI involved. This is your fastest debug loop — build it now, use it constantly.

**Done when:** `python scripts/smoke_test.py samples/simple.mp4` prints plausible raw output
and reports load time, inference time, and peak memory.

---

## M5 — Prompting and constrained decoding

**M1 changed this milestone.** Schema-constrained decoding turned out to be available now as a
plain library call, not the `mlx_vlm.server` feature the plan assumed (NOTES.md M1 Q3). Building
the repair retry here would mean building something we intend to delete at M8. So: adopt
constrained decoding in M5, and **M8 item 3 is struck** because it is done.

`backend/prompts.py`. Single-pass:

- System: terse instruction to act as a video analyst, output **JSON only**, no prose,
  no markdown fences, use `"unknown"` rather than guessing.
- User: the schema rendered from the Pydantic model (`model_json_schema()`, so it can't drift)
  plus a compact one-shot example of a filled-in response.
- Set temperature low (0.0–0.2). This is extraction, not creative writing.

Generation is grammar-constrained:

```python
from mlx_vlm.structured import build_json_schema_logits_processor
lp = build_json_schema_logits_processor(processor.tokenizer, VideoAnalysis.model_json_schema())
generate(..., logits_processors=[lp])
```

Parse pipeline collapses to one step: `VideoAnalysis.model_validate_json(text)`.

**Keep the Pydantic validation.** It costs microseconds and it catches grammar-implementation
bugs. Do not trust llguidance blindly. Preserve `raw_text` on every result regardless of outcome.

**Replace the diagnostic that the repair path used to provide.** A grammar guarantees structure,
not sense — the model can be forced into perfect JSON while emitting `"unknown"` for every scalar
and `[]` for every list. That is valid and useless, and a 100 % parse rate will never reveal it.
So log, across the three sample clips, the **fraction of fields returning `"unknown"` or empty**.
If that fraction is high, the prompt is broken. This number, not parse success, is the M5 signal.

Keep `PROMPT_VERSION` in the file and store it with every result.

**Timebox.** If constrained decoding is not producing valid output against the real schema within
one working session, stop and fall back to M5 exactly as originally written (fence-stripping,
balanced-brace extraction, one repair call, then `status="partial"`). Make the call, record which
path was taken in NOTES.md, and move on. **Do not build both paths behind a flag** — that is the
anticipatory abstraction the scope lock rules out.

**Done when:** all three sample clips parse first-try on 3 consecutive runs, and the
unknown/empty-field fraction is low enough to show the model is actually answering.

**Outcome: constrained decoding adopted; the fallback path was never built.** 9/9 parsed first
try, mean unknown fraction 11 %. The 11 % is entirely `text.mp4`'s location fields — see NOTES.md
M5, and M8 if it turns out to matter.

---

## M6 — FastAPI backend

Because inference takes 30–120 s, `POST /analyze` must not block until completion — that's what
makes a real progress indicator possible.

`backend/jobs.py`: in-process `asyncio.Queue` with exactly one worker task. Job states:
`queued → sampling → encoding → generating → parsing → done | failed`.

Routes in `backend/main.py`:

| Method | Path | Behaviour |
|---|---|---|
| `POST` | `/analyze` | multipart upload → validate → enqueue → `202 {job_id}` |
| `GET` | `/jobs/{id}` | status, stage, elapsed, queue position |
| `GET` | `/jobs/{id}/result` | `VideoAnalysis` + metadata, or error + raw text |
| `GET` | `/health` | model loaded?, ffmpeg present?, memory |
| — | `/` | serve `frontend/` as static files |

There is no listing endpoint and no database. That's deliberate — see "Out of scope" below.

- Model loads in `lifespan` startup, not on first request.
- `store.py` writes one file per analysis to `data/results/{timestamp}-{job_id}.json`,
  containing: `filename`, `created_at`, `duration_s`, `schema_version`, `prompt_version`,
  `status`, the parsed analysis, `raw_text`, and `timings`. Reading is just `json.load`.
  Roughly 20 lines total, no schema migrations, no dependencies.
- `schema_version` and `prompt_version` are mandatory in every file. Without them a folder of
  results from different prompt iterations is uninterpretable, which defeats the point of
  keeping them during M8 tuning.
- Errors return `{"error": {"code": ..., "message": ...}}` with real HTTP codes.
  413 for oversized, 415 for wrong type, 422 for unparseable model output, 503 if model not loaded.

**Done when:** `curl -F file=@samples/simple.mp4 localhost:8000/analyze` returns a job id,
polling shows stages advancing, and the result endpoint returns valid JSON.

---

## M7 — Frontend

Vanilla HTML/CSS/JS, no build step, no framework, no CDN dependencies.

- Drag-and-drop zone plus a normal file input fallback. Client-side size/type check first.
- After upload, poll `/jobs/{id}` every 1 s. Show the **stage name**, elapsed time, and an
  indeterminate bar. Do not fake a percentage.
- Two panes: human-readable summary (rendered card — summary, people, actions, objects, OCR)
  and a collapsible raw-JSON viewer with a copy button.
- Show the confidence value next to `camera_movement`, `weather`, and `mood`.
- Handle the partial-parse case explicitly: show what was extracted plus the raw text, not a
  blank screen.
- Include a `<video>` preview of the uploaded clip next to the results.

**Done when:** drag a clip in, watch stages progress, and see both views populate. Test one
oversized file and one non-video file and confirm the errors are legible.

**Outcome: done.** `frontend/index.html` + `style.css` + `app.js`, 3 files, no build step.
The "partial-parse case" turned out to be reachable after all — not via the repair path that was
never built, but by hitting `max_tokens` mid-object; see NOTES.md "Pre-M7". Also added, because
the plan predates the M5 metric existing: the fraction of scored fields that came back answered,
shown on the result card.

---

## M8 — Tuning (final milestone)

Only after M0–M7 pass. Use `samples/` as the regression set and change one variable at a time,
recording results in `NOTES.md`.

Tuning experiments, in priority order:
1. `max_edge` 448 / 560 / 768 → the biggest lever available, since 4-bit degrades fine text and
   small detail first. Judge on `text.mp4` specifically.
2. Two-pass prompting (dense free-text description, then structure that text into JSON).
   With the grammar already guaranteeing format, the remaining question is whether a free-text
   pass improves *content* — richer `actions`, fewer `"unknown"` fields. Judge it on the
   unknown/empty-field fraction from M5, not on parse rate. Costs roughly 2× latency.
   Measure before adopting.
3. ~~Schema-constrained decoding~~ — **done in M5.** Struck from this list.
4. Frame count 12 / 24 / 32 → mainly affects `actions` and `camera_movement` quality.
5. **If OCR is still poor after 1, 2 and 4**, the fallback is the 8-bit weights, roughly 9 GB,
   which still fits this machine comfortably. Decided 2026-08-05: OCR is a *nice-to-have*, not a
   primary requirement, so **stay on 4-bit** and only revisit this if M8 shows OCR actually
   failing. Don't spend days fighting quantization loss with prompt engineering.

**M8 is the end of this build.** When tuning is done and `NOTES.md` records the chosen
settings, stop and report. Do not continue into the list below.

---

## M9 — Advanced expression analysis

Added after M8 was scoped, at the user's explicit request and with the cost stated and
accepted. It was not part of the original build; do not treat its presence as licence to
add further sections the same way.

A **second constrained generation** per analysis, over its own normalization of the
original upload at `face_max_edge` (784) instead of `max_edge` (560), producing a
per-face expression summary and a change timeline. Its own root model
(`ExpressionAnalysis`), own prompt (`FACE_PROMPT_VERSION`), own compiled grammar.

**What this is not.** Qwen2.5-VL emits text, not landmarks. There is no face mesh, no
blendshape score, no action unit — `cues` is the model describing a region of a face in
words. MediaPipe was the alternative (~1–2 s, real 478-point landmarks) and was
considered and declined: no new dependency was worth more than the resolution. If
measured geometry is ever wanted, that is a separate piece of work, not an edit to this
schema. Never name a field here `landmarks`, `blendshape`, `mesh` or `au_*`.

Design points that are load-bearing:

- **A separate schema, not new fields on `VideoAnalysis`.** That model is rendered into
  the main prompt and compiled into the main grammar; four more nested models would
  inflate every generation, and the main pass only sees 560 px frames.
- **Runs after the main pass, inside the same lock.** The primary analysis is already in
  hand, so a face pass that fails costs nothing.
- **Non-fatal, never silent.** Any exception becomes `FacePass(status="failed")`, logged
  with a traceback, written to the result file, rendered in the UI. `except: pass` is not
  what non-fatal means. A failed or invalid face pass must never fail the job.
- **`timeline[].frame` is an ordinal, not seconds.** The model can count the frames in
  front of it; it cannot ground a timestamp. The frontend divides by `effective_fps`.
- **Both logits processors must be `.clone()`d.** This is now the *second* generation of
  every analysis — exactly the position where a spent llguidance matcher silently stops
  constraining. See NOTES.md M5 bug 2.
- **`scored_fields()` stays at 9.** The denominator is stored in every result file since
  M5; changing it would invalidate the M5 baseline and every M8 comparison.

Acceptance:
- `pytest -q` passes, including the non-fatal cases for all four `FacePass` states.
- `scripts/smoke_test.py` on a clip with a legible face reports faces, a timeline whose
  times fall inside the clip, and `0` for both consistency counters.
- Two analyses back to back in one server session, and the second is not llguidance's
  own grammar spec.
- `VA_FACE_PASS=false` and `VA_FACE_MAX_TOKENS=40` both leave the main analysis intact.
- `NOTES.md` M9 records wall-clock before/after, `expressions_s`, peak memory, and
  whether `face_max_edge=784` earned its latency against 560.

**Outcome: built at M9, and found broken when it was finally measured (2026-08-07).**
The acceptance criterion "a clip with a legible face reports faces" had never been run —
`samples/` had no such clip. Added one, and `face-1` returned `faces_visible: false` on
13 of 13 runs, because that field decodes first and the prompt nudged toward "false"
three times ahead of it. Fixed as `face-2`; `face_max_edge=784` measured and kept; two
more consistency counters added. Full numbers in NOTES.md M9. The lesson generalises and
M11 depends on it: **under a grammar, schema field order is decode order.**

**M9 is the end of this build.** The list below still stands.

---

## OUT OF SCOPE — do not build any of this

The following are **deferred to a future project**, not part of this one. Do not implement them,
do not scaffold for them, do not add "just the interface" or "a quick stub" or an abstraction
layer that anticipates them. If a milestone feels like it would be easier with one of these,
that is not permission — finish the milestone without it and note the friction in `NOTES.md`.

- **Any database.** No SQLite, no FTS5, no ORM, no `.db` file, no migration tooling.
  Flat JSON files in `data/results/` are the storage layer for this project, full stop.
- **Search over previous analyses.** No search endpoint, no index, no query parameters.
- **A history / gallery / list view.** No listing endpoint, no browse UI.
- **Batch processing.** One video per request. Do not generalise the queue to accept multiple
  files "since it's easy" — it is easy, and it is still out of scope.
- **CSV or any other export format.** JSON only.
- **Audio transcription (Whisper).** Regardless of how much it would improve quality.
- **Auth, users, sessions, rate limiting, deployment, Docker, HTTPS.** Localhost, single user.
- **Any second model, of any kind.** MediaPipe, a face detector, a landmark model, an
  embedding model, a classifier. M9 deliberately reads faces with the VLM already loaded
  rather than adding one. `mlx_vlm` in `engine.py` is the only inference dependency.
- **Landmark or mesh geometry.** No coordinates, no blendshapes, no action units, and no
  schema field that implies them. M9's expression output is model inference over pixels
  and is documented as such; do not quietly upgrade the claim.

If you believe one of these has become genuinely necessary to complete M0–M9, stop and ask
before writing any of it. Do not decide unilaterally.

---

## Decisions already made — don't relitigate

- MLX-VLM, not Ollama/llama.cpp — best Apple Silicon path for Qwen2.5-VL video input.
- Local `./models/Qwen2.5-VL-7B/` path only.
- Job queue over synchronous requests — required for honest progress reporting.
- Flat JSON files, no database — the core loop doesn't need one, and the tuning work in M8 only
  needs results to survive a browser refresh.
- Vanilla JS — a build step buys nothing at this scale.

## Confirm with the user before proceeding past M1

1. Typical clip length and resolution? The 60 s cap is a guess.
2. Is audio content relevant? If yes, plan Whisper in from M5 rather than bolting it on.
3. How important is OCR / on-screen text? If it's a primary requirement, benchmark the 8-bit
   weights early (M8 item 5) rather than after building everything around 4-bit.

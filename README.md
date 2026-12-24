# Video Analyzer

Turns a short video into structured JSON, entirely on your own Mac. It runs Qwen2.5-VL 7B
(4-bit) through [MLX](https://github.com/ml-explore/mlx), with a FastAPI backend and a plain
HTML/CSS/JS frontend. There are no cloud calls and no database.

For each clip you get:

- **Scene:** summary, location, environment, mood, weather, camera movement
- **Content:** people, actions, objects, on-screen text
- **Expressions:** per-face expression, gaze, head pose and visible cues, plus a timeline of changes

## Requirements

- An Apple Silicon Mac. Developed on an M4 MacBook Air with 24 GB of memory; other
  configurations are untested. Default settings peak at about 6.8 GB.
- Python 3.12
- ffmpeg

## Setup

```bash
brew install ffmpeg
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The model weights (about 5.3 GB) are not in this repo. Download the MLX 4-bit conversion into
`models/Qwen2.5-VL-7B/`:

```bash
hf download mlx-community/Qwen2.5-VL-7B-Instruct-4bit --local-dir models/Qwen2.5-VL-7B
```

The defaults work as they are. To change them, copy `.env.example` to `.env`; every setting is
explained there.

## Run

```bash
uvicorn backend.main:app --port 8000
```

Open <http://localhost:8000> and drop in a clip. By default, clips can be up to 60 seconds and
200 MB. There is no authentication, so keep the server on localhost.

To run the model without the web server:

```bash
python scripts/smoke_test.py samples/simple.mp4
```

## API

| Route | Purpose |
|---|---|
| `POST /analyze` | Upload a clip as `file`; returns a `job_id` |
| `GET /jobs/{job_id}` | Status, progress and queue position |
| `GET /jobs/{job_id}/result` | The finished analysis |
| `GET /health` | Model status, ffmpeg check and current limits |

```bash
curl -F "file=@samples/simple.mp4" http://localhost:8000/analyze
```

`POST /analyze` also accepts these optional form fields:

- `all_frames=true` sends every frame instead of sampling about one per second
- `unrestricted=true` raises the duration, size and resolution limits; runs can take many minutes
- `dry_run=true` returns the estimated cost without running the analysis

## How it works

1. The upload is checked with ffprobe, then sampled and resized with ffmpeg.
2. The job joins a queue that runs one analysis at a time.
3. The model makes two passes: one for the scene, and one at higher resolution for faces.
4. Both passes are constrained to a JSON schema during generation, then validated with Pydantic.
5. The result is saved in `data/results/`, including the model's raw text.

## Limitations

- **Speed:** the four benchmark clips took 69–97 seconds of inference each on the M4 Air.
- **No audio:** the model only sees frames. `ocr` means visible text, not speech.
- **Weak spots:** small text suffers from 4-bit quantization, and camera movement is unreliable
  at the default sampling rate.
- **Expressions are descriptions, not measurements.** There is no face mesh or landmark tracking.
- **Valid JSON is not the same as correct.** The schema guarantees structure, not accuracy.

## Tests

```bash
pytest -q
```

The tests do not need the model weights. Tests that need ffmpeg are skipped if it is missing.

## More detail

- [PLAN.md](PLAN.md): milestones, scope and design decisions
- [NOTES.md](NOTES.md): benchmarks, bugs found and changes from the plan. Its face benchmarks use
  a `face.mp4` clip that is not included in this repo.

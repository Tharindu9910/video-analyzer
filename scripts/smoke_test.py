#!/usr/bin/env python
"""Engine-only debug loop. No FastAPI, no HTTP.

    python scripts/smoke_test.py samples/simple.mp4

Prints raw output, parsed output, timings, and peak memory.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import get_settings
from backend import prompts
from backend.engine import Engine
from backend.video import VideoError, require_ffmpeg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", type=Path, nargs="+")
    ap.add_argument(
        "--repeat", type=int, default=1,
        help="run the whole set N times — the M5 acceptance is 3 consecutive clean runs",
    )
    ap.add_argument("--max-edge", type=int, help="override VA_MAX_EDGE")
    ap.add_argument("--max-frames", type=int, help="override VA_MAX_FRAMES")
    ap.add_argument("--max-tokens", type=int, help="override VA_MAX_TOKENS")
    ap.add_argument("-q", "--quiet", action="store_true", help="hide the progress log")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(levelname)-7s %(message)s",
    )

    for path in args.video:
        if not path.exists():
            print(f"No such file: {path}", file=sys.stderr)
            return 2

    try:
        require_ffmpeg()
    except VideoError as exc:
        print(exc.message, file=sys.stderr)
        return 2

    settings = get_settings()
    for name in ("max_edge", "max_frames", "max_tokens"):
        override = getattr(args, name)
        if override is not None:
            setattr(settings, name, override)

    print(f"model      {settings.model_path}")
    print(f"knobs      max_edge={settings.max_edge} max_frames={settings.max_frames} "
          f"target_fps={settings.target_fps} max_tokens={settings.max_tokens}")
    print()

    engine = Engine(settings.model_path, settings=settings)
    t0 = time.perf_counter()
    engine.load()
    load_s = time.perf_counter() - t0
    print(f"load       {load_s:.1f}s")

    def progress(stage: str, fraction: float) -> None:
        if not args.quiet:
            print(f"\r  {stage:<11}{fraction * 100:3.0f}%", end="", file=sys.stderr, flush=True)
            if fraction >= 1.0:
                print(file=sys.stderr)

    runs: list[tuple[Path, int, Any]] = []
    for attempt in range(1, args.repeat + 1):
        for path in args.video:
            if args.repeat > 1 or len(args.video) > 1:
                print(f"\n{'#' * 70}\n# {path.name}   run {attempt}/{args.repeat}\n{'#' * 70}")
            runs.append((path, attempt, engine.analyze(path, progress=progress)))
            report(runs[-1][2], load_s)

    if len(runs) > 1:
        summarize(runs)
    return 0 if all(r.ok for _, _, r in runs) else 1


def report(result, load_s: float) -> None:
    print()
    print("=" * 70)
    print("RAW")
    print("=" * 70)
    print(result.raw_text)
    print()
    print("=" * 70)
    print("PARSED")
    print("=" * 70)
    if result.parsed is not None:
        print(result.parsed.model_dump_json(indent=2))
    else:
        print(f"NOT VALID against the schema: {result.parse_error}")
    print()
    print("=" * 70)
    print(f"frames         {result.n_frames} at {result.frame_size[0]}x{result.frame_size[1]}")
    print(f"vision tokens  {result.vision_tokens}")
    print(f"prompt tokens  {result.prompt_tokens}")
    print(f"gen tokens     {result.generation_tokens}  (finish: {result.finish_reason})")
    print(f"prompt version {result.prompt_version}")
    if result.parsed is not None:
        # The M5 signal. Parse success alone proves only that the grammar works.
        scored = len(prompts.scored_fields())
        names = ", ".join(result.unknown_field_names) or "none"
        print(f"unknown fields {len(result.unknown_field_names)}/{scored} "
              f"({result.unknown_fraction:.0%})  [{names}]")
    print()
    print(f"load           {load_s:6.1f}s")
    for stage in ("sampling", "encoding", "generating", "parsing"):
        key = f"{stage}_s"
        if key in result.timings:
            print(f"{stage:<15}{result.timings[key]:6.1f}s")
    total = sum(result.timings.values())
    print(f"{'inference':<15}{total:6.1f}s  (excluding load)")
    print(f"peak memory    {result.peak_memory_gb:6.2f} GB")


def summarize(runs) -> None:
    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    scored = len(prompts.scored_fields())
    print(f"{'clip':<14}{'run':>4}  {'parsed':<7}{'unknown':<10}{'gen tok':>8}{'gen s':>8}")
    for path, attempt, r in runs:
        frac = f"{len(r.unknown_field_names)}/{scored}" if r.ok else "-"
        print(f"{path.name:<14}{attempt:>4}  {'yes' if r.ok else 'NO':<7}{frac:<10}"
              f"{r.generation_tokens:>8}{r.timings.get('generating_s', 0):>8.1f}")
    ok = sum(1 for _, _, r in runs if r.ok)
    print()
    print(f"parsed first try: {ok}/{len(runs)}")
    parsed = [r for _, _, r in runs if r.ok]
    if parsed:
        mean = sum(r.unknown_fraction for r in parsed) / len(parsed)
        print(f"mean unknown/empty fraction: {mean:.0%} of {scored} scored fields")
        every = set.intersection(*(set(r.unknown_field_names) for r in parsed))
        if every:
            print(f"unknown on EVERY run (suspect the prompt): {', '.join(sorted(every))}")


if __name__ == "__main__":
    raise SystemExit(main())
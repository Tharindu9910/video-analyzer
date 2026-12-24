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
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import get_settings, resolve_caps
from backend import prompts
from backend.engine import Engine
from backend.video import HARD_MAX_VISION_TOKENS, VideoError, require_ffmpeg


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
    ap.add_argument(
        "--all-frames", action="store_true",
        help="send every frame instead of sampling — minutes per clip, and subject to "
             "VA_MAX_VISION_TOKENS",
    )
    ap.add_argument(
        "--max-vision-tokens", type=int,
        help="override VA_MAX_VISION_TOKENS (0 disables the *policy* budget; the "
             "model's context window is still enforced and cannot be turned off)",
    )
    ap.add_argument(
        "--unrestricted", action="store_true",
        help="use the M10 unrestricted caps: higher resolution, longer clips, budget "
             "raised to the context wall. Minutes per clip and a hot machine.",
    )
    ap.add_argument("--face-max-edge", type=int, help="override VA_FACE_MAX_EDGE")
    ap.add_argument("--face-max-frames", type=int, help="override VA_FACE_MAX_FRAMES")
    ap.add_argument(
        "--no-face-pass", action="store_true",
        help="skip the expression pass — roughly halves the time per clip",
    )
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
    # Resolved before the explicit overrides below, so `--max-edge 700
    # --unrestricted` means what it looks like: unrestricted everywhere except the
    # one knob named on the command line.
    caps = resolve_caps(settings, args.unrestricted)
    for name in (
        "max_edge", "max_frames", "max_tokens", "max_vision_tokens",
        "face_max_edge", "face_max_frames",
    ):
        override = getattr(args, name)
        if override is not None:
            setattr(settings, name, override)
            if hasattr(caps, name):
                caps = replace(caps, **{name: override})
    if args.no_face_pass:
        settings.face_pass = False

    print(f"model      {settings.model_path}")
    print(f"knobs      max_edge={caps.max_edge} max_frames={settings.max_frames} "
          f"target_fps={settings.target_fps} max_tokens={caps.max_tokens}"
          + ("  [unrestricted]" if args.unrestricted else ""))
    print("faces      " + (
        f"max_edge={settings.face_max_edge} max_frames={settings.face_max_frames} "
        f"max_tokens={settings.face_max_tokens}"
        if settings.face_pass else "off (--no-face-pass)"
    ))
    if args.all_frames:
        print(f"sampling   every frame (budget {caps.max_vision_tokens or 'off'} "
              f"vision tokens, hard ceiling {HARD_MAX_VISION_TOKENS})")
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
            runs.append((
                path, attempt,
                engine.analyze(
                    path, progress=progress, all_frames=args.all_frames, caps=caps
                ),
            ))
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
    report_faces(result.faces)
    print("=" * 70)
    how = "every frame" if result.all_frames else f"{result.effective_fps:.2f} fps"
    print(f"frames         {result.n_frames} at {result.frame_size[0]}x"
          f"{result.frame_size[1]}  ({how})")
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
    stages = ("sampling", "encoding", "generating", "parsing")
    for stage in stages:
        key = f"{stage}_s"
        if key in result.timings:
            print(f"{stage:<15}{result.timings[key]:6.1f}s")
        # Prefill is part of `generating_s`, not a stage of its own — printed under
        # it, and kept out of the total below, which would otherwise double-count it.
        # It is the number that moves when the frame count does.
        if stage == "generating" and "prefill_s" in result.timings:
            print(f"{'  prefill':<15}{result.timings['prefill_s']:6.1f}s")
    # The M9 pass is roughly half the wall clock, so it gets its own line and is
    # counted into the total — otherwise "inference" understates the wait by 2x.
    if "expressions_s" in result.timings:
        print(f"{'expressions':<15}{result.timings['expressions_s']:6.1f}s")
        stages = stages + ("expressions",)
    total = sum(result.timings[f"{s}_s"] for s in stages if f"{s}_s" in result.timings)
    print(f"{'inference':<15}{total:6.1f}s  (excluding load)")
    print(f"peak memory    {result.peak_memory_gb:6.2f} GB")


def report_faces(fp) -> None:
    """The M9 section. Its two consistency counters matter more than the prose.

    `timeline_out_of_range` and `unknown_face_ids` are the checks the grammar cannot
    make — it is compiled once, against fixed bounds, and knows nothing about this
    clip. Non-zero here means the timeline is quietly wrong.
    """
    print("=" * 70)
    print("EXPRESSIONS")
    print("=" * 70)
    if fp is None:
        print("no expression pass on this result")
        print()
        return
    if fp.status != "ok" or fp.parsed is None:
        print(f"status         {fp.status}")
        if fp.error:
            print(f"error          {fp.error}")
        if fp.parse_error:
            print(f"parse error    {fp.parse_error}")
        if fp.raw_text:
            print(f"raw            {fp.raw_text}")
        print()
        return

    a = fp.parsed
    print(f"frames         {fp.n_frames} at {fp.frame_size[0]}x{fp.frame_size[1]} "
          f"({fp.effective_fps:.2f} fps)")
    print(f"vision tokens  {fp.vision_tokens}")
    print(f"gen tokens     {fp.generation_tokens}  (finish: {fp.finish_reason})")
    print(f"prompt version {fp.prompt_version}")
    print(f"consistency    {fp.timeline_out_of_range} timeline entries past "
          f"n_frames, unlisted face ids: {fp.unknown_face_ids or 'none'}")
    print(f"               face_count {'MISMATCHES' if fp.face_count_mismatch else 'matches'}"
          f" len(faces), duplicate ids: {fp.duplicate_face_ids or 'none'}")
    print()

    if not a.faces_visible:
        print("no faces legible in this clip")
        print()
        return

    print(a.overall)
    print()
    for f in a.faces:
        print(f"  face {f.face_id}  {f.dominant_expression} ({f.intensity:.1f}) / "
              f"{f.secondary_expression}   confidence {f.confidence:.2f}")
        print(f"           {f.description} — {f.position}, {f.head_pose}, "
              f"looking {f.gaze}")
        for cue in f.cues:
            print(f"           · {cue.region}: {cue.observation}")
        if f.notes:
            print(f"           {f.notes}")
    if a.timeline:
        print()
        for m in a.timeline:
            # Frame ordinal -> seconds, the same conversion the frontend does.
            at = f"{m.frame / fp.effective_fps:5.1f}s" if fp.effective_fps else "    ?"
            flag = " (PAST END)" if m.frame >= fp.n_frames else ""
            print(f"  {at}  face {m.face_id}  {m.expression:<10} {m.change}{flag}")
    print()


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
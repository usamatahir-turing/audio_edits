"""Fix muffled (sudden quiet) regions using local context loudness.

Reads muffled intervals from::

    Workspace/<conversation>/edited/<channel>_muffled_regions.seglst.json

For each interval, estimates a target level from audio just before/after the
region, then applies a clamped boost inside the interval (with short edge
fades). Non-muffled audio is left unchanged.

WAV source (``--source``), or explicit ``--wav PATH``:
  - ``auto`` (default): prefer ``edited/<channel>_non_speech_muted.wav``,
    then ``edited/<channel>.wav``, then ``original/<channel>.wav``
  - ``edited`` / ``original``: force that folder (edited still prefers
    ``_non_speech_muted`` when present)
  - ``--wav``: use that file (overrides ``--source``)

Output: ``edited/<channel>_muffled_free.wav``

Examples
--------
    python fix_muffled_regions.py --conversation NV-JA-SS08-CONVO24 --channel SPK02
    python fix_muffled_regions.py --conversation NV-JA-SS08-CONVO24 --channel SPK02 --source original
    python fix_muffled_regions.py --conversation NV-JA-SS08-CONVO24 --channel SPK02 \\
        --wav Workspace/NV-JA-SS08-CONVO24/edited/SPK02_noise_removed.wav
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

DEFAULT_WORKSPACE = Path(__file__).resolve().parent / "Workspace"
MUFFLED_SUFFIX = "_muffled_regions.seglst.json"
OUTPUT_SUFFIX = "_muffled_free"
INPUT_MUTED_SUFFIX = "_non_speech_muted"

DEFAULT_CONTEXT_S = 0.5
DEFAULT_MAX_BOOST_DB = 12.0
DEFAULT_MIN_BOOST_DB = 0.5
DEFAULT_FLOOR_DBFS = -50.0
DEFAULT_PEAK_DBFS = -1.0
DEFAULT_EDGE_FADE_MS = 5.0
DEFAULT_MIN_REGION_S = 0.05


def parse_time(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return float(str(value).strip())


def load_muffled_regions(path: Path) -> list[tuple[float, float]]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected JSON array")

    regions: list[tuple[float, float]] = []
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: item {index} is not an object")
        start = parse_time(item["start_time"])
        end = parse_time(item["end_time"])
        if end < start:
            raise ValueError(
                f"{path}: item {index} has end ({end:.3f}s) before start ({start:.3f}s)"
            )
        if end > start:
            regions.append((start, end))

    if not regions:
        raise ValueError(f"{path}: no regions")

    regions.sort(key=lambda pair: pair[0])
    return merge_regions(regions)


def merge_regions(
    regions: list[tuple[float, float]], gap_s: float = 0.02
) -> list[tuple[float, float]]:
    """Merge overlapping / nearly-adjacent muffled intervals."""
    merged: list[list[float]] = []
    for start, end in regions:
        if not merged or start > merged[-1][1] + gap_s:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(a, b) for a, b in merged]


def load_mono_wav(path: Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if getattr(audio, "ndim", 1) > 1:
        audio = np.mean(audio, axis=1)
    return np.asarray(audio, dtype=np.float32), int(sr)


def write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / peak
    sf.write(str(path), audio.astype(np.float32), sr)


def rms_dbfs(x: np.ndarray) -> float | None:
    if x.size == 0:
        return None
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-20))
    return 20.0 * np.log10(max(rms, 1e-20))


def speechish_level_dbfs(x: np.ndarray, floor_dbfs: float) -> float | None:
    """Median short-frame RMS (dBFS) of frames above floor; None if unusable."""
    if x.size < 32:
        return None
    # ~20 ms frames at typical rates; fall back to whole-slice RMS for short audio
    frame = max(32, min(len(x), len(x) // 4 or len(x)))
    hop = max(1, frame // 2)
    levels: list[float] = []
    for i0 in range(0, len(x) - frame + 1, hop):
        db = rms_dbfs(x[i0 : i0 + frame])
        if db is not None and db >= floor_dbfs:
            levels.append(db)
    if not levels:
        db = rms_dbfs(x)
        if db is None or db < floor_dbfs:
            return None
        return db
    return float(np.median(levels))


def context_target_dbfs(
    audio: np.ndarray,
    sr: int,
    i0: int,
    i1: int,
    context_s: float,
    floor_dbfs: float,
) -> float | None:
    """Target level from usable audio before and/or after the muffled span."""
    n_ctx = int(round(context_s * sr))
    before = audio[max(0, i0 - n_ctx) : i0]
    after = audio[i1 : min(len(audio), i1 + n_ctx)]

    levels: list[float] = []
    for chunk in (before, after):
        lvl = speechish_level_dbfs(chunk, floor_dbfs)
        if lvl is not None:
            levels.append(lvl)

    if not levels:
        return None
    return float(np.mean(levels))


def apply_region_gain(
    audio: np.ndarray,
    i0: int,
    i1: int,
    gain_db: float,
    edge_fade_ms: float,
    sr: int,
    peak_dbfs: float,
) -> None:
    """In-place gain on [i0:i1] with raised-cosine edge fades."""
    if i1 <= i0 or gain_db == 0.0:
        return

    slice_ = audio[i0:i1].astype(np.float64)
    n = len(slice_)
    gain_lin = 10.0 ** (gain_db / 20.0)
    envelope = np.ones(n, dtype=np.float64)

    fade = int(round(edge_fade_ms * sr / 1000.0))
    fade = max(0, min(fade, n // 2))
    if fade > 0:
        # Ramp applied gain: 1 → gain_lin in the middle → 1 at the end
        ramp_up = np.linspace(0.0, 1.0, fade, endpoint=False)
        envelope[:fade] = 1.0 + ramp_up * (gain_lin - 1.0)
        envelope[fade : n - fade] = gain_lin
        ramp_down = np.linspace(0.0, 1.0, fade)
        envelope[n - fade :] = gain_lin + ramp_down * (1.0 - gain_lin)
    else:
        envelope[:] = gain_lin

    boosted = slice_ * envelope
    peak_lim = 10.0 ** (peak_dbfs / 20.0)
    peak = float(np.max(np.abs(boosted))) if boosted.size else 0.0
    if peak > peak_lim:
        boosted *= peak_lim / peak

    audio[i0:i1] = boosted.astype(np.float32)


def muffled_seglst_path(conv_dir: Path, stem: str) -> Path:
    return conv_dir / "edited" / f"{stem}{MUFFLED_SUFFIX}"


def resolve_wav(conv_dir: Path, stem: str, source: str | None) -> Path:
    edited_dir = conv_dir / "edited"
    original = conv_dir / "original" / f"{stem}.wav"
    muted = edited_dir / f"{stem}{INPUT_MUTED_SUFFIX}.wav"
    plain_edited = edited_dir / f"{stem}.wav"

    if source == "original":
        if not original.is_file():
            raise FileNotFoundError(f"missing {original}")
        return original

    if source == "edited":
        for candidate in (muted, plain_edited):
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"missing edited wav for {stem} "
            f"(tried {muted.name}, {plain_edited.name})"
        )

    # auto: prefer muted edited, then plain edited, then original
    for candidate in (muted, plain_edited, original):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no wav for {stem} in {conv_dir}")


def process_channel(
    conv_dir: Path,
    stem: str,
    *,
    source: str | None,
    wav: Path | None,
    context_s: float,
    max_boost_db: float,
    min_boost_db: float,
    floor_dbfs: float,
    peak_dbfs: float,
    edge_fade_ms: float,
    min_region_s: float,
) -> Path:
    regions_path = muffled_seglst_path(conv_dir, stem)
    if not regions_path.is_file():
        raise FileNotFoundError(f"missing muffled regions: {regions_path}")

    if wav is not None:
        wav_path = wav.resolve()
        if not wav_path.is_file():
            raise FileNotFoundError(f"missing --wav file: {wav_path}")
    else:
        wav_path = resolve_wav(conv_dir, stem, source)
    regions = load_muffled_regions(regions_path)
    audio, sr = load_mono_wav(wav_path)
    out = audio.copy()

    n_fixed = 0
    n_skipped = 0
    boosts: list[float] = []

    for start_s, end_s in regions:
        if end_s - start_s < min_region_s:
            n_skipped += 1
            continue
        i0 = max(0, int(round(start_s * sr)))
        i1 = min(len(out), int(round(end_s * sr)))
        if i1 <= i0:
            n_skipped += 1
            continue

        target = context_target_dbfs(out, sr, i0, i1, context_s, floor_dbfs)
        current = speechish_level_dbfs(out[i0:i1], floor_dbfs)
        if target is None or current is None:
            n_skipped += 1
            continue

        gain_db = target - current
        if gain_db < min_boost_db:
            n_skipped += 1
            continue
        gain_db = min(gain_db, max_boost_db)

        apply_region_gain(out, i0, i1, gain_db, edge_fade_ms, sr, peak_dbfs)
        n_fixed += 1
        boosts.append(gain_db)

    output_path = conv_dir / "edited" / f"{stem}{OUTPUT_SUFFIX}.wav"
    write_wav(output_path, out, sr)

    max_b = max(boosts) if boosts else 0.0
    mean_b = float(np.mean(boosts)) if boosts else 0.0
    print(
        f"{conv_dir.name}/{stem}: fixed {n_fixed}/{len(regions)} region(s), "
        f"skipped {n_skipped}, boost mean {mean_b:.1f} dB / max {max_b:.1f} dB "
        f"(src={wav_path.name}) -> {output_path.name}"
    )
    return output_path


def find_jobs(
    workspace: Path,
    conversation: str | None,
    channel: str | None,
) -> list[tuple[Path, str]]:
    """Return list of (conversation_dir, channel_stem) that have muffled seglsts."""
    if conversation:
        conv_dirs = [workspace / conversation]
    else:
        conv_dirs = sorted(
            p
            for p in workspace.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        )

    jobs: list[tuple[Path, str]] = []
    for conv_dir in conv_dirs:
        edited = conv_dir / "edited"
        if not edited.is_dir():
            continue
        if channel:
            stem = Path(channel).stem
            # Allow SPK07 or SPK07_muffled_regions
            if stem.endswith("_muffled_regions"):
                stem = stem[: -len("_muffled_regions")]
            path = muffled_seglst_path(conv_dir, stem)
            if path.is_file():
                jobs.append((conv_dir, stem))
            else:
                print(f"WARN: missing {path}", file=sys.stderr)
        else:
            for path in sorted(edited.glob(f"*{MUFFLED_SUFFIX}")):
                stem = path.name[: -len(MUFFLED_SUFFIX)]
                jobs.append((conv_dir, stem))
    return jobs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workspace",
        type=Path,
        default=DEFAULT_WORKSPACE,
        help="Root folder containing conversation directories (default: ./Workspace)",
    )
    parser.add_argument(
        "--conversation",
        default=None,
        help="Process only this conversation (e.g. NV-JA-SS08-CONVO24)",
    )
    parser.add_argument(
        "--channel",
        default=None,
        help="Process only this channel (e.g. SPK02). Default: all *_muffled_regions.seglst.json",
    )
    parser.add_argument(
        "--source",
        choices=("original", "edited", "auto"),
        default="auto",
        help="WAV to read when --wav is not set (default: auto = edited *_non_speech_muted, else edited plain, else original)",
    )
    parser.add_argument(
        "--wav",
        type=Path,
        default=None,
        help="Explicit input WAV path (overrides --source). Requires a single channel.",
    )
    parser.add_argument(
        "--context-s",
        type=float,
        default=DEFAULT_CONTEXT_S,
        help="Seconds of audio before/after each region used as level reference",
    )
    parser.add_argument("--max-boost-db", type=float, default=DEFAULT_MAX_BOOST_DB)
    parser.add_argument(
        "--min-boost-db",
        type=float,
        default=DEFAULT_MIN_BOOST_DB,
        help="Skip regions needing less boost than this (default 0.5 dB)",
    )
    parser.add_argument("--floor-dbfs", type=float, default=DEFAULT_FLOOR_DBFS)
    parser.add_argument("--peak-dbfs", type=float, default=DEFAULT_PEAK_DBFS)
    parser.add_argument("--edge-fade-ms", type=float, default=DEFAULT_EDGE_FADE_MS)
    parser.add_argument("--min-region-s", type=float, default=DEFAULT_MIN_REGION_S)
    args = parser.parse_args(argv)

    workspace = args.workspace.resolve()
    if not workspace.is_dir():
        print(f"ERROR: workspace not found: {workspace}", file=sys.stderr)
        return 1

    source = None if args.source == "auto" else args.source
    wav = args.wav.resolve() if args.wav is not None else None
    jobs = find_jobs(workspace, args.conversation, args.channel)
    if not jobs:
        print(
            "ERROR: no muffled region files found "
            f"(expected edited/*{MUFFLED_SUFFIX})",
            file=sys.stderr,
        )
        return 1

    if wav is not None and len(jobs) > 1:
        print(
            "ERROR: --wav requires a single channel "
            "(pass --conversation and --channel)",
            file=sys.stderr,
        )
        return 1

    n_ok = 0
    for conv_dir, stem in jobs:
        try:
            process_channel(
                conv_dir,
                stem,
                source=source,
                wav=wav,
                context_s=args.context_s,
                max_boost_db=args.max_boost_db,
                min_boost_db=args.min_boost_db,
                floor_dbfs=args.floor_dbfs,
                peak_dbfs=args.peak_dbfs,
                edge_fade_ms=args.edge_fade_ms,
                min_region_s=args.min_region_s,
            )
            n_ok += 1
        except Exception as exc:  # noqa: BLE001
            print(f"{conv_dir.name}/{stem}  ERROR: {exc}", file=sys.stderr)

    if n_ok == 0:
        return 1
    print(f"\nDone. Fixed {n_ok} channel(s) -> edited/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

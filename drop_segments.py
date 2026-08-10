"""Drop irreparable segments: mute them in audio and write a kept seglst.

Reads drop intervals from::

    Workspace/<conversation>/edited/<channel>_dropped_regions.seglst.json

Each entry only needs ``start_time`` and ``end_time`` (seconds), e.g.::

    [
      {"start_time": "45.10", "end_time": "48.20"},
      {"start_time": 90.0, "end_time": 92.5}
    ]

Extra fields (``words``, ``speaker``, …) are ignored if present.

For each interval, zeros that span in the WAV. Also builds a filtered seglst
by removing any row that overlaps a dropped region. Base seglst defaults to
``edited/<channel>_shifted.seglst.json`` if present, else
``original/<channel>.seglst.json``. Override with ``--seglst PATH``.

``original/`` is never modified.

Outputs
-------
    edited/<channel>_dropped.wav
    edited/<channel>_kept.seglst.json

Examples
--------
    python drop_segments.py --conversation NV-AR-SS10-CONVO25 --channel SPK04
    python drop_segments.py --conversation NV-AR-SS10-CONVO25 --channel SPK04 \\
        --seglst Workspace/NV-AR-SS10-CONVO25/edited/SPK04_shifted.seglst.json
    python drop_segments.py --conversation NV-AR-SS10-CONVO25 --channel SPK04 \\
        --wav Workspace/NV-AR-SS10-CONVO25/edited/SPK04_muffled_free.wav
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
DROPPED_REGIONS_SUFFIX = "_dropped_regions.seglst.json"
OUTPUT_WAV_SUFFIX = "_dropped"
OUTPUT_SEGLST_SUFFIX = "_kept.seglst.json"
DEFAULT_EDGE_FADE_MS = 0.0

# Prefer later-stage edited artifacts when picking a source WAV
_EDITED_INPUT_PREFERENCE = (
    "_muffled_free",
    "_noise_removed",
    "_non_speech_muted",
    "",
)


def parse_time(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return float(str(value).strip())


def load_regions(path: Path) -> list[tuple[float, float]]:
    """Load drop intervals. Each item needs only start_time and end_time."""
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected JSON array")

    regions: list[tuple[float, float]] = []
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(
                f"{path}: item {index} must be an object with start_time and end_time"
            )
        if "start_time" not in item or "end_time" not in item:
            raise ValueError(
                f"{path}: item {index} must include start_time and end_time"
            )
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
    merged: list[list[float]] = []
    for start, end in regions:
        if not merged or start > merged[-1][1] + gap_s:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(a, b) for a, b in merged]


def intervals_overlap(a0: float, a1: float, b0: float, b1: float) -> bool:
    return a0 < b1 and a1 > b0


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


def mute_regions(
    audio: np.ndarray,
    sr: int,
    regions: list[tuple[float, float]],
    edge_fade_ms: float,
) -> np.ndarray:
    """Zero dropped spans (optional short fades into silence)."""
    out = audio.astype(np.float64).copy()
    fade = max(0, int(round(edge_fade_ms * sr / 1000.0)))

    for start_s, end_s in regions:
        i0 = max(0, int(round(start_s * sr)))
        i1 = min(len(out), int(round(end_s * sr)))
        if i1 <= i0:
            continue
        if fade <= 0 or (i1 - i0) < 2 * fade:
            out[i0:i1] = 0.0
            continue

        # Fade to 0, hold silence, fade back up
        down = np.linspace(1.0, 0.0, fade, endpoint=False)
        up = np.linspace(0.0, 1.0, fade)
        out[i0 : i0 + fade] *= down
        out[i0 + fade : i1 - fade] = 0.0
        out[i1 - fade : i1] *= up

    return out.astype(np.float32)


def build_kept_seglst(
    original_seglst_path: Path,
    dropped: list[tuple[float, float]],
) -> list[dict]:
    """Keep original seglst rows that do not overlap any dropped region."""
    rows = json.loads(original_seglst_path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list):
        raise ValueError(f"{original_seglst_path}: expected JSON array")

    kept: list[dict] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        try:
            start = parse_time(item["start_time"])
            end = parse_time(item["end_time"])
        except (KeyError, TypeError, ValueError):
            continue
        if end <= start:
            continue
        if any(intervals_overlap(start, end, d0, d1) for d0, d1 in dropped):
            continue
        kept.append(item)
    return kept


def dropped_regions_path(conv_dir: Path, stem: str) -> Path:
    return conv_dir / "edited" / f"{stem}{DROPPED_REGIONS_SUFFIX}"


def resolve_base_seglst(
    conv_dir: Path,
    stem: str,
    seglst: Path | None,
) -> Path:
    """Seglst used to build _kept (after subtracting dropped regions)."""
    if seglst is not None:
        path = seglst.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"missing --seglst file: {path}")
        return path

    edited = conv_dir / "edited" / f"{stem}_shifted.seglst.json"
    if edited.is_file():
        return edited
    original = conv_dir / "original" / f"{stem}.seglst.json"
    if original.is_file():
        return original
    raise FileNotFoundError(
        f"no base seglst for {stem} (tried edited/*_shifted and original/)"
    )


def resolve_wav(conv_dir: Path, stem: str, source: str | None) -> Path:
    edited_dir = conv_dir / "edited"
    original = conv_dir / "original" / f"{stem}.wav"

    edited_candidates = [
        edited_dir / f"{stem}{suffix}.wav" for suffix in _EDITED_INPUT_PREFERENCE
    ]

    if source == "original":
        if not original.is_file():
            raise FileNotFoundError(f"missing {original}")
        return original

    if source == "edited":
        for candidate in edited_candidates:
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"missing edited wav for {stem} under {edited_dir}"
        )

    for candidate in (*edited_candidates, original):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no wav for {stem} in {conv_dir}")


def process_channel(
    conv_dir: Path,
    stem: str,
    *,
    source: str | None,
    edge_fade_ms: float,
    seglst: Path | None,
    wav: Path | None,
) -> tuple[Path, Path]:
    regions_path = dropped_regions_path(conv_dir, stem)
    if not regions_path.is_file():
        raise FileNotFoundError(f"missing dropped regions: {regions_path}")

    base_seglst = resolve_base_seglst(conv_dir, stem, seglst)
    dropped = load_regions(regions_path)
    if wav is not None:
        wav_path = wav.resolve()
        if not wav_path.is_file():
            raise FileNotFoundError(f"missing --wav file: {wav_path}")
    else:
        wav_path = resolve_wav(conv_dir, stem, source)
    audio, sr = load_mono_wav(wav_path)
    muted = mute_regions(audio, sr, dropped, edge_fade_ms)

    edited_dir = conv_dir / "edited"
    out_wav = edited_dir / f"{stem}{OUTPUT_WAV_SUFFIX}.wav"
    out_seglst = edited_dir / f"{stem}{OUTPUT_SEGLST_SUFFIX}"
    write_wav(out_wav, muted, sr)

    kept = build_kept_seglst(base_seglst, dropped)
    out_seglst.parent.mkdir(parents=True, exist_ok=True)
    out_seglst.write_text(
        json.dumps(kept, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    base_n = len(json.loads(base_seglst.read_text(encoding="utf-8-sig")))
    print(
        f"{conv_dir.name}/{stem}: muted {len(dropped)} region(s), "
        f"seglst {base_n} -> {len(kept)} kept "
        f"(wav={wav_path.name}, seglst={base_seglst.name}) "
        f"-> {out_wav.name}, {out_seglst.name}"
    )
    return out_wav, out_seglst


def find_jobs(
    workspace: Path,
    conversation: str | None,
    channel: str | None,
) -> list[tuple[Path, str]]:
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
            if stem.endswith("_dropped_regions"):
                stem = stem[: -len("_dropped_regions")]
            path = dropped_regions_path(conv_dir, stem)
            if path.is_file():
                jobs.append((conv_dir, stem))
            else:
                print(f"WARN: missing {path}", file=sys.stderr)
        else:
            for path in sorted(edited.glob(f"*{DROPPED_REGIONS_SUFFIX}")):
                stem = path.name[: -len(DROPPED_REGIONS_SUFFIX)]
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
    parser.add_argument("--conversation", default=None)
    parser.add_argument(
        "--channel",
        default=None,
        help="Process only this channel. Default: all *_dropped_regions.seglst.json",
    )
    parser.add_argument(
        "--source",
        choices=("original", "edited", "auto"),
        default="auto",
        help="WAV to read when --wav is not set (default: auto = latest edited artifact, else original)",
    )
    parser.add_argument(
        "--wav",
        type=Path,
        default=None,
        help="Explicit input WAV path (overrides --source). Requires a single channel.",
    )
    parser.add_argument(
        "--seglst",
        type=Path,
        default=None,
        help=(
            "Base seglst for building _kept (default: edited/*_shifted.seglst.json "
            "if present, else original/*.seglst.json)"
        ),
    )
    parser.add_argument(
        "--edge-fade-ms",
        type=float,
        default=DEFAULT_EDGE_FADE_MS,
        help="Fade into/out of muted spans in ms (default: 0)",
    )
    args = parser.parse_args(argv)

    workspace = args.workspace.resolve()
    if not workspace.is_dir():
        print(f"ERROR: workspace not found: {workspace}", file=sys.stderr)
        return 1

    source = None if args.source == "auto" else args.source
    wav = args.wav.resolve() if args.wav is not None else None
    seglst = args.seglst.resolve() if args.seglst is not None else None
    jobs = find_jobs(workspace, args.conversation, args.channel)
    if not jobs:
        print(
            "ERROR: no dropped region files found "
            f"(expected edited/*{DROPPED_REGIONS_SUFFIX})",
            file=sys.stderr,
        )
        return 1

    if (wav is not None or seglst is not None) and len(jobs) > 1:
        print(
            "ERROR: --wav/--seglst requires a single channel "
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
                edge_fade_ms=args.edge_fade_ms,
                seglst=seglst,
                wav=wav,
            )
            n_ok += 1
        except Exception as exc:  # noqa: BLE001
            print(f"{conv_dir.name}/{stem}  ERROR: {exc}", file=sys.stderr)

    if n_ok == 0:
        return 1
    print(f"\nDone. Wrote {n_ok} channel(s) -> edited/*_dropped.wav + *_kept.seglst.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Mute regions outside seglst annotations; write gated WAVs to edited/.

Reads ``Workspace/<conversation>/original/<channel>.wav`` by default (override
with ``--wav PATH``), plus matching ``original/<channel>.seglst.json`` (override
with ``--seglst PATH``). Keeps audio only inside annotated segments (with a
short edge fade) and zeros everything else.

Output: ``Workspace/<conversation>/edited/<channel>_non_speech_muted.wav``

Examples
--------
    python mute_non_speech_regions.py
    python mute_non_speech_regions.py --conversation NV-JA-SS08-CONVO24
    python mute_non_speech_regions.py --conversation NV-JA-SS08-CONVO24 --channel SPK02
    python mute_non_speech_regions.py --conversation NV-AR-SS10-CONVO25 --channel SPK04 \\
        --wav Workspace/NV-AR-SS10-CONVO25/edited/SPK04_muffled_free.wav \\
        --seglst Workspace/NV-AR-SS10-CONVO25/edited/SPK04_shifted.seglst.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import wavfile

DEFAULT_WORKSPACE = Path(__file__).resolve().parent / "Workspace"
DEFAULT_FADE_MS = 0.0
SEGLST_SUFFIX = ".seglst.json"
OUTPUT_SUFFIX = "_non_speech_muted"
_KNOWN_EDIT_SUFFIXES = (
    "_dropped",
    "_muffled_free",
    "_noise_removed",
    "_non_speech_muted",
)


def parse_time(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return float(str(value).strip())


def channel_stem_from_name(name: str) -> str:
    """SPK04_muffled_free.wav / SPK04.wav -> SPK04."""
    stem = Path(name).stem
    for suffix in _KNOWN_EDIT_SUFFIXES:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def load_segments(seglst_path: Path) -> list[tuple[float, float]]:
    with seglst_path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"{seglst_path}: expected JSON array")

    segments: list[tuple[float, float]] = []
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"{seglst_path}: item {index} is not an object")
        start = parse_time(item["start_time"])
        end = parse_time(item["end_time"])
        if end < start:
            raise ValueError(
                f"{seglst_path}: item {index} has end ({end:.3f}s) before start ({start:.3f}s)"
            )
        segments.append((start, end))

    if not segments:
        raise ValueError(f"{seglst_path}: no segments")

    segments.sort(key=lambda pair: pair[0])
    return segments


def load_mono_wav(path: Path) -> tuple[int, np.ndarray]:
    sr, data = wavfile.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return sr, data


def build_mask(
    n_samples: int,
    sr: int,
    segments: list[tuple[float, float]],
    fade_ms: float,
) -> np.ndarray:
    mask = np.zeros(n_samples, dtype=np.float64)
    fade_samples = max(0, int(fade_ms * sr / 1000.0))

    for start_sec, end_sec in segments:
        start = int(round(start_sec * sr))
        end = int(round(end_sec * sr))
        start = max(0, min(start, n_samples))
        end = max(0, min(end, n_samples))
        if end <= start:
            continue

        if fade_samples <= 0:
            mask[start:end] = 1.0
            continue

        length = end - start
        rise = min(fade_samples, length // 2 or length)
        fall = min(fade_samples, length - rise)

        if rise:
            mask[start : start + rise] = np.maximum(
                mask[start : start + rise],
                np.linspace(0.0, 1.0, rise, endpoint=False),
            )
        if end - fall > start + rise:
            mask[start + rise : end - fall] = 1.0
        if fall:
            mask[end - fall : end] = np.maximum(
                mask[end - fall : end],
                np.linspace(1.0, 0.0, fall, endpoint=False),
            )

    return mask


def apply_mask(audio: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if np.issubdtype(audio.dtype, np.floating):
        return (audio.astype(np.float64) * mask).astype(audio.dtype)

    peak = np.iinfo(audio.dtype).max
    scaled = audio.astype(np.float64) / peak
    return np.round(scaled * mask * peak).astype(audio.dtype)


def write_wav(path: Path, sr: int, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if np.issubdtype(audio.dtype, np.floating):
        clipped = np.clip(audio, -1.0, 1.0)
        wavfile.write(path, sr, (clipped * 32767.0).astype(np.int16))
    else:
        wavfile.write(path, sr, audio)


def conversation_dir_for_wav(wav_path: Path) -> Path:
    if wav_path.parent.name in ("original", "edited"):
        return wav_path.parent.parent
    raise ValueError(
        f"WAV must live under <conversation>/original/ or <conversation>/edited/: {wav_path}"
    )


def find_wavs(
    workspace: Path,
    conversation: str | None,
    channel: str | None,
    wav: Path | None,
) -> list[Path]:
    if wav is not None:
        path = wav.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"missing --wav file: {path}")
        return [path]

    if conversation:
        conv_dirs = [workspace / conversation]
    else:
        conv_dirs = sorted(
            p
            for p in workspace.iterdir()
            if p.is_dir() and not p.name.startswith(".") and (p / "original").is_dir()
        )

    wavs: list[Path] = []
    for conv_dir in conv_dirs:
        input_dir = conv_dir / "original"
        if not input_dir.is_dir():
            print(f"WARN: missing {input_dir}", file=sys.stderr)
            continue

        if channel:
            stem = channel_stem_from_name(channel)
            candidates = [input_dir / f"{stem}.wav", input_dir / channel]
            matched = next((p for p in candidates if p.is_file()), None)
            if matched is None:
                print(
                    f"WARN: no wav for channel {channel!r} in {input_dir}",
                    file=sys.stderr,
                )
                continue
            wavs.append(matched)
        else:
            wavs.extend(sorted(input_dir.glob("*.wav")))

    return wavs


def resolve_seglst(
    wav_path: Path,
    stem: str,
    seglst: Path | None,
) -> Path:
    if seglst is not None:
        path = seglst.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"missing --seglst file: {path}")
        return path

    # Prefer seglst next to the WAV when it is the plain channel name
    sibling = wav_path.with_name(f"{stem}{SEGLST_SUFFIX}")
    if sibling.is_file():
        return sibling

    conv_dir = conversation_dir_for_wav(wav_path)
    original = conv_dir / "original" / f"{stem}{SEGLST_SUFFIX}"
    if original.is_file():
        return original

    raise FileNotFoundError(f"no seglst for {stem} (tried {sibling.name}, {original})")


def process_wav(
    wav_path: Path,
    fade_ms: float,
    *,
    stem: str | None = None,
    seglst: Path | None = None,
) -> Path:
    channel_stem = stem or channel_stem_from_name(wav_path.name)
    conv_dir = conversation_dir_for_wav(wav_path)
    seglst_path = resolve_seglst(wav_path, channel_stem, seglst)
    segments = load_segments(seglst_path)
    sr, audio = load_mono_wav(wav_path)
    mask = build_mask(len(audio), sr, segments, fade_ms)
    processed = apply_mask(audio, mask)

    output_path = conv_dir / "edited" / f"{channel_stem}{OUTPUT_SUFFIX}.wav"
    write_wav(output_path, sr, processed)

    kept_seconds = float(mask.sum()) / sr
    total_seconds = len(audio) / sr
    kept_pct = 100.0 * kept_seconds / total_seconds if total_seconds else 0.0
    print(
        f"{conv_dir.name}/{wav_path.name}: "
        f"{len(segments)} segment(s), "
        f"kept {kept_seconds:.1f}s / {total_seconds:.1f}s ({kept_pct:.1f}%) "
        f"seglst={seglst_path.name} -> {output_path.name}"
    )
    return output_path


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
        help="Process only this channel / wav (e.g. SPK02 or SPK02.wav)",
    )
    parser.add_argument(
        "--wav",
        type=Path,
        default=None,
        help=(
            "Explicit input WAV path (overrides original/<channel>.wav). "
            "Requires a single file."
        ),
    )
    parser.add_argument(
        "--seglst",
        type=Path,
        default=None,
        help=(
            "Seglst to use for muting (default: original/<channel>.seglst.json). "
            "Requires a single channel."
        ),
    )
    parser.add_argument(
        "--fade-ms",
        type=float,
        default=DEFAULT_FADE_MS,
        help=f"Fade in/out at segment edges in ms (default: {DEFAULT_FADE_MS})",
    )
    args = parser.parse_args(argv)

    workspace = args.workspace.resolve()
    if not workspace.is_dir():
        print(f"ERROR: workspace not found: {workspace}", file=sys.stderr)
        return 1

    wav = args.wav.resolve() if args.wav is not None else None
    seglst = args.seglst.resolve() if args.seglst is not None else None

    try:
        wavs = find_wavs(workspace, args.conversation, args.channel, wav)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if not wavs:
        print("ERROR: no wav files found", file=sys.stderr)
        return 1

    if (wav is not None or seglst is not None) and len(wavs) > 1:
        print(
            "ERROR: --wav/--seglst requires a single channel "
            "(pass --conversation and --channel, or --wav)",
            file=sys.stderr,
        )
        return 1

    stem = channel_stem_from_name(args.channel) if args.channel else None

    n_ok = 0
    for wav_path in wavs:
        try:
            process_wav(
                wav_path,
                args.fade_ms,
                stem=stem or channel_stem_from_name(wav_path.name),
                seglst=seglst,
            )
            n_ok += 1
        except Exception as exc:  # noqa: BLE001
            try:
                rel = wav_path.relative_to(workspace)
            except ValueError:
                rel = wav_path
            print(f"{rel}  ERROR: {exc}", file=sys.stderr)

    if n_ok == 0:
        return 1
    print(f"\nDone. Wrote {n_ok} file(s) to edited/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

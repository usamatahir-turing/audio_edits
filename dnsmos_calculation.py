"""Print DNSMOS SIG for WAV files in Workspace conversations.

Logic copied from transcription_model_research/audio_quality_pipeline:
  - Window: speech seglst on full timeline (non-speech zeroed; NSV-only dropped)
  - Model: DNSMOS ``sig_bak_ovr.onnx`` (not pDNSMOS)
  - Polyfit: Microsoft personalized (``dnsmos_local.py -p``)
  - Device: CUDA when available, else CPU

Seglst annotations come from ``original/<channel>.seglst.json``, or from
``edited/<channel>_kept.seglst.json`` / ``*_shifted.seglst.json`` when present.
Override with ``--seglst PATH``. Edited WAV suffixes such as ``_dropped`` /
``_muffled_free`` / ``_noise_removed`` / ``_non_speech_muted`` are stripped
to resolve the channel stem.

Examples
--------
    python dnsmos_calculation.py
    python dnsmos_calculation.py --conversation NV-JA-SS08-CONVO24
    python dnsmos_calculation.py --conversation NV-JA-SS08-CONVO24 --channel SPK02
    python dnsmos_calculation.py --conversation NV-JA-SS08-CONVO24 --source edited
    python dnsmos_calculation.py --conversation NV-JA-SS08-CONVO24 --channel SPK02 --source edited
    python dnsmos_calculation.py --wav Workspace/NV-JA-SS08-CONVO24/edited/SPK02_muffled_free.wav
    python dnsmos_calculation.py \\
        --wav Workspace/NV-JA-SS08-CONVO24/edited/SPK02_muffled_free.wav \\
        --seglst Workspace/NV-JA-SS08-CONVO24/edited/SPK02_shifted.seglst.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
import urllib.request
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

SAMPLING_RATE = 16_000
INPUT_LENGTH = 9.01
DEFAULT_WORKSPACE = Path(__file__).resolve().parent / "Workspace"

# Prefer most-processed edited artifact when resolving a channel
_EDITED_SUFFIX_PREFERENCE = (
    "_dropped",
    "_muffled_free",
    "_noise_removed",
    "_non_speech_muted",
    "",
)
_KNOWN_EDIT_SUFFIXES = (
    "_dropped",
    "_muffled_free",
    "_noise_removed",
    "_non_speech_muted",
)

# Same speech-tag allowlist as diarization_pipeline.seglst_to_rttm
DEFAULT_SPEECH_TAGS = frozenset(
    {"unintelligible", "muffled", "foreign", "singing", "redacted"}
)
_TAG_RE = re.compile(r"\[[^\]]*\]")

# Personalized polyfit (dnsmos_local.py is_personalized_MOS=True)
_P_SIG_PERS = np.poly1d([-0.01019296, 0.02751166, 1.19576786, -0.24348726])
_P_BAK_PERS = np.poly1d([-0.04976499, 0.44276479, -0.1644611, 0.96883132])
_P_OVR_PERS = np.poly1d([-0.00533021, 0.005101, 1.18058466, -0.11236046])

_MODEL_URLS = (
    "https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx",
    "https://huggingface.co/Vyvo-Research/dnsmos/resolve/main/sig_bak_ovr.onnx",
)
_MODEL_DIR = Path(__file__).resolve().parent / "models"
_MODEL_NAME = "sig_bak_ovr.onnx"

_session = None
_session_device = ""


# ---------------------------------------------------------------------------
# Seglst speech filter (from diarization_pipeline.seglst_to_rttm)
# ---------------------------------------------------------------------------

def _norm_tag(tag: str) -> str:
    return re.sub(r"[\u200b\s]", "", tag.strip("[]")).lower()


def has_real_words(words: str) -> bool:
    no_tags = _TAG_RE.sub(" ", words)
    return any(unicodedata.category(ch)[0] in ("L", "N") for ch in no_tags)


def is_speech_segment(
    words: str, speech_tags: frozenset[str] = DEFAULT_SPEECH_TAGS
) -> bool:
    if has_real_words(words):
        return True
    tags = {_norm_tag(t) for t in _TAG_RE.findall(words)}
    return bool(tags & speech_tags)


def load_speech_seglst_rows(
    seglst_path: Path,
    speech_tags: frozenset[str] = DEFAULT_SPEECH_TAGS,
) -> list[dict]:
    segs = json.loads(seglst_path.read_text(encoding="utf-8-sig"))
    out: list[dict] = []
    for idx, seg in enumerate(segs):
        words = seg.get("words", "")
        if not is_speech_segment(words, speech_tags):
            continue
        try:
            start = float(seg["start_time"])
            end = float(seg["end_time"])
        except (KeyError, TypeError, ValueError):
            continue
        if end <= start:
            continue
        out.append({"idx": idx, "start": start, "end": end, "words": words})
    return out


# ---------------------------------------------------------------------------
# Speech-timeline window (from audio_quality_pipeline.speech_windows)
# ---------------------------------------------------------------------------

def load_mono_wav(wav_path: Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if getattr(audio, "ndim", 1) > 1:
        audio = np.mean(audio, axis=1)
    return np.asarray(audio, dtype=np.float32), int(sr)


def extract_speech_timeline_audio(wav_path: Path, seglst_path: Path) -> dict:
    """Zero non-speech regions but keep the full file timeline."""
    audio, sr = load_mono_wav(wav_path)
    rows = load_speech_seglst_rows(seglst_path)
    mask = np.zeros(len(audio), dtype=np.float32)
    speech_samples = 0
    for row in rows:
        i0 = max(0, int(round(row["start"] * sr)))
        i1 = min(len(audio), int(round(row["end"] * sr)))
        if i1 > i0:
            mask[i0:i1] = 1.0
            speech_samples += i1 - i0

    masked = audio * mask
    speech_s = float(speech_samples / sr) if sr else 0.0
    return {
        "audio": masked,
        "sample_rate": sr,
        "speech_s": round(speech_s, 3),
        "n_speech_segments": len(rows),
        "n_samples": int(speech_samples),
    }


# ---------------------------------------------------------------------------
# DNSMOS P.835 (from audio_quality_pipeline.dnsmos_p835)
# ---------------------------------------------------------------------------

def _looks_like_onnx(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 10_000:
        return False
    head = path.read_bytes()[:100]
    return not head.startswith(b"version https://git-lfs.github.com")


def _speechmos_model_fallback() -> Path | None:
    try:
        import speechmos
    except ImportError:
        return None
    path = Path(speechmos.__file__).resolve().parent / "dnsmos_models" / _MODEL_NAME
    return path if _looks_like_onnx(path) else None


def ensure_model(model_path: Path | None = None) -> Path:
    path = Path(model_path) if model_path else _MODEL_DIR / _MODEL_NAME
    if _looks_like_onnx(path):
        return path

    fallback = _speechmos_model_fallback()
    if fallback is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(fallback.read_bytes())
        return path

    if path.exists():
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for url in _MODEL_URLS:
        try:
            print(f"Downloading DNSMOS P.835 model from {url} ...", file=sys.stderr)
            urllib.request.urlretrieve(url, path)
            if _looks_like_onnx(path):
                return path
            path.unlink(missing_ok=True)
            last_err = RuntimeError(f"downloaded file is not a valid ONNX: {url}")
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            path.unlink(missing_ok=True)
    raise RuntimeError(
        f"Failed to obtain DNSMOS model at {path}. Last error: {last_err}"
    )


def _add_nvidia_dll_dirs() -> None:
    """Expose pip-installed CUDA/cuDNN bins on Windows (needed for ORT GPU)."""
    import os

    try:
        import nvidia  # type: ignore
    except ImportError:
        return
    root = Path(nvidia.__path__[0])
    for bin_dir in sorted({p.parent for p in root.rglob("*.dll")}):
        os.add_dll_directory(str(bin_dir))
        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


def _preload_cuda_dlls() -> None:
    import onnxruntime as ort

    if not hasattr(ort, "preload_dlls"):
        return
    try:
        ort.preload_dlls(cuda=True, cudnn=True, msvc=True)
    except Exception as exc:  # noqa: BLE001
        print(f"DNSMOS CUDA DLL preload skipped ({exc})", file=sys.stderr)


def _cuda_session_works(sess) -> bool:
    """Smoke-test one Conv hop; CUDA EP can load then fail at first run."""
    feats = np.zeros((1, int(INPUT_LENGTH * SAMPLING_RATE)), dtype=np.float32)
    try:
        sess.run(None, {"input_1": feats})
        return True
    except Exception:  # noqa: BLE001
        return False


def get_session(model_path: Path | None = None):
    global _session, _session_device
    if _session is not None:
        return _session

    import onnxruntime as ort

    path = ensure_model(model_path)
    _add_nvidia_dll_dirs()
    _preload_cuda_dlls()
    available = ort.get_available_providers()
    so = ort.SessionOptions()
    so.log_severity_level = 3

    if "CUDAExecutionProvider" in available:
        try:
            cand = ort.InferenceSession(
                str(path),
                sess_options=so,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            if (
                "CUDAExecutionProvider" in cand.get_providers()
                and _cuda_session_works(cand)
            ):
                _session = cand
                _session_device = cand.get_providers()[0]
                print(f"DNSMOS ONNX providers: {cand.get_providers()}", file=sys.stderr)
                return _session
            print("DNSMOS CUDA EP loaded but inference failed; using CPU.", file=sys.stderr)
        except Exception as exc:  # noqa: BLE001
            print(f"DNSMOS CUDA unavailable ({exc}); using CPU.", file=sys.stderr)

    _session = ort.InferenceSession(
        str(path), sess_options=so, providers=["CPUExecutionProvider"]
    )
    _session_device = _session.get_providers()[0] if _session.get_providers() else "unknown"
    print(f"DNSMOS ONNX providers: {_session.get_providers()}", file=sys.stderr)
    return _session


def score_audio(
    audio: np.ndarray,
    sample_rate: int,
    *,
    personalized: bool = True,
) -> dict:
    """Score mono float waveform with DNSMOS P.835 (personalized polyfit default)."""
    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1)
    audio = np.asarray(audio, dtype=np.float64).reshape(-1)
    if audio.size == 0:
        raise ValueError("empty audio for DNSMOS")

    fs = SAMPLING_RATE
    if sample_rate != fs:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=fs)
    audio = np.asarray(audio, dtype=np.float64)

    len_samples = int(INPUT_LENGTH * fs)
    while len(audio) < len_samples:
        audio = np.append(audio, audio)

    num_hops = int(np.floor(len(audio) / fs) - INPUT_LENGTH) + 1
    if num_hops < 1:
        num_hops = 1

    sess = get_session()
    hop_len = fs
    sig_l: list[float] = []

    for idx in range(num_hops):
        start = int(idx * hop_len)
        end = start + len_samples
        if end > len(audio):
            break
        seg = audio[start:end]
        if len(seg) < len_samples:
            continue
        feats = np.asarray(seg, dtype=np.float32)[np.newaxis, :]
        mos_sig_raw, mos_bak_raw, mos_ovr_raw = sess.run(None, {"input_1": feats})[0][0]
        if personalized:
            mos_sig = float(_P_SIG_PERS(float(mos_sig_raw)))
        else:
            mos_sig = float(np.poly1d([-0.08397278, 1.22083953, 0.0052439])(float(mos_sig_raw)))
        sig_l.append(mos_sig)

    if not sig_l:
        raise ValueError("audio too short for DNSMOS")

    sig = float(np.mean(sig_l))
    return {
        "sig": round(sig, 6),
        "n_hops": len(sig_l),
        "personalized": personalized,
        "device": _session_device,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def channel_stem_from_name(name: str) -> str:
    """SPK02_muffled_free.wav / SPK02.wav -> SPK02."""
    stem = Path(name).stem
    for suffix in _KNOWN_EDIT_SUFFIXES:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def resolve_edited_wav(audio_dir: Path, channel: str) -> Path | None:
    stem = channel_stem_from_name(channel)
    for suffix in _EDITED_SUFFIX_PREFERENCE:
        candidate = audio_dir / f"{stem}{suffix}.wav"
        if candidate.is_file():
            return candidate
    # Allow exact filename if user passed one
    exact = audio_dir / channel
    if exact.is_file():
        return exact
    return None


def find_wavs(
    workspace: Path,
    conversation: str | None,
    channel: str | None,
    source: str,
    wav: Path | None = None,
) -> list[Path]:
    if wav is not None:
        path = wav.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"missing --wav file: {path}")
        return [path]

    if conversation:
        conv_dirs = [workspace / conversation]
    else:
        conv_dirs = sorted(p for p in workspace.iterdir() if p.is_dir())

    wavs: list[Path] = []
    for conv_dir in conv_dirs:
        audio_dir = conv_dir / source
        if not audio_dir.is_dir():
            print(f"WARN: missing {audio_dir}", file=sys.stderr)
            continue
        if channel:
            if source == "edited":
                matched = resolve_edited_wav(audio_dir, channel)
            else:
                stem = channel_stem_from_name(channel)
                candidates = [audio_dir / f"{stem}.wav", audio_dir / channel]
                matched = next((p for p in candidates if p.is_file()), None)
            if matched is None:
                print(
                    f"WARN: no wav for channel {channel!r} in {audio_dir}",
                    file=sys.stderr,
                )
                continue
            wavs.append(matched)
        elif source == "edited":
            # One file per channel stem (prefer muffled_free > muted > plain)
            stems: set[str] = set()
            for path in audio_dir.glob("*.wav"):
                stems.add(channel_stem_from_name(path.name))
            for stem in sorted(stems):
                matched = resolve_edited_wav(audio_dir, stem)
                if matched is not None:
                    wavs.append(matched)
        else:
            wavs.extend(sorted(audio_dir.glob("*.wav")))
    return wavs


def seglst_path_for_wav(
    wav_path: Path,
    seglst: Path | None = None,
) -> Path:
    """Prefer explicit --seglst; else edited kept/shifted; else original."""
    if seglst is not None:
        path = seglst.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"missing --seglst file: {path}")
        return path

    stem = channel_stem_from_name(wav_path.name)
    conv_dir = wav_path.parent.parent
    for name in (f"{stem}_kept.seglst.json", f"{stem}_shifted.seglst.json"):
        candidate = conv_dir / "edited" / name
        if candidate.is_file():
            return candidate
    return conv_dir / "original" / f"{stem}.seglst.json"


def score_wav(wav_path: Path, seglst: Path | None = None) -> float:
    seglst_path = seglst_path_for_wav(wav_path, seglst=seglst)
    if seglst_path.is_file():
        win = extract_speech_timeline_audio(wav_path, seglst_path)
        if win["n_samples"] < 1600:
            raise ValueError(f"too little speech ({win['speech_s']}s)")
        audio, sr = win["audio"], win["sample_rate"]
    else:
        raise FileNotFoundError(f"no seglst for {channel_stem_from_name(wav_path.name)}")
    return float(score_audio(audio, sr, personalized=True)["sig"])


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
        help="Score only this conversation (e.g. NV-JA-SS08-CONVO24)",
    )
    parser.add_argument(
        "--channel",
        default=None,
        help="Score only this channel / wav (e.g. SPK02 or SPK02.wav)",
    )
    parser.add_argument(
        "--source",
        choices=("original", "edited"),
        default="original",
        help=(
            "Which subfolder to read WAVs from when --wav is not set (default: original). "
            "Seglst when --seglst is not set: edited/*_kept, else edited/*_shifted, else original/."
        ),
    )
    parser.add_argument(
        "--wav",
        type=Path,
        default=None,
        help="Explicit WAV path to score (overrides --source/--conversation/--channel)",
    )
    parser.add_argument(
        "--seglst",
        type=Path,
        default=None,
        help=(
            "Explicit seglst for speech masking (default: edited/*_kept, else "
            "*_shifted, else original/). Requires a single WAV."
        ),
    )
    args = parser.parse_args(argv)

    workspace = args.workspace.resolve()
    if not workspace.is_dir():
        print(f"ERROR: workspace not found: {workspace}", file=sys.stderr)
        return 1

    wav = args.wav.resolve() if args.wav is not None else None
    seglst = args.seglst.resolve() if args.seglst is not None else None
    try:
        wavs = find_wavs(
            workspace, args.conversation, args.channel, args.source, wav=wav
        )
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if not wavs:
        print("ERROR: no wav files found", file=sys.stderr)
        return 1

    if seglst is not None and len(wavs) > 1:
        print(
            "ERROR: --seglst requires a single WAV "
            "(pass --wav, or --conversation and --channel)",
            file=sys.stderr,
        )
        return 1

    # Warm session once so device is printed before scores
    get_session()

    for wav_path in wavs:
        try:
            rel = wav_path.relative_to(workspace)
        except ValueError:
            rel = wav_path
        try:
            sig = score_wav(wav_path, seglst=seglst)
        except Exception as exc:  # noqa: BLE001
            print(f"{rel}  ERROR: {exc}", file=sys.stderr)
            continue
        print(f"{rel}  SIG={sig:.6f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

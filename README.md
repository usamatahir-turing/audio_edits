# Editing — conversation audio tools

Tools for scoring and editing multi-channel conversation WAVs under `Workspace/`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

DNSMOS uses **CUDA** when available (`onnxruntime-gpu` + CUDA 12 / cuDNN wheels). It falls back to CPU if GPU init fails.

## Folder layout

```
Workspace/
  <conversation>/
    original/
      <channel>.wav
      <channel>.seglst.json              # speech annotations (shared by all tools)
    edited/
      <channel>_non_speech_muted.wav     # from mute_non_speech_regions.py
      <channel>_noise_removed.wav        # optional denoise / other edit
      <channel>_muffled_regions.seglst.json   # you create (muffled intervals)
      <channel>_muffled_free.wav         # from fix_muffled_regions.py
```

Common CLI flags across scripts:

| Flag | Meaning |
|------|---------|
| `--workspace` | Root of conversations (default: `./Workspace`) |
| `--conversation` | One conversation folder name |
| `--channel` | One channel, e.g. `SPK02` |

## Typical workflow

1. **Score original** with DNSMOS SIG  
2. **Mute non-speech** (optional) using `original` seglst  
3. **Mark muffled dips** in `edited/<channel>_muffled_regions.seglst.json`  
4. **Fix muffled regions** (level from surrounding context)  
5. **Re-score edited** with DNSMOS (`--source edited`)

```bash
python dnsmos_calculation.py --conversation NV-JA-SS08-CONVO24

python mute_non_speech_regions.py --conversation NV-JA-SS08-CONVO24 --channel SPK02

# Create edited/SPK02_muffled_regions.seglst.json with start_time / end_time entries

python fix_muffled_regions.py --conversation NV-JA-SS08-CONVO24 --channel SPK02

python dnsmos_calculation.py --conversation NV-JA-SS08-CONVO24 --channel SPK02 --source edited
```

---

## `dnsmos_calculation.py`

Prints **DNSMOS SIG** (personalized polyfit, speech-timeline mask, CUDA when available).

- Seglst always from `original/<channel>.seglst.json`
- Scoring window: speech intervals kept, non-speech zeroed (NSV-only rows dropped)
- `--source edited` prefers, per channel:  
  `_muffled_free` → `_noise_removed` → `_non_speech_muted` → plain `.wav`

```bash
python dnsmos_calculation.py --conversation NV-JA-SS08-CONVO24
python dnsmos_calculation.py --conversation NV-JA-SS08-CONVO24 --channel SPK02
python dnsmos_calculation.py --conversation NV-JA-SS08-CONVO24 --source edited
```

Example output:

```
DNSMOS ONNX providers: ['CUDAExecutionProvider', 'CPUExecutionProvider']
NV-JA-SS08-CONVO24\original\SPK02.wav  SIG=2.767701
```

---

## `mute_non_speech_regions.py`

Zeros audio **outside** seglst intervals (optional edge fade; default `--fade-ms 0`).

- Input: `original/<channel>.wav` + `original/<channel>.seglst.json`
- Output: `edited/<channel>_non_speech_muted.wav`

```bash
python mute_non_speech_regions.py --conversation NV-JA-SS08-CONVO24
python mute_non_speech_regions.py --conversation NV-JA-SS08-CONVO24 --channel SPK02
python mute_non_speech_regions.py --conversation NV-JA-SS08-CONVO24 --channel SPK02 --fade-ms 10
```

---

## `fix_muffled_regions.py`

Fixes **sudden quiet / muffled dips** you annotate. For each region, measures level from nearby audio and applies a clamped boost only inside that span.

- Regions file (required): `edited/<channel>_muffled_regions.seglst.json`
- Input WAV (`--source auto` default):  
  `edited/<channel>_non_speech_muted.wav` → `edited/<channel>.wav` → `original/<channel>.wav`
- Output: `edited/<channel>_muffled_free.wav`

### Muffled regions seglst format

Same style as speech seglst — a JSON array of objects with `start_time` / `end_time` (seconds):

```json
[
  {
    "session_id": "NV-JA-SS13-CONVO38",
    "speaker": "SPK07",
    "start_time": "12.40",
    "end_time": "13.85",
    "words": "[muffled]"
  }
]
```

```bash
python fix_muffled_regions.py --conversation NV-JA-SS13-CONVO38 --channel SPK07
python fix_muffled_regions.py --conversation NV-JA-SS13-CONVO38 --channel SPK07 --source original
```

Useful knobs: `--context-s`, `--max-boost-db`, `--min-boost-db`, `--floor-dbfs`, `--edge-fade-ms`.

---

## Output filename suffixes

| Edit type | Filename |
|-----------|----------|
| Non-speech muted | `<channel>_non_speech_muted.wav` |
| Noise removed | `<channel>_noise_removed.wav` |
| Muffled regions fixed | `<channel>_muffled_free.wav` |
| Muffled region labels | `<channel>_muffled_regions.seglst.json` |

---

## Notes

- Keep `original/` immutable; write derived audio only under `edited/`.
- DNSMOS model is downloaded to `models/sig_bak_ovr.onnx` on first run (or copied from an installed `speechmos` package if present).
- Reference / one-off scripts with `_reference` in the name are not part of the main CLI.
